"""Calibre la marge d'erreur affichée par ombrage.py (à relancer si le modèle ou la sonde changent).

1. Validation croisée : chaque panorama d'entraînement est analysé par une sonde qui ne l'a jamais vu.
2. Pour plusieurs orientations, on compare la perte annuelle d'énergie directe obtenue avec le masque
   prédit et avec le masque de référence. L'écart, rapporté à l'indécision du masque, donne un score.
3. Le quantile à 90 % de ces scores est enregistré dans sondes/marge_<modele>.json. Seuls comptent les cas où des
   obstacles cachent une vraie part du soleil : ailleurs le masque est presque toujours juste, et les inclure
   donnerait une marge trop étroite quand elle sert.
4. Contrôle sur les panoramas de test : la référence doit tomber dans l'intervalle au moins 9 fois sur 10.

La marge vaut donc par rapport à la référence (SegFormer), pas par rapport à une mesure sur le terrain.
"""
import argparse

import cv2
import numpy as np
import torch

from commun import (DONNEES, MASQUES, PANOS, RACINE, SONDES, affiner, agrandir_logits, ecrire_image, ecrire_json,
                    empreinte_sonde, lire_image, lire_json, lire_masque, nb_threads, predire_ciel)
from etape3_vision import cibles_patchs, entrainer_sonde, images_entrainement
from moteur import Moteur
from ombrage import PLANCHER_INDECISION, perte_et_indecision, soleil_annee

NB_BLOCS = 5
AZIMUTS = range(0, 360, 45)
COUVERTURE = 0.90
PERTE_MIN = 5  # points de % : perte annuelle à partir de laquelle une photo compte pour la calibration


def masques_hors_echantillon(nom, ids, dossier, sonde, appareil):
    """Masque de chaque panorama d'entraînement, prédit par une sonde entraînée sans lui."""
    if all((dossier / f"{aid}.png").exists() for aid in ids):
        return
    moteur = Moteur(nom, int(sonde["hauteur"]), int(sonde["couches"]), appareil)
    F, X, Y = [], [], []
    for i, (img, masque) in enumerate(images_entrainement(ids, 1234)):  # droit, incliné, droit, incliné...
        f = moteur(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        damier = np.indices(f.shape[:2]).sum(0) % 2 == 0
        X.append(f[damier])
        Y.append(cibles_patchs(masque, *f.shape[:2])[damier])
        if i % 2 == 0:
            F.append(f.astype(np.float16))
    del moteur
    for k in range(NB_BLOCS):
        garde = [i for i in range(len(X)) if (i // 2) % NB_BLOCS != k]
        w, b = (p.numpy() for p in entrainer_sonde(torch.from_numpy(np.concatenate([X[i] for i in garde])),
                                                   torch.from_numpy(np.concatenate([Y[i] for i in garde])), 1e-3))
        for j in range(k, len(ids), NB_BLOCS):
            img = lire_image(PANOS / f"{ids[j]}.jpg")
            prob = 1 / (1 + np.exp(-agrandir_logits(F[j].astype(np.float32) @ w + b, *img.shape[:2])))
            ecrire_image(dossier / f"{ids[j]}.png", (affiner(prob, img) * 255).round().astype(np.uint8))


def masques_test(nom, ids, dossier, sonde, appareil):
    if all((dossier / f"{aid}.png").exists() for aid in ids):
        return
    moteur = Moteur(nom, int(sonde["hauteur"]), int(sonde["couches"]), appareil)
    for aid in ids:
        ciel = predire_ciel(moteur, sonde["w"], sonde["b"], lire_image(PANOS / f"{aid}.jpg"))
        ecrire_image(dossier / f"{aid}.png", (ciel * 255).round().astype(np.uint8))


def ecarts(ids, dossier, soleil):
    """Pour chaque panorama et orientation : perte prédite, perte de référence, indécision (points de %)."""
    out = np.zeros((len(ids), len(AZIMUTS), 3))
    for i, aid in enumerate(ids):
        pred, ref = (lire_masque(d / f"{aid}.png") for d in (dossier, MASQUES))
        for j, az in enumerate(AZIMUTS):
            perte, indecision = perte_et_indecision(pred, soleil, az)
            out[i, j] = perte, perte_et_indecision(ref, soleil, az)[0], indecision
    return out


def calibrer(e):
    """Facteur de la marge : quantile à 90 % des écarts rapportés à l'indécision, là où des obstacles comptent."""
    score = np.abs(e[..., 0] - e[..., 1]) / (e[..., 2] + PLANCHER_INDECISION)
    return float(np.quantile(score[e[..., 0] >= PERTE_MIN], COUVERTURE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", default="360jepa_p", choices=("360jepa_p", "360jepa_c"))
    ap.add_argument("--lat", type=float, default=48.85)
    ap.add_argument("--appareil", default="auto", choices=("auto", "cuda", "directml", "cpu"))
    a = ap.parse_args()
    torch.set_num_threads(nb_threads())
    jeu = lire_json(DONNEES / "jeu.json")
    sonde = np.load(SONDES / f"{a.modele}.npz")
    dossier = RACINE / "_cache" / "marge" / f"{a.modele}_{empreinte_sonde(sonde)}"
    dossier.mkdir(parents=True, exist_ok=True)
    masques_hors_echantillon(a.modele, jeu["train"], dossier, sonde, a.appareil)
    tests = jeu["test"] + jeu.get("test_etendu", [])
    masques_test(a.modele, tests, dossier, sonde, a.appareil)

    soleil = soleil_annee(a.lat, inclinaison=30, orientation=0)
    facteur = calibrer(ecarts(jeu["train"], dossier, soleil))
    t = ecarts(tests, dossier, soleil)
    marge = facteur * (t[..., 2] + PLANCHER_INDECISION)
    dedans, obstacles = np.abs(t[..., 0] - t[..., 1]) <= marge, t[..., 0] >= PERTE_MIN
    bilan = {"modele": a.modele, "sonde": empreinte_sonde(sonde), "couverture_visee": COUVERTURE, "facteur": facteur,
             "couverture_test": float(dedans.mean()), "couverture_test_avec_obstacles": float(dedans[obstacles].mean()),
             "marge_mediane_test_points": float(np.median(marge)),
             "marge_mediane_test_avec_obstacles_points": float(np.median(marge[obstacles])),
             "ecart_moyen_test_points": float(np.abs(t[..., 0] - t[..., 1]).mean()),
             "biais_test_points": float((t[..., 0] - t[..., 1]).mean()),
             "nb_panoramas_calibration": len(jeu["train"]), "nb_panoramas_test": len(tests)}
    ecrire_json(SONDES / f"marge_{a.modele}.json", bilan)
    for k, v in bilan.items():
        print(f"  {k} : {v:.3f}" if isinstance(v, float) else f"  {k} : {v}")


if __name__ == "__main__":
    main()
