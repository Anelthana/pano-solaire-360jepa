"""Évalue le redressement automatique de bout en bout, sur les panoramas de test.

Chaque panorama est analysé droit, à peine penché (1 à 5°), un peu penché (5 à 20°) et très penché (30 à 60°), sans
l'aide d'un capteur. On compare la perte annuelle d'énergie directe obtenue avec celle de la référence, avec et sans
redressement, et on vérifie que l'intervalle affiché par ombrage.py contient bien la référence. La direction de la photo
est supposée exacte. Résultat dans resultats/niveau_<modele>.json.
"""
import argparse

import numpy as np

from commun import (DONNEES, MASQUES, PANOS, RESULTATS, SONDES, ecrire_json, lire_image, lire_json, lire_masque,
                    predire_ciel, tourner_pano)
from entrainer_niveau import rotation_au_hasard
from moteur import Moteur
from niveau import angle_entre, charger_sonde, estimer_rotation, inclinaison, redresser
from ombrage import choisir_niveau, intervalle, perte_et_indecision, soleil_annee

CAS = {"droite": (0, 0), "à peine penchée": (1, 5), "un peu penchée": (5, 20), "très penchée": (30, 60)}


def tirer_rotation(rng, mini, maxi):
    while True:
        R = rotation_au_hasard(rng, maxi) if maxi else np.eye(3)
        if inclinaison(R) >= mini - 1e-6:
            return R


def mesurer(moteur, sonde, sonde_niveau, facteur, soleil, pano, ref, azimut_centre, rng):
    """Analyse un panorama dans chaque cas, et compare la perte annuelle obtenue à celle de la référence."""
    perte_ref = perte_et_indecision(ref, soleil, azimut_centre)[0]
    lignes = []
    for cas, bornes in CAS.items():
        vraie = tirer_rotation(rng, *bornes)
        img = tourner_pano(pano, vraie)
        avant = vraie.T @ [0, 0, 1]  # direction visée au centre de la photo penchée
        az = azimut_centre + np.degrees(np.arctan2(avant[0], avant[2]))
        lue = estimer_rotation(moteur, sonde_niveau, img)
        R, _, erreur_niveau = choisir_niveau(lue, {})
        ciel, ciel_brut = (predire_ciel(moteur, sonde["w"], sonde["b"], x) for x in (redresser(img, R), img))
        lignes.append({"cas": cas, "inclinaison": inclinaison(vraie), "erreur_lecture_deg": angle_entre(lue, vraie),
                       "erreur_restante_deg": angle_entre(R, vraie), "perte_ref": perte_ref,
                       "perte_sans_redressement": perte_et_indecision(ciel_brut, soleil, az)[0],
                       "perte_redressee": perte_et_indecision(ciel, soleil, az)[0],
                       "intervalle": intervalle(ciel, soleil, az, facteur, 0, erreur_niveau)})
    return lignes


def resumer(lignes):
    lecture, restante, ref, sans, avec = (np.array([x[k] for x in lignes]) for k in (
        "erreur_lecture_deg", "erreur_restante_deg", "perte_ref", "perte_sans_redressement", "perte_redressee"))
    bas, haut = np.array([x["intervalle"] for x in lignes]).T
    return {"nb_photos": len(lignes), "erreur_lecture_mediane_deg": float(np.median(lecture)),
            "erreur_lecture_q90_deg": float(np.quantile(lecture, 0.9)),
            "erreur_restante_mediane_deg": float(np.median(restante)),
            "ecart_moyen_sans_points": float(np.abs(sans - ref).mean()),
            "ecart_moyen_avec_points": float(np.abs(avec - ref).mean()),
            "couverture_intervalle": float(((bas <= ref) & (ref <= haut)).mean()),
            "largeur_moyenne_intervalle": float((haut - bas).mean())}


def enregistrer(modele, lignes):
    """Bilan par cas : toutes les photos, puis celles où des obstacles cachent plus de 5 % de l'énergie directe."""
    bilan = {cas: {groupe: resumer([x for x in lignes if x["cas"] == cas and x["perte_ref"] >= seuil])
                   for groupe, seuil in (("toutes", 0), ("avec obstacles", 5))} for cas in CAS}
    for cas, groupes in bilan.items():
        for groupe, r in groupes.items():
            print(f"{cas}, {groupe} :", {k: round(v, 2) for k, v in r.items()})
    ecrire_json(RESULTATS / f"niveau_{modele}.json", {"modele": modele, "bilan": bilan, "photos": lignes})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", default="360jepa_p", choices=("360jepa_p", "360jepa_c"))
    ap.add_argument("--appareil", default="auto", choices=("auto", "cuda", "directml", "cpu"))
    a = ap.parse_args()
    jeu, tests = lire_json(DONNEES / "jeu.json"), lire_json(DONNEES / "tests.json")
    ids = jeu["test"] + jeu.get("test_etendu", [])
    sonde = np.load(SONDES / f"{a.modele}.npz")
    sonde_niveau = charger_sonde(a.modele, sonde)
    facteur = lire_json(SONDES / f"marge_{a.modele}.json")["facteur"]
    moteur = Moteur(a.modele, int(sonde["hauteur"]), int(sonde["couches"]), a.appareil)
    soleil, lignes = soleil_annee(48.85), []
    for i, aid in enumerate(ids):
        pano, ref = lire_image(PANOS / f"{aid}.jpg"), lire_masque(MASQUES / f"{aid}.png")
        lignes += [{"id": aid, **x} for x in mesurer(moteur, sonde, sonde_niveau, facteur, soleil, pano, ref,
                                                     tests[aid]["azimut_centre"], np.random.default_rng((1, i)))]
        print(f"[{i + 1}/{len(ids)}] {aid}", flush=True)
    enregistrer(a.modele, lignes)


if __name__ == "__main__":
    main()
