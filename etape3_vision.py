"""Étape 3 : 360-JEPA (et DINOv3 en comparaison) + une sonde linéaire « ciel / obstacle ».

- La sonde (régression logistique, 1025 paramètres) est entraînée sur les panoramas
  d'entraînement, droits et inclinés au hasard, puis enregistrée dans sondes/.
- L'évaluation porte sur les panoramas de test, droits puis inclinés.
- On mesure : précision des points soleil, IoU du ciel, erreur sur l'énergie solaire directe,
  temps et énergie GPU consommés pour l'inférence de test.
"""
import argparse
import random
import sys
import threading
import time

import cv2
import numpy as np
import torch

from commun import (COUCHES, DONNEES, MASQUES, PANOS, RESULTATS, SONDES, VERSIONS, CompteurEnergie,
                    charger_test, echantillon, ecrire_image, ecrire_json, energie_directe, heures_soleil, lire_image,
                    lire_json, lire_masque, matrice_inclinaison, nb_threads, nom_processeur, points_soleil, poids_sphere,
                    predire_ciel, tourner_pano)
from moteur import Moteur, choisir_appareil

HAUTEUR_ENTREE = 512


class Mesure:
    """Temps et énergie GPU d'un bloc de code (Wh), avec la part attribuable au calcul."""

    def __init__(self, compteur, device):
        self.c, self.device = compteur, device
        self.echantillons = []

    def _boucle(self):
        while not self._stop:
            self.echantillons.append((time.perf_counter(), self.c.puissance_w()))
            time.sleep(0.05)

    def puissance_repos(self, duree=3.0):
        if not self.c.ok:
            return None
        v = []
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < duree:
            v.append(self.c.puissance_w())
            time.sleep(0.05)
        return float(np.median(v))

    def __enter__(self):
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        if self.c.ok:
            if self.c.compteur:
                self.e0 = self.c.lire_mj()
            else:
                self._stop = False
                self.th = threading.Thread(target=self._boucle, daemon=True)
                self.th.start()
        return self

    def __exit__(self, *exc):
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.duree = time.perf_counter() - self.t0
        self.wh = None
        if self.c.ok:
            if self.c.compteur:
                self.wh = (self.c.lire_mj() - self.e0) / 3.6e6
            else:
                self._stop = True
                self.th.join()
                s = np.array(self.echantillons)
                self.wh = float(getattr(np, "trapezoid", getattr(np, "trapz", None))(s[:, 1], s[:, 0]) / 3600) if len(s) > 1 else None


def entrainer_sonde(X, Y, l2):
    """Régression logistique pénalisée (L-BFGS) : optimum unique, donc résultat reproductible.

    Renvoie (w, b) applicables directement aux features brutes : ciel si f @ w + b > 0.
    """
    moy, ec = X.mean(0), X.std(0) + 1e-6
    Xn = (X - moy) / ec
    p = torch.zeros(X.shape[1] + 1, requires_grad=True)
    opt = torch.optim.LBFGS([p], max_iter=100, line_search_fn="strong_wolfe")

    def perte():
        opt.zero_grad()
        v = torch.nn.functional.binary_cross_entropy_with_logits(Xn @ p[:-1] + p[-1], Y)
        v = v + l2 * (p[:-1] ** 2).sum()
        v.backward()
        return v

    opt.step(perte)
    p = p.detach()
    acc = ((Xn @ p[:-1] + p[-1] > 0) == (Y > 0.5)).float().mean().item()
    print(f"  sonde : précision entraînement {100 * acc:.1f} %")
    w = p[:-1] / ec
    return w, p[-1] - moy @ w


def images_entrainement(ids, graine):
    """Chaque panorama d'entraînement, droit puis incliné au hasard (mêmes amplitudes que le test)."""
    rnd = random.Random(graine)
    for aid in ids:
        img, masque = lire_image(PANOS / f"{aid}.jpg"), lire_masque(MASQUES / f"{aid}.png")
        yield img, masque
        R = matrice_inclinaison(rnd.uniform(30, 60) * rnd.choice([-1, 1]), rnd.uniform(-20, 20), rnd.uniform(0, 360))
        yield tourner_pano(img, R), tourner_pano(masque, R)


def cibles_patchs(masque, h, w):
    return cv2.resize(masque, (w, h), interpolation=cv2.INTER_AREA)


def inter_union(pred, ref, poids):
    p, r = pred > 0.5, ref > 0.5
    return float((poids * (p & r)).sum()), float((poids * (p | r)).sum())


def evaluer(moteur, w, b, ids, tests, mesure, affinage=True, apercus=None):
    """Scores de chaque panorama, droit et incliné. `mesure` ne chronomètre que l'inférence."""
    # Seules les images (uint8) sont gardées en mémoire ; les masques sont relus au moment du score
    entrees = {(aid, v): charger_test(aid, v)[0] for aid in ids for v in VERSIONS}
    preds = {}
    with mesure:
        for cle, img in entrees.items():
            preds[cle] = predire_ciel(moteur, w, b, img, affinage).astype(np.float16)

    par_image = []
    poids_cache = {}
    for aid, version in entrees:
        pred = preds.pop((aid, version)).astype(np.float32)
        ref = charger_test(aid, version)[1]
        if ref.shape not in poids_cache:
            poids_cache[ref.shape] = poids_sphere(*ref.shape)
        inter, union = inter_union(pred, ref, poids_cache[ref.shape])
        res = {"id": aid, "version": version, "inter_ciel": inter, "union_ciel": union}
        for pas, nom_pas in ((1.0, "horaire"), (1 / 6, "fin")):
            pts = points_soleil(tests[aid], version, ref, pas)
            p_pred = echantillon(pred, [p["u"] for p in pts], [p["v"] for p in pts])
            vis_pred = [bool(x > 0.5) for x in p_pred]
            vis_ref = [p["ciel_ref"] for p in pts]
            nets = [i for i, p in enumerate(pts) if not p["ambigu"]]
            res[nom_pas] = {
                "nb_points": len(nets),
                "bons": int(sum(vis_pred[i] == vis_ref[i] for i in nets)),
                "energie_pred": energie_directe(pts, vis_pred, pas),
                "energie_ref": energie_directe(pts, vis_ref, pas),
                "heures_pred": heures_soleil(pts, vis_pred, pas),
                "heures_ref": heures_soleil(pts, vis_ref, pas),
            }
            if nom_pas == "horaire":
                res["points"] = [{"id": p["id"], "pred": vis_pred[i], "ref": vis_ref[i],
                                  "ambigu": p["ambigu"]} for i, p in enumerate(pts)]
        par_image.append(res)
        if apercus and aid in ids[:6]:
            apercus.mkdir(parents=True, exist_ok=True)
            ecrire_image(apercus / f"{aid}__{version}.png", (cv2.resize(pred, (1024, 512)) * 255).astype(np.uint8))
    return par_image


def scores_confiance(par_image, tirages=4000):
    """Précision des points soleil et IoU du ciel (%), avec leur intervalle à 95 % (tirage des panoramas avec remise)."""
    out = {}
    for version in VERSIONS:
        r = [x for x in par_image if x["version"] == version]
        c = np.array([[x["horaire"]["bons"], x["horaire"]["nb_points"], x["inter_ciel"], x["union_ciel"]] for x in r], float)
        k = np.random.default_rng(0).integers(0, len(c), (tirages, len(c)))
        t = c[k].sum(axis=1)
        for nom, i in (("precision", 0), ("iou", 2)):
            bas, haut = np.quantile(100 * t[:, i] / t[:, i + 1], (0.025, 0.975))
            out[f"{nom}_{version}"] = {"valeur": 100 * c[:, i].sum() / c[:, i + 1].sum(), "bas": bas, "haut": haut}
    return {"nb_panoramas": len(par_image) // len(VERSIONS), **out}


def evaluer_etendu(noms, appareil, compteur, jeu, tests):
    """Évalue les sondes publiées, sans nouvel entraînement, sur les panoramas ajoutés au test."""
    bilan = lire_json(RESULTATS / "test_etendu.json", {})  # garde les modèles qui ne sont pas réévalués
    for nom in noms:
        sonde, depart = np.load(SONDES / f"{nom}.npz"), lire_json(RESULTATS / f"vision_{nom}.json")
        hauteur, couches = int(sonde["hauteur"]), int(sonde["couches"])
        if (depart["hauteur_entree"], depart["couches"]) != (hauteur, couches):
            sys.exit(f"{nom} : le jeu de test de départ a été analysé avec d'autres réglages que ceux de la sonde "
                     f"publiée. Relance d'abord etape3_vision.py --modeles {nom}")
        moteur = Moteur(nom, hauteur, couches, appareil)
        ids, par_image = jeu["test_etendu"], []
        for i in range(0, len(ids), 10):  # par lots : la mémoire reste bornée
            par_image += evaluer(moteur, sonde["w"], sonde["b"], ids[i:i + 10], tests, Mesure(compteur, appareil))
            print(f"  [{nom}] {min(i + 10, len(ids))}/{len(ids)}", flush=True)
        for x in par_image:
            del x["points"]
        ecrire_json(RESULTATS / f"etendu_{nom}.json", par_image)
        bilan[nom] = {"ajoutes": scores_confiance(par_image),
                      "ensemble": scores_confiance(depart["par_image"] + par_image)}
        for jeu_nom, r in bilan[nom].items():
            print(f"  {nom}, {jeu_nom} ({r['nb_panoramas']} panoramas) : " + ", ".join(
                f"{k} {v['valeur']:.1f} [{v['bas']:.1f} ; {v['haut']:.1f}]" for k, v in r.items() if k != "nb_panoramas"))
    ecrire_json(RESULTATS / "test_etendu.json", bilan)


def fichier_sonde(nom, hauteur, couches):
    """Avec d'autres réglages, la sonde va dans un fichier à part : ombrage.py, sa marge d'erreur et son redressement ne
    valent que pour les réglages par défaut."""
    return SONDES / (f"{nom}.npz" if (hauteur, couches) == (HAUTEUR_ENTREE, COUCHES) else f"{nom}_{hauteur}_{couches}.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modeles", default="360jepa_p,360jepa_c,dinov3",
                    help="liste parmi 360jepa_p, 360jepa_c, dinov3 (DINOv3 demande un accès Hugging Face)")
    ap.add_argument("--hauteur", type=int, default=HAUTEUR_ENTREE, help="hauteur d'entrée (largeur = 2x)")
    ap.add_argument("--couches", type=int, default=COUCHES, help="blocs du ViT utilisés, de 1 à 24")
    ap.add_argument("--appareil", default="auto", choices=("auto", "cuda", "directml", "cpu"))
    ap.add_argument("--sans-affinage", action="store_true", help="ne pas recaler le contour du ciel sur l'image")
    ap.add_argument("--graine", type=int, default=1234, help="inclinaisons tirées pour l'entraînement")
    ap.add_argument("--l2", type=float, default=1e-3, help="régularisation de la sonde")
    ap.add_argument("--etendu", action="store_true",
                    help="évalue seulement les sondes publiées sur les panoramas ajoutés par etape1 --test-etendu")
    a = ap.parse_args()

    appareil = choisir_appareil(a.appareil)
    torch.set_num_threads(nb_threads())
    compteur = CompteurEnergie()
    if appareil != "cuda":
        compteur.ok = False  # NVML ne mesure que les cartes NVIDIA
    print(f"Appareil : {appareil}"
          + ("" if compteur.ok else " (pas de mesure d'énergie directe : estimation à l'étape 5)"))
    jeu = lire_json(DONNEES / "jeu.json")
    tests = lire_json(DONNEES / "tests.json")

    noms = [n.strip() for n in a.modeles.split(",")]
    if a.etendu:
        if not jeu.get("test_etendu"):
            sys.exit("Aucun panorama ajouté au test : lance etape1_donnees.py --test-etendu 90, puis l'étape 2")
        noms = [n for n in noms if (SONDES / f"{n}.npz").exists()]
        if not noms:
            sys.exit(f"Pas de sonde publiée pour {a.modeles}")
        return evaluer_etendu(noms, appareil, compteur, jeu, tests)
    rates = []
    for nom in noms:
        try:
            moteur = Moteur(nom, a.hauteur, a.couches, appareil)
        except Exception as e:
            print(f"\n[{nom}] ignoré : {e}")
            if nom == "dinov3":
                print("  -> Pour DINOv3 : demande l'accès sur https://huggingface.co/"
                      "facebook/dinov3-vitl16-pretrain-lvd1689m puis lance `hf auth login`.")
            else:
                rates.append(nom)
            continue
        print(f"\n=== {nom} ===")

        # 1) Features des panoramas d'entraînement et cibles par patch
        t0 = time.perf_counter()
        X, Y = [], []
        for img, masque in images_entrainement(jeu["train"], a.graine):
            f = moteur(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            damier = np.indices(f.shape[:2]).sum(0) % 2 == 0  # un patch sur deux suffit et divise la mémoire par 2
            X.append(torch.from_numpy(f[damier]))
            Y.append(torch.from_numpy(cibles_patchs(masque, *f.shape[:2])[damier]))
        X, Y = torch.cat(X), torch.cat(Y)
        print(f"  features d'entraînement : {time.perf_counter() - t0:.0f} s")

        # 2) Sonde linéaire
        w, b = (p.numpy() for p in entrainer_sonde(X, Y, a.l2))
        del X, Y
        np.savez(fichier_sonde(nom, a.hauteur, a.couches), w=w, b=b, hauteur=a.hauteur, couches=a.couches)

        # 3) Évaluation : inférence chronométrée puis calcul des scores
        mesure = Mesure(compteur, appareil)
        repos_w = mesure.puissance_repos()
        predire_ciel(moteur, w, b, charger_test(jeu["test"][0], "droite")[0])  # échauffement
        par_image = evaluer(moteur, w, b, jeu["test"], tests, mesure, not a.sans_affinage,
                            RESULTATS / "predictions" / nom)
        nb_img = len(par_image)
        wh_net = None
        if mesure.wh is not None and repos_w is not None:
            wh_net = max(0.0, mesure.wh - repos_w * mesure.duree / 3600)
        print(f"  inférence : {nb_img} images en {mesure.duree:.1f} s"
              + (f", {mesure.wh:.3f} Wh au total ({wh_net:.3f} Wh au-dessus du repos)" if mesure.wh else ""))

        ecrire_json(RESULTATS / f"vision_{nom}.json", {
            "modele": nom, "appareil": appareil, "gpu": moteur.materiel, "hauteur_entree": a.hauteur,
            "couches": a.couches, "processeur": nom_processeur(),
            "nb_images": nb_img, "duree_s": mesure.duree, "wh_total": mesure.wh, "wh_net": wh_net,
            "puissance_repos_w": repos_w, "par_image": par_image})
        for version in VERSIONS:
            r = [x for x in par_image if x["version"] == version]
            acc = sum(x["horaire"]["bons"] for x in r) / max(1, sum(x["horaire"]["nb_points"] for x in r))
            print(f"  {version:8s} : précision points soleil {100 * acc:.1f} %, "
                  f"IoU ciel {100 * sum(x['inter_ciel'] for x in r) / max(1e-9, sum(x['union_ciel'] for x in r)):.1f} %")
        del moteur
        if appareil == "cuda":
            torch.cuda.empty_cache()
    if rates:
        sys.exit(f"Non évalué : {', '.join(rates)}. Les résultats enregistrés pour ce modèle sont donc anciens.")


if __name__ == "__main__":
    main()
