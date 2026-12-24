"""Étape 3 : 360-JEPA (et DINOv3 en comparaison) + une sonde linéaire « ciel / obstacle ».

- La sonde (régression logistique, 1025 paramètres) est entraînée sur les panoramas
  d'entraînement, droits et inclinés au hasard, puis enregistrée dans sondes/.
- L'évaluation porte sur les panoramas de test, droits puis inclinés.
- On mesure : précision des points soleil, IoU du ciel, erreur sur l'énergie solaire directe,
  temps et énergie GPU consommés pour l'inférence de test.
"""
import argparse
import random
import threading
import time

import cv2
import numpy as np
import torch

from commun import (COUCHES, DONNEES, MASQUES, PANOS, RESULTATS, SONDES, VERSIONS, CompteurEnergie,
                    charger_test, echantillon, ecrire_json, energie_directe, heures_soleil, lire_json,
                    matrice_inclinaison, nb_threads, nom_processeur, points_soleil, poids_sphere,
                    predire_ciel, tourner_pano)
from moteur import Moteur, choisir_appareil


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
        img = cv2.imread(str(PANOS / f"{aid}.jpg"))
        masque = cv2.imread(str(MASQUES / f"{aid}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        yield img, masque
        R = matrice_inclinaison(rnd.uniform(30, 60) * rnd.choice([-1, 1]), rnd.uniform(-20, 20), rnd.uniform(0, 360))
        yield tourner_pano(img, R), tourner_pano(masque, R)


def cibles_patchs(masque, h, w):
    return cv2.resize(masque, (w, h), interpolation=cv2.INTER_AREA)


def inter_union(pred, ref, poids):
    p, r = pred > 0.5, ref > 0.5
    return float((poids * (p & r)).sum()), float((poids * (p | r)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modeles", default="360jepa_p,360jepa_c,dinov3",
                    help="liste parmi 360jepa_p, 360jepa_c, dinov3 (DINOv3 demande un accès Hugging Face)")
    ap.add_argument("--hauteur", type=int, default=512, help="hauteur d'entrée (largeur = 2x)")
    ap.add_argument("--couches", type=int, default=COUCHES, help="blocs du ViT utilisés, de 1 à 24")
    ap.add_argument("--appareil", default="auto", choices=("auto", "cuda", "directml", "cpu"))
    ap.add_argument("--sans-affinage", action="store_true", help="ne pas recaler le contour du ciel sur l'image")
    ap.add_argument("--graine", type=int, default=1234, help="inclinaisons tirées pour l'entraînement")
    ap.add_argument("--l2", type=float, default=1e-3, help="régularisation de la sonde")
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

    for nom in a.modeles.split(","):
        nom = nom.strip()
        try:
            moteur = Moteur(nom, a.hauteur, a.couches, appareil)
        except Exception as e:
            print(f"\n[{nom}] ignoré : {e}")
            if nom == "dinov3":
                print("  -> Pour DINOv3 : demande l'accès sur https://huggingface.co/"
                      "facebook/dinov3-vitl16-pretrain-lvd1689m puis lance `hf auth login`.")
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
        np.savez(SONDES / f"{nom}.npz", w=w, b=b, hauteur=a.hauteur, couches=a.couches)

        # 3) Évaluation : inférence chronométrée puis calcul des scores
        mesure = Mesure(compteur, appareil)
        repos_w = mesure.puissance_repos()
        # Seules les images (uint8) sont gardées en mémoire ; les masques sont relus au moment du score
        entrees = {(aid, v): charger_test(aid, v)[0] for aid in jeu["test"] for v in VERSIONS}
        predire_ciel(moteur, w, b, entrees[next(iter(entrees))])  # échauffement
        preds = {}
        with mesure:
            for cle, img in entrees.items():
                preds[cle] = predire_ciel(moteur, w, b, img, not a.sans_affinage).astype(np.float16)
        nb_img = len(entrees)
        wh_net = None
        if mesure.wh is not None and repos_w is not None:
            wh_net = max(0.0, mesure.wh - repos_w * mesure.duree / 3600)
        print(f"  inférence : {nb_img} images en {mesure.duree:.1f} s"
              + (f", {mesure.wh:.3f} Wh au total ({wh_net:.3f} Wh au-dessus du repos)" if mesure.wh else ""))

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
            if aid in jeu["test"][:6]:
                d = RESULTATS / "predictions" / nom
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{aid}__{version}.png"), (cv2.resize(pred, (1024, 512)) * 255).astype(np.uint8))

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


if __name__ == "__main__":
    main()
