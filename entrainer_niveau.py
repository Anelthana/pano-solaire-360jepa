"""Entraîne la sonde de niveau (niveau.py) sur les panoramas d'entraînement, penchés au hasard de 0 à 60°.

Contrôle par validation croisée : chaque panorama est redressé par une sonde qui ne l'a jamais vu.
Résultat dans sondes/niveau_<modele>.npz.
"""
import argparse
import os

import cv2
import numpy as np

from commun import DONNEES, PANOS, RACINE, SONDES, empreinte, lire_image, lire_json, tourner_pano
from moteur import Moteur
from niveau import directions_blocs, redresser, rotation, verticale

NB_BLOCS = 5
VERSIONS = 5  # versions penchées par panorama, en plus de la photo droite


def rotation_au_hasard(rng, maximum=60):
    """Inclinaison uniforme de 0 à maximum, dans une direction et avec un cap quelconques."""
    i, sens, cap = np.radians(rng.uniform(0, maximum)), rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
    lacet = np.array([[np.cos(cap), 0, np.sin(cap)], [0, 1, 0], [-np.sin(cap), 0, np.cos(cap)]])
    return rotation([np.sin(i) * np.cos(sens), np.cos(i), np.sin(i) * np.sin(sens)]) @ lacet


def resoudre(A, B, penalite):
    """Moindres carrés pondérés, pénalisés selon la variance de chaque feature. A = X'PX et B = X'Py, avec biais."""
    n = A[-1, -1]
    moy, my = A[:-1, -1] / n, B[-1] / n
    C = A[:-1, :-1] / n - np.outer(moy, moy)
    w = np.linalg.solve(C + penalite * np.diag(np.diag(C)), B[:-1] / n - moy * my)
    return w, my - moy @ w


def erreur(haut, R):
    return float(np.degrees(np.arccos(np.clip(haut @ R[:, 1], -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", default="360jepa_p", choices=("360jepa_p", "360jepa_c"))
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--appareil", default="auto", choices=("auto", "cuda", "directml", "cpu"))
    a = ap.parse_args()
    ids = lire_json(DONNEES / "jeu.json")["train"]
    sonde = np.load(SONDES / f"{a.modele}.npz")
    dossier = RACINE / "_cache" / "niveau" / a.modele
    dossier.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.graine)
    rotations = [[np.eye(3)] + [rotation_au_hasard(rng) for _ in range(VERSIONS)] for _ in ids]
    reglages = int(sonde["hauteur"]), int(sonde["couches"])
    fichiers = [dossier / f"{aid}_{empreinte(reglages, *r)}.npy" for aid, r in zip(ids, rotations)]

    moteur = None
    A, B = np.zeros((NB_BLOCS, 1025, 1025)), np.zeros((NB_BLOCS, 1025))
    for i, aid in enumerate(ids):
        if not fichiers[i].exists():
            moteur = moteur or Moteur(a.modele, *reglages, a.appareil)
            img = cv2.cvtColor(lire_image(PANOS / f"{aid}.jpg"), cv2.COLOR_BGR2RGB)
            provisoire = dossier / "provisoire.npy"  # un arrêt en cours d'écriture ne laisse pas de fichier incomplet
            np.save(provisoire, np.stack([moteur(tourner_pano(img, R)) for R in rotations[i]]).astype(np.float16))
            os.replace(provisoire, fichiers[i])
            print(f"[{i + 1}/{len(ids)}] {aid}", flush=True)
        F = np.load(fichiers[i]).astype(np.float32)
        d, p = directions_blocs(*F.shape[1:3])
        for f, R in zip(F, rotations[i]):
            X = np.c_[f.reshape(len(d), -1), np.ones(len(d), np.float32)].astype(np.float64)
            A[i % NB_BLOCS] += (X * p[:, None]).T @ X
            B[i % NB_BLOCS] += (X * p[:, None]).T @ (d @ R[:, 1])

    print("pénalité  erreur médiane / moyenne / 90 % (degrés), une seule passe, validation croisée")
    scores = {}
    for penalite in (1e-3, 1e-2, 1e-1, 1.0):
        e = []
        for k in range(NB_BLOCS):
            w, b = resoudre(A.sum(0) - A[k], B.sum(0) - B[k], penalite)
            for i in range(k, len(ids), NB_BLOCS):
                F = np.load(fichiers[i], mmap_mode="r")
                e += [erreur(verticale(f.astype(np.float32), w, b), R) for f, R in zip(F, rotations[i])]
        scores[penalite] = np.mean(e)
        print(f"{penalite:8g}  {np.median(e):.2f} / {np.mean(e):.2f} / {np.quantile(e, 0.9):.2f}", flush=True)
    penalite = min(scores, key=scores.get)
    # Deuxième passe : photo redressée une première fois, puis relue. Une photo droite et une penchée par panorama.
    moteur = moteur or Moteur(a.modele, *reglages, a.appareil)
    e = np.zeros((len(ids), 2, 2))  # panorama, (droite, penchée), (passe 1, passe 2)
    for i, aid in enumerate(ids):
        k = i % NB_BLOCS
        w, b = resoudre(A.sum(0) - A[k], B.sum(0) - B[k], penalite)
        F = np.load(fichiers[i], mmap_mode="r")
        img = lire_image(PANOS / f"{aid}.jpg")
        for j in range(2):
            vraie = rotations[i][j]
            R1 = rotation(verticale(F[j].astype(np.float32), w, b))
            f = moteur(cv2.cvtColor(redresser(tourner_pano(img, vraie), R1), cv2.COLOR_BGR2RGB))
            R2 = rotation(R1 @ verticale(f, w, b))
            e[i, j] = erreur(R1[:, 1], vraie), erreur(R2[:, 1], vraie)
    np.save(dossier / "erreurs_deux_passes.npy", e)
    for j, nom in enumerate(("droites", "penchées")):
        for p in range(2):
            q = np.quantile(e[:, j, p], (0.5, 0.9, 0.95))
            print(f"photos {nom}, passe {p + 1} : médiane {q[0]:.2f}, 90 % {q[1]:.2f}, 95 % {q[2]:.2f} degrés", flush=True)
    w, b = resoudre(A.sum(0), B.sum(0), penalite)
    np.savez(SONDES / f"niveau_{a.modele}.npz", w=w.astype(np.float32), b=np.float32(b),
             hauteur=sonde["hauteur"], couches=sonde["couches"])
    print(f"OK : sondes/niveau_{a.modele}.npz (pénalité {penalite:g})")


if __name__ == "__main__":
    main()
