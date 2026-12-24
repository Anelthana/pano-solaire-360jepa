"""Étape 2 : masque de ciel de référence pour chaque panorama, et jeu de test incliné.

Référence : un modèle de segmentation classique (SegFormer-B5, ADE20K) appliqué à 20 vues
perspectives non déformées, reprojetées et moyennées sur le panorama. C'est un pipeline lourd
(20 passes par image) qui sert de « vérité terrain » ; il n'est pas évalué contre lui-même.

Jeu de test : chaque panorama de test est aussi tourné d'une inclinaison aléatoire (30 à 60°),
comme une photo 360° prise de travers. Le masque est tourné exactement de la même façon.
"""
import argparse
import math
import random

import cv2
import numpy as np
import torch

from commun import (DONNEES, MASQUES, PANOS, RESULTATS, TESTS, dir_vers_uv, ecrire_json, lire_json,
                    matrice_inclinaison, tourner_pano, uv_vers_dir)

VUES = ([(0, y) for y in range(0, 360, 45)] + [(45, y) for y in range(30, 360, 60)] + [(90, 0)]
        + [(-45, y) for y in range(0, 360, 90)] + [(-90, 0)])


def rotation_vue(tangage, lacet):
    t, l = math.radians(tangage), math.radians(lacet)
    M = np.array([[1, 0, 0], [0, math.cos(t), math.sin(t)], [0, -math.sin(t), math.cos(t)]])
    Ry = np.array([[math.cos(l), 0, math.sin(l)], [0, 1, 0], [-math.sin(l), 0, math.cos(l)]])
    return Ry @ M  # vue -> monde


def rendre_vue(pano, V, taille, fov):
    f = math.tan(math.radians(fov) / 2)
    c = (np.arange(taille) + 0.5) / taille * 2 - 1
    xx, yy = np.meshgrid(c * f, -c * f)
    d = np.stack([xx, yy, np.ones_like(xx)], -1) @ V.T
    u, v = dir_vers_uv(d)
    h, w = pano.shape[:2]
    return cv2.remap(pano, (u * w - 0.5).astype(np.float32) % w,
                     np.clip(v * h - 0.5, 0, h - 1).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_WRAP)


def masque_ciel(pano_bgr, proc, modele, idx_ciel, device, taille, fov, h_sortie):
    w_sortie = 2 * h_sortie
    uu, vv = np.meshgrid((np.arange(w_sortie) + 0.5) / w_sortie, (np.arange(h_sortie) + 0.5) / h_sortie)
    d_monde = uv_vers_dir(uu, vv)
    somme = np.zeros((h_sortie, w_sortie), np.float32)
    poids = np.zeros_like(somme)
    rgb = cv2.cvtColor(pano_bgr, cv2.COLOR_BGR2RGB)
    f = math.tan(math.radians(fov) / 2)
    for tangage, lacet in VUES:
        V = rotation_vue(tangage, lacet)
        vue = rendre_vue(rgb, V, taille, fov)
        entree = proc(images=vue, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = modele(**entree).logits
        logits = torch.nn.functional.interpolate(logits, size=(taille, taille), mode="bilinear",
                                                 align_corners=False)
        p = logits.softmax(1)[0, idx_ciel].float().cpu().numpy()
        dv = d_monde @ V  # monde -> vue
        z = dv[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = dv[..., 0] / z / f, dv[..., 1] / z / f
        dedans = (z > 0) & (np.abs(x) < 0.98) & (np.abs(y) < 0.98)
        px = ((x + 1) / 2 * taille - 0.5).astype(np.float32)
        py = ((1 - y) / 2 * taille - 0.5).astype(np.float32)
        px[~dedans] = 0
        py[~dedans] = 0
        val = cv2.remap(p, px, py, cv2.INTER_LINEAR)
        wgt = np.where(dedans, np.clip(z, 0, 1) ** 4 * (1 - np.maximum(np.abs(x), np.abs(y))) + 1e-6, 0)
        somme += val * wgt
        poids += wgt
    return somme / np.maximum(poids, 1e-6)


def apercu(pano_bgr, masque, chemin):
    m = cv2.resize(masque, (pano_bgr.shape[1], pano_bgr.shape[0]))[..., None]
    bleu = np.array([255, 120, 0], np.float32)
    teinte = pano_bgr * (1 - 0.55 * m) + bleu * 0.55 * m
    cv2.imwrite(str(chemin), cv2.resize(teinte.astype(np.uint8), (1024, 512)), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", default="nvidia/segformer-b5-finetuned-ade-640-640")
    ap.add_argument("--taille", type=int, default=640, help="taille des vues perspectives")
    ap.add_argument("--fov", type=float, default=100)
    ap.add_argument("--graine", type=int, default=0)
    a = ap.parse_args()

    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(a.modele)
    proc.do_resize = False
    modele = SegformerForSemanticSegmentation.from_pretrained(a.modele).eval().to(device)
    idx_ciel = next(int(i) for i, n in modele.config.id2label.items() if n.lower() == "sky")

    jeu = lire_json(DONNEES / "jeu.json")
    ids = jeu["train"] + jeu["test"]
    apercus = RESULTATS / "apercus_verite_terrain"
    apercus.mkdir(exist_ok=True)
    for i, aid in enumerate(ids):
        dest = MASQUES / f"{aid}.png"
        if dest.exists():
            continue
        pano = cv2.imread(str(PANOS / f"{aid}.jpg"))
        m = masque_ciel(pano, proc, modele, idx_ciel, device, a.taille, a.fov, pano.shape[0])
        cv2.imwrite(str(dest), (m * 255).round().astype(np.uint8))
        if i % 10 == 0 or aid in jeu["test"][:5]:
            apercu(pano, m, apercus / f"{aid}.jpg")
        print(f"[{i + 1}/{len(ids)}] {aid} : {100 * m.mean():.0f} % de ciel")

    # Jeu de test : versions droite et inclinée, orientation au hasard
    rnd = random.Random(a.graine)
    tests = {}
    for aid in jeu["test"]:
        tangage = rnd.uniform(30, 60) * rnd.choice([-1, 1])
        roulis = rnd.uniform(-20, 20)
        lacet = rnd.uniform(0, 360)
        R = matrice_inclinaison(tangage, roulis, lacet)
        azimut_centre = rnd.uniform(0, 360)  # direction (depuis le nord) du centre de l'image
        pano = cv2.imread(str(PANOS / f"{aid}.jpg"))
        m = cv2.imread(str(MASQUES / f"{aid}.png"), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(TESTS / f"{aid}__incline.jpg"), tourner_pano(pano, R), [cv2.IMWRITE_JPEG_QUALITY, 93])
        cv2.imwrite(str(TESTS / f"{aid}__incline_masque.png"), tourner_pano(m, R))
        tests[aid] = {"tangage": tangage, "roulis": roulis, "lacet": lacet, "R": R.tolist(),
                      "azimut_centre": azimut_centre}
    ecrire_json(DONNEES / "tests.json", tests)
    print("OK : masques dans donnees/masques_ciel, tests dans donnees/tests.json")


if __name__ == "__main__":
    main()
