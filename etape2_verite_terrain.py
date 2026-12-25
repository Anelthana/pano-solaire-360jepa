"""Étape 2 : masque de ciel de référence pour chaque panorama, et jeu de test incliné.

Référence : un modèle de segmentation classique (SegFormer-B2, ADE20K) appliqué à 20 vues
perspectives non déformées, reprojetées et moyennées sur le panorama. C'est un pipeline lourd
(20 passes par image) qui sert de « vérité terrain » ; il n'est pas évalué contre lui-même.

Jeu de test : chaque panorama de test est aussi tourné d'une inclinaison aléatoire (30 à 60°),
comme une photo 360° prise de travers. Le masque est tourné exactement de la même façon.
"""
import argparse
import math
import random
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from commun import (DONNEES, MASQUES, PANOS, POIDS, RESULTATS, TESTS, dir_vers_uv, ecrire_image, ecrire_json,
                    lire_image, lire_json, matrice_inclinaison, tourner_pano, uv_vers_dir)

VUES = ([(0, y) for y in range(0, 360, 45)] + [(45, y) for y in range(30, 360, 60)] + [(90, 0)]
        + [(-45, y) for y in range(0, 360, 90)] + [(-90, 0)])


def rotation_vue(tangage, lacet):
    t, l = math.radians(tangage), math.radians(lacet)
    M = np.array([[1, 0, 0], [0, math.cos(t), math.sin(t)], [0, -math.sin(t), math.cos(t)]])
    Ry = np.array([[math.cos(l), 0, math.sin(l)], [0, 1, 0], [-math.sin(l), 0, math.cos(l)]])
    return Ry @ M  # vue -> monde


def preparer_vues(h, w, taille, fov, h_sortie):
    """Tables de reprojection des 20 vues : elles ne dépendent pas de l'image, on les calcule une fois."""
    f = math.tan(math.radians(fov) / 2)
    c = (np.arange(taille) + 0.5) / taille * 2 - 1
    xx, yy = np.meshgrid(c * f, -c * f)
    rayons = np.stack([xx, yy, np.ones_like(xx)], -1)
    w_sortie = 2 * h_sortie
    uu, vv = np.meshgrid((np.arange(w_sortie) + 0.5) / w_sortie, (np.arange(h_sortie) + 0.5) / h_sortie)
    d_monde = uv_vers_dir(uu, vv).reshape(-1, 3)
    vues, poids = [], np.zeros(len(d_monde), np.float32)
    for tangage, lacet in VUES:
        V = rotation_vue(tangage, lacet)
        # panorama -> vue
        u, v = dir_vers_uv(rayons @ V.T)
        aller = ((u * w - 0.5).astype(np.float32) % w, np.clip(v * h - 0.5, 0, h - 1).astype(np.float32))
        # vue -> panorama, seulement pour les pixels couverts par la vue
        dv = d_monde @ V
        z = dv[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = dv[:, 0] / z / f, dv[:, 1] / z / f
        idx = np.flatnonzero((z > 0) & (np.abs(x) < 0.98) & (np.abs(y) < 0.98))
        x, y, z = x[idx], y[idx], z[idx]
        px = ((x + 1) / 2 * taille - 0.5).astype(np.float32)
        py = ((1 - y) / 2 * taille - 0.5).astype(np.float32)
        wgt = np.clip(z, 0, 1) ** 4 * (1 - np.maximum(np.abs(x), np.abs(y))) + 1e-6
        poids[idx] += wgt
        vues.append((aller, idx.astype(np.int32), _en_grille(px), _en_grille(py), wgt))
    return {"vues": vues, "poids": poids, "taille": taille, "forme": (h_sortie, w_sortie)}


def _en_grille(a, largeur=1024):
    """cv2.remap limite chaque dimension à 32767 : on range la liste de points en lignes de 1024."""
    return np.pad(a, (0, -len(a) % largeur)).reshape(-1, largeur)


class Logits(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(pixel_values=x).logits


class SegformerDirectML:
    """SegFormer sur une carte graphique AMD ou Intel, avec la même interface que le modèle PyTorch."""

    def __init__(self, modele, taille, chemin):
        from moteur import convertir, ouvrir_session
        if not chemin.exists():
            print("  conversion de SegFormer pour la carte graphique (une seule fois)...", flush=True)
            convertir(Logits(modele).eval(), (1, 3, taille, taille), chemin)
        self.session = ouvrir_session(str(chemin))

    def __call__(self, pixel_values):
        return SimpleNamespace(logits=torch.from_numpy(self.session.run(None, {"x": pixel_values.numpy()})[0]))


def charger_segformer(nom, taille, appareil="auto"):
    """Préparation d'image, modèle, indice de la classe « ciel » et appareil PyTorch des entrées."""
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
    from moteur import choisir_appareil
    appareil = choisir_appareil(appareil)
    proc = AutoImageProcessor.from_pretrained(nom)
    proc.do_resize = False
    modele = SegformerForSemanticSegmentation.from_pretrained(nom).eval()
    idx_ciel = next(int(i) for i, n in modele.config.id2label.items() if n.lower() == "sky")
    if appareil == "directml":
        chemin = POIDS / "onnx" / f"{nom.split('/')[-1]}_{taille}.onnx"
        return proc, SegformerDirectML(modele, taille, chemin), idx_ciel, "cpu"
    return proc, modele.to(appareil), idx_ciel, appareil


def masque_ciel(pano_bgr, proc, modele, idx_ciel, device, tables):
    taille = tables["taille"]
    somme = np.zeros_like(tables["poids"])
    rgb = cv2.cvtColor(pano_bgr, cv2.COLOR_BGR2RGB)
    for aller, idx, px, py, wgt in tables["vues"]:
        vue = cv2.remap(rgb, *aller, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        entree = proc(images=vue, return_tensors="pt").to(device)
        with torch.inference_mode():
            logits = modele(**entree).logits
            logits = torch.nn.functional.interpolate(logits, size=(taille, taille), mode="bilinear",
                                                     align_corners=False)
            p = logits.softmax(1)[0, idx_ciel].float().cpu().numpy()
        val = cv2.remap(p, px, py, cv2.INTER_LINEAR).ravel()[:len(idx)]
        somme[idx] += val * wgt
    return (somme / np.maximum(tables["poids"], 1e-6)).reshape(tables["forme"])


def apercu(pano_bgr, masque, chemin):
    m = cv2.resize(masque, (pano_bgr.shape[1], pano_bgr.shape[0]))[..., None]
    bleu = np.array([255, 120, 0], np.float32)
    teinte = pano_bgr * (1 - 0.55 * m) + bleu * 0.55 * m
    ecrire_image(chemin, cv2.resize(teinte.astype(np.uint8), (1024, 512)), 85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", default="nvidia/segformer-b2-finetuned-ade-512-512",
                    help="modèle de référence ; les masques déjà présents sont gardés, donc vide donnees/masques_ciel "
                         "avant d'en changer")
    ap.add_argument("--taille", type=int, default=512, help="taille des vues perspectives")
    ap.add_argument("--fov", type=float, default=100)
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--appareil", default="auto", choices=("auto", "cuda", "directml", "cpu"))
    a = ap.parse_args()

    proc, modele, idx_ciel, device = charger_segformer(a.modele, a.taille, a.appareil)
    jeu = lire_json(DONNEES / "jeu.json")
    tests_ids = jeu["test"] + jeu.get("test_etendu", [])
    ids = jeu["train"] + tests_ids
    apercus = RESULTATS / "apercus_verite_terrain"
    apercus.mkdir(exist_ok=True)
    tables = None
    for i, aid in enumerate(ids):
        dest = MASQUES / f"{aid}.png"
        if dest.exists():
            continue
        pano = lire_image(PANOS / f"{aid}.jpg")
        if tables is None or tables["entree"] != pano.shape[:2]:
            tables = preparer_vues(*pano.shape[:2], a.taille, a.fov, pano.shape[0])
            tables["entree"] = pano.shape[:2]
        m = masque_ciel(pano, proc, modele, idx_ciel, device, tables)
        ecrire_image(dest, (m * 255).round().astype(np.uint8))
        if i % 10 == 0 or aid in jeu["test"][:5]:
            apercu(pano, m, apercus / f"{aid}.jpg")
        print(f"[{i + 1}/{len(ids)}] {aid} : {100 * m.mean():.0f} % de ciel")

    # Jeu de test : versions droite et inclinée, orientation au hasard
    rnd = random.Random(a.graine)
    tests = {}
    for aid in tests_ids:
        tangage = rnd.uniform(30, 60) * rnd.choice([-1, 1])
        roulis = rnd.uniform(-20, 20)
        lacet = rnd.uniform(0, 360)
        R = matrice_inclinaison(tangage, roulis, lacet)
        azimut_centre = rnd.uniform(0, 360)  # direction (depuis le nord) du centre de l'image
        pano = lire_image(PANOS / f"{aid}.jpg")
        m = lire_image(MASQUES / f"{aid}.png", cv2.IMREAD_GRAYSCALE)
        ecrire_image(TESTS / f"{aid}__incline.jpg", tourner_pano(pano, R), 93)
        ecrire_image(TESTS / f"{aid}__incline_masque.png", tourner_pano(m, R))
        tests[aid] = {"tangage": tangage, "roulis": roulis, "lacet": lacet, "R": R.tolist(),
                      "azimut_centre": azimut_centre}
    ecrire_json(DONNEES / "tests.json", tests)
    print("OK : masques dans donnees/masques_ciel, tests dans donnees/tests.json")


if __name__ == "__main__":
    main()
