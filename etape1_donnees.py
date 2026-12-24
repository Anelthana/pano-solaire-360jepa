"""Étape 1 : télécharge des panoramas 360° extérieurs libres de droits (Poly Haven, CC0).

Sélection : scènes de jour, sans brouillard ni pluie. Le jeu de test privilégie les scènes
« obstructed » (arbres, bâtiments, relief), plus intéressantes pour l'ombrage.
"""
import argparse
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests

from commun import DONNEES, LARGEUR, PANOS, ecrire_json

API = "https://api.polyhaven.com/assets?t=hdris&c=outdoor"
IMG = "https://cdn.polyhaven.com/asset_img/primary/{id}.png?width=2048"
ENTETES = {"User-Agent": "pano-solaire-benchmark/1.0 (usage personnel, recherche)"}


def choisir(assets, n_train, n_test, graine):
    ok = {k: v for k, v in assets.items()
          if v.get("attributes", {}).get("time_of_day") in ("morning", "midday", "afternoon")
          and v.get("attributes", {}).get("weather") in ("clear", "partly_cloudy", "overcast")
          and "puresky" not in k}  # les « puresky » n'ont pas de sol
    obst = sorted(k for k, v in ok.items() if v["attributes"].get("sky_view") == "obstructed")
    ouv = sorted(k for k, v in ok.items() if v["attributes"].get("sky_view") == "open")
    rnd = random.Random(graine)
    rnd.shuffle(obst)
    rnd.shuffle(ouv)
    n_test_obst = round(n_test * 0.75)
    test = obst[:n_test_obst] + ouv[:n_test - n_test_obst]
    reste_obst, reste_ouv = obst[n_test_obst:], ouv[n_test - n_test_obst:]
    n_tr_obst = min(len(reste_obst), n_train // 2)
    train = reste_obst[:n_tr_obst] + reste_ouv[:n_train - n_tr_obst]
    return train, test


def telecharger(aid):
    for _ in range(3):
        try:
            r = requests.get(IMG.format(id=aid), headers=ENTETES, timeout=120)
            r.raise_for_status()
            img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
            if img.shape[1] != LARGEUR:
                img = cv2.resize(img, (LARGEUR, LARGEUR // 2), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(PANOS / f"{aid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
            return True
        except Exception as e:
            print(f"  {aid} : échec ({e})")
            time.sleep(2)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=120, help="panoramas pour entraîner la sonde")
    ap.add_argument("--test", type=int, default=60, help="panoramas pour l'évaluation")
    ap.add_argument("--graine", type=int, default=0)
    a = ap.parse_args()

    assets = requests.get(API, headers=ENTETES, timeout=60).json()
    train, test = choisir(assets, a.train, a.test, a.graine)
    print(f"{len(train)} panoramas d'entraînement, {len(test)} de test")

    a_faire = [aid for aid in train + test if not (PANOS / f"{aid}.jpg").exists()]
    with ThreadPoolExecutor(max_workers=4) as ex:  # 4 à la fois : rapide sans abuser du serveur
        for i, (aid, ok) in enumerate(zip(a_faire, ex.map(telecharger, a_faire))):
            print(f"[{i + 1}/{len(a_faire)}] {aid}" + ("" if ok else " : ÉCHEC"))
    manquants = [aid for aid in train + test if not (PANOS / f"{aid}.jpg").exists()]
    if manquants:
        sys.exit(f"{len(manquants)} panoramas manquants, relance l'étape 1 : {', '.join(manquants)}")

    meta = {"train": train, "test": test, "source": "Poly Haven (CC0)",
            "infos": {k: {"nom": assets[k]["name"], "attributs": assets[k]["attributes"]}
                      for k in train + test}}
    ecrire_json(DONNEES / "jeu.json", meta)
    print("OK : donnees/jeu.json")


if __name__ == "__main__":
    main()
