"""Étape 6 : d'un masque de ciel 360° à la production photovoltaïque annuelle (PVGIS).

1. Le masque (probabilité de ciel, panorama droit) devient un profil d'horizon : pour chacune des
   48 directions demandées par PVGIS, la hauteur angulaire du sommet des obstacles.
2. PVGIS (Commission européenne) calcule la production avec la météo réelle du lieu, trois fois :
   sans horizon, avec l'horizon du relief (modèle de terrain PVGIS), avec l'horizon de la photo.
   L'écart entre les deux derniers chiffre la perte due aux obstacles proches (arbres, bâtiments).

Exemple :
  python etape6_horizon_pvgis.py --masque resultats/predictions/360jepa_c/cambridge__droite.png ^
      --azimut-centre 180 --lat 48.85 --lon 2.35
"""
import argparse
import http.client
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from commun import lire_image

API = "https://re.jrc.ec.europa.eu/api/v5_3/PVcalc"
N_DIRECTIONS = 48


def profil_horizon(masque, azimut_centre, seuil=0.5, ouverture_deg=0.75):
    """Hauteur d'horizon (degrés) pour 48 azimuts, depuis le nord dans le sens horaire.

    masque : probabilité de ciel (0..1), panorama équirectangulaire droit.
    azimut_centre : direction (depuis le nord, sens horaire) vers laquelle regarde le centre de l'image.
    ouverture_deg : les obstacles plus fins que cette taille (branches isolées) sont ignorés.
    """
    m = cv2.resize(masque.astype(np.float32), (1440, 720), interpolation=cv2.INTER_AREA)  # 0,25° par pixel
    obstacle = (m < 0.5).astype(np.uint8)
    k = max(1, int(round(ouverture_deg / 0.25)))
    if k > 1:
        obstacle = cv2.morphologyEx(obstacle, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    h, w = obstacle.shape
    haut = obstacle[: h // 2].astype(np.float32)  # lignes de 90° (haut) à 0° (horizon)
    elev = 90 - (np.arange(h // 2) + 0.5) * 180 / h
    pas = 360 / N_DIRECTIONS
    hauteurs = []
    for i in range(N_DIRECTIONS):
        az = i * pas
        lon = (az - azimut_centre + 180) % 360 - 180  # -180..180, 0 au centre de l'image
        c0 = int(round((lon - pas / 2 + 180) / 360 * w))
        cols = [(c0 + j) % w for j in range(int(round(pas / 360 * w)))]
        frac = haut[:, cols].mean(axis=1)
        lignes = np.where(frac >= seuil)[0]
        hauteurs.append(float(max(0.0, elev[lignes[0]])) if len(lignes) else 0.0)
    return hauteurs


class PvgisIndisponible(RuntimeError):
    pass


def interroger(url, essais=3, pause_s=2):
    """Réponse JSON de PVGIS, avec de nouveaux essais en cas de coupure passagère."""
    for essai in range(essais):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                if "json" not in r.headers.get("Content-Type", ""):  # redirection vers la page de maintenance
                    raise PvgisIndisponible(f"PVGIS est indisponible pour le moment (réponse : {r.url})")
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429:  # demande refusée : inutile d'insister
                raise PvgisIndisponible(f"PVGIS a refusé la demande : {e.read().decode(errors='replace')[:300]}") from e
            erreur = e
        except (OSError, http.client.HTTPException, ValueError) as e:  # coupure, réponse incomplète
            erreur = e
        if essai < essais - 1:
            time.sleep(pause_s * 2 ** essai)
    raise PvgisIndisponible(f"PVGIS ne répond pas après {essais} essais : {erreur}")


def pvgis(lat, lon, kwc, inclinaison, orientation, perte, horizon):
    p = {"lat": lat, "lon": lon, "peakpower": kwc, "loss": perte, "angle": inclinaison,
         "aspect": orientation, "outputformat": "json"}
    if horizon == "aucun":
        p["usehorizon"] = 0
    elif horizon == "relief":
        p["usehorizon"] = 1
    else:
        p["usehorizon"] = 1
        p["userhorizon"] = ",".join(f"{x:.1f}" for x in horizon)
    url = API + "?" + urllib.parse.urlencode(p)
    d = interroger(url)
    f = d["outputs"]["totals"]["fixed"]
    return {"kwh_an": f["E_y"], "kwh_mois": [m["E_m"] for m in d["outputs"]["monthly"]["fixed"]],
            "pertes_angle_spectre_temp_pct": f.get("l_aoi"), "url": url}


def figure(pano_bgr, hauteurs, azimut_centre, res, chemin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 8), dpi=110, gridspec_kw={"height_ratios": [1.1, 1]})
    if pano_bgr is not None:
        img = cv2.cvtColor(cv2.resize(pano_bgr, (1440, 720)), cv2.COLOR_BGR2RGB)
        a1.imshow(img, extent=[-180, 180, -90, 90], aspect="auto")
    az = np.arange(N_DIRECTIONS) * 360 / N_DIRECTIONS
    lon = (az - azimut_centre + 180) % 360 - 180
    o = np.argsort(lon)
    a1.plot(np.r_[lon[o], lon[o][0] + 360], np.r_[np.array(hauteurs)[o], hauteurs[o[0]]], color="#f59e0b", lw=2.5,
            drawstyle="steps-mid", label="profil d'horizon envoyé à PVGIS")
    a1.set_xlim(-180, 180)
    a1.set_ylim(-10, 90)
    a1.set_xlabel(f"direction par rapport au centre de l'image (centre = azimut {azimut_centre:.0f}°)")
    a1.set_ylabel("hauteur (°)")
    a1.legend(loc="upper right", fontsize=8)
    mois = np.arange(1, 13)
    for i, (cle, nom, coul) in enumerate((("relief", "relief seul (PVGIS)", "#94a3b8"),
                                          ("photo", "horizon de la photo", "#1d4ed8"))):
        a2.bar(mois + (i - 0.5) * 0.38, res[cle]["kwh_mois"], width=0.38, label=nom, color=coul)
    a2.set_xticks(mois, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    a2.set_ylabel("kWh par mois")
    perte = 100 * (1 - res["photo"]["kwh_an"] / res["relief"]["kwh_an"])
    a2.set_title(f"Production : {res['relief']['kwh_an']:.0f} kWh/an sans obstacles proches, "
                 f"{res['photo']['kwh_an']:.0f} kWh/an avec (perte {perte:.0f} %)", fontsize=10)
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chemin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masque", required=True, help="PNG de probabilité de ciel (panorama droit)")
    ap.add_argument("--pano", help="image du panorama, pour la figure (facultatif)")
    ap.add_argument("--azimut-centre", type=float, required=True,
                    help="direction du centre de l'image, depuis le nord (180 = sud)")
    ap.add_argument("--lat", type=float, default=48.85)
    ap.add_argument("--lon", type=float, default=2.35)
    ap.add_argument("--kwc", type=float, default=1.0, help="puissance crête installée")
    ap.add_argument("--inclinaison", type=float, default=30)
    ap.add_argument("--orientation", type=float, default=0, help="convention PVGIS : 0 = sud, 90 = ouest, -90 = est")
    ap.add_argument("--perte", type=float, default=14, help="pertes du système (%%)")
    ap.add_argument("--sortie", default="resultats/horizon")
    a = ap.parse_args()

    try:
        masque = lire_image(a.masque, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        pano = lire_image(a.pano) if a.pano else None
    except ValueError as e:
        sys.exit(str(e))
    hauteurs = profil_horizon(masque, a.azimut_centre)
    res = {k: pvgis(a.lat, a.lon, a.kwc, a.inclinaison, a.orientation, a.perte, h)
           for k, h in (("aucun", "aucun"), ("relief", "relief"), ("photo", hauteurs))}
    sortie = Path(a.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    nom = Path(a.masque).stem
    # Fichier d'horizon au format d'import du site PVGIS : azimut (0 = sud, 90 = ouest), hauteur
    lignes = [f"{i * 360 / N_DIRECTIONS - 180:.1f},{h:.1f}" for i, h in enumerate(hauteurs)]
    (sortie / f"{nom}_horizon_pvgis.csv").write_text("\n".join(lignes) + "\n", encoding="utf-8")
    bilan = {"masque": a.masque, "azimut_centre": a.azimut_centre, "lat": a.lat, "lon": a.lon, "kwc": a.kwc,
             "inclinaison": a.inclinaison, "orientation_pvgis": a.orientation,
             "horizon_deg_depuis_nord": hauteurs,
             "kwh_an": {k: v["kwh_an"] for k, v in res.items()},
             "perte_obstacles_proches_pct": 100 * (1 - res["photo"]["kwh_an"] / res["relief"]["kwh_an"]),
             "kwh_mois": {k: v["kwh_mois"] for k, v in res.items()}}
    (sortie / f"{nom}_bilan.json").write_text(json.dumps(bilan, indent=2, ensure_ascii=False), encoding="utf-8")
    figure(pano, hauteurs, a.azimut_centre, res, sortie / f"{nom}_production.png")
    print(f"{nom} : {res['aucun']['kwh_an']:.0f} kWh/an sans horizon, {res['relief']['kwh_an']:.0f} avec le relief, "
          f"{res['photo']['kwh_an']:.0f} avec l'horizon de la photo "
          f"(perte due aux obstacles proches : {bilan['perte_obstacles_proches_pct']:.1f} %)")


if __name__ == "__main__":
    try:
        main()
    except PvgisIndisponible as e:
        sys.exit(str(e))
