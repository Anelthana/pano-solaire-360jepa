"""Analyse d'ombrage d'une photo 360° : une photo en entrée, un bilan solaire annuel en sortie.

    python ombrage.py photo.jpg --azimut-centre 180 --lat 48.85 --lon 2.35

La photo doit être un panorama équirectangulaire (deux fois plus large que haut), pris à l'endroit
du futur panneau et tenu droit. Résultats dans resultats/ombrage/ : une figure, le masque de ciel,
le profil d'horizon et un bilan JSON.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from commun import (RESULTATS, SONDES, dir_vers_uv, echantillon, ecrire_json, lire_json, matrice_inclinaison,
                    predire_ciel)

MOIS = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
JOURS_PAR_MOIS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
PAS_H = 1 / 6  # une position du soleil toutes les 10 minutes
PLANCHER_INDECISION = 1.0  # points de % : évite une marge nulle quand le masque est très net
NB_TIRAGES = 300


def soleil_annee(lat, inclinaison=30, orientation=0):
    """Positions du soleil au-dessus de l'horizon sur toute l'année (heure solaire vraie), et énergie directe
    reçue par le panneau à chaque pas (kWh/m², ciel clair). Orientation : 0 = sud, 90 = ouest, -90 = est."""
    jour, heure = np.meshgrid(np.arange(1, 366), np.arange(PAS_H / 2, 24, PAS_H), indexing="ij")
    phi = np.radians(lat)
    dec = np.radians(23.44) * np.sin(np.radians(360 / 365 * (284 + jour)))
    H = np.radians(15 * (heure - 12))
    est = -np.cos(dec) * np.sin(H)
    nord = np.sin(dec) * np.cos(phi) - np.cos(dec) * np.cos(H) * np.sin(phi)
    haut = np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(H)
    leve = haut > 0
    mois = np.repeat(np.arange(12), JOURS_PAR_MOIS)[jour - 1]
    # Éclairement direct par ciel clair : même modèle que commun.eclairement_direct
    z = 90 - np.degrees(np.arcsin(np.clip(haut[leve], 0, 1)))
    masse_air = 1 / (np.cos(np.radians(z)) + 0.50572 * (96.07995 - z) ** -1.6364)
    directions = np.stack([est[leve], nord[leve], haut[leve]], axis=-1)
    dni = 1353 * 0.7 ** (masse_air ** 0.678)
    i, az = np.radians(inclinaison), np.radians(orientation + 180)
    normale = np.array([np.sin(i) * np.sin(az), np.sin(i) * np.cos(az), np.cos(i)])
    return {"jour": jour[leve], "heure": heure[leve], "mois": mois[leve], "dir": directions, "dni": dni,
            "energie": dni * np.clip(directions @ normale, 0, None) * PAS_H / 1000}


def vers_image(d_enu, azimut_centre, R=None):
    """Directions (est, nord, haut) -> coordonnées (u, v) dans le panorama.

    R : rotation monde -> appareil (voir commun.matrice_inclinaison) si la photo n'est pas droite."""
    a = np.radians(azimut_centre)
    est, nord, haut = d_enu[..., 0], d_enu[..., 1], d_enu[..., 2]
    avant = est * np.sin(a) + nord * np.cos(a)
    droite = est * np.cos(a) - nord * np.sin(a)
    d = np.stack([droite, haut, avant], axis=-1)
    return dir_vers_uv(d if R is None else d @ R.T)


def perte_et_indecision(ciel, soleil, azimut_centre, R=None):
    """Perte annuelle d'énergie directe et indécision du masque sur la course du soleil (points de %).

    L'indécision vaut 0 si chaque position est nettement ciel ou obstacle, 100 si tout est à 50/50."""
    p = echantillon(ciel, *vers_image(soleil["dir"], azimut_centre, R))
    e = soleil["energie"] / soleil["energie"].sum()
    return 100 * float(e @ (p <= 0.5)), 100 * float(e @ (4 * p * (1 - p)))


def intervalle(ciel, soleil, azimut_centre, facteur, erreur_azimut, erreur_niveau, graine=0):
    """Intervalle à 90 % sur la perte annuelle, par tirages : erreur du modèle, de boussole et de niveau.

    erreur_azimut et erreur_niveau sont des erreurs maximales plausibles (degrés), tirées uniformément."""
    rng = np.random.default_rng(graine)
    tirages = []
    for _ in range(NB_TIRAGES):
        az = azimut_centre + rng.uniform(-1, 1) * erreur_azimut
        R = matrice_inclinaison(*(rng.uniform(-1, 1, 2) * erreur_niveau))
        perte, indecision = perte_et_indecision(ciel, soleil, az, R)
        # facteur * (indécision + plancher) contient 90 % des écarts, soit 1,645 écart-type d'une loi normale
        ecart_type = facteur * (indecision + PLANCHER_INDECISION) / 1.645
        tirages.append(perte + rng.normal() * ecart_type)
    bas, haut = np.quantile(tirages, (0.05, 0.95))
    return max(0.0, float(bas)), min(100.0, float(haut))


def bilan_annuel(ciel, azimut_centre, s):
    """Heures de soleil et énergie directe reçue par le panneau, mois par mois, avec et sans obstacles."""
    u, v = vers_image(s["dir"], azimut_centre)
    visible = echantillon(ciel, u, v) > 0.5

    def par_mois(x):
        return np.bincount(s["mois"], weights=x, minlength=12)

    return {"heures_possibles": par_mois(np.full(len(visible), PAS_H)), "heures": par_mois(visible * PAS_H),
            "energie_possible": par_mois(s["energie"]), "energie": par_mois(s["energie"] * visible)}, u, v, visible


def figure(img, ciel, bilan, s, u, v, visible, titre, chemin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vue = cv2.cvtColor(cv2.resize(img, (1600, 800), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    m = cv2.resize(ciel, (1600, 800), interpolation=cv2.INTER_AREA)[..., None]
    vue = (vue * (1 - 0.35 * m) + np.array([40, 120, 255]) * 0.35 * m).astype(np.uint8)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 8.6), dpi=120, gridspec_kw={"height_ratios": [1.5, 1]})
    a1.imshow(vue)
    for jour, nom in ((172, "21 juin"), (79, "20 mars"), (355, "21 décembre")):
        k = s["jour"] == jour
        a1.scatter(u[k] * 1600, v[k] * 800, s=9, c=np.where(visible[k], "#ffd400", "#d11a2a"), linewidths=0)
        midi = np.flatnonzero(k)[np.argmax(s["dir"][k][:, 2])]
        a1.annotate(nom, (u[midi] * 1600, v[midi] * 800), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=8, color="white",
                    bbox={"boxstyle": "round,pad=0.2", "fc": "black", "alpha": 0.6, "lw": 0})
    a1.set_axis_off()
    a1.set_title("Course du soleil : visible (jaune) ou caché (rouge). Ciel détecté en bleu.", fontsize=10)
    x = np.arange(12)
    a2.bar(x, bilan["energie_possible"], color="#cbd5e1", label="sans obstacle")
    a2.bar(x, bilan["energie"], color="#1d4ed8", label="avec les obstacles de la photo")
    a2.set_xticks(x, MOIS)
    a2.set_ylabel("énergie directe, ciel clair (kWh/m²)")
    a2.set_title(titre, fontsize=10)
    a2.legend(fontsize=8)
    a2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


def estimer_production(a, ciel, horizon):
    """Production annuelle par PVGIS ou, à défaut, à partir de la météo d'Open-Meteo. None si impossible."""
    from etape6_horizon_pvgis import PvgisIndisponible, pvgis
    from production import MeteoIndisponible, charger_meteo, produire
    if a.production in ("auto", "pvgis"):
        try:
            sans, avec = (pvgis(a.lat, a.lon, a.kwc, a.inclinaison, a.orientation, a.perte, x)["kwh_an"]
                          for x in ("relief", horizon))
            # PVGIS ne donne qu'une valeur, plutôt optimiste : voir production.py
            return {"source": "PVGIS", "sans_obstacle": sans, "avec_obstacles_min": avec, "avec_obstacles_max": avec}
        except PvgisIndisponible as e:
            print(e)
    if a.production in ("auto", "open-meteo"):
        try:
            meteo = charger_meteo(a.lat, a.lon)
            reglages = (meteo, a.lat, a.lon, a.kwc, a.inclinaison, a.orientation, a.perte)
            return {"source": f"météo Open-Meteo, {meteo['source']}",
                    "sans_obstacle": produire(*reglages)["kwh_an"],
                    "avec_obstacles_min": produire(*reglages, ciel, a.azimut_centre)["kwh_an"],
                    "avec_obstacles_max": produire(*reglages, ciel, a.azimut_centre, masquer_diffus=False)["kwh_an"]}
        except MeteoIndisponible as e:
            print(e)
    return None


def main():
    ap = argparse.ArgumentParser(description="Analyse d'ombrage d'une photo 360°")
    ap.add_argument("photo", help="panorama équirectangulaire (2:1)")
    ap.add_argument("--azimut-centre", type=float, required=True,
                    help="direction visée au centre de la photo, depuis le nord (180 = sud)")
    ap.add_argument("--lat", type=float, default=48.85)
    ap.add_argument("--lon", type=float, default=2.35)
    ap.add_argument("--inclinaison", type=float, default=30, help="inclinaison du panneau (degrés)")
    ap.add_argument("--orientation", type=float, default=0, help="0 = sud, 90 = ouest, -90 = est")
    ap.add_argument("--kwc", type=float, default=1.0, help="puissance crête installée")
    ap.add_argument("--perte", type=float, default=14, help="pertes du système (%%)")
    ap.add_argument("--erreur-azimut", type=float, default=5,
                    help="erreur maximale plausible sur --azimut-centre (degrés), pour la marge d'erreur")
    ap.add_argument("--erreur-niveau", type=float, default=2,
                    help="défaut de niveau maximal plausible de l'appareil (degrés), pour la marge d'erreur")
    ap.add_argument("--modele", default="360jepa_p", choices=("360jepa_p", "360jepa_c"))
    ap.add_argument("--appareil", default="auto", choices=("auto", "cuda", "directml", "cpu"))
    ap.add_argument("--production", default="auto", choices=("auto", "pvgis", "open-meteo", "aucune"),
                    help="source de la production annuelle ; auto : PVGIS, puis Open-Meteo s'il est en panne ; "
                         "aucune : pas d'accès réseau")
    ap.add_argument("--sortie", default=str(RESULTATS / "ombrage"))
    a = ap.parse_args()

    marge = lire_json(SONDES / f"marge_{a.modele}.json")
    if marge is None:
        sys.exit(f"Marge d'erreur non calibrée : lance d'abord python calibrer_marge.py --modele {a.modele}")

    # imdecode plutôt que imread : accepte les chemins accentués sous Windows
    try:
        img = cv2.imdecode(np.fromfile(a.photo, np.uint8), cv2.IMREAD_COLOR)
    except OSError as e:
        sys.exit(f"Photo illisible : {e}")
    if img is None:
        sys.exit(f"Ce fichier n'est pas une image lisible : {a.photo}")
    h, w = img.shape[:2]
    if abs(w / h - 2) > 0.02:
        sys.exit(f"Il faut un panorama 360° deux fois plus large que haut ; cette image fait {w} x {h}.")
    img = cv2.resize(img, (2048, 1024), interpolation=cv2.INTER_AREA)

    from moteur import Moteur
    sonde = np.load(SONDES / f"{a.modele}.npz")
    moteur = Moteur(a.modele, int(sonde["hauteur"]), int(sonde["couches"]), a.appareil)
    t0 = time.perf_counter()
    ciel = predire_ciel(moteur, sonde["w"], sonde["b"], img)
    print(f"Ciel détecté en {time.perf_counter() - t0:.1f} s ({moteur.materiel or 'processeur'})")

    s = soleil_annee(a.lat, a.inclinaison, a.orientation)
    bilan, u, v, visible = bilan_annuel(ciel, a.azimut_centre, s)
    perte = 100 * (1 - bilan["energie"].sum() / bilan["energie_possible"].sum())
    bas, haut = intervalle(ciel, s, a.azimut_centre, marge["facteur"], a.erreur_azimut, a.erreur_niveau)
    heures, possibles = bilan["heures"].sum(), bilan["heures_possibles"].sum()

    from etape6_horizon_pvgis import profil_horizon
    horizon = profil_horizon(ciel, a.azimut_centre)
    production = estimer_production(a, ciel, horizon)

    sortie = Path(a.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    nom = Path(a.photo).stem
    titre = (f"Les obstacles cachent {perte:.0f} % de l'énergie solaire directe sur l'année "
             f"(entre {bas:.0f} et {haut:.0f} %)")
    cv2.imencode(".png", (ciel * 255).round().astype(np.uint8))[1].tofile(str(sortie / f"{nom}_ciel.png"))
    figure(img, ciel, bilan, s, u, v, visible, titre, sortie / f"{nom}_ombrage.png")
    ecrire_json(sortie / f"{nom}_bilan.json", {
        "photo": Path(a.photo).name, "azimut_centre": a.azimut_centre, "lat": a.lat, "lon": a.lon,
        "inclinaison": a.inclinaison, "orientation": a.orientation, "kwc": a.kwc, "modele": a.modele,
        "perte_energie_directe_pct": perte, "intervalle_90_pct": [bas, haut],
        "erreur_azimut_deg": a.erreur_azimut, "erreur_niveau_deg": a.erreur_niveau, "heures_soleil_an": heures, "heures_soleil_possibles_an": possibles,
        "par_mois": {k: x.round(2).tolist() for k, x in bilan.items()},
        "horizon_deg_depuis_nord": horizon, "production_kwh_an": production})

    print(titre)
    print(f"Soleil direct : {heures:.0f} h par an sur {possibles:.0f} possibles (ciel clair)")
    if production:
        bornes = sorted({round(production[k]) for k in ("avec_obstacles_min", "avec_obstacles_max")})
        print(f"Production estimée ({production['source']}) : "
              + (f"entre {bornes[0]} et {bornes[1]}" if len(bornes) == 2 else str(bornes[0]))
              + f" kWh par an, contre {production['sans_obstacle']:.0f} sans les obstacles proches")
    print(f"Figure : {sortie / f'{nom}_ombrage.png'}")


if __name__ == "__main__":
    main()
