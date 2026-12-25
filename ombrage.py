"""Analyse d'ombrage d'une photo 360° : une photo en entrée, un bilan solaire annuel en sortie.

    python ombrage.py photo.jpg --azimut-centre 180 --lat 48.85 --lon 2.35

La photo doit être un panorama équirectangulaire (deux fois plus large que haut), pris à l'endroit du futur
panneau. Direction, inclinaison et position sont lues dans ses métadonnées si elles y sont, et une photo penchée est
redressée. Résultats dans resultats/ombrage/ : une figure, le masque de ciel, le profil d'horizon et un bilan JSON.
"""
import argparse
import sys
import time
from pathlib import Path
from statistics import NormalDist

import cv2
import numpy as np

from commun import (RESULTATS, SONDES, dir_vers_uv, echantillon, ecrire_image, ecrire_json, empreinte_sonde, lire_image,
                    lire_json, matrice_inclinaison, predire_ciel)
from metadonnees import lire as lire_metadonnees
from niveau import angle_entre, attenuer, charger_sonde, estimer_rotation, inclinaison, redresser, rotation_pose

MOIS = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
JOURS_PAR_MOIS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
PAS_H = 1 / 6  # une position du soleil toutes les 10 minutes
PLANCHER_INDECISION = 1.0  # points de % : évite une marge nulle quand le masque est très net
# Erreurs essayées pour la marge : 128 points entre 0 et 1 dans 4 dimensions (réseau de Korobov). Chaque dimension reçoit
# un point par 128e, donc les quantiles sont stables et toujours les mêmes, contrairement à des tirages au hasard.
ESSAIS = (np.arange(128)[:, None] * (1, 21, 57, 45) + 0.5) / 128 % 1
NORMALE = np.array([NormalDist().inv_cdf((k + 0.5) / 200) for k in range(200)])  # loi normale en 200 parts égales
PARIS = (48.85, 2.35)
SAUT_MAX = 2.5  # saut de couleur entre les bords gauche et droit, comparé à deux colonnes voisines : voir format_suspect
COIN_NOIR = 10  # sur 255
ERREUR_AZIMUT, ERREUR_BOUSSOLE_APPAREIL = 5, 10  # degrés
# Verticale lue dans l'image, sur 120 photos de test : moins de 2° d'erreur une fois sur deux, moins de 5° neuf fois sur
# dix, plus de 10° sur une ou deux photos (scènes sans repère, comme une grotte).
# Une petite inclinaison lue peut donc venir d'une erreur de lecture : on corrige la moitié de 3°, presque tout au-delà
# de 10°. Sur les photos d'entraînement, toute valeur entre 1,5 et 3 convient aussi bien.
DOUTE_LECTURE = 3  # degrés
DESACCORD = 5, 10  # degrés : écart accepté entre appareil et image, sur une photo peu penchée puis très penchée
ERREUR_NIVEAU_CAPTEUR, ERREUR_NIVEAU_IMAGE = 2, 4  # degrés, sur chaque axe
INCLINAISON_MESUREE = 60  # degrés : au-delà, le redressement n'a pas été évalué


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
    return min(100.0, 100 * float(e @ (p <= 0.5))), 100 * float(e @ (4 * p * (1 - p)))  # min : arrondi de la somme


def ecart_type_modele(indecision, facteur):
    """Écart-type de l'erreur due au masque sur la perte annuelle (points de %).

    facteur * (indécision + plancher) contient 90 % des écarts, soit 1,645 écart-type d'une loi normale."""
    return facteur * (indecision + PLANCHER_INDECISION) / 1.645


def quantiles_90(centres, ecarts_types):
    """Quantiles à 5 et 95 % quand chaque pose essayée a son propre résultat et sa propre erreur, de loi normale."""
    valeurs = np.asarray(centres)[:, None] + np.asarray(ecarts_types)[:, None] * NORMALE
    return tuple(float(x) for x in np.quantile(valeurs, (0.05, 0.95)))


def intervalle(ciel, soleil, azimut_centre, facteur, erreur_azimut, erreur_niveau):
    """Intervalle à 90 % sur la perte annuelle, qui réunit l'erreur du modèle, de boussole et de niveau.

    erreur_azimut et erreur_niveau sont des erreurs maximales plausibles (degrés), réparties uniformément."""
    pertes, ecarts = [], []
    for x, y, z in 2 * ESSAIS[:, :3] - 1:
        perte, indecision = perte_et_indecision(ciel, soleil, azimut_centre + x * erreur_azimut,
                                                matrice_inclinaison(y * erreur_niveau, z * erreur_niveau))
        pertes.append(perte)
        ecarts.append(ecart_type_modele(indecision, facteur))
    bas, haut = quantiles_90(pertes, ecarts)
    return max(0.0, bas), min(100.0, haut)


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
        if not k.any():  # au-delà du cercle polaire, le soleil ne se lève pas ce jour-là
            continue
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


def estimer_production(a, ciel, horizon, soleil, facteur):
    """Production annuelle (kWh) : fourchette calculée avec la météo d'Open-Meteo, et valeur de PVGIS s'il répond."""
    from etape6_horizon_pvgis import PvgisIndisponible, pvgis
    from production import MeteoIndisponible, charger_meteo, intervalle as intervalle_kwh, produire
    r = {}
    if a.production in ("auto", "open-meteo"):
        try:
            meteo = charger_meteo(a.lat, a.lon)
            reglages = (a.lat, a.lon, a.kwc, a.inclinaison, a.orientation, a.perte)
            r["open_meteo"] = {
                "ensoleillement": str(meteo["source"]), "sans_obstacle": produire(meteo, *reglages)["kwh_an"],
                "intervalle_90_pct": intervalle_kwh(meteo, reglages, ciel, a.azimut_centre, soleil, facteur,
                                                    a.erreur_azimut, a.erreur_niveau)}
        except MeteoIndisponible as e:
            print(e)
    if a.production in ("auto", "pvgis"):
        try:
            r["pvgis"] = {nom: pvgis(a.lat, a.lon, a.kwc, a.inclinaison, a.orientation, a.perte, x)["kwh_an"]
                          for nom, x in (("sans_obstacle", "relief"), ("avec_obstacles", horizon))}
        except PvgisIndisponible as e:
            print(e)
    return r or None


def lire_photo(chemin):
    """Panorama BGR en 2048 x 1024. Arrête le programme avec un message clair si la photo ne convient pas."""
    try:
        img = lire_image(chemin)
    except ValueError as e:
        sys.exit(str(e))
    h, w = img.shape[:2]
    if abs(w / h - 2) > 0.02:
        sys.exit(f"Il faut un panorama 360° deux fois plus large que haut ; cette image fait {w} x {h}.")
    return cv2.resize(img, (2048, 1024), interpolation=cv2.INTER_AREA)


def format_suspect(img):
    """Avertissement si l'image, bien que deux fois plus large que haute, n'a pas l'air d'un panorama 360° complet.

    Sur les 180 panoramas du projet, le saut entre les bords gauche et droit ne dépasse pas 2,1 fois celui entre deux
    colonnes voisines ; il vaut en général 5 fois ou plus sur une photo ordinaire."""
    x = cv2.resize(img, (1024, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
    if max(x[lignes, colonnes].mean() for lignes in (slice(16), slice(-16, None))
           for colonnes in (slice(16), slice(-16, None))) < COIN_NOIR:
        return ("Attention : les quatre coins de l'image sont noirs. Si c'est le fichier brut d'une caméra 360° (deux cercles "
                "côte à côte), le résultat est faux : exporte d'abord la photo en panorama équirectangulaire.")
    if np.abs(x[:, 0] - x[:, -1]).mean() > SAUT_MAX * np.abs(np.diff(x, axis=1)).mean():
        return ("Attention : les bords gauche et droit de l'image ne se rejoignent pas. Si ce n'est pas un panorama 360° "
                "complet, le résultat est faux.")
    return None


def completer_reglages(a, infos):
    """Complète azimut et position avec les métadonnées de la photo. Ce qui est tapé à la main l'emporte."""
    if a.azimut_centre is None:
        if round(infos.get("cap", 0), 1) % 360 == 0:
            sys.exit(("La photo indique une direction de 0°, valeur que beaucoup d'appareils sans boussole écrivent par "
                      "défaut" if "cap" in infos else "La photo n'indique pas sa direction")
                     + " : ajoute --azimut-centre (180 = centre de la photo au sud, 0 = au nord).")
        a.azimut_centre = infos["cap"]
        print(f"Direction lue dans la photo : {a.azimut_centre:.0f}° (boussole de l'appareil, à vérifier si possible)")
        if a.erreur_azimut is None:
            a.erreur_azimut = ERREUR_BOUSSOLE_APPAREIL
    if a.erreur_azimut is None:
        a.erreur_azimut = ERREUR_AZIMUT
    if (a.lat is None) != (a.lon is None):
        sys.exit("Indique --lat et --lon ensemble.")
    if a.lat is None and "lat" in infos:
        a.lat, a.lon = infos["lat"], infos["lon"]
        print(f"Position lue dans la photo (GPS) : latitude {a.lat:.2f}, longitude {a.lon:.2f}")
    elif a.lat is None:
        a.lat, a.lon = PARIS
        print("Position non indiquée : calcul pour Paris (--lat et --lon pour changer)")
    if a.orientation is None:
        a.orientation = 0 if a.lat >= 0 else 180
        if a.lat < 0:
            print("Panneau supposé tourné vers le nord (hémisphère sud) ; --orientation pour changer")


def choisir_niveau(estimee, infos):
    """Rotation monde -> appareil à corriger, son origine et l'erreur de niveau à prévoir (degrés).

    L'inclinaison notée par l'appareil est plus fine que celle lue dans l'image, mais elle peut être fausse : signe
    inversé, valeur par défaut, photo déjà redressée par une application. Elle ne sert donc que si l'image la confirme :
    un écart de 5° au plus (l'erreur de lecture, neuf fois sur dix) ou, au-delà de 10° lus, de la moitié de l'inclinaison
    lue sans dépasser 10°. La verticale lue doit aussi être plus proche de la valeur notée que d'une photo droite.
    L'erreur prévue couvre alors l'écart entre les deux.
    Sinon, c'est l'inclinaison lue dans l'image qui sert. Une petite valeur n'est corrigée qu'en partie, car elle peut
    venir d'une erreur de lecture : 50 % pour 3° lus, 74 % pour 5°, 92 % pour 10°."""
    lue = inclinaison(estimee)
    notee = infos.get("tangage", 0), infos.get("roulis", 0)
    if any(round(x, 1) for x in notee):  # zéro, ou presque : valeur écrite par défaut, sans mesure
        try:
            capteur = rotation_pose(*notee)
            ecart = angle_entre(estimee, capteur)
            if ecart <= min(lue, np.clip(lue / 2, *DESACCORD)):
                return capteur, "capteur", max(ERREUR_NIVEAU_CAPTEUR, ecart)
        except ValueError:  # l'appareil dit viser le ciel ou le sol
            pass
    return attenuer(estimee, lue ** 2 / (lue ** 2 + DOUTE_LECTURE ** 2)), "image", ERREUR_NIVEAU_IMAGE


def nombre(mini, maxi):
    """Type d'option argparse : un nombre compris entre mini et maxi."""
    def lire(texte):
        try:
            v = float(texte)
        except ValueError:
            v = np.nan
        if not mini <= v <= maxi:  # refuse aussi nan
            raise argparse.ArgumentTypeError(f"« {texte} » : il faut un nombre entre {mini} et {maxi}")
        return v
    return lire


def main():
    ap = argparse.ArgumentParser(description="Analyse d'ombrage d'une photo 360°")
    ap.add_argument("photo", help="panorama équirectangulaire (2:1)")
    ap.add_argument("--azimut-centre", type=nombre(-360, 360),
                    help="direction visée au centre de la photo, depuis le nord (180 = sud) ; par défaut, celle "
                         "enregistrée par l'appareil")
    ap.add_argument("--lat", type=nombre(-90, 90), help="par défaut : position GPS de la photo, sinon Paris")
    ap.add_argument("--lon", type=nombre(-180, 180))
    ap.add_argument("--inclinaison", type=nombre(0, 90), default=30, help="inclinaison du panneau (degrés)")
    ap.add_argument("--orientation", type=nombre(-180, 180),
                    help="0 = sud, 90 = ouest, -90 = est, 180 = nord ; par défaut, vers l'équateur")
    ap.add_argument("--kwc", type=nombre(0.01, 1e6), default=1.0, help="puissance crête installée")
    ap.add_argument("--perte", type=nombre(0, 99), default=14, help="pertes du système (%%)")
    ap.add_argument("--erreur-azimut", type=nombre(0, 180),
                    help=f"erreur maximale plausible sur la direction (degrés), pour la marge d'erreur ; par défaut "
                         f"{ERREUR_AZIMUT}, ou {ERREUR_BOUSSOLE_APPAREIL} si elle vient de la boussole de l'appareil")
    ap.add_argument("--niveau", default="auto", choices=("auto", "aucun"),
                    help="auto : redresse une photo penchée ; aucun : la photo est supposée droite")
    ap.add_argument("--erreur-niveau", type=nombre(0, 90),
                    help=f"défaut de niveau maximal plausible (degrés), pour la marge d'erreur ; par défaut "
                         f"{ERREUR_NIVEAU_IMAGE}, {ERREUR_NIVEAU_CAPTEUR} à {DESACCORD[1]} si l'appareil a noté son "
                         f"inclinaison, {ERREUR_NIVEAU_CAPTEUR} avec --niveau aucun")
    ap.add_argument("--modele", default="360jepa_p", choices=("360jepa_p", "360jepa_c"))
    ap.add_argument("--appareil", default="auto", choices=("auto", "cuda", "directml", "cpu"))
    ap.add_argument("--production", default="auto", choices=("auto", "pvgis", "open-meteo", "aucune"),
                    help="source de la production annuelle ; auto : les deux ; aucune : pas d'accès réseau")
    ap.add_argument("--sortie", default=str(RESULTATS / "ombrage"))
    a = ap.parse_args()

    marge = lire_json(SONDES / f"marge_{a.modele}.json")
    if marge is None:
        sys.exit(f"Marge d'erreur non calibrée : lance d'abord python calibrer_marge.py --modele {a.modele}")

    sonde = np.load(SONDES / f"{a.modele}.npz")
    if marge.get("sonde") != empreinte_sonde(sonde):
        print("Attention : la marge d'erreur a été calculée pour une autre sonde. Relance "
              f"python calibrer_marge.py --modele {a.modele}")
    img = lire_photo(a.photo)
    if probleme := format_suspect(img):
        print(probleme)
    infos = lire_metadonnees(a.photo)
    completer_reglages(a, infos)
    sortie = Path(a.sortie)
    try:
        sortie.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        sys.exit(f"Dossier de sortie inutilisable : {e}")

    from moteur import Moteur
    try:
        sonde_niveau = charger_sonde(a.modele, sonde) if a.niveau == "auto" else None
    except ValueError as e:
        sys.exit(f"Redressement impossible, {e} (ou ajoute --niveau aucun si la photo est droite).")
    try:
        moteur = Moteur(a.modele, int(sonde["hauteur"]), int(sonde["couches"]), a.appareil)
    except Exception as e:  # réseau coupé au premier téléchargement, mémoire insuffisante, carte absente...
        sys.exit(f"Modèle impossible à charger : {e}")
    t0 = time.perf_counter()
    R, origine, erreur_niveau = np.eye(3), "droite", ERREUR_NIVEAU_CAPTEUR
    if a.niveau == "auto":
        try:
            estimee = estimer_rotation(moteur, sonde_niveau, img)
            R, origine, erreur_niveau = choisir_niveau(estimee, infos)
        except ValueError as e:
            sys.exit(f"Impossible de redresser la photo : {e}. Reprends-la en tenant l'appareil droit "
                     "(--niveau aucun ne convient que si elle est déjà droite).")
        if inclinaison(R) >= 1:
            print(f"Photo redressée de {inclinaison(R):.0f}° avant l'analyse "
                  + ("(inclinaison notée par l'appareil)" if origine == "capteur" else "(verticale lue dans l'image)"))
        if inclinaison(R) > INCLINAISON_MESUREE:
            print(f"Attention : au-delà de {INCLINAISON_MESUREE}°, la précision du redressement n'a pas été mesurée. "
                  "Vérifie la figure.")
        img = redresser(img, R)
    if a.erreur_niveau is None:
        a.erreur_niveau = erreur_niveau
    ciel = predire_ciel(moteur, sonde["w"], sonde["b"], img)
    print(f"Ciel détecté en {time.perf_counter() - t0:.1f} s ({moteur.materiel or 'processeur'})")

    s = soleil_annee(a.lat, a.inclinaison, a.orientation)
    bilan, u, v, visible = bilan_annuel(ciel, a.azimut_centre, s)
    perte = 100 * (1 - bilan["energie"].sum() / bilan["energie_possible"].sum())
    bas, haut = intervalle(ciel, s, a.azimut_centre, marge["facteur"], a.erreur_azimut, a.erreur_niveau)
    heures, possibles = bilan["heures"].sum(), bilan["heures_possibles"].sum()

    from etape6_horizon_pvgis import profil_horizon
    horizon = profil_horizon(ciel, a.azimut_centre)
    nom = Path(a.photo).stem
    titre = (f"Les obstacles cachent {perte:.0f} % de l'énergie solaire directe sur l'année "
             f"(entre {bas:.0f} et {haut:.0f} %)")
    ecrire_image(sortie / f"{nom}_ciel.png", (ciel * 255).round().astype(np.uint8))
    figure(img, ciel, bilan, s, u, v, visible, titre, sortie / f"{nom}_ombrage.png")
    resume = {
        "photo": Path(a.photo).name, "azimut_centre": a.azimut_centre, "lat": a.lat, "lon": a.lon,
        "inclinaison": a.inclinaison, "orientation": a.orientation, "kwc": a.kwc, "modele": a.modele,
        "perte_energie_directe_pct": perte, "intervalle_90_pct": [bas, haut],
        "erreur_azimut_deg": a.erreur_azimut, "erreur_niveau_deg": a.erreur_niveau,
        "inclinaison_corrigee_deg": inclinaison(R), "origine_niveau": origine,
        "heures_soleil_an": heures, "heures_soleil_possibles_an": possibles,
        "par_mois": {k: x.round(2).tolist() for k, x in bilan.items()},
        "horizon_deg_depuis_nord": horizon, "production_kwh_an": None}
    ecrire_json(sortie / f"{nom}_bilan.json", resume)
    print(titre)
    print(f"Soleil direct : {heures:.0f} h par an sur {possibles:.0f} possibles (ciel clair)")
    print(f"Figure : {sortie / f'{nom}_ombrage.png'}", flush=True)

    # En dernier : les services en ligne peuvent être lents, ou ne pas répondre
    production = estimer_production(a, ciel, horizon, s, marge["facteur"])
    if production and "open_meteo" in production:
        p = production["open_meteo"]
        print("Production estimée : entre {:.0f} et {:.0f} kWh par an".format(*p["intervalle_90_pct"])
              + f", contre {p['sans_obstacle']:.0f} sans obstacle (météo Open-Meteo, {p['ensoleillement']})")
    if production and "pvgis" in production:
        p = production["pvgis"]
        print(f"Production selon PVGIS : {p['avec_obstacles']:.0f} kWh par an, contre {p['sans_obstacle']:.0f} sans "
              "les obstacles proches")
    if production:
        ecrire_json(sortie / f"{nom}_bilan.json", {**resume, "production_kwh_an": production})


if __name__ == "__main__":
    main()
