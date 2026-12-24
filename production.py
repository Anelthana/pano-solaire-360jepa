"""Production photovoltaïque annuelle sans PVGIS, à partir de la météo d'Open-Meteo.

Sert de secours quand PVGIS est injoignable. L'ensoleillement vient des mêmes mesures satellite que PVGIS
(SARAH-3) quand elles couvrent le lieu, sinon de la réanalyse ERA5 ; température et vent viennent d'ERA5.

Le masque de ciel est utilisé directement : le rayonnement direct est coupé quand le soleil passe derrière un
obstacle. Pour la lumière diffuse, deux hypothèses donnent une fourchette :
- haute : diffus intact, sauf la part qui vient du voisinage du soleil. C'est la plus proche de PVGIS, qui donne
  encore 3 à 5 % de plus sur les deux photos comparées ;
- basse : diffus réduit à la part de ciel visible, comme si les obstacles étaient noirs.
La fourchette ne couvre ni l'erreur sur le masque de ciel, ni celle de la météo.

Open-Meteo (https://open-meteo.com) : gratuit pour un usage non commercial, données CC BY 4.0.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from commun import RACINE, echantillon
from ombrage import vers_image

SATELLITE = "https://satellite-api.open-meteo.com/v1/archive"
REANALYSE = "https://archive-api.open-meteo.com/v1/archive"
RAYONNEMENT = ("shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation")
ANNEES = (2014, 2023)  # dix années complètes, comprises dans la période de PVGIS 5.3 (2005-2023)
CACHE = RACINE / "_cache" / "meteo"
ALBEDO = 0.2
SOUS_PAS = 6  # positions du soleil calculées par heure
# Rendement du silicium cristallin selon l'éclairement et la température (Huld et al., 2011), comme PVGIS
HULD = (-0.017237, -0.040465, -0.004702, 0.000149, 0.000170, 0.000005)


class MeteoIndisponible(RuntimeError):
    pass


def _demander(url, parametres, essais=3):
    adresse = url + "?" + urllib.parse.urlencode(parametres)
    for essai in range(essais):
        try:
            with urllib.request.urlopen(adresse, timeout=90) as r:
                return json.load(r)["hourly"]
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429:
                raise MeteoIndisponible(f"Open-Meteo a refusé la demande : {e.read().decode(errors='replace')[:200]}") from e
            erreur = e
        except (OSError, ValueError, KeyError) as e:
            erreur = e
        if essai < essais - 1:
            time.sleep(3 * 2 ** essai)
    raise MeteoIndisponible(f"Open-Meteo ne répond pas après {essais} essais : {erreur}")


def charger_meteo(lat, lon, annees=ANNEES):
    """Météo horaire (heure UTC, moyennes sur l'heure écoulée), gardée en cache sur le disque."""
    lat, lon = round(lat, 2), round(lon, 2)  # environ 1 km : bien plus fin que les données
    fichier = CACHE / f"{lat}_{lon}_{annees[0]}-{annees[1]}.npz"
    if fichier.exists():
        with np.load(fichier) as d:
            return {k: d[k] for k in d.files}
    commun = {"latitude": lat, "longitude": lon, "start_date": f"{annees[0]}-01-01",
              "end_date": f"{annees[1]}-12-31", "timezone": "GMT"}
    r = _demander(REANALYSE, {**commun, "wind_speed_unit": "ms",
                              "hourly": ",".join((*RAYONNEMENT, "temperature_2m", "wind_speed_10m"))})
    colonnes = {k: np.array(r[k], dtype=float) for k in (*RAYONNEMENT, "temperature_2m", "wind_speed_10m")}
    source = "ERA5"
    try:
        s = _demander(SATELLITE, {**commun, "models": "eumetsat_sarah3", "hourly": ",".join(RAYONNEMENT)})
        sat = {k: np.array(s[k], dtype=float) for k in RAYONNEMENT}
        valides = np.isfinite(np.stack(list(sat.values()))).all(axis=0)
        if s["time"] == r["time"] and valides.mean() > 0.95:  # couvre l'Europe et l'Afrique
            for k in RAYONNEMENT:  # les rares trous sont bouchés avec ERA5
                colonnes[k] = np.where(valides, sat[k], colonnes[k])
            source = "SARAH-3"
    except MeteoIndisponible:
        pass
    if not all(np.isfinite(v).all() for v in colonnes.values()):
        raise MeteoIndisponible("Météo incomplète pour ce lieu")
    m = {"temps": np.array(r["time"], dtype="datetime64[m]"), "source": np.array(source), "ghi": colonnes[RAYONNEMENT[0]],
         "dni": colonnes[RAYONNEMENT[1]], "dhi": colonnes[RAYONNEMENT[2]],
         "temperature": colonnes["temperature_2m"], "vent": colonnes["wind_speed_10m"]}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fichier, **m)
    return m


def soleil_utc(temps, lat, lon):
    """Direction du soleil (est, nord, haut) à des instants UTC (formules de la NOAA)."""
    j = (temps - np.datetime64("2000-01-01T12:00")) / np.timedelta64(1, "D")
    g = np.radians((357.529 + 0.98560028 * j) % 360)
    q = (280.459 + 0.98564736 * j) % 360
    lam = np.radians(q + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    eps = np.radians(23.439 - 0.00000036 * j)
    dec = np.arcsin(np.sin(eps) * np.sin(lam))
    asc = np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))
    sideral = np.radians((280.46062 + 360.98564737 * j + lon) % 360)
    H, phi = sideral - asc, np.radians(lat)
    return np.stack([-np.cos(dec) * np.sin(H), np.sin(dec) * np.cos(phi) - np.cos(dec) * np.cos(H) * np.sin(phi),
                     np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(H)], axis=-1)


def normale_panneau(inclinaison, orientation):
    i, az = np.radians(inclinaison), np.radians(orientation + 180)
    return np.array([np.sin(i) * np.sin(az), np.sin(i) * np.cos(az), np.cos(i)])


def part_ciel_visible(ciel, azimut_centre, normale):
    """Part de la lumière diffuse (ciel uniforme) qui atteint le panneau malgré les obstacles."""
    az, el = np.meshgrid(np.radians(np.arange(0.5, 360)), np.radians(np.arange(0.5, 90)))
    d = np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], axis=-1)
    poids = np.clip(d @ normale, 0, None) * np.cos(el)
    return float((echantillon(ciel, *vers_image(d, azimut_centre)) * poids).sum() / poids.sum())


def transmission_verre(cos_inc, ar=0.17):
    """Pertes par réflexion selon l'angle d'incidence (Martin et Ruiz)."""
    return (1 - np.exp(-np.clip(cos_inc, 0, None) / ar)) / (1 - np.exp(-1 / ar))


def produire(meteo, lat, lon, kwc, inclinaison, orientation, perte, ciel=None, azimut_centre=0,
             masquer_diffus=True):
    """Production (kWh) : moyenne par an, par mois, et pour chaque année. ciel=None : aucun obstacle."""
    n = normale_panneau(inclinaison, orientation)
    decalages = ((np.arange(SOUS_PAS) + 0.5) * 60 / SOUS_PAS).astype("timedelta64[m]")
    d = soleil_utc(meteo["temps"][:, None] - decalages, lat, lon)  # valeurs moyennées sur l'heure écoulée
    leve = d[..., 2] > 0
    nb = np.maximum(leve.sum(axis=1), 1)
    cos_inc = np.clip(d @ n, 0, None)
    visible = leve if ciel is None else leve & (echantillon(ciel, *vers_image(d, azimut_centre)) > 0.5)
    direct = (cos_inc * transmission_verre(cos_inc) * visible).sum(axis=1) / nb
    # Diffus de Hay et Davies : une partie vient du voisinage du soleil et subit les mêmes ombres que lui
    jour = (meteo["temps"] - meteo["temps"].astype("datetime64[Y]")) / np.timedelta64(1, "D")
    circumsolaire = np.clip(meteo["dni"] / (1361 * (1 + 0.033 * np.cos(2 * np.pi * jour / 365.25))), 0, 1)
    hauteur = np.maximum((np.clip(d[..., 2], 0, None)).sum(axis=1) / nb, np.sin(np.radians(3)))
    vu = 1.0 if ciel is None or not masquer_diffus else part_ciel_visible(ciel, azimut_centre, n)
    cos_i = np.cos(np.radians(inclinaison))
    diffus = meteo["dhi"] * (circumsolaire * direct / hauteur + 0.95 * (1 - circumsolaire) * (1 + cos_i) / 2 * vu)
    g = meteo["dni"] * direct + diffus + 0.95 * ALBEDO * meteo["ghi"] * (1 - cos_i) / 2

    # Température des cellules (Faiman), puis rendement relatif (Huld)
    t = meteo["temperature"] + g / (26.9 + 6.2 * meteo["vent"]) - 25
    log = np.log(np.maximum(g, 1) / 1000)
    k1, k2, k3, k4, k5, k6 = HULD
    rendement = np.clip(1 + k1 * log + k2 * log ** 2 + t * (k3 + k4 * log + k5 * log ** 2) + k6 * t ** 2, 0, None)
    kwh = kwc * g / 1000 * rendement * (1 - perte / 100)
    # L'heure étiquetée 00:00 appartient au jour précédent
    debut = meteo["temps"] - np.timedelta64(60, "m")
    annee = debut.astype("datetime64[Y]").astype(int) + 1970
    mois = debut.astype("datetime64[M]").astype(int) % 12
    garde = annee >= annee[1]
    annees = np.unique(annee[garde])
    return {"kwh_an": float(kwh[garde].sum() / len(annees)),
            "kwh_mois": (np.bincount(mois[garde], weights=kwh[garde], minlength=12) / len(annees)).tolist(),
            "par_annee": {int(y): float(kwh[annee == y].sum()) for y in annees}}
