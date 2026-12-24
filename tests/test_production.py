import json
import urllib.error

import cv2
import numpy as np
import pytest

import etape6_horizon_pvgis as e6
import production as p
from test_ombrage import lancer

LIBRE, CACHE = np.ones((256, 512), np.float32), np.zeros((256, 512), np.float32)
REGLAGES = (48.85, 2.35, 1.0, 30, 0, 14)


def beau_temps(annees=("2021", "2023")):
    """Météo artificielle : ciel clair toute l'année."""
    t = np.arange(f"{annees[0]}-01-01T00:00", f"{annees[1]}-01-01T00:00", 60, dtype="datetime64[m]")
    haut = np.clip(p.soleil_utc(t - np.timedelta64(30, "m"), 48.85, 2.35)[:, 2], 0, None)
    dni = np.where(haut > 0.03, 800.0, 0.0)
    dhi = np.where(haut > 0, 80.0, 0.0)
    return {"temps": t, "ghi": dni * haut + dhi, "dni": dni, "dhi": dhi, "source": np.array("essai"),
            "temperature": np.full(len(t), 15.0), "vent": np.full(len(t), 3.0)}


def test_soleil_utc():
    """Solstice d'été à Paris : midi solaire vers 11 h 52 UTC, soleil plein sud à 64,6° de hauteur."""
    d = p.soleil_utc(np.array(["2023-06-21T11:52"], dtype="datetime64[m]"), 48.85, 2.35)[0]
    assert np.degrees(np.arcsin(d[2])) == pytest.approx(64.6, abs=0.1)
    assert np.degrees(np.arctan2(d[0], d[1])) % 360 == pytest.approx(180, abs=1)
    assert np.linalg.norm(d) == pytest.approx(1)


def test_part_de_ciel_visible():
    n = p.normale_panneau(30, 0)
    assert p.part_ciel_visible(LIBRE, 180, n) == pytest.approx(1)
    assert p.part_ciel_visible(CACHE, 180, n) == pytest.approx(0)
    ouest = LIBRE.copy()
    ouest[:, 256:] = 0
    assert p.part_ciel_visible(ouest, 180, n) == pytest.approx(0.5, abs=0.01)


def test_production_sans_puis_avec_obstacles():
    m = beau_temps()
    libre = p.produire(m, *REGLAGES)
    assert 1000 < libre["kwh_an"] < 2500
    assert sum(libre["kwh_mois"]) == pytest.approx(libre["kwh_an"])
    assert set(libre["par_annee"]) == {2021, 2022}
    assert p.produire(m, *REGLAGES, LIBRE, 180)["kwh_an"] == pytest.approx(libre["kwh_an"])
    mur = LIBRE.copy()
    mur[80:] = 0
    bas = p.produire(m, *REGLAGES, mur, 180)["kwh_an"]
    haut = p.produire(m, *REGLAGES, mur, 180, masquer_diffus=False)["kwh_an"]
    assert 0 < bas < haut < libre["kwh_an"]
    assert p.produire(m, *REGLAGES, CACHE, 180)["kwh_an"] < 0.03 * libre["kwh_an"]


def test_production_proportionnelle_a_la_puissance():
    m = beau_temps()
    assert p.produire(m, 48.85, 2.35, 3, 30, 0, 14)["kwh_an"] == pytest.approx(3 * p.produire(m, *REGLAGES)["kwh_an"])


def reponse(satellite):
    temps = [f"2023-01-01T{h:02d}:00" for h in range(24)]

    def demander(url, parametres, essais=3):
        if url == p.SATELLITE:
            if isinstance(satellite, Exception):
                raise satellite
            return {"time": temps, **{k: [satellite] * 24 for k in p.RAYONNEMENT}}
        return {"time": temps, **{k: [1.0] * 24 for k in (*p.RAYONNEMENT, "temperature_2m", "wind_speed_10m")}}

    return demander


@pytest.mark.parametrize("satellite, source, ghi", [(5.0, "SARAH-3", 5), (None, "ERA5", 1),
                                                    (p.MeteoIndisponible("panne"), "ERA5", 1)])
def test_choix_de_la_source(monkeypatch, tmp_path, satellite, source, ghi):
    monkeypatch.setattr(p, "CACHE", tmp_path / "meteo")
    monkeypatch.setattr(p, "_demander", reponse(satellite))
    m = p.charger_meteo(10, 20)
    assert m["source"] == source and (m["ghi"] == ghi).all()

    def interdit(*args):
        raise AssertionError("le cache devait suffire")

    monkeypatch.setattr(p, "_demander", interdit)
    assert p.charger_meteo(10, 20)["source"] == source


def test_open_meteo_en_panne(monkeypatch, tmp_path):
    def urlopen(url, timeout):
        raise urllib.error.URLError("coupure")

    monkeypatch.setattr(p, "CACHE", tmp_path)
    monkeypatch.setattr(p.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(p.time, "sleep", lambda s: None)
    with pytest.raises(p.MeteoIndisponible, match="3 essais"):
        p.charger_meteo(10, 20)


def panne(*args):
    raise e6.PvgisIndisponible("PVGIS est indisponible")


@pytest.mark.parametrize("secours", [True, False])
def test_commande_quand_pvgis_est_en_panne(monkeypatch, tmp_path, capsys, secours):
    img = np.zeros((300, 600, 3), np.uint8)
    img[:150] = 220
    cv2.imwrite(str(tmp_path / "x.png"), img)
    monkeypatch.setattr(e6, "pvgis", panne)

    def meteo(lat, lon):
        if not secours:
            raise p.MeteoIndisponible("Open-Meteo ne répond pas")
        return beau_temps()

    monkeypatch.setattr(p, "charger_meteo", meteo)
    lancer(monkeypatch, tmp_path / "x.png", "--sortie", tmp_path)
    r = json.loads((tmp_path / "x_bilan.json").read_text(encoding="utf-8"))["production_kwh_an"]
    if secours:
        assert r["avec_obstacles_min"] <= r["avec_obstacles_max"] <= r["sans_obstacle"]
        assert "Production estimée (météo Open-Meteo" in capsys.readouterr().out
    else:
        assert r is None  # le reste de l'analyse est quand même produit
