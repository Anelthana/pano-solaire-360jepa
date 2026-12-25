import http.client
import io
import json
import urllib.error

import numpy as np
import pytest

import etape6_horizon_pvgis as e6
import production as p
from commun import matrice_inclinaison
from ombrage import PLANCHER_INDECISION, perte_et_indecision, soleil_annee
from test_ombrage import POSES, SONDES, ciel_enregistre, ecrire, lancer, masque_varie, monde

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
    matin, soir = p.soleil_utc(np.array(["2023-06-21T06:00", "2023-06-21T18:00"], dtype="datetime64[m]"), 48.85, 2.35)
    assert matin[0] > 0.8 and soir[0] < -0.8  # lever à l'est, coucher à l'ouest


def test_panneau_oriente_du_bon_cote():
    for orientation, (est, nord) in ((0, (0, -1)), (90, (-1, 0)), (-90, (1, 0)), (180, (0, 1))):
        np.testing.assert_allclose(p.normale_panneau(90, orientation), [est, nord, 0], atol=1e-12)
    np.testing.assert_allclose(p.normale_panneau(0, 90), [0, 0, 1], atol=1e-12)


def test_meteo_de_l_heure_ecoulee():
    """La valeur notée à 3 h UTC couvre 2 h à 3 h : à Paris le 21 juin, le soleil se lève à 3 h 47."""
    m = beau_temps()
    for heure, produit in (("03:00", False), ("04:00", True)):
        seule = m["temps"] == np.datetime64(f"2022-06-21T{heure}")
        n = {**m, "dni": np.where(seule, 800.0, 0.0), "dhi": 0 * m["dhi"], "ghi": 0 * m["ghi"]}
        assert (p.produire(n, 48.85, 2.35, 1, 90, -120, 0)["kwh_an"] > 0) == produit


def test_pertes_et_temperature():
    m = beau_temps()
    sans, avec = (p.produire(m, 48.85, 2.35, 1, 30, 0, perte)["kwh_an"] for perte in (0, 14))
    assert avec == pytest.approx(0.86 * sans)
    chaud = p.produire({**m, "temperature": m["temperature"] + 10}, 48.85, 2.35, 1, 30, 0, 0)["kwh_an"]
    assert 0.94 < chaud / sans < 0.97  # environ 0,4 % de moins par degré


def test_direction_de_la_photo():
    """Un mur à 60° à droite du centre cache le soleil si la photo vise 120° (mur au sud), pas si elle vise 300°."""
    m, mur = beau_temps(), LIBRE.copy()
    mur[40:, 277:405] = 0
    sud, nord = (p.produire(m, *REGLAGES, mur, azimut)["kwh_an"] for azimut in (120, 300))
    assert sud < 0.6 * nord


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
    # Valeur du calcul au moment où il donnait 1 139 kWh à Paris, contre 1 140 pour PVGIS : elle ne doit plus bouger
    assert libre["kwh_an"] == pytest.approx(1984.8, abs=0.1)
    assert sum(libre["kwh_mois"]) == pytest.approx(libre["kwh_an"])
    assert set(libre["par_annee"]) == {2021, 2022}
    assert p.produire(m, *REGLAGES, LIBRE, 180)["kwh_an"] == pytest.approx(libre["kwh_an"])
    mur = LIBRE.copy()
    mur[80:] = 0
    bas = p.produire(m, *REGLAGES, mur, 180)["kwh_an"]
    haut = p.produire(m, *REGLAGES, mur, 180, diffus_cache=0)["kwh_an"]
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
                                                    (p.DemandeRefusee("hors zone"), "ERA5", 1)])
def test_choix_de_la_source(monkeypatch, tmp_path, satellite, source, ghi):
    monkeypatch.setattr(p, "CACHE", tmp_path / "meteo")
    monkeypatch.setattr(p, "_demander", reponse(satellite))
    m = p.charger_meteo(10, 20)
    assert m["source"] == source and (m["ghi"] == ghi).all()

    def interdit(*args):
        raise AssertionError("le cache devait suffire")

    monkeypatch.setattr(p, "_demander", interdit)
    assert p.charger_meteo(10, 20)["source"] == source


def test_panne_du_satellite_sans_cache(monkeypatch, tmp_path):
    """ERA5 dépanne une fois, puis la mesure par satellite est redemandée."""
    monkeypatch.setattr(p, "CACHE", tmp_path / "meteo")
    for satellite, source in ((p.MeteoIndisponible("panne"), "ERA5"), (5.0, "SARAH-3")):
        monkeypatch.setattr(p, "_demander", reponse(satellite))
        assert p.charger_meteo(10, 20)["source"] == source


def test_demande_refusee(monkeypatch):
    def urlopen(url, timeout):
        raise urllib.error.HTTPError(url, 400, "Bad Request", {}, io.BytesIO(b"hors zone"))

    monkeypatch.setattr(p.urllib.request, "urlopen", urlopen)
    with pytest.raises(p.DemandeRefusee, match="hors zone"):
        p._demander("https://exemple", {})


@pytest.mark.parametrize("panne", [urllib.error.URLError("coupure"), http.client.IncompleteRead(b"")])
def test_open_meteo_en_panne(monkeypatch, tmp_path, panne):
    def urlopen(url, timeout):
        raise panne

    monkeypatch.setattr(p, "CACHE", tmp_path)
    monkeypatch.setattr(p.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(p.time, "sleep", lambda s: None)
    with pytest.raises(p.MeteoIndisponible, match="3 essais"):
        p.charger_meteo(10, 20)


def test_intervalle():
    m, soleil = beau_temps(), soleil_annee(48.85)
    mur = LIBRE.copy()
    mur[80:, 150:350] = 0
    bas, haut = (p.produire(m, *REGLAGES, mur, 180, d)["kwh_an"] for d in (1, 0))
    a, b = p.intervalle(m, REGLAGES, mur, 180, soleil, 0.2, 5, 2)
    libre = p.produire(m, *REGLAGES)["kwh_an"]
    assert 0 < a < b <= libre
    assert a < (bas + haut) / 2 < b and b - a > 0.8 * (haut - bas)
    assert p.intervalle(m, REGLAGES, mur, 180, soleil, 50, 5, 2) == pytest.approx((0, libre))  # jamais d'impossible
    a2, b2 = p.intervalle(m, REGLAGES, mur, 180, soleil, 0.2, 40, 2)
    assert b2 - a2 > b - a  # une boussole moins sûre élargit la fourchette
    assert p.intervalle(m, REGLAGES, LIBRE, 180, soleil, 0.2, 5, 2) == pytest.approx((libre, libre), rel=0.01)


@pytest.mark.parametrize("x, y, z", POSES)
def test_chaque_pose_essayee_est_la_bonne(monkeypatch, x, y, z):
    """Avec un seul essai, la fourchette est la marge du modèle autour de la production exacte dans cette pose."""
    m, soleil, ciel, cache = beau_temps(), soleil_annee(48.85), masque_varie(), 0.3
    monkeypatch.setattr(p, "ESSAIS", np.array([[cache, (x + 1) / 2, (y + 1) / 2, (z + 1) / 2]]))
    pose = 180 + 30 * x, matrice_inclinaison(12 * y, 12 * z)
    libre = p.produire(m, *REGLAGES)["kwh_an"]
    centre = p.produire(m, *REGLAGES, ciel, pose[0], cache, pose[1])["kwh_an"]
    direct = libre - p.produire(m, *REGLAGES, CACHE, diffus_cache=0)["kwh_an"]
    marge = 0.1 / 100 * (perte_et_indecision(ciel, soleil, *pose)[1] + PLANCHER_INDECISION) * (direct + cache * (libre - direct))
    bas, haut = p.intervalle(m, REGLAGES, ciel, 180, soleil, 0.1, 30, 12)
    assert (haut - bas) / 2 == pytest.approx(marge, rel=0.02)
    assert (haut + bas) / 2 == pytest.approx(centre, abs=0.01 * libre)
    if (x, y, z) != (0, 0, 0):  # la pose compte vraiment, donc la comparaison ci-dessus aussi
        assert abs(centre - p.produire(m, *REGLAGES, ciel, 180, cache)["kwh_an"]) > 0.02 * libre


def test_intervalle_sans_autre_erreur_que_le_diffus():
    """Sans erreur de masque ni de pose, l'intervalle couvre 90 % de l'écart entre les deux hypothèses."""
    m, soleil = beau_temps(), soleil_annee(48.85)
    mur = LIBRE.copy()
    mur[80:, 150:350] = 0
    bas, haut = (p.produire(m, *REGLAGES, mur, 180, d)["kwh_an"] for d in (1, 0))
    marge = 0.05 * (haut - bas)
    assert p.intervalle(m, REGLAGES, mur, 180, soleil, 0, 0, 0) == pytest.approx((bas + marge, haut - marge), abs=marge / 2)


@pytest.mark.parametrize("erreurs", [(0.5, 0, 0), (0, 25, 0), (0, 0, 10)])  # masque, boussole, niveau
def test_chaque_erreur_elargit_la_fourchette(erreurs):
    m, soleil = beau_temps(), soleil_annee(48.85)
    mur = LIBRE.copy()
    mur[80:, 150:300] = 0
    bas, haut = (p.produire(m, *REGLAGES, mur, 180, d)["kwh_an"] for d in (1, 0))
    a, b = p.intervalle(m, REGLAGES, mur, 180, soleil, *erreurs)
    assert b - a > 1.1 * 0.9 * (haut - bas)  # 0,9 : largeur due à la seule lumière diffuse


def panne(*args):
    raise e6.PvgisIndisponible("PVGIS est indisponible")


def meteo_en_panne(*args):
    raise p.MeteoIndisponible("Open-Meteo ne répond pas")


@pytest.mark.parametrize("pvgis", [True, False])
@pytest.mark.parametrize("open_meteo", [True, False])
def test_commande_selon_les_services_disponibles(monkeypatch, tmp_path, capsys, open_meteo, pvgis):
    monkeypatch.setattr(e6, "pvgis", (lambda *a: {"kwh_an": 900.0}) if pvgis else panne)
    monkeypatch.setattr(p, "charger_meteo", (lambda *a: beau_temps()) if open_meteo else meteo_en_panne)
    lancer(monkeypatch, ecrire(tmp_path / "x.png", monde()), "--sortie", tmp_path)
    r = json.loads((tmp_path / "x_bilan.json").read_text(encoding="utf-8"))["production_kwh_an"]
    texte = capsys.readouterr().out
    assert set(r or {}) == {n for n, ok in (("open_meteo", open_meteo), ("pvgis", pvgis)) if ok}
    assert ("Production estimée : entre" in texte) == open_meteo
    assert ("Production selon PVGIS : 900 kWh" in texte) == pvgis
    if open_meteo:
        bas, haut = r["open_meteo"]["intervalle_90_pct"]
        assert bas <= haut <= r["open_meteo"]["sans_obstacle"]


def test_commande_transmet_tous_les_reglages(monkeypatch, tmp_path):
    """Position, panneau, direction et erreurs demandés doivent arriver jusqu'aux deux calculs de production."""
    appels = []
    monkeypatch.setattr(e6, "pvgis", lambda *a: appels.append(a) or {"kwh_an": 900.0})
    monkeypatch.setattr(p, "charger_meteo", lambda *a: appels.append(a) or beau_temps())
    lancer(monkeypatch, ecrire(tmp_path / "x.png", monde(mur=60)), "--sortie", tmp_path, "--lat", "43", "--lon", "5",
           "--kwc", "3", "--inclinaison", "20", "--orientation", "-40", "--perte", "10", "--erreur-azimut", "12",
           "--erreur-niveau", "7", azimut=("--azimut-centre", "80"))
    bilan = json.loads((tmp_path / "x_bilan.json").read_text(encoding="utf-8"))
    reglages = (43, 5, 3, 20, -40, 10)
    assert appels == [(43, 5), (*reglages, "relief"), (*reglages, bilan["horizon_deg_depuis_nord"])]
    facteur = json.loads((SONDES / "marge_360jepa_p.json").read_text(encoding="utf-8"))["facteur"]
    attendu = p.intervalle(beau_temps(), reglages, ciel_enregistre(tmp_path), 80, soleil_annee(43, 20, -40), facteur, 12, 7)
    r = bilan["production_kwh_an"]["open_meteo"]
    assert r["sans_obstacle"] == pytest.approx(p.produire(beau_temps(), *reglages)["kwh_an"])
    assert r["intervalle_90_pct"] == pytest.approx(attendu, rel=0.003)
