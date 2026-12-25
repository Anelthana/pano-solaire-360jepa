import http.client
import io
import json
import sys
import urllib.error

import cv2
import numpy as np
import pytest

import etape6_horizon_pvgis as e6


class Reponse(io.BytesIO):
    url = "https://exemple/maintenance"

    def __init__(self, corps, type_mime="application/json"):
        super().__init__(corps)
        self.headers = {"Content-Type": type_mime}


def brancher(monkeypatch, *reponses):
    suite = iter(reponses)
    appels = []

    def urlopen(url, timeout):
        appels.append(url)
        r = next(suite)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(e6.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(e6.time, "sleep", lambda s: None)
    return appels


def test_reponse_normale(monkeypatch):
    corps = {"outputs": {"totals": {"fixed": {"E_y": 1000.0}}, "monthly": {"fixed": [{"E_m": 80.0}] * 12}}}
    appels = brancher(monkeypatch, Reponse(json.dumps(corps).encode()))
    r = e6.pvgis(48.85, 2.35, 1, 30, 0, 14, [10.0] * 48)
    assert r["kwh_an"] == 1000 and len(r["kwh_mois"]) == 12
    assert "userhorizon=10.0%2C10.0" in appels[0]


def test_coupure_passagere_puis_reponse(monkeypatch):
    appels = brancher(monkeypatch, urllib.error.URLError("coupure"), Reponse(b'{"ok": 1}'))
    assert e6.interroger("https://exemple") == {"ok": 1} and len(appels) == 2


def test_reponse_incomplete_puis_reponse(monkeypatch):
    """Connexion coupée au milieu de la réponse, ou texte tronqué : on redemande."""
    class Coupee(Reponse):
        def read(self, *args):
            raise http.client.IncompleteRead(b'{"o')

    appels = brancher(monkeypatch, Coupee(b""), Reponse(b'{"o'), Reponse(b'{"ok": 1}'))
    assert e6.interroger("https://exemple") == {"ok": 1} and len(appels) == 3


def test_maintenance(monkeypatch):
    brancher(monkeypatch, Reponse(b"<html>", "text/html"))
    with pytest.raises(e6.PvgisIndisponible, match="indisponible"):
        e6.interroger("https://exemple")


def test_demande_refusee_sans_insister(monkeypatch):
    appels = brancher(monkeypatch, urllib.error.HTTPError("u", 400, "Bad", {}, io.BytesIO(b"Location over the sea")))
    with pytest.raises(e6.PvgisIndisponible, match="over the sea"):
        e6.interroger("https://exemple")
    assert len(appels) == 1


def test_abandon_apres_trois_essais(monkeypatch):
    appels = brancher(monkeypatch, *[TimeoutError("lent")] * 3)
    with pytest.raises(e6.PvgisIndisponible, match="3 essais"):
        e6.interroger("https://exemple")
    assert len(appels) == 3


def test_profil_horizon():
    """Un mur de 30° de haut plein est, photo centrée au sud."""
    masque = np.zeros((720, 1440), np.float32)
    masque[:360] = 1
    masque[240:360, 300:420] = 0  # est = 90° à gauche du centre, soit la colonne 360
    h = e6.profil_horizon(masque, azimut_centre=180)
    assert h[12] == pytest.approx(30, abs=0.5)  # 12e direction de 7,5° : azimut 90°
    assert h[36] == 0 and h[24] == 0


def test_etape_6_accepte_les_accents_et_refuse_un_mauvais_fichier(monkeypatch, tmp_path):
    masque = np.zeros((90, 180), np.uint8)
    masque[:45] = 255
    chemin = tmp_path / "été.png"
    cv2.imencode(".png", masque)[1].tofile(str(chemin))
    monkeypatch.setattr(e6, "pvgis", lambda *a: {"kwh_an": 1000.0, "kwh_mois": [80.0] * 12})

    def lancer(fichier):
        monkeypatch.setattr(sys, "argv", ["etape6", "--masque", str(fichier), "--pano", str(fichier), "--azimut-centre",
                                          "180", "--sortie", str(tmp_path / "s")])
        e6.main()

    lancer(chemin)
    assert {p.name for p in (tmp_path / "s").iterdir()} == {"été_horizon_pvgis.csv", "été_bilan.json", "été_production.png"}
    with pytest.raises(SystemExit, match="illisible"):
        lancer(tmp_path / "absent.png")
