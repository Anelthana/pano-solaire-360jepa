import json
import math
import sys

import cv2
import numpy as np
import pytest

import moteur
import ombrage
from commun import SONDES, eclairement_direct, position_soleil

LIBRE, CACHE = np.ones((256, 512), np.float32), np.zeros((256, 512), np.float32)


@pytest.fixture(scope="module")
def soleil():
    return ombrage.soleil_annee(48.85)


def test_meme_soleil_que_le_banc_d_essai(soleil):
    for i in np.random.default_rng(0).choice(len(soleil["jour"]), 200, replace=False):
        alt, az = (math.radians(x) for x in position_soleil(int(soleil["jour"][i]), float(soleil["heure"][i])))
        attendu = [math.cos(alt) * math.sin(az), math.cos(alt) * math.cos(az), math.sin(alt)]
        np.testing.assert_allclose(soleil["dir"][i], attendu, atol=1e-9)
        assert soleil["dni"][i] == pytest.approx(eclairement_direct(math.degrees(alt)))


def test_ciel_libre_et_ciel_cache(soleil):
    assert ombrage.perte_et_indecision(LIBRE, soleil, 180) == (0, 0)
    assert ombrage.perte_et_indecision(CACHE, soleil, 180) == pytest.approx((100, 0))
    assert ombrage.perte_et_indecision(np.full_like(LIBRE, 0.5), soleil, 180)[1] == pytest.approx(100)


def test_obstacle_a_l_ouest_supprime_l_apres_midi(soleil):
    ouest = LIBRE.copy()
    ouest[:, 256:] = 0  # photo centrée au sud : la moitié droite est à l'ouest
    _, _, _, visible = ombrage.bilan_annuel(ouest, 180, soleil)
    assert visible[soleil["heure"] < 11.5].all() and not visible[soleil["heure"] > 12.5].any()


def test_bilan_coherent_avec_la_perte(soleil):
    mur = LIBRE.copy()
    mur[90:] = 0  # obstacles jusqu'à environ 27° de hauteur
    bilan, *_ = ombrage.bilan_annuel(mur, 180, soleil)
    perte = 100 * (1 - bilan["energie"].sum() / bilan["energie_possible"].sum())
    assert perte == pytest.approx(ombrage.perte_et_indecision(mur, soleil, 180)[0])
    assert bilan["energie"][11] == 0 < bilan["energie"][5]  # caché en décembre, visible en juin


def test_intervalle(soleil):
    mur = LIBRE.copy()
    mur[60:, 200:300] = 0
    perte = ombrage.perte_et_indecision(mur, soleil, 180)[0]
    bas, haut = ombrage.intervalle(mur, soleil, 180, 0.5, 2, 1)
    bas2, haut2 = ombrage.intervalle(mur, soleil, 180, 0.5, 20, 1)
    assert 0 <= bas < perte < haut <= 100
    assert haut2 - bas2 > haut - bas  # une boussole moins sûre élargit la marge
    assert (bas, haut) == ombrage.intervalle(mur, soleil, 180, 0.5, 2, 1)  # reproductible


@pytest.mark.parametrize("nom", ["360jepa_p", "360jepa_c"])
def test_fichiers_fournis(nom):
    sonde = np.load(SONDES / f"{nom}.npz")
    assert sonde["w"].shape == (1024,) and np.isfinite(sonde["w"]).all() and np.isfinite(sonde["b"])
    marge = json.loads((SONDES / f"marge_{nom}.json").read_text(encoding="utf-8"))
    assert marge["facteur"] > 0 and marge["couverture_test"] >= 0.8


class FauxMoteur:
    """Remplace le réseau : « ciel » dans la moitié haute de l'image."""
    materiel = None

    def __init__(self, *args):
        pass

    def __call__(self, img):
        w = np.load(SONDES / "360jepa_p.npz")["w"]
        f = np.zeros((32, 64, 1024), np.float32)
        f[:16], f[16:] = 20 * w / (w @ w), -20 * w / (w @ w)
        return f


def lancer(monkeypatch, *args):
    monkeypatch.setattr(moteur, "Moteur", FauxMoteur)
    monkeypatch.setattr(sys, "argv", ["ombrage.py", *map(str, args), "--azimut-centre", "180"])
    ombrage.main()


def test_commande_complete(monkeypatch, tmp_path):
    photo = tmp_path / "été à la maison.png"  # accents et espaces, fréquents sous Windows
    img = np.zeros((300, 600, 3), np.uint8)
    img[:150] = 220
    cv2.imencode(".png", img)[1].tofile(str(photo))
    lancer(monkeypatch, photo, "--production", "aucune", "--sortie", tmp_path / "s")
    bilan = json.loads((tmp_path / "s" / "été à la maison_bilan.json").read_text(encoding="utf-8"))
    assert bilan["perte_energie_directe_pct"] < 2  # horizon dégagé
    assert bilan["intervalle_90_pct"][0] <= bilan["perte_energie_directe_pct"] <= bilan["intervalle_90_pct"][1]
    assert {p.suffix for p in (tmp_path / "s").iterdir()} == {".png", ".json"}


@pytest.mark.parametrize("contenu, message", [(None, "illisible"), (b"pas une image", "pas une image"),
                                              ((200, 300), "deux fois plus large")])
def test_mauvaises_photos(monkeypatch, tmp_path, contenu, message):
    photo = tmp_path / "x.png"
    if isinstance(contenu, bytes):
        photo.write_bytes(contenu)
    elif contenu:
        cv2.imencode(".png", np.zeros((*contenu, 3), np.uint8))[1].tofile(str(photo))
    with pytest.raises(SystemExit, match=message):
        lancer(monkeypatch, photo)
