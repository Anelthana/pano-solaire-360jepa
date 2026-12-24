import cv2
import numpy as np
import pytest

from commun import (affiner, agrandir_logits, dir_vers_uv, echantillon, eclairement_direct, matrice_inclinaison,
                    position_soleil, tourner_pano, uv_vers_dir)


def test_aller_retour_uv_direction():
    u, v = np.meshgrid(np.linspace(0.01, 0.99, 40), np.linspace(0.01, 0.99, 40))
    u2, v2 = dir_vers_uv(uv_vers_dir(u, v))
    np.testing.assert_allclose(u2, u, atol=1e-9)
    np.testing.assert_allclose(v2, v, atol=1e-9)


@pytest.mark.parametrize("jour, hauteur", [(172, 90 - 48.85 + 23.44), (355, 90 - 48.85 - 23.44), (81, 90 - 48.85)])
def test_hauteur_du_soleil_a_midi(jour, hauteur):
    alt, az = position_soleil(jour, 12)
    assert alt == pytest.approx(hauteur, abs=0.1)
    assert az == pytest.approx(180, abs=0.1)


def test_soleil_a_l_est_le_matin_et_a_l_ouest_le_soir():
    assert 0 < position_soleil(172, 8)[1] < 180 < position_soleil(172, 16)[1] < 360


def test_eclairement_croissant_et_nul_sous_l_horizon():
    assert eclairement_direct(-1) == 0
    assert 0 < eclairement_direct(5) < eclairement_direct(30) < eclairement_direct(90) < 1353


def test_rotation_inverse_redonne_l_image():
    img = cv2.GaussianBlur(np.random.default_rng(0).random((256, 512)).astype(np.float32), (0, 0), 12)
    R = matrice_inclinaison(40, 15, 100)
    retour = tourner_pano(tourner_pano(img, R), R.T)
    assert np.abs(retour - img)[30:-30].mean() < 0.02 * np.ptp(img)


def test_point_tourne_comme_l_image():
    """Un point du monde se retrouve, dans l'image tournée, là où points_soleil va le chercher."""
    img = np.zeros((512, 1024), np.float32)
    d = uv_vers_dir(np.array([0.3]), np.array([0.35]))
    u, v = dir_vers_uv(d)
    cv2.circle(img, (int(u[0] * 1024), int(v[0] * 512)), 12, 1, -1)
    R = matrice_inclinaison(35, -10, 60)
    assert echantillon(tourner_pano(img, R), *dir_vers_uv(d @ R.T))[0] > 0.9


def test_echantillon_raccorde_les_bords():
    img = np.zeros((4, 8), np.float32)
    img[:, 0] = img[:, -1] = 1
    assert echantillon(img, np.array([0.0, 1.0]), np.array([0.5, 0.5])) == pytest.approx([1, 1])


def test_agrandir_logits():
    assert np.allclose(agrandir_logits(np.full((32, 64), 3.0, np.float32), 1024, 2048), 3)
    assert agrandir_logits(np.zeros((24, 48), np.float32), 1024, 2048).shape == (1024, 2048)
    bord = np.zeros((32, 64), np.float32)
    bord[:, 0] = 1  # la colonne de gauche doit déborder sur le bord droit de l'image
    assert agrandir_logits(bord, 1024, 2048)[500, -1] > 0.4


def test_affiner_recale_le_contour_sur_l_image():
    img = np.zeros((256, 512, 3), np.uint8)
    img[:100] = 230  # ciel clair au-dessus de la ligne 100
    grossier = np.zeros((256, 512), np.float32)
    grossier[:108] = 1  # masque décalé de 8 pixels
    vrai = np.arange(256)[:, None] < 100
    fin = affiner(grossier, img, rayon=64)
    assert fin.min() >= 0 and fin.max() <= 1
    assert ((fin > 0.5) != vrai).mean() < ((grossier > 0.5) != vrai).mean()


def test_affiner_ne_change_pas_un_masque_uniforme():
    img = np.random.default_rng(0).integers(0, 255, (128, 256, 3), np.uint8)
    np.testing.assert_allclose(affiner(np.ones((128, 256), np.float32), img), 1, atol=1e-3)
