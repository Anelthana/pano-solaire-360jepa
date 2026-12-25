import cv2
import numpy as np
import pytest

from entrainer_niveau import resoudre, rotation_au_hasard
from commun import echantillon, tourner_pano, uv_vers_dir
from niveau import (angle_entre, attenuer, directions_blocs, estimer_rotation, inclinaison, redresser, rotation,
                    rotation_pose, verticale)
from ombrage import (DESACCORD, DOUTE_LECTURE, ERREUR_NIVEAU_CAPTEUR, ERREUR_NIVEAU_IMAGE, choisir_niveau,
                     soleil_annee, vers_image)

SONDE = {"w": np.ones(1, np.float32), "b": 0.0}


def monde(h=256):
    """Panorama droit où chaque pixel vaut sa hauteur réelle : 128 + 100 * sin(hauteur)."""
    u, v = np.meshgrid((np.arange(2 * h) + 0.5) / (2 * h), (np.arange(h) + 0.5) / h)
    return np.repeat((128 + 100 * uv_vers_dir(u, v)[..., 1:2]).astype(np.float32), 3, axis=2)


def lire_hauteur(img_rgb):
    """Faux réseau : donne la hauteur exacte de chaque bloc."""
    return (cv2.resize(img_rgb[..., 0], (64, 32), interpolation=cv2.INTER_AREA)[..., None] - 128) / 100


def test_verticale_exacte():
    R = rotation([0.3, 0.8, -0.2])
    d, _ = directions_blocs(32, 64)
    np.testing.assert_allclose(verticale((d @ R[:, 1]).reshape(32, 64, 1), np.ones(1), 0), R[:, 1], atol=1e-9)


def test_pose_gpano():
    """Définitions de Google : tangage = hauteur du centre ; roulis positif = horizon qui tourne en sens antihoraire."""
    R = rotation_pose(20, 0)
    assert np.degrees(np.arcsin((R.T @ [0, 0, 1])[1])) == pytest.approx(20)
    horizon_a_droite = rotation_pose(0, 15) @ [np.sin(0.3), 0, np.cos(0.3)]
    assert horizon_a_droite[1] > 0
    assert inclinaison(rotation_pose(0, 15)) == pytest.approx(15)
    np.testing.assert_allclose(rotation_pose(0, 0), np.eye(3), atol=1e-12)
    # Le roulis tourne l'image autour de son centre : il ne change pas la hauteur visée
    assert np.degrees(np.arcsin((rotation_pose(20, 40).T @ [0, 0, 1])[1])) == pytest.approx(20)


def test_soleil_place_dans_une_photo_penchee():
    """Pencher la photo et placer le soleil avec la même rotation doit donner le même point du paysage."""
    u, v = np.meshgrid((np.arange(1024) + 0.5) / 1024, (np.arange(512) + 0.5) / 512)
    paysage = (uv_vers_dir(u, v) @ [0.5, 0.3, 0.2]).astype(np.float32)  # une valeur différente dans chaque direction
    d, R = soleil_annee(48.85)["dir"][::97], rotation_pose(25, -15)
    droite = echantillon(paysage, *vers_image(d, 150))
    penchee = echantillon(tourner_pano(paysage, R), *vers_image(d, 150, R))
    np.testing.assert_allclose(penchee, droite, atol=0.01)
    assert np.ptp(droite) > 0.3


def test_rotation_garde_la_direction_du_centre():
    """Le centre de la photo vise le même azimut avant et après redressement."""
    centre = rotation([0.3, 0.8, -0.2]).T @ [0, 0, 1]
    assert centre[0] == pytest.approx(0, abs=1e-12) and centre[2] > 0


def test_image_sans_repere_refusee():
    for constante in (0, 0.3, 5):
        with pytest.raises(ValueError, match="horizon"):
            verticale(np.full((32, 64, 1), constante, float), np.ones(1), 0)


def test_centre_vers_le_zenith_refuse():
    with pytest.raises(ValueError, match="verticale"):
        rotation_pose(88, 0)


@pytest.mark.parametrize("tangage, roulis", [(0, 0), (12, -5), (-35, 20), (50, 0)])
def test_photo_penchee_puis_redressee(tangage, roulis):
    R = rotation_pose(tangage, roulis)
    penchee = tourner_pano(monde(), R)
    lue = estimer_rotation(lire_hauteur, SONDE, penchee)
    assert angle_entre(lue, R) < 0.5
    assert np.abs(redresser(penchee, lue) - monde())[5:-5].max() < 3  # sur 255


def test_sonde_retrouvee_par_moindres_carres():
    rng = np.random.default_rng(0)
    X, vrai = rng.normal(3, 2, (500, 4)), np.array([0.5, -1, 0, 2])
    Xb = np.c_[X, np.ones(500)]
    w, b = resoudre(Xb.T @ Xb, Xb.T @ (X @ vrai - 7), 1e-9)
    np.testing.assert_allclose(w, vrai, atol=1e-6)
    assert b == pytest.approx(-7, abs=1e-5)


def test_inclinaisons_tirees_dans_les_bornes():
    rng = np.random.default_rng(0)
    R = [rotation_au_hasard(rng, 60) for _ in range(200)]
    assert max(map(inclinaison, R)) <= 60 and np.mean([inclinaison(r) for r in R]) == pytest.approx(30, abs=4)
    np.testing.assert_allclose(R[0] @ R[0].T, np.eye(3), atol=1e-12)


def test_attenuer_garde_la_direction():
    R = rotation_pose(20, -30)
    moitie = attenuer(R, 0.5)
    assert inclinaison(moitie) == pytest.approx(inclinaison(R) / 2)
    assert moitie[0, 1] / moitie[2, 1] == pytest.approx(R[0, 1] / R[2, 1])
    np.testing.assert_allclose(attenuer(R, 1), R, atol=1e-12)
    np.testing.assert_allclose(attenuer(R, 0), np.eye(3), atol=1e-12)
    np.testing.assert_allclose(attenuer(np.eye(3), 0.5), np.eye(3), atol=1e-12)
    assert inclinaison(attenuer(rotation_pose(0, 170), 0.9)) == pytest.approx(153)


def test_sans_capteur_correction_progressive():
    """Une petite inclinaison lue peut venir d'une erreur de lecture : on n'en corrige qu'une partie."""
    corrigees = {}
    for lue in (0, 1, DOUTE_LECTURE, 10, 40):
        R, origine, erreur = choisir_niveau(rotation_pose(lue, 0), {})
        assert origine == "image" and erreur == ERREUR_NIVEAU_IMAGE
        corrigees[lue] = inclinaison(R)
    assert corrigees[0] == 0 and corrigees[1] < 0.2
    assert corrigees[DOUTE_LECTURE] == pytest.approx(DOUTE_LECTURE / 2)
    assert 9 < corrigees[10] < 10 and corrigees[40] == pytest.approx(40, abs=0.3)
    assert choisir_niveau(rotation_pose(10, 0), {"tangage": 0.0, "roulis": 0.0})[1] == "image"  # 0 : valeur par défaut


def test_capteur_departage_par_l_image():
    capteur = {"tangage": 30.0, "roulis": 5.0}
    pose = rotation_pose(30, 5)
    R, origine, erreur = choisir_niveau(rotation_pose(31, 5), capteur)
    np.testing.assert_allclose(R, pose)
    assert origine == "capteur" and erreur == ERREUR_NIVEAU_CAPTEUR
    # Image un peu en désaccord : on garde le capteur, plus précis, mais la marge couvre l'écart
    assert choisir_niveau(rotation_pose(34, 5), capteur)[1:] == ("capteur", pytest.approx(4))
    assert choisir_niveau(rotation_pose(30 + DESACCORD[1] - 0.5, 5), capteur)[1:] == ("capteur", pytest.approx(9.5))
    assert choisir_niveau(rotation_pose(30 + DESACCORD[1] + 0.5, 5), capteur)[1:] == ("image", ERREUR_NIVEAU_IMAGE)
    # Photo peu penchée : l'écart accepté est plus petit
    assert choisir_niveau(rotation_pose(8, 0), {"tangage": 8 - DESACCORD[0] + 0.1})[1] == "capteur"
    assert choisir_niveau(rotation_pose(8, 0), {"tangage": 8 - DESACCORD[0] - 0.1})[1] == "image"
    # Une vraie mesure peut être petite
    assert choisir_niveau(rotation_pose(0.6, 0), {"tangage": 0.4})[1:] == ("capteur", ERREUR_NIVEAU_CAPTEUR)
    # Capteur démenti par l'image, ou qui dit viser le ciel : l'image sert seule
    assert choisir_niveau(pose, {"tangage": -40.0})[1] == "image"
    assert choisir_niveau(pose, {"tangage": 88.0})[1] == "image"


@pytest.mark.parametrize("lue, note", [(9, -9.0), (4, -4.0), (9, 0.0), (9, 7.62939453125e-6), (4, -7.62939453125e-6),
                                       (9, 0.1), (9, 1.0), (15, 5.0)])
def test_inclinaison_notee_fausse(lue, note):
    """Signe inversé, valeur par défaut : une photo penchée doit quand même être redressée."""
    R, origine, erreur = choisir_niveau(rotation_pose(lue, 0), {"tangage": note, "roulis": 0.0})
    assert origine == "image" and lue / 2 < inclinaison(R) < lue and erreur == ERREUR_NIVEAU_IMAGE


@pytest.mark.parametrize("note", [3.0, 8.0, 30.0])
def test_photo_deja_redressee_par_une_application(note):
    """L'inclinaison d'origine reste parfois dans les métadonnées : il ne faut pas pencher la photo."""
    R, origine, _ = choisir_niveau(rotation_pose(1, 0), {"tangage": note})
    assert origine == "image" and inclinaison(R) < 0.2
