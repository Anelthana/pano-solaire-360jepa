import json
import math
import sys

import cv2
import numpy as np
import pytest
from PIL import Image

import evaluer_niveau
import moteur
import niveau
import ombrage
from commun import SONDES, eclairement_direct, empreinte_sonde, matrice_inclinaison, position_soleil, tourner_pano
from metadonnees import IFD_GPS
from niveau import charger_sonde, inclinaison, rotation_pose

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


def test_energie_recue_selon_la_pose_du_panneau():
    """Au midi du 21 juin à Paris, le soleil est au sud à 64,6° de haut. L'énergie suit son angle avec le panneau."""
    for inclinaison_panneau, attendu in ((0, math.sin(math.radians(64.6))), (30, math.cos(math.radians(90 - 64.6 - 30)))):
        s = ombrage.soleil_annee(48.85, inclinaison_panneau)
        k = np.flatnonzero(s["jour"] == 172)[np.argmax(s["dir"][s["jour"] == 172][:, 2])]
        assert s["energie"][k] == pytest.approx(s["dni"][k] * ombrage.PAS_H / 1000 * attendu, rel=1e-3)
    ouest = ombrage.soleil_annee(48.85, 30, 90)
    assert ouest["energie"][ouest["heure"] > 12].sum() > 1.2 * ouest["energie"][ouest["heure"] < 12].sum()


def test_calendrier(soleil):
    for jour, mois in ((1, 0), (31, 0), (32, 1), (59, 1), (60, 2), (334, 10), (335, 11), (365, 11)):
        assert set(soleil["mois"][soleil["jour"] == jour]) == {mois}
    heures = ombrage.bilan_annuel(LIBRE, 180, soleil)[0]["heures"]
    assert heures.sum() == pytest.approx(365 * 12, rel=0.01)  # sur l'année, il fait jour la moitié du temps
    assert heures.argmax() in (5, 6) and heures.argmin() in (11, 1)


def test_ciel_libre_et_ciel_cache(soleil):
    assert ombrage.perte_et_indecision(LIBRE, soleil, 180) == (0, 0)
    assert ombrage.perte_et_indecision(CACHE, soleil, 180) == pytest.approx((100, 0))
    assert ombrage.perte_et_indecision(np.full_like(LIBRE, 0.5), soleil, 180)[1] == pytest.approx(100)


@pytest.mark.parametrize("lat", [0, 35, 48.85, 60, -33.9])
def test_perte_dans_son_intervalle_quand_tout_est_cache(lat):
    """La somme des énergies s'arrondit parfois à 100,00000000000003 % : ce serait hors de l'intervalle."""
    s = ombrage.soleil_annee(lat)
    perte = ombrage.perte_et_indecision(CACHE, s, 180)[0]
    assert 99.999 < perte <= ombrage.intervalle(CACHE, s, 180, 0.2, 0, 4)[1] <= 100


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
    bas3, haut3 = ombrage.intervalle(mur, soleil, 180, 0, 0, 10)  # niveau seul
    assert bas3 < perte - 1 and perte + 1 < haut3


def test_intervalle_sans_erreur_de_pose_egal_a_la_marge_calibree(soleil):
    """La couverture annoncée est mesurée avec cette marge : l'intervalle affiché doit lui correspondre des deux côtés."""
    mur = LIBRE.copy()
    mur[60:, 200:300] = 0
    perte, indecision = ombrage.perte_et_indecision(mur, soleil, 180)
    marge = 0.5 * (indecision + ombrage.PLANCHER_INDECISION)
    assert ombrage.intervalle(mur, soleil, 180, 0.5, 0, 0) == pytest.approx((perte - marge, perte + marge), abs=0.02 * marge)


def masque_varie():
    """Un mur au sud-est, une zone où le masque hésite au sud-ouest : le résultat dépend de chaque angle de la pose."""
    m = LIBRE.copy()
    m[71:, 142:235] = 0  # azimuts 100 à 165° et 40° de haut, sur une photo centrée au sud
    m[57:, 284:398] = 0.6  # azimuts 200 à 280° et 50° de haut
    return m


POSES = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


@pytest.mark.parametrize("x, y, z", POSES)
def test_chaque_pose_essayee_est_la_bonne(monkeypatch, soleil, x, y, z):
    """Avec un seul essai, l'intervalle est la marge du modèle autour du résultat exact dans cette pose."""
    monkeypatch.setattr(ombrage, "ESSAIS", (np.array([[x, y, z, 0]]) + 1) / 2)
    ciel = masque_varie()
    perte, indecision = ombrage.perte_et_indecision(ciel, soleil, 180 + 30 * x, matrice_inclinaison(12 * y, 12 * z))
    marge = 0.2 * (indecision + ombrage.PLANCHER_INDECISION)
    assert ombrage.intervalle(ciel, soleil, 180, 0.2, 30, 12) == pytest.approx((perte - marge, perte + marge), abs=0.1)
    if (x, y, z) != (0, 0, 0):  # la pose compte vraiment, donc la comparaison ci-dessus aussi
        assert abs(perte - ombrage.perte_et_indecision(ciel, soleil, 180)[0]) > 3


def test_erreurs_essayees_bien_reparties():
    assert ombrage.ESSAIS.shape == (128, 4)
    for colonne in ombrage.ESSAIS.T:
        np.testing.assert_allclose(np.sort(colonne), (np.arange(128) + 0.5) / 128)
    assert np.abs(np.corrcoef(ombrage.ESSAIS.T) - np.eye(4)).max() < 0.1


@pytest.mark.parametrize("nom", ["360jepa_p", "360jepa_c"])
def test_fichiers_fournis(nom):
    sonde = np.load(SONDES / f"{nom}.npz")
    assert sonde["w"].shape == (1024,) and np.isfinite(sonde["w"]).all() and np.isfinite(sonde["b"])
    assert charger_sonde(nom, sonde)["w"].shape == (1024,)
    marge = json.loads((SONDES / f"marge_{nom}.json").read_text(encoding="utf-8"))
    assert marge["facteur"] > 0 and marge["couverture_test_avec_obstacles"] >= 0.85
    assert marge["sonde"] == empreinte_sonde(sonde)


def monde(mur=None):
    """Photo droite et artificielle. Le rouge et le vert donnent la hauteur réelle : clair au-dessus de l'horizon.
    Le bleu marque un mur de 60° de haut et 90° de large, centré à `mur` degrés à droite du centre de la photo."""
    lon, lat = np.meshgrid((np.arange(600) + 0.5) * 360 / 600 - 180, 90 - (np.arange(300) + 0.5) * 180 / 300)
    img = np.repeat(128 + 100 * np.sin(np.radians(lat))[..., None], 3, axis=2)
    img[..., 0] = 0 if mur is None else 255 * ((np.abs((lon - mur + 180) % 360 - 180) < 45) & (lat < 60))
    return img.astype(np.uint8)


class FauxMoteur:
    """Remplace le réseau : fabrique des features où les deux sondes publiées lisent les couleurs de `monde`."""
    materiel = None

    def __init__(self, nom, *args):
        self.sondes = [np.load(SONDES / f"{nom}.npz"), np.load(SONDES / f"niveau_{nom}.npz")]
        self.base = np.linalg.pinv(np.stack([s["w"] for s in self.sondes]).astype(float))

    def __call__(self, img):
        rouge, _, bleu = np.moveaxis(cv2.resize(img, (64, 32), interpolation=cv2.INTER_AREA).astype(float), 2, 0)
        hauteur, ciel = (rouge - 128) / 100, (rouge > 128) & (bleu < 128)
        lus = np.stack([np.where(ciel, 20, -20) - self.sondes[0]["b"], hauteur - self.sondes[1]["b"]], axis=-1)
        return (lus @ self.base.T).astype(np.float32)


def ecrire(chemin, img, **options):
    """Passe par Pillow, qui sait écrire les métadonnées et les chemins accentués."""
    Image.fromarray(img[..., ::-1]).save(chemin, **options)
    return chemin


def lancer(monkeypatch, *args, azimut=("--azimut-centre", "180")):
    monkeypatch.setattr(moteur, "Moteur", FauxMoteur)
    monkeypatch.setattr(sys, "argv", ["ombrage.py", *map(str, args), *azimut])
    ombrage.main()


def bilan_de(monkeypatch, photo, *args, **options):
    lancer(monkeypatch, photo, "--production", "aucune", "--sortie", photo.parent / "s", *args, **options)
    return json.loads((photo.parent / "s" / f"{photo.stem}_bilan.json").read_text(encoding="utf-8"))


def ciel_enregistre(dossier, nom="x"):
    return cv2.imdecode(np.fromfile(dossier / f"{nom}_ciel.png", np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255


def test_commande_complete(monkeypatch, tmp_path):
    photo = ecrire(tmp_path / "été à la maison.png", monde())  # accents et espaces, fréquents sous Windows
    bilan = bilan_de(monkeypatch, photo)
    assert bilan["perte_energie_directe_pct"] < 2  # horizon dégagé
    assert bilan["intervalle_90_pct"][0] <= bilan["perte_energie_directe_pct"] <= bilan["intervalle_90_pct"][1]
    assert bilan["origine_niveau"] == "image" and bilan["inclinaison_corrigee_deg"] < 0.1
    assert bilan["erreur_azimut_deg"] == ombrage.ERREUR_AZIMUT and bilan["erreur_niveau_deg"] == ombrage.ERREUR_NIVEAU_IMAGE
    assert {p.suffix for p in (tmp_path / "s").iterdir()} == {".png", ".json"}


def test_direction_de_la_photo(monkeypatch, tmp_path):
    """Un mur à 60° à droite du centre cache le soleil si la photo vise 120° (mur au sud), pas si elle vise 300°."""
    photo = ecrire(tmp_path / "x.png", monde(mur=60))
    sud = bilan_de(monkeypatch, photo, azimut=("--azimut-centre", "120"))
    nord = bilan_de(monkeypatch, photo, azimut=("--azimut-centre", "300"))
    assert sud["perte_energie_directe_pct"] > 50 and nord["perte_energie_directe_pct"] < 5
    assert sud["horizon_deg_depuis_nord"][24] > 50 and sud["horizon_deg_depuis_nord"][0] < 5
    assert nord["horizon_deg_depuis_nord"][0] > 50 and nord["horizon_deg_depuis_nord"][24] < 5


def test_tous_les_reglages_sont_utilises(monkeypatch, tmp_path):
    photo = ecrire(tmp_path / "x.png", monde(mur=60))
    bilan = bilan_de(monkeypatch, photo, "--lat", "10", "--lon", "20", "--inclinaison", "15", "--orientation", "-60",
                     "--erreur-azimut", "12", "--erreur-niveau", "7", azimut=("--azimut-centre", "80"))
    s = ombrage.soleil_annee(10, 15, -60)
    assert sum(bilan["par_mois"]["energie_possible"]) == pytest.approx(s["energie"].sum(), abs=0.1)
    ciel = ciel_enregistre(tmp_path / "s")
    assert bilan["perte_energie_directe_pct"] == pytest.approx(ombrage.perte_et_indecision(ciel, s, 80)[0], abs=0.1)
    facteur = json.loads((SONDES / "marge_360jepa_p.json").read_text(encoding="utf-8"))["facteur"]
    assert bilan["intervalle_90_pct"] == pytest.approx(ombrage.intervalle(ciel, s, 80, facteur, 12, 7), abs=0.1)


def test_photo_penchee_redressee(monkeypatch, tmp_path):
    photo = ecrire(tmp_path / "x.png", tourner_pano(monde(), rotation_pose(-40, 10)))
    sans = bilan_de(monkeypatch, photo, "--niveau", "aucun")
    avec = bilan_de(monkeypatch, photo)
    assert sans["perte_energie_directe_pct"] > 10 and sans["erreur_niveau_deg"] == ombrage.ERREUR_NIVEAU_CAPTEUR
    assert avec["perte_energie_directe_pct"] < 2 and avec["origine_niveau"] == "image"
    assert avec["inclinaison_corrigee_deg"] == pytest.approx(41, abs=1)
    # Avec un mur au sud-ouest : le redressement ne doit pas décaler les directions
    droite = bilan_de(monkeypatch, ecrire(tmp_path / "x.png", monde(mur=60)), azimut=("--azimut-centre", "165"))
    ecrire(tmp_path / "x.png", tourner_pano(monde(mur=60), rotation_pose(-40, 10)))
    penchee = bilan_de(monkeypatch, photo, azimut=("--azimut-centre", "165"))
    assert penchee["origine_niveau"] == "image"
    assert penchee["perte_energie_directe_pct"] == pytest.approx(droite["perte_energie_directe_pct"], abs=3)


def test_mesure_du_redressement(monkeypatch, soleil):
    """Le programme d'évaluation compare la photo penchée et la référence dans les mêmes directions."""
    reglages = []

    def noter(*args):
        reglages.append(args[3:])
        return ombrage.intervalle(*args)

    monkeypatch.setattr(evaluer_niveau, "intervalle", noter)
    pano = monde(mur=60)
    ref = ((pano[..., 2] > 128) & (pano[..., 0] < 128)).astype(np.float32)
    sonde = np.load(SONDES / "360jepa_p.npz")
    lignes = evaluer_niveau.mesurer(FauxMoteur("360jepa_p"), sonde, charger_sonde("360jepa_p", sonde), 0.2, soleil, pano,
                                    ref, 165, np.random.default_rng(0))
    assert [x["cas"] for x in lignes] == list(evaluer_niveau.CAS)
    for x in lignes:
        mini, maxi = evaluer_niveau.CAS[x["cas"]]
        assert mini - 1e-6 <= x["inclinaison"] <= maxi + 1e-6
        assert x["erreur_lecture_deg"] < 1 and x["erreur_restante_deg"] < 2.5
        assert x["perte_redressee"] == pytest.approx(x["perte_ref"], abs=3)
    r = evaluer_niveau.resumer(lignes)
    assert r["nb_photos"] == 4 and r["couverture_intervalle"] == 1
    assert r["ecart_moyen_avec_points"] < 2 < r["ecart_moyen_sans_points"]
    assert reglages == [(0.2, 0, ombrage.ERREUR_NIVEAU_IMAGE)] * 4  # comme ombrage.py, avec une direction exacte


def test_inclinaison_notee_par_l_appareil(monkeypatch, tmp_path, capsys):
    pose = b'<a GPano:PosePitchDegrees="25" GPano:PoseRollDegrees="-8"/>'
    photo = ecrire(tmp_path / "x.jpg", tourner_pano(monde(), rotation_pose(25, -8)), xmp=pose, quality=95)
    bilan = bilan_de(monkeypatch, photo)
    assert bilan["origine_niveau"] == "capteur" and bilan["perte_energie_directe_pct"] < 2
    assert bilan["inclinaison_corrigee_deg"] == pytest.approx(inclinaison(rotation_pose(25, -8)))
    assert bilan["erreur_niveau_deg"] == ombrage.ERREUR_NIVEAU_CAPTEUR
    assert "redressée de 26° avant l'analyse (inclinaison notée par l'appareil)" in capsys.readouterr().out
    # Même inclinaison notée, mais photo déjà redressée par l'appareil : ne pas la pencher
    bilan = bilan_de(monkeypatch, ecrire(tmp_path / "x.jpg", monde(), xmp=pose, quality=95))
    assert bilan["origine_niveau"] == "image" and bilan["inclinaison_corrigee_deg"] < 0.1


def test_reglages_lus_dans_la_photo(monkeypatch, tmp_path):
    exif = Image.Exif()
    exif.get_ifd(IFD_GPS).update({1: "N", 2: (43.0, 30.0, 0.0), 3: "W", 4: (1.0, 0.0, 0.0)})
    photo = ecrire(tmp_path / "x.jpg", monde(), exif=exif, xmp=b'<a GPano:PoseHeadingDegrees="172.5"/>')
    bilan = bilan_de(monkeypatch, photo, azimut=())
    assert (bilan["azimut_centre"], bilan["lat"], bilan["lon"]) == (172.5, 43.5, -1)
    assert bilan["erreur_azimut_deg"] == ombrage.ERREUR_BOUSSOLE_APPAREIL
    bilan = bilan_de(monkeypatch, photo, "--lat", "10", "--lon", "20")  # ce qui est tapé l'emporte
    assert (bilan["azimut_centre"], bilan["lat"], bilan["lon"]) == (180, 10, 20)


def test_sonde_de_niveau_incompatible(monkeypatch, tmp_path):
    """Sonde de ciel réentraînée avec d'autres réglages : la sonde de niveau ne lit plus les bonnes features."""
    photo = ecrire(tmp_path / "x.png", monde())
    sonde = dict(np.load(SONDES / "360jepa_p.npz"))
    with pytest.raises(ValueError, match="autres réglages"):
        charger_sonde("360jepa_p", {**sonde, "couches": 14})
    monkeypatch.setattr(niveau, "SONDES", tmp_path)
    with pytest.raises(SystemExit, match="entrainer_niveau.py --modele 360jepa_p"):
        lancer(monkeypatch, photo)
    assert bilan_de(monkeypatch, photo, "--niveau", "aucun")["origine_niveau"] == "droite"


def test_marge_d_une_autre_sonde_signalee(monkeypatch, tmp_path, capsys):
    """Sonde de ciel réentraînée sans recalibrer la marge d'erreur."""
    photo, lire = ecrire(tmp_path / "x.png", monde()), ombrage.lire_json
    bilan_de(monkeypatch, photo)
    assert "calibrer_marge.py" not in capsys.readouterr().out
    for note in ({"sonde": "ancienne"}, {}):  # {} : marge calibrée avant que la sonde n'y soit notée
        monkeypatch.setattr(ombrage, "lire_json", lambda *a: {"facteur": lire(*a)["facteur"], **note})
        bilan_de(monkeypatch, photo)
        assert "calibrer_marge.py --modele 360jepa_p" in capsys.readouterr().out


def test_erreurs_sans_trace_python(monkeypatch, tmp_path):
    photo = ecrire(tmp_path / "x.png", monde())
    with pytest.raises(SystemExit, match="Dossier de sortie inutilisable"):
        lancer(monkeypatch, photo, "--sortie", photo)

    def panne(*args):
        raise RuntimeError("mémoire insuffisante")

    monkeypatch.setattr(FauxMoteur, "__init__", panne)
    with pytest.raises(SystemExit, match="Modèle impossible à charger : mémoire insuffisante"):
        bilan_de(monkeypatch, photo)


def test_analyse_gardee_si_le_reseau_ne_repond_pas(monkeypatch, tmp_path):
    """Interrompre l'attente des services en ligne ne fait pas perdre le reste."""
    def attente(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(ombrage, "estimer_production", attente)
    with pytest.raises(KeyboardInterrupt):
        bilan_de(monkeypatch, ecrire(tmp_path / "x.png", monde()))
    assert {f.name for f in (tmp_path / "s").iterdir()} == {"x_bilan.json", "x_ciel.png", "x_ombrage.png"}


def test_image_unie_refusee(monkeypatch, tmp_path):
    """Rien à lire dans l'image : mieux vaut un refus qu'une verticale au hasard."""
    photo = ecrire(tmp_path / "x.png", np.full((300, 600, 3), 128, np.uint8))
    with pytest.raises(SystemExit, match="horizon"):
        lancer(monkeypatch, photo)


def test_photo_ordinaire_signalee(monkeypatch, tmp_path, capsys):
    """Une photo de téléphone peut être deux fois plus large que haute sans être un panorama."""
    pano = monde(mur=60)
    bilan_de(monkeypatch, ecrire(tmp_path / "x.png", pano))
    assert "ne se rejoignent pas" not in capsys.readouterr().out
    bilan_de(monkeypatch, ecrire(tmp_path / "x.png", pano[60:210, 100:400]))  # bord droit sur le mur, gauche dans le ciel
    assert "ne se rejoignent pas" in capsys.readouterr().out


def test_fichier_brut_a_deux_cercles_signale(monkeypatch, tmp_path, capsys):
    """Beaucoup de caméras 360° enregistrent deux cercles côte à côte, dans une image elle aussi deux fois plus large."""
    y, x = np.mgrid[:300, :600]
    cercles = np.hypot(x % 300 - 150, y - 150) < 148
    bilan_de(monkeypatch, ecrire(tmp_path / "x.png", monde() * cercles[..., None].astype(np.uint8)), "--niveau", "aucun")
    assert "deux cercles" in capsys.readouterr().out


def test_photo_a_l_envers_signalee(monkeypatch, tmp_path, capsys):
    photo = ecrire(tmp_path / "x.png", tourner_pano(monde(), rotation_pose(0, 175)))
    assert bilan_de(monkeypatch, photo)["perte_energie_directe_pct"] < 2
    assert "n'a pas été mesurée" in capsys.readouterr().out


@pytest.mark.parametrize("cap", ["0", "360.0", "-7.62939453125E-6"])
def test_direction_nulle_ecrite_par_defaut(monkeypatch, tmp_path, cap):
    photo = ecrire(tmp_path / "x.jpg", monde(), xmp=f'<a GPano:PoseHeadingDegrees="{cap}"/>'.encode())
    with pytest.raises(SystemExit, match="0°"):
        lancer(monkeypatch, photo, azimut=())


def test_reglages_manquants(monkeypatch, tmp_path):
    photo = ecrire(tmp_path / "x.png", monde())
    with pytest.raises(SystemExit, match="--azimut-centre"):
        lancer(monkeypatch, photo, azimut=())
    with pytest.raises(SystemExit, match="ensemble"):
        lancer(monkeypatch, photo, "--lat", "10")


@pytest.mark.parametrize("option, valeur", [("--lat", "95"), ("--lon", "200"), ("--azimut-centre", "nan"), ("--kwc", "0"),
                                            ("--inclinaison", "180"), ("--erreur-azimut", "-20"), ("--perte", "beaucoup")])
def test_reglages_impossibles(monkeypatch, tmp_path, capsys, option, valeur):
    with pytest.raises(SystemExit):
        lancer(monkeypatch, tmp_path / "x.png", option, valeur)
    assert f"« {valeur} » : il faut un nombre entre" in capsys.readouterr().err


def test_grand_nord_et_hemisphere_sud(monkeypatch, tmp_path):
    photo = ecrire(tmp_path / "x.png", monde())
    nord = bilan_de(monkeypatch, photo, "--lat", "69.65", "--lon", "18.95")  # Tromsø : pas de soleil le 21 décembre
    assert nord["orientation"] == 0 and nord["par_mois"]["heures_possibles"][11] < 20
    sud = bilan_de(monkeypatch, photo, "--lat", "-33.9", "--lon", "151.2")
    assert sud["orientation"] == 180  # panneau tourné vers l'équateur
    assert bilan_de(monkeypatch, photo, "--lat", "-33.9", "--lon", "151.2", "--orientation", "90")["orientation"] == 90


@pytest.mark.parametrize("contenu, message", [(None, "illisible"), (b"pas une image", "pas une image"),
                                              (b"", "pas une image"), ((200, 300), "deux fois plus large")])
def test_mauvaises_photos(monkeypatch, tmp_path, contenu, message):
    photo = tmp_path / "x.png"
    if isinstance(contenu, bytes):
        photo.write_bytes(contenu)
    elif contenu:
        cv2.imencode(".png", np.zeros((*contenu, 3), np.uint8))[1].tofile(str(photo))
    with pytest.raises(SystemExit, match=message):
        lancer(monkeypatch, photo)
