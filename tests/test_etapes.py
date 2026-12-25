"""Programmes de préparation et d'évaluation : options, jeux de données, caches et bilans."""
import importlib
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

import calibrer_marge
import commun
import etape1_donnees as e1
import etape3_vision as e3
import etape4_claude as e4
import etape5_rapport as e5
import evaluer_niveau
import superviser
from commun import (DONNEES, RACINE, RESULTATS, SONDES, ecrire_image, ecrire_json, empreinte, lire_image, lire_json,
                    points_soleil)
from ombrage import soleil_annee


@pytest.mark.parametrize("nom", ["etape1_donnees", "etape2_verite_terrain", "etape3_vision", "etape4_claude",
                                 "etape5_rapport", "etape6_horizon_pvgis", "ombrage", "calibrer_marge",
                                 "entrainer_niveau", "evaluer_niveau"])
def test_aide_de_chaque_programme(monkeypatch, capsys, nom):
    monkeypatch.setattr(sys, "argv", [nom, "--help"])
    with pytest.raises(SystemExit) as fin:
        importlib.import_module(nom).main()
    assert fin.value.code == 0 and "usage" in capsys.readouterr().out


def test_empreinte_change_avec_le_contenu():
    """Une sonde réentraînée ou d'autres réglages ne doivent pas reprendre les calculs gardés en cache."""
    w = np.arange(4, dtype=np.float32)
    assert empreinte(w, (512, 24)) == empreinte(w.copy(), (512, 24))
    assert len({empreinte(w, (512, 24)), empreinte(w + 1e-3, (512, 24)), empreinte(w, (512, 14))}) == 3


def test_fichiers_jamais_a_moitie_ecrits(monkeypatch, tmp_path):
    """Les chemins accentués passent, et un arrêt en cours d'écriture laisse l'ancienne version intacte."""
    dossier = tmp_path / "Été à Orléans"
    dossier.mkdir()
    img = np.random.default_rng(0).integers(0, 255, (32, 64, 3), np.uint8)
    ecrire_image(dossier / "a.png", img)
    ecrire_json(dossier / "a.json", {"clé": 1})

    def arret(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(commun.os, "replace", arret)
    with pytest.raises(KeyboardInterrupt):
        ecrire_image(dossier / "a.png", 0 * img)
    with pytest.raises(KeyboardInterrupt):
        ecrire_json(dossier / "a.json", {})
    np.testing.assert_array_equal(lire_image(dossier / "a.png"), img)
    assert lire_json(dossier / "a.json") == {"clé": 1}


def test_fichier_ouvert_dans_un_autre_programme(tmp_path):
    """Windows refuse alors de le remplacer."""
    ecrire_json(tmp_path / "a.json", {"avant": 1})
    with open(tmp_path / "a.json", encoding="utf-8"):
        ecrire_json(tmp_path / "a.json", {"après": 2})
    assert lire_json(tmp_path / "a.json") == {"après": 2}
    assert [f.name for f in tmp_path.iterdir()] == ["a.json"]


@pytest.mark.parametrize("ratee", [None, "etape4_claude.py", "etape5_rapport.py"])
def test_lancement_complet(monkeypatch, tmp_path, ratee):
    """Une étape en échec est signalée : sinon, le tableau d'avant passerait pour celui de cette machine."""
    monkeypatch.setenv("PATH", os.environ["PATH"])  # modifié par le programme, puis remis en place
    monkeypatch.setattr(superviser, "ETAT", tmp_path / "etat.json")
    monkeypatch.setattr(superviser, "etat", {"etapes": {}})
    monkeypatch.setattr(superviser, "installer", lambda: False)
    monkeypatch.setattr(superviser, "directml_ok", lambda: True)
    monkeypatch.setattr(superviser, "claude_pret", lambda: ("claude", None))
    monkeypatch.setattr(superviser, "lancer", lambda commande: int(ratee in commande))
    if ratee is None:
        superviser.main()
    else:
        with pytest.raises(SystemExit, match="Étapes en échec"):
            superviser.main()
    assert len(lire_json(tmp_path / "etat.json")["etapes"]) == 6  # le mode, puis les cinq étapes


def test_telechargement_dans_un_dossier_accentue(monkeypatch, tmp_path):
    octets = cv2.imencode(".png", np.full((32, 64, 3), 200, np.uint8))[1].tobytes()
    monkeypatch.setattr(e1, "PANOS", tmp_path / "Jérôme")
    monkeypatch.setattr(e1.requests, "get", lambda *a, **k: SimpleNamespace(content=octets, raise_for_status=lambda: None))
    e1.PANOS.mkdir()
    assert e1.telecharger("a") and lire_image(e1.PANOS / "a.jpg").shape == (1024, 2048, 3)


def cas(perte, ecart):
    """Une photo, une orientation : perte prédite, perte de référence, indécision."""
    return [[perte, perte + ecart, 9.0]]


OBSTACLES = [cas(40, 0.1 * k) for k in range(101)]
FACTEUR = 9 / (9 + calibrer_marge.PLANCHER_INDECISION)  # 90 % des écarts, de 0 à 10 points, sont sous 9 points


@pytest.mark.parametrize("degagees", [[], [cas(1, 0)] * 500, [cas(1, 30)] * 500])
def test_marge_calibree_sur_les_photos_avec_obstacles(degagees):
    """Seule compte la perte annoncée par le modèle. Les photos dégagées ne doivent pas rétrécir la marge des autres."""
    assert calibrer_marge.calibrer(np.array(OBSTACLES + degagees)) == pytest.approx(FACTEUR)


def test_bilan_de_la_marge(monkeypatch, tmp_path):
    """La marge vient des photos d'entraînement, et sa couverture des photos de test."""
    test = np.array([cas(40, 5), cas(40, -12), cas(1, 2), cas(1, 0)])  # marge de 9 points : la deuxième en sort
    for nom in ("DONNEES", "SONDES", "RACINE"):
        monkeypatch.setattr(calibrer_marge, nom, tmp_path)
    for nom in ("masques_hors_echantillon", "masques_test"):
        monkeypatch.setattr(calibrer_marge, nom, lambda *a: None)
    monkeypatch.setattr(calibrer_marge, "ecarts", lambda ids, *a: np.array(OBSTACLES) if ids == ["a"] else test)
    monkeypatch.setattr(sys, "argv", ["calibrer_marge"])
    ecrire_json(tmp_path / "jeu.json", {"train": ["a"], "test": ["b", "c"], "test_etendu": ["d", "e"]})
    np.savez(tmp_path / "360jepa_p.npz", w=np.zeros(4), b=0)
    calibrer_marge.main()
    bilan = lire_json(tmp_path / "marge_360jepa_p.json")
    assert (bilan["nb_panoramas_calibration"], bilan["nb_panoramas_test"]) == (1, 4)
    assert bilan["facteur"] == pytest.approx(FACTEUR)
    assert (bilan["couverture_test"], bilan["couverture_test_avec_obstacles"]) == (0.75, 0.5)
    assert (bilan["ecart_moyen_test_points"], bilan["biais_test_points"]) == pytest.approx((19 / 4, 5 / 4))
    assert bilan["marge_mediane_test_points"] == pytest.approx(9)


def test_calibration_sans_avoir_vu_la_photo(monkeypatch, tmp_path):
    """Chaque photo d'entraînement est analysée par une sonde entraînée sur les autres seulement."""
    ids = [f"photo_{j}" for j in range(12)]
    for aid in ids:
        ecrire_image(tmp_path / f"{aid}.jpg", np.full((64, 128, 3), 128, np.uint8))
    apprises = []

    def images_entrainement(ids, graine):
        for j in range(len(ids)):
            for _ in ("droite", "inclinée"):
                yield np.full((64, 128, 3), j, np.uint8), np.ones((64, 128), np.float32)

    def entrainer_sonde(X, Y, l2):  # sonde qui répond toujours pareil, avec une valeur propre à chaque groupe
        apprises.append(set(X.numpy().ravel().astype(int)))
        return torch.zeros(1), torch.tensor(float(len(apprises) - 3))

    monkeypatch.setattr(calibrer_marge, "PANOS", tmp_path)
    monkeypatch.setattr(calibrer_marge, "images_entrainement", images_entrainement)
    monkeypatch.setattr(calibrer_marge, "entrainer_sonde", entrainer_sonde)
    monkeypatch.setattr(calibrer_marge, "Moteur", lambda *a: lambda rgb: np.full((4, 8, 1), rgb[0, 0, 0], np.float32))
    calibrer_marge.masques_hors_echantillon("360jepa_p", ids, tmp_path, {"hauteur": 64, "couches": 1}, "cpu")
    reponses = [round(255 / (1 + np.exp(-b))) for b in range(-2, 3)]
    for j, aid in enumerate(ids):
        masque = lire_image(tmp_path / f"{aid}.png", cv2.IMREAD_GRAYSCALE)
        groupe = int(np.argmin([abs(float(np.median(masque)) - r) for r in reponses]))
        assert j not in apprises[groupe] and len(apprises[groupe]) >= 9


def test_ecarts_entre_modele_et_reference(monkeypatch, tmp_path):
    for dossier, valeur in (("modele", 0), ("reference", 255)):  # tout est obstacle pour l'un, ciel pour l'autre
        (tmp_path / dossier).mkdir()
        ecrire_image(tmp_path / dossier / "a.png", np.full((64, 128), valeur, np.uint8))
    monkeypatch.setattr(calibrer_marge, "MASQUES", tmp_path / "reference")
    e = calibrer_marge.ecarts(["a"], tmp_path / "modele", soleil_annee(48.85))
    np.testing.assert_allclose(e, np.tile([100, 0, 0], (1, 8, 1)), atol=1e-6)


def test_bilan_du_redressement(monkeypatch, tmp_path):
    """Chaque chiffre publié vient de la bonne colonne, du bon cas et du bon groupe de photos."""
    def photo(cas, ref, sans, avec, intervalle, lecture, restante):
        return {"cas": cas, "erreur_lecture_deg": lecture, "erreur_restante_deg": restante, "perte_ref": ref,
                "perte_sans_redressement": sans, "perte_redressee": avec, "intervalle": intervalle}

    droites = [photo("droite", 40, 50, 41, (35, 45), 1, 4), photo("droite", 20, 24, 23, (10, 15), 3, 6),
               photo("droite", 1, 1, 1, (0, 2), 8, 5)]
    autres = [photo(cas, 30, 90, 60, (80, 90), 20, 30) for cas in list(evaluer_niveau.CAS)[1:]]
    monkeypatch.setattr(evaluer_niveau, "RESULTATS", tmp_path)
    evaluer_niveau.enregistrer("360jepa_p", droites + autres)
    bilan = lire_json(tmp_path / "niveau_360jepa_p.json")["bilan"]
    assert bilan["droite"]["toutes"] == pytest.approx({
        "nb_photos": 3, "erreur_lecture_mediane_deg": 3, "erreur_lecture_q90_deg": 7, "erreur_restante_mediane_deg": 5,
        "ecart_moyen_sans_points": 14 / 3, "ecart_moyen_avec_points": 4 / 3, "couverture_intervalle": 2 / 3,
        "largeur_moyenne_intervalle": 17 / 3})
    assert bilan["droite"]["avec obstacles"] == pytest.approx({
        "nb_photos": 2, "erreur_lecture_mediane_deg": 2, "erreur_lecture_q90_deg": 2.8, "erreur_restante_mediane_deg": 5,
        "ecart_moyen_sans_points": 7, "ecart_moyen_avec_points": 2, "couverture_intervalle": 0.5,
        "largeur_moyenne_intervalle": 7.5})
    assert [g["toutes"]["couverture_intervalle"] for g in bilan.values()] == pytest.approx([2 / 3, 0, 0, 0])


def test_jeu_de_test_complete_puis_conserve(monkeypatch, tmp_path):
    catalogue = {f"lieu_{i:02d}": {"name": f"Lieu {i}", "attributes": {
        "time_of_day": "midday", "weather": "clear", "sky_view": "open" if i % 3 == 0 else "obstructed"}} for i in range(60)}

    def telecharger(aid):
        (tmp_path / f"{aid}.jpg").touch()
        return True

    monkeypatch.setattr(e1, "DONNEES", tmp_path)
    monkeypatch.setattr(e1, "PANOS", tmp_path)
    monkeypatch.setattr(e1, "telecharger", telecharger)
    monkeypatch.setattr(e1.requests, "get", lambda *a, **k: SimpleNamespace(json=lambda: catalogue))

    def lancer(*args):
        monkeypatch.setattr(sys, "argv", ["etape1", "--train", "8", "--test", "4", *args])
        e1.main()
        return lire_json(tmp_path / "jeu.json")

    with pytest.raises(SystemExit, match="jeu de départ"):
        lancer("--test-etendu", "8")
    depart = lancer()
    assert "test_etendu" not in depart
    ecrire_json(tmp_path / "jeu.json", {k: v for k, v in depart.items() if k != "graine"})  # créé par une ancienne version
    assert lancer() == depart
    complet = lancer("--test-etendu", "8")
    assert (complet["train"], complet["test"]) == (depart["train"], depart["test"])
    assert len(set(complet["train"] + complet["test"] + complet["test_etendu"])) == 20 == len(complet["infos"])
    assert lancer() == complet  # relancer l'étape 1 ne perd pas les panoramas ajoutés
    lancer("--test-etendu", "4")
    assert lancer("--test-etendu", "8", "--graine", "1") == complet  # le tirage suit la graine du jeu de départ
    catalogue["nouveau"] = catalogue.pop(complet["test"][0])  # le catalogue change : le jeu, lui, ne bouge pas
    assert lancer() == complet == lancer("--test-etendu", "8")
    assert "test_etendu" not in lancer("--graine", "1")  # autre jeu de départ : les ajouts ne valent plus


def test_bilan_etendu_garde_les_autres_modeles(monkeypatch, tmp_path):
    """Réévaluer un seul modèle ne doit pas effacer les résultats publiés de l'autre."""
    cas = [{"id": "a", "version": v, "inter_ciel": 1.0, "union_ciel": 2.0, "horaire": {"bons": 9, "nb_points": 10}}
           for v in e3.VERSIONS]
    monkeypatch.setattr(e3, "RESULTATS", tmp_path)
    monkeypatch.setattr(e3, "Moteur", lambda *a: None)
    monkeypatch.setattr(e3, "Mesure", lambda *a: None)
    monkeypatch.setattr(e3, "evaluer", lambda *a: [{**c, "points": []} for c in cas])
    ecrire_json(tmp_path / "test_etendu.json", {"360jepa_p": "déjà là"})
    ecrire_json(tmp_path / "vision_360jepa_c.json", {"hauteur_entree": 384, "couches": 24, "par_image": cas})
    with pytest.raises(SystemExit, match="autres réglages"):  # deux modèles différents ne s'additionnent pas
        e3.evaluer_etendu(["360jepa_c"], "cpu", None, {"test_etendu": ["a"]}, {})
    ecrire_json(tmp_path / "vision_360jepa_c.json", {"hauteur_entree": 512, "couches": 24, "par_image": cas})
    e3.evaluer_etendu(["360jepa_c"], "cpu", None, {"test_etendu": ["a"]}, {})
    bilan = lire_json(tmp_path / "test_etendu.json")
    assert bilan["360jepa_p"] == "déjà là"
    assert bilan["360jepa_c"]["ajoutes"]["precision_droite"]["valeur"] == 90
    assert bilan["360jepa_c"]["ensemble"]["nb_panoramas"] == 2


def test_sonde_publiee_gardee_avec_d_autres_reglages():
    assert e3.fichier_sonde("360jepa_p", 512, 24) == SONDES / "360jepa_p.npz"
    assert len({e3.fichier_sonde("360jepa_p", *r) for r in ((512, 24), (384, 24), (512, 14))}) == 3
    for nom in ("360jepa_p", "360jepa_c"):
        publiee = np.load(SONDES / f"{nom}.npz")
        assert e3.fichier_sonde(nom, int(publiee["hauteur"]), int(publiee["couches"])) == SONDES / f"{nom}.npz"


def test_modele_non_evalue_signale(monkeypatch):
    """Sinon, les anciens résultats passeraient pour ceux de cette machine. Seul DINOv3, facultatif, peut manquer."""
    def panne(*args):
        raise RuntimeError("téléchargement coupé")

    monkeypatch.setattr(e3, "Moteur", panne)
    monkeypatch.setattr(e3, "choisir_appareil", lambda demande: "cpu")
    monkeypatch.setattr(sys, "argv", ["etape3", "--modeles", "360jepa_p,dinov3"])
    with pytest.raises(SystemExit, match="Non évalué : 360jepa_p\\."):
        e3.main()
    monkeypatch.setattr(sys, "argv", ["etape3", "--modeles", "dinov3"])
    e3.main()


def test_reponses_de_claude_reprises_pour_la_meme_question(monkeypatch, tmp_path):
    appels = []

    def appeler_claude(exe, brute, annotee, n, modele, systeme_court):
        appels.append(modele)
        return {"ok": True, "reponse": {"ciel": list(range(1, n + 1)), "obstacle": []}}

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(e4, "DONNEES", tmp_path)
    monkeypatch.setattr(e4, "RESULTATS", tmp_path)
    monkeypatch.setattr(e4.shutil, "which", lambda nom: nom)
    monkeypatch.setattr(e4, "appeler_claude", appeler_claude)
    monkeypatch.setattr(e4, "charger_test", lambda *a: (np.zeros((64, 128, 3), np.uint8), np.ones((64, 128), np.float32)))
    ecrire_json(tmp_path / "jeu.json", {"test": ["a"]})

    def nb_appels(azimut, *args):
        appels.clear()
        ecrire_json(tmp_path / "tests.json", {"a": {"azimut_centre": azimut, "R": np.eye(3).tolist()}})
        monkeypatch.setattr(sys, "argv", ["etape4", *args])
        e4.main()
        return len(appels)

    assert nb_appels(180) == 2  # photo droite, puis inclinée
    assert nb_appels(180) == 0
    assert nb_appels(90) == 2  # points placés ailleurs sur la même photo
    assert nb_appels(90, "--modele", "sonnet") == 2


def refaits(*chemins):
    """Vrai si ces fichiers publiés ont été recalculés sur cette machine, par exemple avec un autre modèle de Claude."""
    git = shutil.which("git")
    return bool(git and subprocess.run([git, "status", "--porcelain", "--", *chemins], cwd=RACINE,
                                       capture_output=True).stdout)


def test_reponses_publiees_de_claude_encore_valables():
    if refaits("resultats/claude", "donnees/tests.json"):
        pytest.skip("réponses de Claude refaites sur cette machine")
    tests, ciel = lire_json(DONNEES / "tests.json"), np.ones((64, 128), np.float32)
    reponses = list((RESULTATS / "claude").glob("*.json"))
    assert len(reponses) == 60
    for f in reponses:
        aid, version = f.stem.split("__")
        reponse = lire_json(f)
        assert reponse["ok"] and e4.question(points_soleil(tests[aid], version, ciel, 1.0), None).items() <= reponse.items()


def rapport(monkeypatch, dossier, **remplaces):
    """Tableau de l'étape 5 à partir des résultats publiés, dont certains peuvent être remplacés."""
    for nom in ("claude", "vision_360jepa_p", "vision_360jepa_c"):
        ecrire_json(dossier / f"{nom}.json", remplaces.get(nom) or lire_json(RESULTATS / f"{nom}.json"))
    monkeypatch.setattr(e5, "RESULTATS", dossier)
    monkeypatch.setattr(sys, "argv", ["etape5"])
    e5.main()
    return (dossier / "resume.md").read_text(encoding="utf-8")


def test_tableau_publie_se_refait_a_l_identique(monkeypatch, tmp_path):
    if refaits(*(f"resultats/{nom}" for nom in ("claude.json", "vision_360jepa_p.json", "vision_360jepa_c.json",
                                                "resume.md"))):
        pytest.skip("résultats refaits sur cette machine")
    assert rapport(monkeypatch, tmp_path) == (RESULTATS / "resume.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("cas", ["un modèle réévalué sur un autre jeu", "aucune réponse de Claude"])
def test_claude_ecarte_du_tableau(monkeypatch, tmp_path, capsys, cas):
    """Les autres méthodes restent alors notées sur toutes les images."""
    vision, claude = lire_json(RESULTATS / "vision_360jepa_c.json"), lire_json(RESULTATS / "claude.json")
    if cas == "aucune réponse de Claude":
        for x in claude["par_image"]:
            x["ok"] = False
    else:
        vision["par_image"][0]["points"][0]["ref"] ^= True
    rapport(monkeypatch, tmp_path, claude=claude, vision_360jepa_c=vision)
    assert "Relance l'étape 4" in capsys.readouterr().out
    methodes = lire_json(tmp_path / "resume.json")["methodes"]
    assert [m["cle"] for m in methodes] == ["360jepa_p", "360jepa_c"]
    assert methodes[1]["droite"]["nb_points"] == sum(
        x["horaire"]["nb_points"] for x in vision["par_image"] if x["version"] == "droite")
