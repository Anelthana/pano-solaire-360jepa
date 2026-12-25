from types import SimpleNamespace

import numpy as np
import pytest
import torch

import etape2_verite_terrain as e2
import etape3_vision as e3
import moteur
from etape4_claude import extraire_json


def test_sonde_reproductible_et_juste():
    X = torch.randn(4000, 16, generator=torch.Generator().manual_seed(0)) * 3 + 5
    vrai = torch.linspace(-1, 1, 16)
    Y = ((X - 5) @ vrai > 0).float()
    w, b = e3.entrainer_sonde(X, Y, 1e-3)
    w2, b2 = e3.entrainer_sonde(X, Y, 1e-3)
    assert ((X @ w + b > 0) == (Y > 0.5)).float().mean() > 0.97
    assert torch.equal(w, w2) and torch.equal(b, b2)


def test_reprojection_des_20_vues():
    """Un faux segmenteur « blanc = ciel » doit redonner le panorama de départ."""
    pano = np.zeros((128, 256, 3), np.uint8)
    pano[:64] = 255

    class Entree(dict):
        def to(self, _):
            return self

    def proc(images, return_tensors):
        return Entree(x=torch.from_numpy(images[..., 0].astype(np.float32)))

    def modele(x):
        return SimpleNamespace(logits=torch.stack([(x / 255 - 0.5) * 40, torch.zeros_like(x)])[None])

    tables = e2.preparer_vues(128, 256, 128, 100, 128)
    assert (tables["poids"] > 0).all()  # les 20 vues couvrent toute la sphère
    m = e2.masque_ciel(pano, proc, modele, 0, "cpu", tables)
    assert m[:58].min() > 0.95 and m[70:].max() < 0.05


@pytest.fixture
def petit_modele(monkeypatch, tmp_path):
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    torch.manual_seed(0)
    m = DINOv3ViTModel(DINOv3ViTConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                                       intermediate_size=128, num_register_tokens=4, patch_size=16)).eval()
    monkeypatch.setattr(moteur, "charger_encodeur", lambda nom, appareil, couches: m)
    monkeypatch.setattr(moteur, "POIDS", tmp_path)
    return m


def photo():
    return np.random.default_rng(0).integers(0, 255, (128, 256, 3), np.uint8)


def test_moteur_processeur(petit_modele):
    f = moteur.Moteur("petit", 64, appareil="cpu")(photo())
    assert f.shape == (4, 8, 64) and f.dtype == np.float32 and np.isfinite(f).all()


def test_conversion_onnx_fidele(petit_modele, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    moteur.exporter_onnx("petit", 64, 24, tmp_path / "m.onnx")
    assert not list(tmp_path.glob("*provisoire*"))
    s = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    x = moteur.preparer(photo(), 64)
    attendu = moteur.Moteur("petit", 64, appareil="cpu")(photo()).reshape(1, 32, 64)
    np.testing.assert_allclose(s.run(None, {"x": x.numpy()})[0], attendu, atol=1e-3)


def test_conversion_segformer_fidele(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
    torch.manual_seed(0)
    m = SegformerForSemanticSegmentation(SegformerConfig(
        depths=[1, 1, 1, 1], hidden_sizes=[8, 16, 24, 32], num_attention_heads=[1, 2, 3, 4], decoder_hidden_size=16,
        num_labels=5)).eval()
    moteur.convertir(e2.Logits(m).eval(), (1, 3, 64, 64), tmp_path / "s.onnx")
    s = ort.InferenceSession(str(tmp_path / "s.onnx"), providers=["CPUExecutionProvider"])
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        attendu = m(pixel_values=x).logits.numpy()
    np.testing.assert_allclose(s.run(None, {"x": x.numpy()})[0], attendu, atol=1e-4)


@pytest.mark.skipif(moteur.carte_directml() is None, reason="pas de carte graphique DirectML")
def test_directml_comme_le_processeur(petit_modele):
    a = moteur.Moteur("petit", 64, appareil="directml")(photo())
    b = moteur.Moteur("petit", 64, appareil="cpu")(photo())
    np.testing.assert_allclose(a, b, atol=0.02)


def test_carte_fantome_ignoree(monkeypatch):
    """Carte annoncée mais inutilisable (cas des serveurs de GitHub) : on prend le processeur."""
    ort = pytest.importorskip("onnxruntime")
    fantome = SimpleNamespace(ep_name="DmlExecutionProvider",
                              device=SimpleNamespace(type=ort.OrtHardwareDeviceType.GPU, metadata={}))

    def session(*args, **kwargs):
        raise RuntimeError("No devices detected that match the filter criteria.")

    monkeypatch.setattr(ort, "get_ep_devices", lambda: [fantome], raising=False)
    monkeypatch.setattr(ort, "InferenceSession", session)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    moteur.carte_directml.cache_clear()
    try:
        assert moteur.choisir_appareil() == "cpu"
    finally:
        moteur.carte_directml.cache_clear()


@pytest.mark.parametrize("texte, attendu", [('Voici : {"ciel": [1], "obstacle": [2]}', {"ciel": [1], "obstacle": [2]}),
                                            ("rien", None), ("{cassé", None), ("{cassé}", None), (None, None)])
def test_lecture_des_reponses_de_claude(texte, attendu):
    assert extraire_json(texte) == attendu
