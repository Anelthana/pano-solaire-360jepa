import pytest
from PIL import Image

from metadonnees import IFD_GPS, lire

ATTRIBUTS = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:Description GPano:PoseHeadingDegrees="172.5" '
             'GPano:PosePitchDegrees="-3.25" GPano:PoseRollDegrees="1"/></x:xmpmeta>')
ELEMENTS = ("<rdf:Description><GPano:PoseHeadingDegrees>350.0</GPano:PoseHeadingDegrees>"
            "<GPano:InitialViewHeadingDegrees>90.0</GPano:InitialViewHeadingDegrees></rdf:Description>")


def ecrire(chemin, xmp=None, gps=None):
    exif = Image.Exif()
    if gps:
        exif.get_ifd(IFD_GPS).update(gps)
    Image.new("RGB", (64, 32)).save(chemin, exif=exif, **({"xmp": xmp.encode()} if xmp else {}))
    return chemin


def test_cap_et_inclinaison(tmp_path):
    assert lire(ecrire(tmp_path / "a.jpg", ATTRIBUTS)) == {"cap": 172.5, "tangage": -3.25, "roulis": 1}
    assert lire(ecrire(tmp_path / "é b.jpg", ELEMENTS)) == {"cap": 350}


@pytest.mark.parametrize("ns, ew, signe_lat, signe_lon", [("N", "E", 1, 1), ("S", "W", -1, -1)])
def test_position(tmp_path, ns, ew, signe_lat, signe_lon):
    p = lire(ecrire(tmp_path / "a.jpg", gps={1: ns, 2: (48.0, 51.0, 0.0), 3: ew, 4: (2.0, 21.0, 0.0)}))
    assert p["lat"] == pytest.approx(signe_lat * 48.85) and p["lon"] == pytest.approx(signe_lon * 2.35)


@pytest.mark.parametrize("ecrit, lu", [("-7.62939453125E-6", 0), ("1.725e+02", 172.5), ("345/2", 172.5), ("172,5", 172.5),
                                       (" .5 ", 0.5), ("172.5abc", None), ("NaN", None), ("", None), ("1/0", None)])
def test_ecritures_d_un_nombre(tmp_path, ecrit, lu):
    """Une lecture partielle transformerait 7,6 millionièmes de degré en 7,6 degrés."""
    for xmp in (f'<a GPano:PoseHeadingDegrees="{ecrit}"/>', f"<a GPano:PoseHeadingDegrees = '{ecrit}'/>",
                f'<GPano:PoseHeadingDegrees rdf:datatype="r">{ecrit}</GPano:PoseHeadingDegrees>'):
        infos = lire(ecrire(tmp_path / "a.jpg", xmp))
        assert infos == ({} if lu is None else {"cap": pytest.approx(lu, abs=1e-4)})


@pytest.mark.parametrize("ns, dms, attendu", [(b"S\0", (43.0, 30.0, 0.0), -43.5), ("", (43.0, 30.0, 0.0), None),
                                              ("S", (-43.0, 30.0, 0.0), None)])
def test_hemisphere_jamais_devine(tmp_path, monkeypatch, ns, dms, attendu):
    monkeypatch.setattr(Image.Exif, "get_ifd", lambda *a: {1: ns, 2: dms, 3: "E", 4: (1.0, 0.0, 0.0)})
    assert lire(ecrire(tmp_path / "a.jpg")) == ({} if attendu is None else {"lat": attendu, "lon": 1})


def test_photo_sans_metadonnees_ou_illisible(tmp_path):
    assert lire(ecrire(tmp_path / "a.jpg")) == {}
    assert lire(ecrire(tmp_path / "gps_vide.jpg", gps={1: "N", 2: (0.0, 0.0, 0.0), 3: "E", 4: (0.0, 0.0, 0.0)})) == {}
    (tmp_path / "b.jpg").write_bytes(b"pas une image")
    assert lire(tmp_path / "b.jpg") == {} == lire(tmp_path / "absente.jpg")


def test_valeur_aberrante_ignoree(tmp_path):
    assert lire(ecrire(tmp_path / "a.jpg", '<a GPano:PoseHeadingDegrees="9999"/>')) == {}
