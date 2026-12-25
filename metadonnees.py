"""Lit dans une photo 360° ce que l'appareil y a noté : cap, inclinaison et position GPS.

- Cap et inclinaison : métadonnées XMP « GPano » (https://developers.google.com/streetview/spherical-metadata),
  écrites par la plupart des caméras 360° et des applications de panorama.
- Position : données GPS de l'EXIF.
Une valeur mal écrite ou impossible est ignorée, plutôt que devinée.
"""
import re

from PIL import Image

CHAMPS = {"cap": "PoseHeadingDegrees", "tangage": "PosePitchDegrees", "roulis": "PoseRollDegrees"}
BORNES = {"cap": 360, "tangage": 90, "roulis": 180}
IFD_GPS = 0x8825
Image.MAX_IMAGE_PIXELS = None  # seules les métadonnées sont lues ici : pas de limite de taille


def _nombre(texte):
    """Nombre écrit sous une forme quelconque : 172.5, 172,5, 1.725E+02 ou 345/2."""
    a, _, b = texte.replace(",", ".").partition("/")
    return float(a) / float(b or 1)


def _nombre_xmp(xmp, champ):
    """Valeur d'un champ GPano, écrit en attribut (champ="1.5") ou en élément (<GPano:champ>1.5</...>)."""
    r = re.search(rf'GPano:{champ}(?:\s*=\s*["\']([^"\']*)|(?:\s[^>]*)?>([^<]*))', xmp)
    return _nombre(r.group(1) or r.group(2) or "")


def _degres(dms, ref, positif, negatif):
    """Degrés, minutes, secondes et hémisphère -> degrés signés."""
    ref = ref.decode("ascii", "replace") if isinstance(ref, bytes) else str(ref)
    signe = {positif: 1, negatif: -1}[ref.strip("\0 ").upper()]  # sans hémisphère lisible, la position est inutilisable
    d, m, s = (float(x) for x in dms)
    if min(d, m, s) < 0:
        raise ValueError("le signe est donné par l'hémisphère")
    return signe * (d + m / 60 + s / 3600)


def lire(chemin):
    """Dictionnaire des seules informations trouvées : cap, tangage, roulis, lat, lon (degrés)."""
    infos = {}
    try:
        with Image.open(chemin) as img:
            xmp = img.info.get("xmp") or img.info.get("XML:com.adobe.xmp") or b""
            gps = img.getexif().get_ifd(IFD_GPS)
    except (OSError, ValueError, SyntaxError):
        return infos
    xmp = xmp.decode("utf-8", "replace") if isinstance(xmp, bytes) else str(xmp)
    for nom, champ in CHAMPS.items():
        try:
            v = _nombre_xmp(xmp, champ)
        except (AttributeError, ValueError, ZeroDivisionError):  # champ absent ou illisible
            continue
        if abs(v) <= BORNES[nom]:
            infos[nom] = v
    try:
        lat, lon = _degres(gps[2], gps[1], "N", "S"), _degres(gps[4], gps[3], "E", "W")
        if abs(lat) <= 90 and abs(lon) <= 180 and (lat, lon) != (0, 0):  # 0, 0 : GPS sans position
            infos["lat"], infos["lon"] = lat, lon
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        pass
    return infos
