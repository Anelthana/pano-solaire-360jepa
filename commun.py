"""Fonctions partagées : chemins, géométrie des panoramas, course du soleil, modèles."""
import hashlib
import json
import math
import os
import re
from pathlib import Path

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent
DONNEES = RACINE / "donnees"
PANOS = DONNEES / "panoramas"          # images 2048x1024 (droites)
MASQUES = DONNEES / "masques_ciel"     # vérité terrain : probabilité de ciel 0-255
TESTS = DONNEES / "tests"              # images de test droites + inclinées, avec leur masque
POIDS = RACINE / "poids"
RESULTATS = RACINE / "resultats"
SONDES = RACINE / "sondes"           # sondes entraînées (1 025 nombres), utilisables directement
for d in (PANOS, MASQUES, TESTS, POIDS, RESULTATS, SONDES):
    d.mkdir(parents=True, exist_ok=True)

LARGEUR, HAUTEUR = 2048, 1024
LATITUDE_PARIS = 48.85
JOURS = {"ete": 172, "equinoxe": 79, "hiver": 355}  # 21 juin, 20 mars, 21 décembre


def lire_image(chemin, mode=cv2.IMREAD_COLOR):
    """Comme cv2.imread, mais accepte les chemins accentués sous Windows. ValueError si le fichier est inutilisable."""
    try:
        octets = np.fromfile(chemin, np.uint8)
        img = cv2.imdecode(octets, mode) if octets.size else None
    except (OSError, cv2.error) as e:  # fichier absent, ou image trop grande pour OpenCV
        raise ValueError(f"Photo illisible : {e}") from None
    if img is None:
        raise ValueError(f"Ce fichier n'est pas une image lisible : {chemin}")
    return img


def _ecrire(chemin, octets):
    """Écrit sous un nom provisoire, puis renomme : un arrêt en cours d'écriture ne laisse pas de fichier coupé."""
    chemin = Path(chemin)
    provisoire = chemin.with_name(chemin.name + ".tmp")
    provisoire.write_bytes(octets)
    try:
        os.replace(provisoire, chemin)
    except PermissionError:  # Windows : on ne remplace pas un fichier ouvert ailleurs, mais on peut souvent y écrire
        chemin.write_bytes(octets)
        provisoire.unlink()


def ecrire_image(chemin, img, qualite=None):
    """Comme cv2.imwrite, mais accepte les chemins accentués sous Windows. qualite : de 0 à 100, pour un JPEG."""
    reglages = [] if qualite is None else [cv2.IMWRITE_JPEG_QUALITY, qualite]
    _ecrire(chemin, cv2.imencode(Path(chemin).suffix, img, reglages)[1].tobytes())


def lire_masque(chemin):
    """Masque de ciel enregistré en niveaux de gris, ramené entre 0 et 1."""
    return lire_image(chemin, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255


def lire_json(p, defaut=None):
    p = Path(p)
    if not p.exists():
        return defaut
    return json.loads(p.read_text(encoding="utf-8"))


def ecrire_json(p, obj):
    _ecrire(p, json.dumps(obj, indent=2, ensure_ascii=False).encode())


def empreinte(*tableaux):
    """Nom court tiré du contenu : un cache rangé sous ce nom n'est plus réutilisé dès qu'un des tableaux change."""
    h = hashlib.sha1()
    for t in tableaux:
        h.update(np.ascontiguousarray(t).tobytes())
    return h.hexdigest()[:10]


def empreinte_sonde(sonde):
    return empreinte(*(sonde[k] for k in sorted(sonde.files)))


# ---------------------------------------------------------------------------
# Géométrie équirectangulaire
# Convention : u (0..1) de gauche à droite, v (0..1) de haut en bas.
# lon = (u - 0.5) * 2pi (0 au centre de l'image, positif vers la droite)
# lat = (0.5 - v) * pi (positif vers le haut)
# direction (x droite, y haut, z avant) = (cos lat sin lon, sin lat, cos lat cos lon)
# ---------------------------------------------------------------------------

def uv_vers_dir(u, v):
    lon = (u - 0.5) * 2 * np.pi
    lat = (0.5 - v) * np.pi
    return np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], axis=-1)


def dir_vers_uv(d):
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    lon = np.arctan2(d[..., 0], d[..., 2])
    lat = np.arcsin(np.clip(d[..., 1], -1, 1))
    return lon / (2 * np.pi) + 0.5, 0.5 - lat / np.pi


def matrice_inclinaison(tangage_deg, roulis_deg, lacet_deg=0.0):
    """Rotation monde -> caméra inclinée (tangage autour de x, roulis autour de z, lacet autour de y)."""
    t, r, l = (math.radians(a) for a in (tangage_deg, roulis_deg, lacet_deg))
    rx = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    ry = np.array([[math.cos(l), 0, math.sin(l)], [0, 1, 0], [-math.sin(l), 0, math.cos(l)]])
    return rz @ rx @ ry


def tourner_pano(img, R, interpolation=cv2.INTER_LINEAR):
    """Image vue par une caméra tournée de R : I'(d') = I(R^T d')."""
    h, w = img.shape[:2]
    uu, vv = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
    d_cam = uv_vers_dir(uu, vv)
    d_monde = d_cam @ R  # (R^T d) écrit en ligne : d @ R
    u, v = dir_vers_uv(d_monde)
    map_x = (u * w - 0.5).astype(np.float32) % w
    map_y = np.clip(v * h - 0.5, 0, h - 1).astype(np.float32)
    return cv2.remap(img, map_x, map_y, interpolation, borderMode=cv2.BORDER_WRAP)


def echantillon(img, u, v):
    """Valeur bilinéaire d'une image (H, W) aux coordonnées u, v (0..1)."""
    h, w = img.shape[:2]
    x = np.asarray(u) * w - 0.5
    y = np.clip(np.asarray(v) * h - 0.5, 0, h - 1.001)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    x1 = (x0 + 1) % w
    x0 = x0 % w
    y1 = np.minimum(y0 + 1, h - 1)
    a = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    b = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return a * (1 - fy) + b * fy


# ---------------------------------------------------------------------------
# Soleil
# ---------------------------------------------------------------------------

def position_soleil(jour, heure_solaire, latitude=LATITUDE_PARIS):
    """Hauteur et azimut (degrés, azimut depuis le nord, sens horaire), heure solaire vraie."""
    phi = math.radians(latitude)
    dec = math.radians(23.44) * math.sin(math.radians(360 / 365 * (284 + jour)))
    H = math.radians(15 * (heure_solaire - 12))
    alt = math.asin(math.sin(phi) * math.sin(dec) + math.cos(phi) * math.cos(dec) * math.cos(H))
    az_sud = math.atan2(math.sin(H), math.cos(H) * math.sin(phi) - math.tan(dec) * math.cos(phi))
    return math.degrees(alt), (math.degrees(az_sud) + 180) % 360


def eclairement_direct(alt_deg):
    """Éclairement direct normal par ciel clair (W/m²), modèle de Meinel avec masse d'air de Kasten-Young."""
    if alt_deg <= 0:
        return 0.0
    z = 90 - alt_deg
    am = 1 / (math.cos(math.radians(z)) + 0.50572 * (96.07995 - z) ** -1.6364)
    return 1353 * 0.7 ** (am ** 0.678)


def course_soleil(azimut_centre, pas_h=1.0, hauteur_min=2.0):
    """Liste des positions du soleil au-dessus de l'horizon : jour, heure, hauteur, azimut, direction monde."""
    pts = []
    for nom, jour in JOURS.items():
        h = 0.0
        while h <= 24.0 + 1e-9:
            alt, az = position_soleil(jour, h)
            if alt >= hauteur_min:
                lon = math.radians(az - azimut_centre)
                la = math.radians(alt)
                d = np.array([math.cos(la) * math.sin(lon), math.sin(la), math.cos(la) * math.cos(lon)])
                pts.append({"date": nom, "heure": round(h, 3), "hauteur": alt, "azimut": az,
                            "dni": eclairement_direct(alt), "dir": d})
            h += pas_h
    return pts


def energie_directe(points, visibles, pas_h):
    """Énergie directe sur un plan horizontal (kWh/m²) par date, pour les points visibles."""
    out = {nom: 0.0 for nom in JOURS}
    for p, vis in zip(points, visibles):
        if vis:
            out[p["date"]] += p["dni"] * math.sin(math.radians(p["hauteur"])) * pas_h / 1000
    return out


def heures_soleil(points, visibles, pas_h):
    """Heures d'ensoleillement direct par date."""
    out = {nom: 0.0 for nom in JOURS}
    for p, vis in zip(points, visibles):
        if vis:
            out[p["date"]] += pas_h
    return out


VERSIONS = ("droite", "incline")


def charger_test(aid, version):
    """Image BGR et masque de ciel (0..1) d'un panorama de test, dans sa version droite ou inclinée."""
    if version == "droite":
        return lire_image(PANOS / f"{aid}.jpg"), lire_masque(MASQUES / f"{aid}.png")
    return lire_image(TESTS / f"{aid}__incline.jpg"), lire_masque(TESTS / f"{aid}__incline_masque.png")


def points_soleil(info, version, masque_gt, pas_h):
    """Positions du soleil dans l'image (u, v), avec la réponse de référence (ciel ou obstacle).

    `ambigu` marque les points posés sur un bord flou de la référence (probabilité 0,3 à 0,7) :
    ils sont exclus du score par point, mais comptés dans l'énergie.
    """
    pts = course_soleil(info["azimut_centre"], pas_h=pas_h)
    R = np.array(info["R"]) if version == "incline" else np.eye(3)
    d = np.array([p["dir"] for p in pts]) @ R.T  # monde -> caméra
    u, v = dir_vers_uv(d)
    p_gt = echantillon(masque_gt, u, v)
    out = []
    for i, p in enumerate(pts):
        out.append({"id": i + 1, "date": p["date"], "heure": p["heure"], "hauteur": p["hauteur"],
                    "dni": p["dni"], "u": float(u[i]), "v": float(v[i]), "p_ciel_ref": float(p_gt[i]),
                    "ciel_ref": bool(p_gt[i] > 0.5), "ambigu": bool(0.3 < p_gt[i] < 0.7)})
    return out


def agrandir_logits(logits, h, w):
    """Agrandit une carte (h/16, w/16) à la taille de l'image, en raccordant les bords gauche et droit."""
    hp, wp = logits.shape
    bord = np.concatenate([logits[:, -1:], logits, logits[:, :1]], axis=1).astype(np.float32)
    f = w // wp
    grand = cv2.resize(bord, ((wp + 2) * f, h), interpolation=cv2.INTER_LINEAR)[:, f:-f]
    return grand if grand.shape == (h, w) else cv2.resize(grand, (w, h), interpolation=cv2.INTER_LINEAR)


def affiner(prob, img_bgr, rayon=32, eps=1e-3):
    """Recale le contour du ciel sur l'image (filtre guidé par le canal bleu).

    Le réseau raisonne par blocs de 16 pixels ; ce filtre retrouve les toits, branches et poteaux.
    `rayon` est donné pour une image de 2048 pixels de large.
    """
    r = max(1, round(rayon * prob.shape[1] / 2048))
    guide = img_bgr[..., 0].astype(np.float32) / 255
    # Le panorama est cyclique : on prolonge l'image à gauche et à droite avant de filtrer
    prob, guide = (cv2.copyMakeBorder(x, 0, 0, 2 * r, 2 * r, cv2.BORDER_WRAP) for x in (prob, guide))

    def moyenne(x):
        return cv2.blur(x, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)

    mg, mp = moyenne(guide), moyenne(prob)
    a = (moyenne(guide * prob) - mg * mp) / (moyenne(guide * guide) - mg * mg + eps)
    q = moyenne(a) * guide + moyenne(mp - a * mg)
    return np.clip(q[:, 2 * r:-2 * r], 0, 1)


def predire_ciel(moteur, w, b, img_bgr, affinage=True):
    """Probabilité de ciel (0..1) de chaque pixel d'un panorama."""
    f = moteur(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    prob = 1 / (1 + np.exp(-agrandir_logits(f @ w + b, *img_bgr.shape[:2])))
    return affiner(prob, img_bgr) if affinage else prob


def poids_sphere(h, w):
    """Poids de surface (cos latitude) de chaque pixel équirectangulaire."""
    lat = (0.5 - (np.arange(h) + 0.5) / h) * np.pi
    return np.repeat(np.cos(lat)[:, None], w, axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# Modèles de vision
# ---------------------------------------------------------------------------

CHECKPOINTS = {
    "360jepa_p": "360-jepa-p-dinov3-l.pth",
    "360jepa_c": "360-jepa-c-dinov3-l.pth",
}
DINOV3_HF = "facebook/dinov3-vitl16-pretrain-lvd1689m"
# Blocs du ViT utilisés par défaut (réseau complet). 14 est un bon mode rapide sur photo droite,
# mais il perd en précision sur photo inclinée : voir « Mode rapide » dans README.md.
COUCHES = 24
MOYENNE = np.array([0.485, 0.456, 0.406], dtype=np.float32)
ECART = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def config_vitl(couches=24):
    from transformers import DINOv3ViTConfig
    return DINOv3ViTConfig(hidden_size=1024, num_hidden_layers=couches, num_attention_heads=16,
                           intermediate_size=4096, num_register_tokens=4, patch_size=16)


def telecharger_checkpoint(nom):
    local = POIDS / CHECKPOINTS[nom]
    if local.exists():  # pas d'appel réseau si les poids sont déjà là
        return str(local)
    from huggingface_hub import hf_hub_download
    return hf_hub_download("Sofilyzia/360-JEPA", CHECKPOINTS[nom], local_dir=str(POIDS))


def _adapter_cles(sd, cibles):
    """Fait correspondre les noms des poids publiés à ceux de la version installée de transformers."""
    sd2 = {}
    for k, v in sd.items():
        k2 = k[5:] if k.startswith("body.") else k
        if k2 not in cibles and ("model." + k2) in cibles:
            k2 = "model." + k2
        if k2 not in cibles and k2.startswith("model.") and k2[6:] in cibles:
            k2 = k2[6:]
        sd2[k2] = v
    return sd2


def charger_encodeur(nom, device, couches=24):
    """Renvoie un DINOv3ViTModel (ViT-L/16) : 360-JEPA (poids publiés) ou DINOv3 d'origine.

    couches : nombre de blocs gardés (24 = réseau complet). Les blocs supprimés ne sont ni chargés
    ni calculés. Les poids 360-JEPA sont lus par projection mémoire, sans copie ni initialisation.
    """
    import torch
    from transformers import DINOv3ViTModel
    if nom == "dinov3":
        m = DINOv3ViTModel.from_pretrained(DINOV3_HF)
        blocs = m.model.layer if hasattr(m, "model") else m.layer
        del blocs[couches:]
        return m.eval().to(device)

    cfg = config_vitl(couches)
    with torch.device("meta"):
        m = DINOv3ViTModel(cfg)
    sd = torch.load(telecharger_checkpoint(nom), map_location="cpu", mmap=True, weights_only=True)
    sd = _adapter_cles(sd.get("state_dict", sd), set(m.state_dict()))
    r = m.load_state_dict(sd, strict=False, assign=True)
    inattendus = [k for k in r.unexpected_keys if not _bloc_supprime(k, couches)]
    if r.missing_keys or inattendus:
        raise RuntimeError(f"Poids incompatibles : manquants={r.missing_keys[:5]} inattendus={inattendus[:5]}")
    # Les tampons non enregistrés dans les poids (fréquences de position) sont recalculés
    for nom_mod, mod in list(m.named_children()):
        if any(t.is_meta for t in mod.buffers()):
            setattr(m, nom_mod, type(mod)(cfg))
    return m.eval().to(device)


def _bloc_supprime(cle, couches):
    r = re.search(r"\blayer\.(\d+)\.", cle)
    return bool(r) and int(r.group(1)) >= couches


def preparer(img_rgb, hauteur):
    """Image RGB uint8 -> tenseur normalisé (1, 3, hauteur, 2*hauteur)."""
    import torch
    x = cv2.resize(img_rgb, (2 * hauteur, hauteur), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x = (x - MOYENNE) / ECART
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)


def features_patchs(modele, x, nb_registres=4):
    """Features des patchs (1, C, H/16, W/16)."""
    o = modele(pixel_values=x).last_hidden_state
    h, w = x.shape[2] // 16, x.shape[3] // 16
    p = o[:, 1 + nb_registres:, :]
    return p.transpose(1, 2).reshape(1, -1, h, w)


class CompteurEnergie:
    """Énergie GPU (Wh) via NVML, avec repli sur un échantillonnage de la puissance."""

    def __init__(self):
        self.ok = False
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.nom_gpu = pynvml.nvmlDeviceGetName(self.h)
            if isinstance(self.nom_gpu, bytes):
                self.nom_gpu = self.nom_gpu.decode()
            try:
                pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
                self.compteur = True
            except Exception:
                self.compteur = False
            self.ok = True
        except Exception:
            self.nom_gpu = None

    def lire_mj(self):
        return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)

    def puissance_w(self):
        return self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000


def nb_threads():
    """Un thread par cœur physique : le calcul matriciel ne gagne rien à l'hyperthreading."""
    import torch
    return torch.get_num_threads()


def nom_processeur():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        import platform
        return platform.processor()
