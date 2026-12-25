"""Retrouve la verticale dans une photo 360° penchée, pour la redresser avant l'analyse.

Une sonde linéaire de 1 025 nombres lit, dans les features de 360-JEPA déjà utilisées pour le ciel, la hauteur
de chaque bloc de l'image au-dessus ou au-dessous de l'horizon réel. Chaque bloc donne alors une équation :
« direction du bloc . verticale = hauteur lue ». Les moindres carrés sur les 2 048 blocs donnent la verticale.
"""
import cv2
import numpy as np

from commun import SONDES, tourner_pano, uv_vers_dir

INCLINAISON_MAX = 80  # au-delà, le centre de la photo vise le ciel ou le sol : sa direction n'a plus de sens


def charger_sonde(modele, sonde_ciel):
    """Sonde de niveau d'un modèle. Elle lit les mêmes features que la sonde de ciel, donc avec les mêmes réglages."""
    chemin = SONDES / f"niveau_{modele}.npz"
    if not chemin.exists():
        raise ValueError(f"sonde de niveau absente : lance python entrainer_niveau.py --modele {modele}")
    with np.load(chemin) as f:
        sonde = {k: f[k] for k in f.files}
    if any(int(sonde[k]) != int(sonde_ciel[k]) for k in ("hauteur", "couches")):
        raise ValueError("la sonde de ciel a été réentraînée avec d'autres réglages : lance "
                         f"python entrainer_niveau.py --modele {modele}")
    return sonde


def directions_blocs(h, w):
    """Direction (repère appareil) et surface relative de chaque bloc de l'image."""
    u, v = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
    return uv_vers_dir(u, v).reshape(-1, 3), np.cos((0.5 - v.ravel()) * np.pi)


def verticale(f, w, b):
    """Verticale (vers le haut, repère appareil) lue dans les features (H, L, C) d'une photo."""
    d, p = directions_blocs(*f.shape[:2])
    hauteur = np.clip(f.reshape(len(d), -1) @ w + b, -1, 1)
    haut = np.linalg.solve((d * p[:, None]).T @ d, (d * p[:, None]).T @ hauteur)
    norme = np.linalg.norm(haut)  # vaut 0,85 ou plus sur les photos d'entraînement, 0 sur une image unie
    if not norme > 0.5:
        raise ValueError("rien dans l'image n'indique où est l'horizon")
    return haut / norme


def rotation(haut):
    """Rotation monde -> appareil d'une photo dont on connaît la verticale.

    L'avant du monde est la direction visée au centre de la photo, ramenée à l'horizontale : l'azimut du centre
    garde donc le même sens avant et après le redressement."""
    haut = np.asarray(haut, float) / np.linalg.norm(haut)
    avant = np.array([0.0, 0.0, 1.0]) - haut[2] * haut
    if np.linalg.norm(avant) < np.cos(np.radians(INCLINAISON_MAX)):
        raise ValueError("le centre de la photo vise presque la verticale")
    avant /= np.linalg.norm(avant)
    return np.stack([np.cross(haut, avant), haut, avant], axis=1)


def rotation_pose(tangage, roulis):
    """Rotation monde -> appareil à partir des angles GPano (PosePitchDegrees, PoseRollDegrees).

    Tangage : hauteur du centre de l'image au-dessus de l'horizon. Roulis : quand il augmente, l'horizon tourne
    dans le sens inverse des aiguilles d'une montre dans l'image."""
    t, r = np.radians(tangage), np.radians(roulis)
    return rotation([-np.cos(t) * np.sin(r), np.cos(t) * np.cos(r), np.sin(t)])


def attenuer(R, part):
    """Rotation qui penche dans la même direction que R, mais d'une partie seulement de son angle."""
    haut = R[:, 1]
    cote = np.hypot(haut[0], haut[2])
    if cote < 1e-9:
        return R
    angle = part * np.arctan2(cote, haut[1])
    return rotation([np.sin(angle) * haut[0] / cote, np.cos(angle), np.sin(angle) * haut[2] / cote])


def inclinaison(R):
    """Angle (degrés) entre la verticale de l'appareil et la vraie verticale."""
    return float(np.degrees(np.arccos(np.clip(R[1, 1], -1, 1))))


def angle_entre(R1, R2):
    """Angle (degrés) entre les verticales de deux rotations monde -> appareil."""
    return float(np.degrees(np.arccos(np.clip(R1[:, 1] @ R2[:, 1], -1, 1))))


def redresser(img, R):
    return img if np.allclose(R, np.eye(3)) else tourner_pano(img, R.T)


def estimer_rotation(moteur, sonde, img_bgr, passes=2):
    """Rotation monde -> appareil lue dans l'image. Chaque passe corrige ce que la précédente a laissé."""
    R = np.eye(3)
    for _ in range(passes):
        f = moteur(cv2.cvtColor(redresser(img_bgr, R), cv2.COLOR_BGR2RGB))
        R = rotation(R @ verticale(f, sonde["w"], sonde["b"]))
    return R
