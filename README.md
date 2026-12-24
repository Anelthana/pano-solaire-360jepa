# Ombrage solaire à partir d'une photo 360°

**Une seule photo panoramique suffit-elle pour savoir quand un panneau solaire sera à l'ombre ?**

Ce projet détecte le ciel et les obstacles (bâtiments, arbres, relief) dans une photo 360°, y projette la
course du soleil et en déduit l'ensoleillement direct, puis la production photovoltaïque annuelle. Il
compare deux approches : un modèle de vision spécialisé qui tourne en local (**360-JEPA**) et un grand
modèle multimodal (**Claude**).

![Profil d'horizon extrait d'une photo 360° et production mensuelle estimée](resultats/horizon/cambridge__droite_production.png)

*En haut, l'horizon détecté sur la photo. En bas, la production mensuelle estimée avec la météo de Paris
(PVGIS, 1 kWc) : ici, les bâtiments proches font perdre 34 % de la production annuelle.*

## Résultats

| Méthode | Points soleil (droit) | Points soleil (incliné) | IoU du ciel (incliné) | Coût pour 1 000 photos |
|---|---|---|---|---|
| 360-JEPA-P | 97,4 % | **97,5 %** | **92,5 %** | environ 0,07 € |
| 360-JEPA-C | 97,4 % | 96,8 % | 91,9 % | **environ 0,05 €** |
| Claude | **98,1 %** | 96,2 % | non mesuré | environ 194 € |

**À précision comparable, le modèle spécialisé coûte plusieurs milliers de fois moins cher par photo.** Il
tourne sans carte graphique, en 10 à 15 s par photo sur un Ryzen 5 2600 déjà occupé par d'autres tâches.
Tableau complet : [`resultats/resume.md`](resultats/resume.md).


- **Points soleil** : part des positions du soleil correctement classées « visible » ou « caché ».
- **Incliné** : la même photo tournée de 30 à 60°, comme si l'appareil avait été tenu de travers.
- **Coût** : électricité pour 360-JEPA, estimée au maximum de puissance du processeur ; tarif API
  équivalent pour Claude.

![Précision en fonction du coût](resultats/precision_vs_cout.png)

## Fonctionnement

1. **Données** : 90 panoramas extérieurs libres de droits (Poly Haven), 60 pour l'entraînement, 30 pour le test.
2. **Référence** : masque de ciel obtenu avec SegFormer sur 20 vues non déformées par panorama.
3. **360-JEPA** : encodeur ViT-L gelé, plus une sonde linéaire de 1 025 paramètres (ciel ou obstacle).
4. **Claude** : reçoit la photo avec les positions du soleil numérotées et classe chacune.
5. **Rapport** : précision, erreur sur l'énergie reçue, temps et coût.
6. **Production** : le masque devient un profil d'horizon envoyé à PVGIS (Commission européenne), qui
   renvoie la production annuelle avec la météo réelle du lieu.

Les positions du soleil sont évaluées chaque heure le 21 juin, le 20 mars et le 21 décembre.

## Installation et lancement (Windows)

Le plus simple : `lancer_auto.bat` crée l'environnement, choisit la version de PyTorch adaptée à la machine
et enchaîne les étapes 1 à 5. Sans carte graphique compatible, il utilise le processeur et un jeu réduit :
c'est la configuration des résultats ci-dessus.

Installation manuelle, avec une carte NVIDIA :

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
.\lancer.ps1
```

| Étape | Script | Rôle |
|---|---|---|
| 1 | `etape1_donnees.py` | télécharge les panoramas |
| 2 | `etape2_verite_terrain.py` | calcule les masques de référence et les versions inclinées |
| 3 | `etape3_vision.py` | évalue 360-JEPA (et DINOv3 si l'accès est accordé) |
| 4 | `etape4_claude.py` | évalue Claude via Claude Code |
| 5 | `etape5_rapport.py` | produit le tableau et le graphique dans `resultats/` |
| 6 | `etape6_horizon_pvgis.py` | estime la production annuelle (facultatif) |

Exemple pour l'étape 6 :

```powershell
python etape6_horizon_pvgis.py --masque resultats/predictions/360jepa_c/cambridge__droite.png --azimut-centre 180 --lat 48.85 --lon 2.35
```

À savoir :

- Prévoir environ 4 Go de disque pour les poids et les images.
- L'étape 4 demande la commande `claude`, connectée à un compte. Elle s'arrête si `ANTHROPIC_API_KEY` est
  définie, pour éviter une facturation involontaire, et reprend là où elle s'était arrêtée.
- DINOv3 est en accès restreint : demander l'accès sur
  [Hugging Face](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m), puis `hf auth login`.
  Sans accès, il est simplement ignoré.

## Vitesse

- **Étape 2** : les tables de reprojection sont calculées une seule fois. La reprojection passe de 14,0 s à
  1,2 s par image, pour un masque identique.
- **Mode rapide** (`etape3_vision.py --couches 14`) : seuls 14 blocs du réseau sur 24 sont calculés. C'est
  environ 2 fois plus rapide sur processeur, mais le contour du ciel est moins précis sur photo inclinée
  (360-JEPA-C : IoU de 89,8 % au lieu de 91,9 %). Le réseau complet reste donc le réglage par défaut.

  Validation croisée sur les 60 panoramas d'entraînement, droits (360-JEPA-C, entrée 768x384) :

  | Blocs | 4 | 8 | 12 | 14 | 16 | 18 | 21 | **24** |
  |---|---|---|---|---|---|---|---|---|
  | IoU du ciel (%) | 88,8 | 91,1 | 92,7 | 93,7 | 93,7 | 93,9 | 94,3 | **94,6** |

- **Sonde** : entraînée par L-BFGS vers un optimum unique, donc reproductible.

## Limites

- La référence vient d'un autre modèle, pas d'une annotation humaine. Des aperçus sont dans
  `resultats/apercus_verite_terrain/`.
- Le test ne compte que 30 panoramas : des écarts de l'ordre d'un point ne permettent pas de départager
  les méthodes.
- L'orientation réelle des photos est inconnue : elle est tirée au hasard, à l'identique pour toutes les méthodes.
- La sonde est entraînée sur des photos droites uniquement.
- Le coût de Claude inclut l'outil de lecture d'image, comme dans une utilisation réelle de Claude Code.

## Sources et licences

- Panoramas : [Poly Haven](https://polyhaven.com), CC0.
- [360-JEPA](https://huggingface.co/Sofilyzia/360-JEPA) et DINOv3 : licence DINOv3 de Meta.
- SegFormer : licence NVIDIA, réservée à un usage non commercial.
- [PVGIS](https://re.jrc.ec.europa.eu/pvg_tools/fr/) : Commission européenne, Centre commun de recherche.
