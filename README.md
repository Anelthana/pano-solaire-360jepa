# Ombrage solaire à partir d'une photo 360°

[![tests](https://github.com/Anelthana/pano-solaire-360jepa/actions/workflows/tests.yml/badge.svg)](https://github.com/Anelthana/pano-solaire-360jepa/actions/workflows/tests.yml)

**Une seule photo panoramique suffit-elle pour savoir quand un panneau solaire sera à l'ombre ?**

Ce projet détecte le ciel et les obstacles (bâtiments, arbres, relief) dans une photo 360°, y projette la
course du soleil et en déduit l'ensoleillement direct, puis la production photovoltaïque annuelle. Il
compare deux approches : un modèle de vision spécialisé qui tourne en local (**360-JEPA**) et un grand
modèle multimodal (**Claude**).

![Course du soleil et énergie reçue mois par mois, à partir d'une photo 360°](docs/exemple_ombrage.png)

*Analyse obtenue avec une seule commande, en une dizaine de secondes :*

```powershell
python ombrage.py photo.jpg --azimut-centre 180 --lat 48.85 --lon 2.35
```

## Résultats

| Méthode | Points soleil (droit) | Points soleil (incliné) | IoU du ciel (incliné) | Temps par photo | Coût pour 1 000 photos |
|---|---|---|---|---|---|
| 360-JEPA-P | **98,2 %** | **98,0 %** | **93,8 %** | **1,3 s** | **environ 0,01 €** |
| 360-JEPA-C | 98,1 % | 97,8 % | 93,1 % | **1,3 s** | **environ 0,01 €** |
| Claude | 98,1 % | 96,2 % | non mesuré | 16,6 s | environ 194 € |

**Le modèle spécialisé fait jeu égal avec Claude sur photo droite, le dépasse sur photo inclinée (14 photos
mieux analysées contre 3 moins bien) et coûte plus de 10 000 fois moins cher.** Il tourne en local sur une
carte graphique grand public de 2019 (Radeon RX 5500 XT).
Tableau complet : [`resultats/resume.md`](resultats/resume.md).


- **Points soleil** : part des positions du soleil correctement classées « visible » ou « caché ».
- **Incliné** : la même photo tournée de 30 à 60°, comme si l'appareil avait été tenu de travers.
- **Coût** : électricité pour 360-JEPA, estimée au maximum de puissance de la carte graphique ; tarif API
  équivalent pour Claude.

![Précision en fonction du coût](resultats/precision_vs_cout.png)

## Fonctionnement

1. **Données** : 90 panoramas extérieurs libres de droits (Poly Haven), 60 pour l'entraînement, 30 pour le test.
2. **Référence** : masque de ciel obtenu avec SegFormer sur 20 vues non déformées par panorama.
3. **360-JEPA** : encodeur ViT-L gelé, plus une sonde linéaire de 1 025 paramètres (ciel ou obstacle)
   entraînée sur des photos droites et inclinées. Un filtre guidé recale ensuite le contour sur l'image.
4. **Claude** : reçoit la photo avec les positions du soleil numérotées et classe chacune.
5. **Rapport** : précision, erreur sur l'énergie reçue, temps et coût.
6. **Production** : le masque devient un profil d'horizon envoyé à PVGIS (Commission européenne), qui
   renvoie la production annuelle avec la météo réelle du lieu. Si PVGIS est en panne, `ombrage.py` fait le
   calcul lui-même avec la météo d'Open-Meteo.

Les positions du soleil sont évaluées chaque heure le 21 juin, le 20 mars et le 21 décembre.

## Analyser sa propre photo

`ombrage.py` attend un panorama équirectangulaire (deux fois plus large que haut), pris droit à l'endroit du
futur panneau. La seule information indispensable est la direction visée au centre de la photo
(`--azimut-centre`, 180 = sud). Les sondes entraînées sont fournies dans `sondes/` ; les poids de 360-JEPA
(1,2 Go) sont téléchargés au premier lancement.

Le script produit une figure, le masque de ciel, le profil d'horizon et un bilan JSON dans
`resultats/ombrage/`. La perte affichée porte sur le rayonnement **direct par ciel clair**. La production annuelle
est calculée à part, avec la météo réelle ; la perte y est en général plus faible, car les nuages et la lumière
diffuse comptent aussi. Exemple avec la même cour, calculé avec une version antérieure du masque :

![Profil d'horizon envoyé à PVGIS et production mensuelle](resultats/horizon/cambridge__droite_production.png)

### Production sans PVGIS

Quand PVGIS ne répond pas, `production.py` prend le relais : dix ans de météo horaire (2014-2023) fournis par
Open-Meteo, avec les mesures satellite SARAH-3 là où elles existent, sinon la réanalyse ERA5. Comparaison avec
des résultats PVGIS obtenus avant la panne, pour 1 kWc plein sud incliné à 30° à Paris et le même horizon :

| Production annuelle (kWh) | PVGIS | Calcul de secours |
|---|---|---|
| Sans obstacle | 1 140 | 1 139 |
| Cour de Cambridge | 755 | 580 à 722 |
| Douves de Dresde | 874 | 741 à 851 |

La fourchette vient de la lumière diffuse : intacte dans l'hypothèse haute, réduite à la part de ciel visible dans
l'hypothèse basse. PVGIS se situe 3 à 5 % au-dessus de l'hypothèse haute. La fourchette ne comprend pas l'erreur
sur le masque de ciel, et la comparaison ne porte que sur un seul climat.

`--production` choisit la source : `auto` (par défaut), `pvgis`, `open-meteo` ou `aucune` (pas d'accès réseau). Les
coordonnées sont envoyées au service choisi, arrondies à environ 1 km pour Open-Meteo.

### Marge d'erreur

La perte annuelle est donnée avec un intervalle à 90 %, qui réunit trois sources d'erreur :

- **le modèle** : écart avec la référence, calibré sur 60 panoramas analysés par une sonde qui ne les a jamais
  vus. Plus le masque hésite sur la course du soleil, plus la marge est large ;
- **la boussole** : `--erreur-azimut`, 5° par défaut ;
- **le niveau de l'appareil** : `--erreur-niveau`, 2° par défaut.

Contrôle sur les 30 panoramas de test, pour l'erreur du modèle seule : la référence tombe dans l'intervalle dans
90 % des cas, et l'écart moyen sur la perte annuelle est de 1,9 point (360-JEPA-P, panneau plein sud incliné à
30°, latitude de Paris). Avec 360-JEPA-C, l'intervalle est un peu trop étroit : 85 % des cas. Cette marge vaut par rapport à la référence, pas à une mesure sur le terrain. Après un
nouvel entraînement de la sonde (étape 3), relancer `python calibrer_marge.py`.

## Installation et lancement (Windows)

Le plus simple : `lancer_auto.bat` crée l'environnement, choisit la version de PyTorch adaptée à la machine
et enchaîne les étapes 1 à 5. Sans carte NVIDIA, il utilise un jeu réduit (60 panoramas d'entraînement, 30 de
test) : c'est la configuration des résultats ci-dessus.

Installation manuelle, avec une carte NVIDIA :

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
.\lancer.ps1
```

Avec une carte AMD ou Intel, installer PyTorch pour processeur (`pip install torch`), puis
`pip install -r requirements-directml.txt` : le modèle est converti au premier lancement et tourne sur
la carte graphique via DirectML. Le choix du matériel est automatique (`--appareil` pour le forcer).

| Étape | Script | Rôle |
|---|---|---|
| 1 | `etape1_donnees.py` | télécharge les panoramas |
| 2 | `etape2_verite_terrain.py` | calcule les masques de référence et les versions inclinées |
| 3 | `etape3_vision.py` | évalue 360-JEPA (et DINOv3 si l'accès est accordé) |
| 4 | `etape4_claude.py` | évalue Claude via Claude Code |
| 5 | `etape5_rapport.py` | produit le tableau et le graphique dans `resultats/` |
| - | `ombrage.py` | analyse une photo de bout en bout |
| - | `calibrer_marge.py` | calibre la marge d'erreur de `ombrage.py` |
| - | `production.py` | calcule la production annuelle quand PVGIS est en panne |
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

## Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

Les tests couvrent la géométrie, la course du soleil, la conversion du modèle, les pannes de PVGIS, le calcul de
production de secours et la commande complète. Ils n'ont besoin ni des poids, ni du réseau, ni d'une carte graphique, et tournent à chaque envoi sur
GitHub. Les versions des dépendances sont figées.

## Ce qui a fait progresser le projet

Chaque choix a été fait par validation croisée sur les panoramas d'entraînement, puis vérifié une seule fois sur
le test (360-JEPA-P).

| Étape | IoU du ciel, droit | IoU du ciel, incliné |
|---|---|---|
| Départ : entrée 768x384, sonde apprise sur photos droites | 92,7 % | 92,6 % |
| + sonde apprise aussi sur photos inclinées | 92,9 % | 92,8 % |
| + entrée 1024x512 | 93,5 % | 93,6 % |
| + contour recalé sur l'image (filtre guidé) | **94,2 %** | **94,3 %** |

- **Carte graphique AMD** : environ 1,3 s par photo au lieu de 9 à 14 s sur processeur (Ryzen 5 2600), malgré une
  entrée plus grande, pour un masque identique à 6 pixels près sur 2 millions.
- **Pas de float16** : les activations dépassent la limite de ce format et le résultat devient invalide.
- **Étape 2** : reprojection en 1,2 s par image au lieu de 14,0 s, pour un masque identique.
- **Mode rapide** : `etape3_vision.py --couches 14` ne calcule que 14 blocs sur 24, environ 2 fois plus vite mais
  avec 2 points d'IoU en moins sur photo inclinée (mesuré avec les réglages de départ).

## Limites

- La référence vient d'un autre modèle, pas d'une annotation humaine. Des aperçus sont dans
  `resultats/apercus_verite_terrain/`.
- Le test ne compte que 30 panoramas : des écarts de l'ordre d'un point ne permettent pas de départager
  les méthodes.
- L'orientation réelle des photos est inconnue : elle est tirée au hasard, à l'identique pour toutes les méthodes.
- Les surfaces translucides (filets, serres) sont ambiguës, y compris pour la référence. Une seule photo de serre
  fait passer l'erreur sur l'énergie de 360-JEPA-P de 4,7 % à 6,2 % sur photo inclinée.
- `ombrage.py` suppose une photo droite : il ne corrige pas l'inclinaison de l'appareil.
- Le coût de Claude inclut l'outil de lecture d'image, comme dans une utilisation réelle de Claude Code.

## Sources et licences

- Panoramas : [Poly Haven](https://polyhaven.com), CC0.
- [360-JEPA](https://huggingface.co/Sofilyzia/360-JEPA) et DINOv3 : licence DINOv3 de Meta.
- SegFormer : licence NVIDIA, réservée à un usage non commercial.
- [PVGIS](https://re.jrc.ec.europa.eu/pvg_tools/fr/) : Commission européenne, Centre commun de recherche.
- Météo : [Open-Meteo](https://open-meteo.com), données CC BY 4.0, accès gratuit réservé à un usage non commercial.
  Sources : SARAH-3 (EUMETSAT CM SAF) et ERA5 (Copernicus).
