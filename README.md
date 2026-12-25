# Ombrage solaire à partir d'une photo 360°

[![tests](https://github.com/Anelthana/pano-solaire-360jepa/actions/workflows/tests.yml/badge.svg)](https://github.com/Anelthana/pano-solaire-360jepa/actions/workflows/tests.yml)

**Une seule photo panoramique suffit-elle pour savoir quand un panneau solaire sera à l'ombre ?**

Ce projet détecte le ciel et les obstacles (bâtiments, arbres, relief) dans une photo 360°, y projette la
course du soleil et en déduit l'ensoleillement direct, puis la production photovoltaïque annuelle. Il
compare deux approches : un modèle de vision spécialisé qui tourne en local (**360-JEPA**) et un grand
modèle multimodal (**Claude**).

![Course du soleil et énergie reçue mois par mois, à partir d'une photo 360°](docs/exemple_ombrage.png)

*Analyse obtenue avec une seule commande :*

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

Contrôle élargi à 120 panoramas jamais vus (90 de plus, sans Claude) : 360-JEPA-P classe correctement 98,6 % des
points soleil sur photo droite et 98,4 % sur photo inclinée (intervalles à 95 % : 98,0 à 99,0 % et 97,6 à 99,0 %).
360-JEPA-C fait jeu égal (98,4 % dans les deux cas). Détail :
[`resultats/test_etendu.json`](resultats/test_etendu.json).

- **Points soleil** : part des positions du soleil correctement classées « visible » ou « caché », sans compter les 5 %
  qui tombent sur un contour flou de la référence. Les compter retire 1 à 2 points à chaque méthode, sans changer le
  classement.
- **Incliné** : la même photo tournée de 30 à 60°, comme si l'appareil avait été tenu de travers.
- **Coût** : électricité pour 360-JEPA, estimée au maximum de puissance de la carte graphique ; tarif API
  équivalent pour Claude.

![Précision en fonction du coût](resultats/precision_vs_cout.png)

## Fonctionnement

1. **Données** : 90 panoramas extérieurs libres de droits (Poly Haven), 60 pour l'entraînement, 30 pour le test.
   90 autres servent au contrôle élargi.
2. **Référence** : masque de ciel obtenu avec SegFormer-B2 sur 20 vues non déformées par panorama.
3. **360-JEPA** : encodeur ViT-L gelé, plus une sonde linéaire de 1 025 paramètres (ciel ou obstacle)
   entraînée sur des photos droites et inclinées. Un filtre guidé recale ensuite le contour sur l'image.
4. **Claude** : reçoit la photo avec les positions du soleil numérotées et classe chacune.
5. **Rapport** : précision, erreur sur l'énergie reçue, temps et coût.
6. **Production** : `ombrage.py` calcule une fourchette avec la météo réelle du lieu (Open-Meteo) et interroge
   PVGIS (Commission européenne), qui sert de point de comparaison.

Les positions du soleil sont évaluées chaque heure le 21 juin, le 20 mars et le 21 décembre.

## Analyser sa propre photo

`ombrage.py` attend un panorama équirectangulaire (deux fois plus large que haut), pris à l'endroit du futur
panneau. Les sondes entraînées sont fournies dans `sondes/` ; les poids de 360-JEPA (1,2 Go) sont téléchargés au
premier lancement.

- **Direction** : `--azimut-centre` (direction visée au centre de la photo, 180 = sud), sinon celle enregistrée par
  l'appareil.
- **Position** : `--lat` et `--lon`, sinon le GPS de la photo, sinon Paris.
- **Panneau** : `--inclinaison` (30° par défaut), `--orientation` (0 = sud, 90 = ouest, -90 = est ; par défaut, vers
  l'équateur) et `--kwc` (puissance, 1 par défaut).
- **Photo penchée** : redressée automatiquement (voir plus bas).

Le script produit une figure, le masque de ciel, le profil d'horizon et un bilan JSON dans
`resultats/ombrage/`. La perte affichée porte sur le rayonnement **direct par ciel clair**. La production annuelle
est calculée à part, avec la météo réelle ; la perte y est en général plus faible, car les nuages et la lumière
diffuse comptent aussi. Exemple avec la même cour, calculé avec une version antérieure du masque :

![Profil d'horizon envoyé à PVGIS et production mensuelle](resultats/horizon/cambridge__droite_production.png)

### Photo penchée

Une photo prise de travers décale la course du soleil et fausse le résultat. `niveau.py` retrouve la verticale dans
l'image : une seconde sonde de 1 025 nombres lit, dans les mêmes features de 360-JEPA, la hauteur de chaque zone par
rapport à l'horizon. La photo est alors redressée. Une petite inclinaison lue peut venir d'une erreur de lecture : elle
n'est corrigée qu'en partie, la moitié pour 3°, presque tout au-delà de 10°. L'inclinaison enregistrée par l'appareil,
plus précise, sert si l'image la confirme.

Écart moyen avec la référence sur les 120 panoramas de test, en points de perte annuelle, sans l'aide de l'appareil et
avec une direction supposée exacte :

| Photo | Sans redressement | Avec redressement | Référence dans l'intervalle à 90 % |
|---|---|---|---|
| Très penchée (30 à 60°) | 16,7 | **2,6** | 92 % |
| Un peu penchée (5 à 20°) | 5,9 | **2,9** | 95 % |
| À peine penchée (1 à 5°) | 2,8 | **2,6** | 96 % |
| Droite | **2,2** | 2,4 | 95 % |

Quand des obstacles cachent au moins 5 % de l'énergie, l'écart avec redressement va de 3,2 à 3,7 points et l'intervalle
contient la référence dans 89 à 94 % des cas. L'erreur sur la verticale est de 1,7° en médiane et dépasse 4,6° une fois sur
dix. Une photo droite perd donc un peu en précision : `--niveau aucun` désactive le redressement si l'appareil était sur un
pied bien réglé. Ces chiffres sont ceux de 360-JEPA-P ([détail](resultats/niveau_360jepa_p.json)). 360-JEPA-C lit la
verticale aussi bien, mais son masque est un peu moins précis : 2,9 à 3,2 points d'écart avec redressement
([détail](resultats/niveau_360jepa_c.json)).

### Production annuelle

`production.py` calcule la production avec dix ans de météo horaire (2014-2023) fournis par Open-Meteo : mesures
satellite SARAH-3 là où elles existent, sinon réanalyse ERA5. Comparaison avec des résultats PVGIS, pour 1 kWc plein
sud incliné à 30° à Paris et le même horizon :

| Production annuelle (kWh) | PVGIS | Hypothèses basse et haute |
|---|---|---|
| Sans obstacle | 1 140 | 1 139 |
| Cour de Cambridge | 755 | 580 à 722 |
| Douves de Dresde | 874 | 741 à 851 |

Les deux hypothèses portent sur la lumière diffuse : réduite à la part de ciel visible, ou intacte. PVGIS se situe 3 à
5 % au-dessus de l'hypothèse haute, donc en dehors de cette fourchette sur les deux photos. La comparaison ne porte que
sur un seul climat.

La fourchette affichée par `ombrage.py` est un intervalle à 90 % qui réunit cette incertitude et les erreurs sur le
masque, la boussole et le niveau. Elle ne couvre ni l'erreur de la météo et des formules, ni les pertes réelles de
l'installation, ni les écarts d'une année à l'autre.

`--production` choisit la source : `auto` (Open-Meteo et PVGIS, par défaut), `open-meteo`, `pvgis` ou `aucune` (pas
d'accès réseau). Les coordonnées sont envoyées aux services interrogés, arrondies à environ 1 km pour Open-Meteo.

### Marge d'erreur

La perte annuelle est donnée avec un intervalle à 90 %, qui réunit trois sources d'erreur :

- **le modèle** : écart avec la référence, calibré sur 60 panoramas analysés par une sonde qui ne les a jamais
  vus. Seuls comptent les cas où des obstacles cachent au moins 5 % de l'énergie : les photos dégagées, faciles,
  rendraient la marge trop optimiste. Plus le masque hésite sur la course du soleil, plus la marge est large ;
- **la direction** : `--erreur-azimut`, 5° par défaut, 10° si elle vient de la boussole de l'appareil ;
- **le niveau** : `--erreur-niveau`, 4° par défaut, 2° avec `--niveau aucun`, ou de 2 à 10° si l'appareil a noté son
  inclinaison, selon son accord avec l'image.

Contrôle sur les 120 panoramas de test, pour l'erreur du modèle seule (panneau plein sud incliné à 30°, latitude de
Paris) : la référence tombe dans l'intervalle dans 94 % des cas où des obstacles cachent au moins 5 % de l'énergie, avec
les deux modèles. L'écart moyen sur la perte annuelle, toutes photos confondues, est de 2,1 points avec 360-JEPA-P et
2,3 avec 360-JEPA-C. Cette marge vaut par rapport à la référence, pas à une mesure sur le terrain. Après un nouvel
entraînement de la sonde (étape 3), relancer `calibrer_marge.py` et `entrainer_niveau.py`.

## Installation et lancement (Windows)

Pour analyser une photo, avec une carte graphique AMD ou Intel, ou sans carte :

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch==2.16.0
.venv\Scripts\python -m pip install -r requirements.txt -r requirements-directml.txt
.venv\Scripts\python ombrage.py photo.jpg --azimut-centre 180 --lat 48.85 --lon 2.35
```

Avec une carte NVIDIA, remplacer les deux installations par :

```powershell
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
```

Les autres commandes `python` de cette page se lancent de la même façon, avec `.venv\Scripts\python`. Le choix du
matériel est automatique (`--appareil` pour le forcer). Sur une carte AMD ou Intel, le modèle est converti au premier
lancement, puis tourne via DirectML.

Pour refaire tout le banc d'essai, `lancer_auto.bat` crée l'environnement, choisit la version de PyTorch adaptée à la
machine et enchaîne les étapes 1 à 5 ; l'avancement s'écrit dans `resultats/journal.txt`. Si PyTorch ne peut pas utiliser
la carte graphique, comme avec la plupart des cartes AMD et Intel, il prend le jeu réduit des résultats ci-dessus
(60 panoramas d'entraînement, 30 de test). Sans aucune carte graphique, l'entrée passe aussi à 768x384, moins précise. Si
l'environnement existe déjà : `powershell -ExecutionPolicy Bypass -File lancer.ps1 -Train 60 -Test 30`.

| Étape | Script | Rôle |
|---|---|---|
| 1 | `etape1_donnees.py` | télécharge les panoramas |
| 2 | `etape2_verite_terrain.py` | calcule les masques de référence et les versions inclinées |
| 3 | `etape3_vision.py` | évalue 360-JEPA (et DINOv3 si l'accès est accordé) |
| 4 | `etape4_claude.py` | évalue Claude via Claude Code |
| 5 | `etape5_rapport.py` | produit le tableau et le graphique dans `resultats/` |
| - | `ombrage.py` | analyse une photo de bout en bout |
| - | `production.py` | calcule la production annuelle avec la météo d'Open-Meteo |
| - | `niveau.py`, `metadonnees.py` | redressent la photo, lisent sa direction et son GPS |
| - | `entrainer_niveau.py`, `evaluer_niveau.py` | entraînent et évaluent le redressement |
| - | `calibrer_marge.py` | calibre la marge d'erreur de `ombrage.py` |
| 6 | `etape6_horizon_pvgis.py` | estime la production annuelle (facultatif) |

Exemple pour l'étape 6 :

```powershell
python etape6_horizon_pvgis.py --masque resultats/predictions/360jepa_c/cambridge__droite.png --azimut-centre 180 --lat 48.85 --lon 2.35
```

À savoir :

- Place sur le disque, sans compter l'environnement Python : environ 3 Go pour tout le banc d'essai, 5,5 Go avec une
  carte AMD ou Intel, car les modèles convertis s'ajoutent aux poids.
- Contrôle élargi : `etape1_donnees.py --test-etendu 90`, puis l'étape 2 et `etape3_vision.py --etendu`.
- L'étape 4 demande la commande `claude`, connectée à un compte. Elle s'arrête si `ANTHROPIC_API_KEY` est
  définie, pour éviter une facturation involontaire, et reprend là où elle s'était arrêtée.
- DINOv3 est en accès restreint : demander l'accès sur
  [Hugging Face](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m), puis `hf auth login`.
  Sans accès, il est simplement ignoré.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

Les tests couvrent la géométrie, la course du soleil, la conversion du modèle, le redressement, les métadonnées, la
production, les pannes de service et la commande complète. Ils n'ont besoin ni des poids, ni du réseau, ni d'une carte
graphique. Ils tournent sur GitHub à chaque envoi sur `main` et à chaque pull request. Les versions des dépendances sont
figées, sauf celle de PyTorch pour carte NVIDIA, qui n'a pas pu être essayée.

## Ce qui a fait progresser le projet

Chaque choix a été fait par validation croisée sur les 60 panoramas d'entraînement : ce sont les chiffres du tableau
(360-JEPA-P). Le résultat final a ensuite été vérifié une seule fois sur le test : 93,8 % dans les deux cas.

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
- La comparaison avec Claude ne porte que sur 30 panoramas : des écarts de l'ordre d'un point ne permettent pas de
  départager les méthodes.
- L'orientation réelle des photos est inconnue : elle est tirée au hasard, à l'identique pour toutes les méthodes.
- Les surfaces translucides (filets, serres) sont ambiguës, y compris pour la référence. Une seule photo de serre
  fait passer l'erreur sur l'énergie de 360-JEPA-P de 3,4 % à 6,2 % sur les 30 photos inclinées.
- Sans repère dans l'image (grotte, sous-bois fermé), la verticale lue peut être fausse de plus de 10° : c'est le cas
  d'une ou deux photos de test sur 120, selon le modèle. Le redressement a été mesuré jusqu'à 60° ; au-delà, un
  avertissement s'affiche, et l'analyse est refusée si le centre de la photo vise presque le ciel ou le sol.
- Quelques panoramas de test (16 sur 120, d'après leur nom) ont été pris près d'un panorama d'entraînement. Sans eux,
  la précision est la même : 98,5 % sur photo droite et 98,3 % sur photo inclinée.
- La lecture des métadonnées suit la norme GPano, mais n'a été essayée que sur des fichiers fabriqués pour les tests.
- Le coût de Claude inclut l'outil de lecture d'image, comme dans une utilisation réelle de Claude Code.

## Sources et licences

Le code de ce dépôt est sous [licence MIT](LICENSE). Les modèles, les photos et les données gardent leur propre licence :

- Panoramas : [Poly Haven](https://polyhaven.com), CC0.
- [360-JEPA](https://huggingface.co/Sydelora/360-JEPA) et DINOv3 : licence DINOv3 de Meta.
- SegFormer : licence NVIDIA, réservée à un usage non commercial. Ses masques ont servi à entraîner les sondes qui
  repèrent le ciel.
- [PVGIS](https://re.jrc.ec.europa.eu/pvg_tools/fr/) : Commission européenne, Centre commun de recherche.
- Météo : [Open-Meteo](https://open-meteo.com), données CC BY 4.0, accès gratuit réservé à un usage non commercial.
  Sources : SARAH-3 (EUMETSAT CM SAF) et ERA5 (Copernicus).
