# Ombrage solaire 360° : 360-JEPA contre Claude

**La question posée :** à partir d'une seule photo 360° prise à l'endroit où l'on veut poser un panneau
solaire, le soleil est-il visible ou caché par un obstacle (arbre, bâtiment, relief) à chaque heure
du 21 juin, du 20 mars et du 21 décembre ? On en déduit les heures d'ensoleillement direct et
l'énergie directe reçue (kWh/m² par jour, ciel clair, latitude de Paris).

**Les concurrents :**
- **360-JEPA** (encodeur ViT-L de 300M de paramètres) avec une sonde linéaire de 1 025 paramètres
  entraînée en quelques secondes ;
- **DINOv3** d'origine, avec la même sonde, pour voir ce qu'apporte l'adaptation 360° ;
- **Claude**, appelé via Claude Code avec ton abonnement : il voit l'image et les positions du
  soleil marquées par des cercles numérotés, et répond pour chaque cercle.

Chaque panorama de test est évalué **droit**, puis **incliné de 30 à 60°** (photo prise de travers).
C'est le cas que 360-JEPA est censé corriger.

## Installation (Windows, une seule fois)

Dans PowerShell, depuis ce dossier :

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

La dernière ligne doit afficher `True` et le nom de ta carte graphique. Sinon, prends la commande
d'installation de PyTorch adaptée à ta carte sur https://pytorch.org/get-started/locally/.

**DINOv3 (facultatif mais recommandé)** : les poids d'origine sont en accès restreint. Demande l'accès sur
https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m, puis lance `hf auth login` et colle
ton jeton Hugging Face. Sans accès, l'étape 3 ignore simplement DINOv3.

**Claude Code** : la commande `claude` doit être installée et connectée à ton compte Claude
(lance `claude` une fois, puis `/login`). Vérifie aussi que `ANTHROPIC_API_KEY` n'est pas définie,
sinon l'usage serait facturé au tarif API : le script s'arrête dans ce cas.

## Lancer

```powershell
.venv\Scripts\Activate.ps1
.\lancer.ps1
```

Ou étape par étape :

| Étape | Commande | Ce qu'elle fait |
|---|---|---|
| 1 | `python etape1_donnees.py` | télécharge 180 panoramas Poly Haven (CC0) : 120 d'entraînement, 60 de test |
| 2 | `python etape2_verite_terrain.py` | ciel de référence (SegFormer-B5 sur 20 vues par panorama) et versions inclinées |
| 3 | `python etape3_vision.py` | 360-JEPA-P, 360-JEPA-C, DINOv3 : sonde, scores, temps et Wh mesurés sur le GPU |
| 4 | `python etape4_claude.py` | 120 appels `claude -p` (60 panoramas x 2 versions) |
| 5 | `python etape5_rapport.py` | tableau `resultats/resume.md`, graphique, `resultats/resume.json` |

Options utiles : `etape4_claude.py --modele sonnet` (ou `opus`, `haiku`), `--max-images 10` pour un
premier essai court, `--paralleles 1` si tu atteins tes limites d'usage. L'étape 4 reprend là où elle
s'est arrêtée : les réponses déjà obtenues sont gardées dans `resultats/claude/`.

Place disque : environ 4 Go (poids des modèles + images). Les étapes 1 à 3 prennent quelques minutes
sur une carte graphique récente ; l'étape 4 est la plus longue et consomme une partie de tes limites
d'usage Claude.

## Comment lire les résultats

- **Points soleil corrects** : part des positions horaires du soleil bien classées (ciel ou obstacle).
  Les points posés sur un bord flou de la référence sont exclus du score.
- **Erreur énergie** : écart relatif entre l'énergie directe estimée et celle de la référence.
- **Coût** : pour 360-JEPA et DINOv3, l'énergie GPU mesurée pendant l'inférence (au-dessus de la
  consommation au repos), convertie en euros avec `--prix-kwh` (0,20 €/kWh par défaut, à ajuster).
  Pour Claude, le coût équivalent API estimé par Claude Code (`total_cost_usd`), converti avec
  `--eur-par-usd` (à ajuster). Avec ton abonnement, ce coût n'est pas facturé.

## Limites à garder en tête

- La référence est produite par un autre modèle (SegFormer sur des vues non déformées), pas par
  une annotation humaine. Les aperçus dans `resultats/apercus_verite_terrain/` permettent de la vérifier.
- L'orientation réelle des photos est inconnue : chaque panorama reçoit une orientation tirée au
  hasard (même tirage pour tous les concurrents).
- La sonde de 360-JEPA est entraînée sur des images droites uniquement ; aucun concurrent ne voit
  d'image inclinée avant le test.
- Le coût de Claude inclut le travail de l'outil Read et d'éventuels tours supplémentaires, comme
  dans une vraie utilisation de Claude Code.

## Licences

- Panoramas : Poly Haven, CC0.
- Poids 360-JEPA : https://huggingface.co/Sofilyzia/360-JEPA, soumis à la licence DINOv3.
- DINOv3 : licence DINOv3 de Meta.
- SegFormer : licence NVIDIA, réservée à un usage non commercial (voir sa page Hugging Face).
