# Lance tout le banc d'essai, étape par étape. Usage (dans PowerShell, depuis ce dossier) :
#   .\lancer.ps1                 # tout
#   .\lancer.ps1 -SansClaude     # seulement la partie vision
#   .\lancer.ps1 -Modele sonnet  # choisir le modèle Claude
param(
    [switch]$SansClaude,
    [string]$Modele = "",
    [int]$Train = 120,
    [int]$Test = 60
)

$Python = if (Test-Path .venv\Scripts\python.exe) { ".venv\Scripts\python.exe" } else { "python" }

function Etape($titre, $commande) {
    Write-Host "`n===== $titre =====" -ForegroundColor Cyan
    Invoke-Expression $commande
    if ($LASTEXITCODE -ne 0) { Write-Host "Échec : $titre" -ForegroundColor Red; exit 1 }
}

Etape "1. Téléchargement des panoramas" "$Python etape1_donnees.py --train $Train --test $Test"
Etape "2. Ciel de référence et jeu de test incliné" "$Python etape2_verite_terrain.py"
Etape "3. 360-JEPA et DINOv3" "$Python etape3_vision.py"
if (-not $SansClaude) {
    $m = ""
    if ($Modele -ne "") { $m = "--modele $Modele" }
    Etape "4. Claude via Claude Code" "$Python etape4_claude.py $m"
}
Etape "5. Rapport" "$Python etape5_rapport.py"
Write-Host "`nTerminé. Résultats dans le dossier resultats\" -ForegroundColor Green
