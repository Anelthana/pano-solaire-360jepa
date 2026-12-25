@echo off
rem Lancement automatique du banc d'essai : installe l'environnement puis lance toutes les etapes.
rem Tout reste dans ce dossier : Python 3.12, environnement, caches pip / Hugging Face, fichiers temporaires.
rem Le detail est ecrit dans resultats\journal.txt et l'avancement dans resultats\etat.json.
cd /d "%~dp0"
set "BASE=%~dp0"
set "TEMP=%BASE%_tmp"
set "TMP=%BASE%_tmp"
set "PIP_CACHE_DIR=%BASE%_cache\pip"
set "UV_CACHE_DIR=%BASE%_cache\uv"
set "UV_PYTHON_INSTALL_DIR=%BASE%_python"
set "HF_HOME=%BASE%_cache\huggingface"
set "TORCH_HOME=%BASE%_cache\torch"
set "XDG_CACHE_HOME=%BASE%_cache"
set "MPLCONFIGDIR=%BASE%_cache\matplotlib"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set PIP_DISABLE_PIP_VERSION_CHECK=1
if not exist _tmp mkdir _tmp
if not exist _cache mkdir _cache
if not exist resultats mkdir resultats
echo Demarrage %date% %time% > resultats\journal.txt
echo Installation puis calculs en cours : cela peut durer plusieurs heures. Laisse cette fenetre ouverte.
echo Suivi detaille : resultats\journal.txt

if exist .venv\Scripts\python.exe goto :lancer

rem 1. Un Python d'amorcage (celui deja installe) pour recuperer uv
if not exist _amorce\Scripts\python.exe (
    py -3 -m venv _amorce >> resultats\journal.txt 2>&1 || python -m venv _amorce >> resultats\journal.txt 2>&1
)
_amorce\Scripts\python.exe -m pip install --no-cache-dir uv >> resultats\journal.txt 2>&1
if errorlevel 1 (
    echo {"etape": "amorce", "statut": "echec", "message": "installation de uv impossible"} > resultats\etat.json
    echo Echec : Python est introuvable, ou Internet ne repond pas. Installe Python depuis python.org puis relance.
    pause
    exit /b 1
)

rem 2. Python 3.12 (exige par PyTorch pour cartes AMD) installe dans ce dossier, puis l'environnement
_amorce\Scripts\uv.exe python install 3.12 >> resultats\journal.txt 2>&1
_amorce\Scripts\uv.exe venv .venv --python 3.12 --seed >> resultats\journal.txt 2>&1
if not exist .venv\Scripts\python.exe (
    echo {"etape": "python", "statut": "echec", "message": "creation de l'environnement 3.12 impossible"} > resultats\etat.json
    echo Echec : l'environnement Python n'a pas pu etre cree. Le detail est dans resultats\journal.txt
    pause
    exit /b 1
)

:lancer
.venv\Scripts\python.exe -u superviser.py >> resultats\journal.txt 2>&1
set "CODE=%errorlevel%"
echo FIN code %CODE% %date% %time% >> resultats\journal.txt
if "%CODE%"=="0" (echo Termine : le tableau est dans resultats\resume.md) else (echo Echec : le detail est a la fin de resultats\journal.txt)
pause
exit /b %CODE%
