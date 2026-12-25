"""Installe les dépendances puis lance les 5 étapes, en notant l'avancement dans resultats/etat.json.

Lancé par lancer_auto.bat avec le Python de l'environnement .venv.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent
RES = RACINE / "resultats"
RES.mkdir(exist_ok=True)
ETAT = RES / "etat.json"
etat = {"debut": time.strftime("%Y-%m-%d %H:%M:%S"), "etapes": {}}


def noter(etape, statut, **infos):
    etat["etapes"][etape] = {"statut": statut, "heure": time.strftime("%H:%M:%S"), **infos}
    etat["etape_courante"] = etape
    ETAT.write_text(json.dumps(etat, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n##### {etape} : {statut} {infos if infos else ''}", flush=True)


def lancer(cmd, **kw):
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=str(RACINE), **kw).returncode


ROCM = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/"
ROCM_SDK = ["rocm_sdk_core-7.2.1-py3-none-win_amd64.whl", "rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
            "rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl", "rocm-7.2.1.tar.gz"]
ROCM_TORCH = ["torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
              "torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl"]


def cartes():
    """Nom et version de pilote des cartes graphiques (Windows)."""
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name + ' | pilote ' + $_.DriverVersion }"],
                           capture_output=True, text=True, timeout=60)
        return [l.strip() for l in r.stdout.splitlines() if l.strip()]
    except Exception as e:
        return [f"inconnu ({e})"]


def verifier_torch():
    r = subprocess.run([sys.executable, "-c",
                        "import torch;ok=torch.cuda.is_available();"
                        "print(torch.__version__, ok, torch.cuda.get_device_name(0) if ok else '')"],
                       capture_output=True, text=True)
    print(r.stdout, r.stderr[-1500:], flush=True)
    return r.stdout.strip(), " True " in f" {r.stdout} "


AMD_COMPATIBLES = ("9070", "9060", "7900", "w7900", "r9700", "ai max")


def processeur():
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "Get-CimInstance Win32_Processor | ForEach-Object { $_.Name + ' | ' + $_.NumberOfCores + ' coeurs' }"],
                           capture_output=True, text=True, timeout=60)
        return r.stdout.strip()
    except Exception as e:
        return f"inconnu ({e})"


def version_torch():
    """Version de torch installée, lue sans l'importer (un torch AMD cassé ferait planter l'import)."""
    from importlib import metadata
    try:
        return metadata.version("torch")
    except metadata.PackageNotFoundError:
        return None


def installer():
    gpus = cartes()
    noms = " ".join(gpus).lower()
    nvidia = "nvidia" in noms
    amd_ok = any(k in noms for k in AMD_COMPATIBLES)
    noter("installation", "en_cours", python=sys.version.split()[0], cartes=gpus, processeur=processeur(),
          voie="cuda" if nvidia else ("rocm" if amd_ok else "cpu"))
    pip = [sys.executable, "-m", "pip", "install", "--no-cache-dir"]
    vt = version_torch()
    if vt and "rocm" in vt and not amd_ok:
        # PyTorch AMD installé alors que la carte n'est pas prise en charge : on le remplace
        lancer([sys.executable, "-m", "pip", "uninstall", "-y", "torch", "torchvision", "torchaudio",
                "rocm", "rocm-sdk-core", "rocm-sdk-devel", "rocm-sdk-libraries-custom"])
        vt = None
    if not vt:
        if nvidia:
            code = lancer(pip + ["torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu128"])
        elif amd_ok:
            if sys.version_info[:2] != (3, 12):
                noter("installation", "echec", message="PyTorch AMD demande Python 3.12")
                sys.exit(1)
            code = lancer(pip + [ROCM + f for f in ROCM_SDK])
            if code == 0:
                code = lancer(pip + [ROCM + f for f in ROCM_TORCH])
        else:
            code = lancer(pip + ["torch==2.16.0", "torchvision", "--index-url", "https://download.pytorch.org/whl/cpu"])
        if code != 0:
            noter("installation", "echec", message="installation de PyTorch impossible")
            sys.exit(1)
    if lancer(pip + ["-r", "requirements.txt"]) != 0:
        noter("installation", "echec", message="pip install -r requirements.txt a échoué")
        sys.exit(1)
    if not nvidia and not amd_ok:
        # Autre carte graphique : 360-JEPA passe par DirectML. Un échec ici n'est pas bloquant (processeur).
        lancer(pip + ["-r", "requirements-directml.txt"])
    version, gpu_ok = verifier_torch()
    etat["gpu_ok"] = gpu_ok
    noter("installation", "ok", torch=version, gpu=gpu_ok)
    return gpu_ok


def trouver_claude():
    exe = shutil.which("claude")
    if exe:
        return exe
    for p in (Path.home() / ".local" / "bin" / "claude.exe",
              Path(os.environ.get("APPDATA", "")) / "npm" / "claude.cmd"):
        if p.exists():
            return str(p)
    return None


def claude_pret():
    if os.environ.get("ANTHROPIC_API_KEY"):
        return None, "ANTHROPIC_API_KEY est définie : étape Claude non lancée pour éviter une facturation API"
    exe = trouver_claude()
    if not exe:
        return None, "commande claude introuvable"
    try:
        r = subprocess.run([exe, "-p", "Reponds juste OK", "--output-format", "json"], capture_output=True,
                           text=True, encoding="utf-8", timeout=180, cwd=str(RACINE))
        d = json.loads(r.stdout)
        if d.get("is_error"):
            return None, f"claude répond une erreur : {str(d.get('result'))[:300]}"
        return exe, None
    except Exception as e:
        return None, f"test de claude échoué : {e}"


def directml_ok():
    """Vrai si 360-JEPA peut tourner sur la carte graphique via DirectML."""
    r = subprocess.run([sys.executable, "-c", "from moteur import carte_directml; print(carte_directml() or '')"],
                       capture_output=True, text=True, cwd=str(RACINE))
    return r.returncode == 0 and bool(r.stdout.strip())


def main():
    gpu_ok = installer()
    # Sans carte graphique utilisable, on garde le même protocole sur un jeu plus petit.
    args = {"1_donnees": [] if gpu_ok else ["--train", "60", "--test", "30"],
            "2_verite_terrain": [],
            "3_vision": [] if gpu_ok or directml_ok() else ["--hauteur", "384"]}
    if not gpu_ok:
        noter("mode", "cpu", message="carte graphique non disponible pour PyTorch : jeu réduit sur le processeur")
    for nom, script in (("1_donnees", "etape1_donnees.py"), ("2_verite_terrain", "etape2_verite_terrain.py"),
                        ("3_vision", "etape3_vision.py")):
        noter(nom, "en_cours")
        t0 = time.time()
        if lancer([sys.executable, "-u", script] + args[nom]) != 0:
            noter(nom, "echec")
            sys.exit(1)
        noter(nom, "ok", duree_s=round(time.time() - t0))

    exe, raison = claude_pret()
    if exe:
        os.environ["PATH"] = str(Path(exe).parent) + os.pathsep + os.environ.get("PATH", "")
        noter("4_claude", "en_cours", claude=exe)
        t0 = time.time()
        code = lancer([sys.executable, "-u", "etape4_claude.py", "--paralleles", "2"])
        noter("4_claude", "ok" if code == 0 else "echec", duree_s=round(time.time() - t0))
    else:
        noter("4_claude", "ignore", message=raison)

    noter("5_rapport", "en_cours")
    code = lancer([sys.executable, "-u", "etape5_rapport.py"])
    noter("5_rapport", "ok" if code == 0 else "echec")
    etat["fin"] = time.strftime("%Y-%m-%d %H:%M:%S")
    ETAT.write_text(json.dumps(etat, indent=2, ensure_ascii=False), encoding="utf-8")
    rates = [nom for nom, e in etat["etapes"].items() if e["statut"] == "echec"]
    if rates:  # sinon, lancer_auto.bat annoncerait un tableau qui est peut-être resté celui d'avant
        sys.exit(f"Étapes en échec : {', '.join(rates)}")


if __name__ == "__main__":
    main()
