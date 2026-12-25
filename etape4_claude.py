"""Étape 4 : la même question posée à Claude, via Claude Code (`claude -p`) et ton abonnement.

Pour chaque panorama de test (droit et incliné), on envoie l'image brute et la même image avec
les positions horaires du soleil (21 juin, 20 mars, 21 décembre) marquées par des cercles numérotés.
Claude répond, pour chaque numéro, si le centre du cercle tombe sur du ciel ou sur un obstacle.

Le coût affiché est le coût équivalent API estimé par Claude Code (`total_cost_usd`) : avec un
abonnement, rien n'est facturé, mais c'est ce que coûterait la même requête au tarif API.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np

from commun import (DONNEES, RACINE, RESULTATS, VERSIONS, charger_test, ecrire_image, ecrire_json, empreinte,
                    energie_directe, heures_soleil, lire_json, points_soleil)

COULEURS = {"ete": (0, 220, 255), "equinoxe": (0, 140, 255), "hiver": (255, 230, 0)}  # BGR
SYSTEME = ("You are a careful image analyst. Use the Read tool to open the image files you are given. "
           "Answer with a single JSON object and nothing else.")
CONSIGNE = """Tu analyses une photo panoramique 360 degres (projection equirectangulaire, format 2:1) pour une etude d'ombrage solaire.

Fichier 1, image brute : {brute}
Fichier 2, meme image avec des cercles numerotes : {annotee}
Ouvre les deux fichiers avec l'outil Read.

Chaque cercle marque une position du soleil dans le ciel. Pour chaque numero, dis si le CENTRE du cercle tombe sur du ciel (le soleil serait visible, les nuages comptent comme du ciel) ou sur un obstacle (batiment, arbre, feuillage, relief, sol, objet, personne).
Attention : la camera peut etre inclinee, l'horizon n'est donc pas forcement une ligne horizontale au milieu de l'image. Les bords gauche et droit de l'image se rejoignent.

Il y a {n} cercles, numerotes de 1 a {n}.
Reponds uniquement par un objet JSON de la forme {{"ciel": [numeros], "obstacle": [numeros]}}, chaque numero apparaissant exactement une fois."""


def annoter(img, pts, chemin):
    out = img.copy()
    h, w = out.shape[:2]
    r = max(7, w // 220)
    for p in pts:
        x, y = int(p["u"] * w) % w, int(min(h - 1, p["v"] * h))
        c = COULEURS[p["date"]]
        cv2.circle(out, (x, y), r + 2, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(out, (x, y), r, c, 2, cv2.LINE_AA)
        txt = str(p["id"])
        tx, ty = min(w - 40, x + r + 3), max(16, y - r - 3)
        cv2.putText(out, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 1, cv2.LINE_AA)
    ecrire_image(chemin, out, 92)


def extraire_json(texte):
    m = re.search(r"\{.*\}", texte or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def appeler_claude(exe, brute, annotee, n, modele, systeme_court):
    consigne = CONSIGNE.format(brute=brute, annotee=annotee, n=n)
    cmd = [exe, "-p", "Suis les instructions ci-dessous.", "--output-format", "json",
           "--allowedTools", "Read"]
    if systeme_court:
        cmd += ["--system-prompt", SYSTEME]
    if modele:
        cmd += ["--model", modele]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, input=consigne, capture_output=True, text=True, encoding="utf-8",
                       cwd=str(RACINE), timeout=600)
    duree = time.perf_counter() - t0
    try:
        sortie = json.loads(r.stdout)
    except json.JSONDecodeError:
        return {"ok": False, "erreur": (r.stderr or r.stdout)[-800:], "duree_s": duree}
    rep = extraire_json(sortie.get("result", ""))
    return {"ok": (not sortie.get("is_error")) and rep is not None, "reponse": rep,
            "texte": sortie.get("result", "")[-2000:], "cout_usd": sortie.get("total_cost_usd"),
            "duree_s": duree, "duree_api_ms": sortie.get("duration_api_ms"),
            "nb_tours": sortie.get("num_turns"), "usage": sortie.get("usage"),
            "modeles": list((sortie.get("modelUsage") or {}).keys())}


def question(pts, modele):
    """Identifie une question posée : une réponse gardée sur le disque ne sert que si modèle et points n'ont pas changé."""
    return {"modele_demande": modele, "points": empreinte(np.round([(p["u"], p["v"]) for p in pts], 3))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", default=None, help="ex. opus, sonnet, haiku (défaut : celui de ton compte)")
    ap.add_argument("--max-images", type=int, default=None, help="limiter le nombre de panoramas de test")
    ap.add_argument("--paralleles", type=int, default=2, help="appels simultanés")
    ap.add_argument("--prompt-systeme-complet", action="store_true",
                    help="garder le prompt système de Claude Code (plus lourd, plus cher)")
    ap.add_argument("--autoriser-cle-api", action="store_true",
                    help="continuer même si ANTHROPIC_API_KEY est définie (usage facturé au tarif API)")
    a = ap.parse_args()

    if os.environ.get("ANTHROPIC_API_KEY") and not a.autoriser_cle_api:
        sys.exit("ANTHROPIC_API_KEY est définie : Claude Code l'utiliserait à la place de ton abonnement "
                 "et facturerait au tarif API. Retire-la de cette console (PowerShell : "
                 "Remove-Item Env:ANTHROPIC_API_KEY) ou relance avec --autoriser-cle-api.")
    exe = shutil.which("claude")
    if not exe:
        sys.exit("Commande `claude` introuvable. Installe Claude Code puis connecte-toi avec ton compte.")

    jeu = lire_json(DONNEES / "jeu.json")
    tests = lire_json(DONNEES / "tests.json")
    ids = jeu["test"][:a.max_images] if a.max_images else jeu["test"]
    dossier = RESULTATS / "claude"
    dossier.mkdir(exist_ok=True)

    taches = []
    for aid in ids:
        for version in VERSIONS:
            img, ref = charger_test(aid, version)
            pts = points_soleil(tests[aid], version, ref, 1.0)
            brute = dossier / f"{aid}__{version}.jpg"
            annotee = dossier / f"{aid}__{version}_annote.jpg"
            ecrire_image(brute, img, 92)
            annoter(img, pts, annotee)
            taches.append((aid, version, pts, brute, annotee))

    def traiter(t):
        aid, version, pts, brute, annotee = t
        cache = dossier / f"{aid}__{version}.json"
        posee, prec = question(pts, a.modele), lire_json(cache, {})
        if prec.get("ok") and all(prec.get(k) == v for k, v in posee.items()):
            return aid, version, pts, prec
        res = appeler_claude(exe, str(brute), str(annotee), len(pts), a.modele, not a.prompt_systeme_complet)
        if not res["ok"] and not a.prompt_systeme_complet and "system" in str(res.get("erreur", "")).lower():
            res = appeler_claude(exe, str(brute), str(annotee), len(pts), a.modele, False)
        ecrire_json(cache, {**posee, **res})
        return aid, version, pts, res

    par_image = []
    with ThreadPoolExecutor(max_workers=a.paralleles) as ex:
        futurs = [ex.submit(traiter, t) for t in taches]
        for i, f in enumerate(as_completed(futurs)):
            aid, version, pts, res = f.result()
            rep = res.get("reponse") or {}
            ciel = {int(x) for x in rep.get("ciel", []) if str(x).isdigit()}
            obst = {int(x) for x in rep.get("obstacle", []) if str(x).isdigit()}
            vis_pred = [p["id"] in ciel and p["id"] not in obst for p in pts]
            repondu = [p["id"] in ciel or p["id"] in obst for p in pts]
            vis_ref = [p["ciel_ref"] for p in pts]
            nets = [k for k, p in enumerate(pts) if not p["ambigu"]]
            par_image.append({
                "id": aid, "version": version, "ok": res.get("ok"), "cout_usd": res.get("cout_usd"),
                "duree_s": res.get("duree_s"), "modeles": res.get("modeles"),
                "horaire": {"nb_points": len(nets),
                            "bons": int(sum(repondu[k] and vis_pred[k] == vis_ref[k] for k in nets)),
                            "sans_reponse": int(sum(not repondu[k] for k in nets)),
                            "energie_pred": energie_directe(pts, vis_pred, 1.0),
                            "energie_ref": energie_directe(pts, vis_ref, 1.0),
                            "heures_pred": heures_soleil(pts, vis_pred, 1.0),
                            "heures_ref": heures_soleil(pts, vis_ref, 1.0)},
                "points": [{"id": p["id"], "pred": vis_pred[k], "ref": vis_ref[k], "ambigu": p["ambigu"]}
                           for k, p in enumerate(pts)]})
            etat = "ok" if res.get("ok") else "ÉCHEC"
            print(f"[{i + 1}/{len(taches)}] {aid} {version} : {etat}, "
                  f"{par_image[-1]['horaire']['bons']}/{len(nets)} bons, {res.get('duree_s', 0):.0f} s, "
                  f"{res.get('cout_usd') or 0:.4f} $")

    ecrire_json(RESULTATS / "claude.json", {"modele_demande": a.modele, "par_image": par_image})
    for version in VERSIONS:
        r = [x for x in par_image if x["version"] == version]
        acc = sum(x["horaire"]["bons"] for x in r) / max(1, sum(x["horaire"]["nb_points"] for x in r))
        print(f"{version:8s} : précision points soleil {100 * acc:.1f} %")


if __name__ == "__main__":
    main()
