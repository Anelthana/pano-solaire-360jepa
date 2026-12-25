"""Étape 5 : agrège les résultats en un tableau, un graphique et un fichier resume.json."""
import argparse

import numpy as np

from commun import JOURS, RESULTATS, VERSIONS, ecrire_json, lire_json

NOMS = {"360jepa_p": "360-JEPA-P", "360jepa_c": "360-JEPA-C", "dinov3": "DINOv3 (d'origine)",
        "claude": "Claude (via Claude Code)"}


# Puissance maximale (W) de la carte graphique ou du processeur, d'après les fabricants :
# sert d'estimation haute quand l'énergie n'a pas pu être mesurée (le reste du PC n'est pas compté).
PUISSANCES = {"ryzen 5 2600": 88, "rx 5500 xt": 130, "9070 xt": 304, "9070": 220, "9060 xt": 160, "7900 xtx": 355, "7900 xt": 315}


def puissance_max(nom):
    nom = nom.lower()
    for cle in sorted(PUISSANCES, key=len, reverse=True):
        if cle in nom:
            return PUISSANCES[cle]
    return None


def scores(par_image, version):
    r = [x for x in par_image if x["version"] == version]
    bons = sum(x["horaire"]["bons"] for x in r)
    total = sum(x["horaire"]["nb_points"] for x in r)
    err, ref = 0.0, 0.0
    for x in r:
        for d in JOURS:
            err += abs(x["horaire"]["energie_pred"][d] - x["horaire"]["energie_ref"][d])
            ref += x["horaire"]["energie_ref"][d]
    out = {"precision_points": bons / total if total else None, "nb_points": total,
           "erreur_energie_rel": err / ref if ref else None}
    if r and "inter_ciel" in r[0]:
        out["iou_ciel"] = sum(x["inter_ciel"] for x in r) / max(1e-9, sum(x["union_ciel"] for x in r))
    return out


def memes_points(a, b):
    """Vrai si chaque image de `a` a aussi été analysée dans `b`, avec les mêmes points soleil et la même référence."""
    def points(par_image):
        return {(x["id"], x["version"]): [(p["id"], p["ref"], p["ambigu"]) for p in x["points"]] for x in par_image}
    return points(a).items() <= points(b).items()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prix-kwh", type=float, default=0.20, help="prix de l'électricité en €/kWh (à ajuster)")
    ap.add_argument("--eur-par-usd", type=float, default=0.86, help="taux de change (à ajuster)")
    ap.add_argument("--puissance-w", type=float, default=None,
                    help="puissance à pleine charge de la carte ou du processeur (W), si l'énergie n'a pas pu être mesurée")
    a = ap.parse_args()

    # Comparaison sur les mêmes images : si Claude n'a traité qu'une partie du jeu de test,
    # les scores de tous les concurrents sont calculés sur cette partie.
    c = lire_json(RESULTATS / "claude.json")
    visions = {nom: lire_json(RESULTATS / f"vision_{nom}.json") for nom in ("360jepa_p", "360jepa_c", "dinov3")}
    if c and not any(x.get("ok") for x in c["par_image"]):
        print("Claude est laissé hors du tableau : il n'a donné aucune réponse exploitable. Relance l'étape 4.\n")
        c = None
    if c and not all(memes_points(c["par_image"], v["par_image"]) for v in visions.values() if v):
        print("Claude est laissé hors du tableau : ses résultats portent sur un autre jeu de test. Relance l'étape 4.\n")
        c = None
    communs = {(x["id"], x["version"]) for x in c["par_image"] if x.get("ok")} if c else None

    def filtrer(par_image):
        return [x for x in par_image if communs is None or (x["id"], x["version"]) in communs]

    lignes = []
    for nom, v in visions.items():
        if not v:
            continue
        v["par_image"] = filtrer(v["par_image"])
        wh = v["wh_net"] if v["wh_net"] is not None else v["wh_total"]
        estime = False
        if wh is None:
            p_w = a.puissance_w or puissance_max(v.get("gpu") or v.get("processeur") or "")
            if p_w:
                wh, estime = v["duree_s"] * p_w / 3600, True
        ligne = {"energie_estimee": estime, "methode": NOMS[nom], "cle": nom, "appareil": v["gpu"] or v.get("processeur") or v["appareil"],
                 "s_par_image": v["duree_s"] / v["nb_images"],
                 "wh_par_1000": 1000 * wh / v["nb_images"] if wh is not None else None,
                 "wh_total_par_1000": 1000 * v["wh_total"] / v["nb_images"] if v["wh_total"] else None}
        ligne["eur_par_1000"] = ligne["wh_par_1000"] / 1000 * a.prix_kwh if ligne["wh_par_1000"] else None
        for ver in VERSIONS:
            ligne[ver] = scores(v["par_image"], ver)
        lignes.append(ligne)

    if c:
        ok = [x for x in c["par_image"] if x.get("ok")]
        couts = [x["cout_usd"] for x in ok if x.get("cout_usd") is not None]
        ligne = {"methode": NOMS["claude"], "cle": "claude",
                 "appareil": ", ".join(sorted({m for x in ok for m in (x.get("modeles") or [])})) or "?",
                 "s_par_image": float(np.mean([x["duree_s"] for x in ok])) if ok else None,
                 "usd_par_1000": 1000 * float(np.mean(couts)) if couts else None,
                 "echecs": len(c["par_image"]) - len(ok)}
        ligne["eur_par_1000"] = ligne["usd_par_1000"] * a.eur_par_usd if ligne["usd_par_1000"] else None
        for ver in VERSIONS:
            ligne[ver] = scores(ok, ver)
        lignes.append(ligne)

    ecrire_json(RESULTATS / "resume.json", {"parametres": vars(a), "methodes": lignes,
                                            "nb_images_comparees": len(communs) if communs else None})
    if communs:
        print(f"Scores calculés sur les {len(communs)} images traitées par Claude.\n")

    def pc(x):
        return f"{100 * x:.1f} %" if x is not None else "-"

    md = ["| Méthode | Points soleil (droit) | Points soleil (incliné) | Erreur énergie (incliné) "
          "| IoU ciel (incliné) | s / image | Coût / 1000 images |",
          "|---|---|---|---|---|---|---|"]
    for l in lignes:
        cout = f"{l['eur_par_1000']:.3f} €" if l.get("eur_par_1000") is not None else "-"
        if l.get("wh_par_1000") is not None:
            cout += f" ({l['wh_par_1000']:.1f} Wh{', estimé' if l.get('energie_estimee') else ''})"
        md.append(f"| {l['methode']} | {pc(l['droite']['precision_points'])} | {pc(l['incline']['precision_points'])} "
                  f"| {pc(l['incline']['erreur_energie_rel'])} | {pc(l['incline'].get('iou_ciel'))} "
                  f"| {l['s_par_image']:.2f} | {cout} |")
    (RESULTATS / "resume.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=130)
        for l in lignes:
            if l.get("eur_par_1000") is None:
                continue
            for ver, mk in (("droite", "o"), ("incline", "s")):
                y = l[ver]["precision_points"]
                if y is not None:
                    ax.scatter(l["eur_par_1000"], 100 * y, marker=mk, s=60,
                               color="#c2410c" if l["cle"] == "claude" else "#1d4ed8")
            ax.annotate(l["methode"], (l["eur_par_1000"], 100 * l["incline"]["precision_points"]),
                        textcoords="offset points", fontsize=8,
                        xytext=(-8, -3) if l["cle"] == "claude" else (6, -12),
                        ha="right" if l["cle"] == "claude" else "left")
        ax.set_xscale("log")
        ax.set_xlabel("Coût pour 1000 panoramas (€, échelle log)")
        ax.set_ylabel("Points soleil corrects (%)")
        ax.set_title("Ombrage solaire : précision vs coût (rond = droit, carré = incliné)", fontsize=10)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(RESULTATS / "precision_vs_cout.png")
        print("Graphique : resultats/precision_vs_cout.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
