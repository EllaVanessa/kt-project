"""
Lot 4 - Études de cas lisibles par un enseignant (élèves types choisis par run_xai.py).

Pour chaque élève type (en difficulté, en progression, maîtrise stable, erreur confiante de DKT) :
  figures/cas_<profil>.png            historique récent + contribution de chaque exercice passé
                                      selon SHAP (DKT) + poids d'attention (SAKT) + top 5 détaillé
  figures/cas_<profil>_attention.png  carte de chaleur de l'attention SAKT (couche 1)
  analysis/etudes_de_cas.md           explication rédigée, en langage d'enseignant

Usage : python src/xai/cases.py --tag skillbuilder
"""
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import matplotlib                                                   # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402

from src.xai.data import bkt_params, load_chunks, load_details, skill_names   # noqa: E402

PROFILES = {"difficulte": "Élève en difficulté", "progression": "Élève en progression",
            "maitrise": "Élève qui maîtrise", "erreur_dkt": "Erreur très confiante de DKT"}
WINDOW = 40                                  # interactions passées affichées
K = 5


def short(name, n=28):
    name = str(name)
    return name if len(name) <= n else name[: n - 1] + "…"


def describe(row, names):
    parts = [f"il y a {int(row.lag)} exercice{'s' if row.lag > 1 else ''}",
             f"« {short(names.get(int(row.skill_id), row.skill_id), 40)} »",
             "réussi" if row.correct else "raté"]
    if getattr(row, "hint_count", 0) and row.hint_count > 0:
        parts.append(f"{int(row.hint_count)} indice{'s' if row.hint_count > 1 else ''}")
    if getattr(row, "attempt_count", 0) and row.attempt_count > 1:
        parts.append(f"{int(row.attempt_count)} tentatives")
    return ", ".join(parts)


def case_figure(tgt, past, names, att_matrix, out_png, out_heat):
    t = int(tgt.t)
    w = past[past["lag"] <= WINDOW].sort_values("j")
    x = w["lag"].to_numpy() * -1                                     # -1 = juste avant
    fig = plt.figure(figsize=(13, 8.5))
    gs = fig.add_gridspec(4, 1, height_ratios=[0.8, 2, 2, 2.2], hspace=0.75)

    title = (f"{PROFILES.get(tgt.group, tgt.group)} (élève {tgt.uid}) - exercice à prédire : "
             f"« {short(names.get(int(tgt.skill_id), tgt.skill_id), 45)} »\n"
             f"DKT : {tgt.p_dkt:.0%} de chances de réussite   |   SAKT : {tgt.p_sakt:.0%}   |   "
             f"résultat réel : {'réussite' if tgt.y_true else 'échec'}")
    fig.suptitle(title, fontsize=11)

    ax0 = fig.add_subplot(gs[0])
    for xi, row in zip(x, w.itertuples()):
        col = "#2a9d8f" if row.correct else "#e76f51"
        ax0.scatter(xi, 0, s=90, marker="o" if row.correct else "X",
                    facecolors=col if row.same_skill else "white", edgecolors=col, linewidths=1.5)
        if getattr(row, "hint_count", 0) and row.hint_count > 0:
            ax0.scatter(xi, 0.6, s=25, marker="v", color="#555")
    ax0.set_ylim(-0.8, 1)
    ax0.set_yticks([])
    ax0.set_xlim(x.min() - 1, 0)
    ax0.set_title("Historique récent (● réussi  ✕ raté ; plein = même compétence que la cible ; "
                  "▼ indice demandé)", fontsize=9)

    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    v = w["shap_dkt"].to_numpy() * 100
    ax1.bar(x, v, color=np.where(v > 0, "#2a9d8f", "#e76f51"))
    ax1.axhline(0, c="k", lw=0.8)
    ax1.set_ylabel("points de %")
    ax1.set_title("DKT (SHAP) : chaque exercice passé fait monter (vert) ou baisser (rouge) "
                  "la probabilité prédite", fontsize=9)

    ax2 = fig.add_subplot(gs[2], sharex=ax0)
    ax2.bar(x, w["att1_sakt"] * 100, color="#e07b39")
    ax2.set_ylabel("% de l'attention")
    ax2.set_title("SAKT (attention, couche 1) : part de l'attention portée à chaque exercice passé",
                  fontsize=9)
    ax2.set_xlabel("Position par rapport à l'exercice prédit (-1 = juste avant)")

    ax3 = fig.add_subplot(gs[3])
    ax3.axis("off")
    top = past.reindex(past["shap_dkt"].abs().sort_values(ascending=False).index).head(K)
    cells = [[f"-{int(r.lag)}", short(names.get(int(r.skill_id), r.skill_id), 34),
              "oui" if r.same_skill else "non", "réussi" if r.correct else "raté",
              "" if pd.isna(getattr(r, "hint_count", np.nan)) else int(r.hint_count),
              "" if pd.isna(getattr(r, "attempt_count", np.nan)) else int(r.attempt_count),
              f"{r.shap_dkt * 100:+.1f}", f"{r.att1_sakt * 100:.1f}"] for r in top.itertuples()]
    tab = ax3.table(cellText=cells, loc="center", cellLoc="center",
                    colWidths=[0.07, 0.31, 0.08, 0.08, 0.07, 0.08, 0.12, 0.13],
                    colLabels=["position", "compétence", "même comp.", "résultat", "indices",
                               "tentatives", "SHAP DKT (pts)", "attention SAKT (%)"])
    tab.auto_set_font_size(False)
    tab.set_fontsize(8)
    tab.scale(1, 1.3)
    ax3.set_title(f"Les {K} exercices passés qui pèsent le plus pour DKT (tout l'historique)",
                  fontsize=9, pad=14)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if att_matrix is not None:
        a = att_matrix[-WINDOW:, -WINDOW:] if t > WINDOW else att_matrix
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(a, cmap="Oranges", aspect="auto")
        ax.set_xlabel("Exercice passé regardé")
        ax.set_ylabel("Prédiction de l'exercice suivant")
        ax.set_title(f"Attention SAKT (couche 1), {len(a)} derniers exercices", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(out_heat, dpi=150)
        plt.close(fig)


def case_text(tgt, past, names, bkt):
    s = names.get(int(tgt.skill_id), tgt.skill_id)
    L = [f"## {PROFILES.get(tgt.group, tgt.group)} (élève {tgt.uid})", "",
         f"- Exercice à prédire : « {s} » ; résultat réel : **{'réussite' if tgt.y_true else 'échec'}**.",
         f"- Taux de réussite passé de l'élève : {tgt.past_rate:.0%} sur {int(tgt.t)} exercices.",
         f"- DKT prédit **{tgt.p_dkt:.0%}** de chances de réussite ; SAKT **{tgt.p_sakt:.0%}**."]
    if bkt is not None and int(tgt.skill_id) in bkt.index:
        b = bkt.loc[int(tgt.skill_id)]
        L.append(f"- BKT pour cette compétence : apprentissage {b['learn']:.2f}, "
                 f"devinette {b['guess']:.2f}, inattention {b['slip']:.2f} ({b['status']}).")
    neg = past[past["shap_dkt"] < 0].nsmallest(3, "shap_dkt")
    pos = past[past["shap_dkt"] > 0].nlargest(3, "shap_dkt")
    if len(neg):
        L += ["", "**Ce qui fait baisser la prédiction de DKT :**"]
        L += [f"- {describe(r, names)} : {r.shap_dkt * 100:+.1f} points" for r in neg.itertuples()]
    if len(pos):
        L += ["", "**Ce qui la fait monter :**"]
        L += [f"- {describe(r, names)} : {r.shap_dkt * 100:+.1f} points" for r in pos.itertuples()]
    att = past.nlargest(3, "att1_sakt")
    L += ["", "**Ce que SAKT regarde le plus (attention) :**"]
    L += [f"- {describe(r, names)} : {r.att1_sakt:.0%} de l'attention" for r in att.itertuples()]
    ta = set(past.nlargest(K, "att1_sakt")["j"])
    ts = set(past.reindex(past["shap_dkt"].abs().sort_values(ascending=False).index).head(K)["j"])
    L += ["", f"Accord entre les deux explications : {len(ta & ts)} exercice(s) en commun dans "
              f"les {K} plus importants (hasard ≈ {K * K / max(len(past), K):.1f}).", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="skillbuilder", choices=["all", "skillbuilder"])
    ap.add_argument("--no-heatmap", action="store_true", help="sans recharger SAKT")
    args = ap.parse_args()
    base = os.path.join("results", args.tag, "xai")
    figs, out = os.path.join(base, "figures"), os.path.join(base, "analysis")
    os.makedirs(figs, exist_ok=True)
    os.makedirs(out, exist_ok=True)

    tg = pd.read_csv(os.path.join(base, "targets.csv"))
    at = pd.read_csv(os.path.join(base, "attributions.csv"))
    cases = tg[tg["group"] != "global"]
    if cases.empty:
        raise SystemExit("aucune étude de cas dans targets.csv (relancer run_xai.py)")
    names = skill_names(args.tag)
    bkt = bkt_params(args.tag)
    det = load_details(args.tag, uids=cases["uid"].unique())
    chunks = load_chunks(args.tag, uids=cases["uid"].unique())
    sakt = None
    if not args.no_heatmap:
        from src.xai.attribution import sakt_attention_matrix
        from src.xai.models import load_model
        sakt = load_model(args.tag, "sakt", double=True)

    texts = ["# Lot 4 - Études de cas", "",
             "Lecture : SHAP indique de combien de points de pourcentage chaque exercice passé "
             "fait monter ou baisser la probabilité de réussite prédite par DKT. L'attention "
             "indique où SAKT « regarde » ; ce n'est pas un effet signé. Ces explications "
             "décrivent le fonctionnement des modèles, pas les causes réelles de la réussite.", ""]
    for tgt in cases.itertuples():
        past = at[at["target_id"] == tgt.target_id].join(det, on=["uid", "pos"])
        mat = None
        if sakt is not None:
            ch = chunks[(chunks["uid"] == tgt.uid) & (chunks["start"] == 0)].iloc[0]
            mat = sakt_attention_matrix(sakt, ch["c"], ch["r"], int(tgt.t))
        case_figure(tgt, past, names, mat, os.path.join(figs, f"cas_{tgt.group}.png"),
                    os.path.join(figs, f"cas_{tgt.group}_attention.png"))
        texts.append(case_text(tgt, past, names, bkt))
        print("cas", tgt.group, "-> figures/cas_%s.png" % tgt.group)
    open(os.path.join(out, "etudes_de_cas.md"), "w").write("\n".join(texts))
    print("Texte ->", os.path.join(out, "etudes_de_cas.md"))


if __name__ == "__main__":
    main()
