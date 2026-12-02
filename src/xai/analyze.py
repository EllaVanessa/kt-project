"""
Lot 4 - Analyses des explications (pas de GPU nécessaire).

Entrées : results/<tag>/xai/targets.csv, attributions.csv (run_xai.py) ; données nettoyées
          (déroulement des interactions passées) ; paramètres BKT du Lot 2.
Seules les cibles du groupe « global » (tirées au hasard) entrent dans les statistiques.

Importance relative d'une interaction passée j pour une cible à t interactions passées :
    rel_j = t * |a_j| / somme_k |a_k|        (attention : t * poids)
rel = 1 correspond à un poids uniforme ; rel = 3 : trois fois plus que la moyenne.
Cela rend comparables des cibles d'historiques différents et des méthodes d'échelles différentes.

Analyses :
  1. récence          importance relative selon l'ancienneté (lag = t - j)
  2. compétence       même compétence que la cible vs autre ; part de l'importance totale
  3. signe            (méthodes signées) une réussite passée sur la même compétence fait-elle
                      monter la prédiction, un échec la faire baisser ?
  4. RQ2 comportement interactions passées avec indice, plusieurs tentatives, indice final,
                      temps long, affect élevé : plus d'importance ? (parmi les ÉCHECS passés,
                      car indice / tentatives impliquent un échec - règle D1) + régression
                      logistique « dans le top 5 » (erreurs standard groupées par cible)
  5. BKT              part de l'importance sur la même compétence vs paramètres BKT de la
                      compétence cible (learn, guess, slip ; compétences interprétables)
  6. RQ3 convergence  par cible : corrélation de Spearman entre méthodes et recouvrement du
                      top 5, comparé au hasard (5 / t) ; test de Wilcoxon

Précaution (cahier des charges § 7.2) : les modèles ne voient NI les indices, NI les tentatives,
NI le temps, NI l'affect. Une association entre importance et comportement est une association,
pas une cause : elle passe par ce que le modèle voit (réussite, compétence, position).

Sorties : results/<tag>/xai/analysis/*.csv, figures/*.png, summary.json, resume.md
Usage   : python src/xai/analyze.py --tag skillbuilder
"""
import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import matplotlib                                                   # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402
from scipy import stats                                             # noqa: E402

from src.xai.data import bkt_params, load_details                   # noqa: E402

METHODS = {                       # colonne -> libellé (ordre d'affichage)
    "shap_dkt": "SHAP (DKT)",
    "occ_dkt": "Perturbation (DKT)",
    "att1_sakt": "Attention c.1 (SAKT)",
    "occ_sakt": "Perturbation (SAKT)",
    "shap_sakt": "SHAP (SAKT)",
    "att2_sakt": "Attention c.2 (SAKT)",
}
SIGNED = ["shap_dkt", "occ_dkt", "occ_sakt", "shap_sakt"]
PAIRS = [                         # (a, b, rôle dans l'analyse)
    ("shap_dkt", "occ_dkt", "cohérence interne DKT (deux méthodes, même modèle)"),
    ("att1_sakt", "occ_sakt", "fidélité de l'attention (SAKT)"),
    ("shap_sakt", "att1_sakt", "SHAP vs attention, même modèle (SAKT)"),
    ("shap_dkt", "att1_sakt", "RQ3 : SHAP (DKT) vs attention (SAKT)"),
    ("occ_dkt", "occ_sakt", "les deux modèles regardent-ils les mêmes interactions ?"),
]
LAG_BINS = [0, 1, 3, 7, 15, 31, np.inf]
LAG_LABELS = ["1", "2-3", "4-7", "8-15", "16-31", "32+"]
K = 5
COLORS = {"shap_dkt": "#2a6fdb", "occ_dkt": "#7fa7e8", "att1_sakt": "#e07b39",
          "occ_sakt": "#f0b48a", "shap_sakt": "#b5541c", "att2_sakt": "#c9a27e"}


def relative(at, methods):
    """Ajoute rel_<méthode> = t * |a| / somme|a| par cible."""
    for m in methods:
        a = at[m].abs()
        tot = a.groupby(at["target_id"]).transform("sum")
        n = at.groupby("target_id")["j"].transform("size")
        at[f"rel_{m}"] = (n * a / tot).where(tot > 0)
    return at


def recency(at, methods):
    at["lag_bin"] = pd.cut(at["lag"], LAG_BINS, labels=LAG_LABELS)
    tab = at.groupby("lag_bin", observed=True)[[f"rel_{m}" for m in methods]].mean()
    tab.columns = methods
    return tab


def same_skill(at, methods):
    rows = []
    for m in methods:
        g = at.groupby("same_skill")[f"rel_{m}"].mean()
        share = (at[f"rel_{m}"] * at["same_skill"]).groupby(at["target_id"]).sum() \
            / at.groupby("target_id")[f"rel_{m}"].sum()
        rows.append({"methode": m, "rel_meme_competence": g.get(1, np.nan),
                     "rel_autre_competence": g.get(0, np.nan),
                     "part_importance_meme_competence": share.mean(),
                     "part_interactions_meme_competence": at.groupby("target_id")["same_skill"]
                     .mean().mean()})
    return pd.DataFrame(rows)


def signs(at, methods):
    rows = []
    for m in [x for x in methods if x in SIGNED]:
        for (ss, c), g in at.groupby(["same_skill", "correct"]):
            v = g[m]
            expected = np.sign(c - 0.5)                    # réussite -> +, échec -> -
            rows.append({"methode": m, "meme_competence": ss, "reussite_passee": c,
                         "n": len(v), "contribution_moyenne": v.mean(),
                         "signe_attendu": (np.sign(v) == expected).mean()})
    return pd.DataFrame(rows)


def behaviour(at, det, methods):
    """RQ2 : comparaisons parmi les échecs passés + affect."""
    d = at.join(det, on=["uid", "pos"])

    def flag(col, test):                       # 1 / 0, NaN si la donnée manque
        return test(d[col]).astype(float).where(d[col].notna())

    flags = {}
    if "hint_count" in d:
        flags["indice demandé"] = flag("hint_count", lambda s: s > 0)
    if "attempt_count" in d:
        flags["plusieurs tentatives"] = flag("attempt_count", lambda s: s > 1)
    if "bottom_hint" in d:
        flags["indice final (réponse donnée)"] = flag("bottom_hint", lambda s: s == 1)
    if "temps_s" in d:
        d["temps_long"] = flag("temps_s", lambda s: s > s.quantile(0.75))
        flags["temps de réponse long (> Q3)"] = d["temps_long"]
    for a in ["frustration", "confusion", "ennui", "concentration"]:
        if a in d:
            flags[f"{a} élevée (> Q3)"] = flag(a, lambda s: s > s.quantile(0.75))
    rows = []
    fail = d["correct"] == 0
    for name, f in flags.items():
        for scope, mask in [("échecs passés", fail), ("toutes", pd.Series(True, index=d.index))]:
            yes, no = d[mask & (f == 1)], d[mask & (f == 0)]
            for m in methods:
                a, b = yes[f"rel_{m}"].dropna(), no[f"rel_{m}"].dropna()
                if len(a) < 20 or len(b) < 20:
                    continue
                p = stats.mannwhitneyu(a, b).pvalue
                row = {"variable": name, "perimetre": scope, "methode": m, "n_avec": len(a),
                       "n_sans": len(b), "rel_avec": a.mean(), "rel_sans": b.mean(),
                       "rapport": a.mean() / b.mean(), "p_mannwhitney": p}
                if m in SIGNED:
                    row["contrib_avec"] = yes[m].mean()
                    row["contrib_sans"] = no[m].mean()
                rows.append(row)
    return pd.DataFrame(rows), d


def topk_logit(d, methods):
    """Régression logistique : P(interaction dans le top 5 de la méthode)."""
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        print("  statsmodels absent : régression ignorée")
        return pd.DataFrame()
    x = d.copy()
    x["log_lag"] = np.log(x["lag"])
    preds = ["log_lag", "same_skill", "correct"]
    for col, new in [("hint_count", "indice"), ("attempt_count", "tentatives")]:
        if col in x:
            x[new] = (x[col] > (0 if col == "hint_count" else 1)).astype(float)
            preds.append(new)
    if "temps_long" in x:
        preds.append("temps_long")
    for a in ["frustration", "confusion", "ennui", "concentration"]:
        if a in x:
            x[a + "_z"] = (x[a] - x[a].mean()) / x[a].std()
            preds.append(a + "_z")
    rows = []
    for m in methods:
        x["rk"] = x.groupby("target_id")[m].transform(lambda s: s.abs().rank(ascending=False))
        x["top"] = (x["rk"] <= K).astype(int)
        sub = x.dropna(subset=preds + ["top"])
        try:
            fit = smf.logit("top ~ " + " + ".join(preds), sub).fit(
                disp=0, cov_type="cluster", cov_kwds={"groups": sub["target_id"]})
        except Exception as e:                                       # noqa: BLE001
            print(f"  régression {m} impossible : {e}")
            continue
        for v in preds:
            rows.append({"methode": m, "variable": v, "coef": fit.params[v],
                         "odds_ratio": np.exp(fit.params[v]), "p": fit.pvalues[v],
                         "n": int(fit.nobs)})
    return pd.DataFrame(rows)


def bkt_link(at, tg, methods, bkt):
    if bkt is None:
        return pd.DataFrame()
    rows = []
    t = tg.set_index("target_id")
    for m in methods:
        share = (at[f"rel_{m}"] * at["same_skill"]).groupby(at["target_id"]).sum() \
            / at.groupby("target_id")[f"rel_{m}"].sum()
        df = pd.DataFrame({"share": share}).join(t["skill_id"])
        df = df.join(bkt[["learn", "guess", "slip", "status"]], on="skill_id")
        df = df[(df["status"] == "interprétable") & df["share"].notna()]
        for p in ["learn", "guess", "slip"]:
            if len(df) >= 10:
                rho, pv = stats.spearmanr(df["share"], df[p])
                rows.append({"methode": m, "parametre_bkt": p, "spearman": rho, "p": pv,
                             "n_cibles": len(df)})
    return pd.DataFrame(rows)


def convergence(at, methods):
    rows = []
    for tid, g in at.groupby("target_id"):
        n = len(g)
        if n < K + 1:
            continue
        for a, b, role in PAIRS:
            if a not in methods or b not in methods:
                continue
            xa, xb = g[a].abs().to_numpy(), g[b].abs().to_numpy()
            if np.ptp(xa) == 0 or np.ptp(xb) == 0:
                continue
            rho = stats.spearmanr(xa, xb).statistic
            ta, tb = set(np.argsort(-xa)[:K]), set(np.argsort(-xb)[:K])
            rows.append({"target_id": tid, "paire": f"{a} / {b}", "role": role, "t": n,
                         "spearman": rho, "top5_commun": len(ta & tb) / K, "hasard": K / n})
    per = pd.DataFrame(rows)
    summ = []
    for (pair, role), g in per.groupby(["paire", "role"], sort=False):
        diff = g["top5_commun"] - g["hasard"]
        summ.append({"paire": pair, "role": role, "n_cibles": len(g),
                     "spearman_median": g["spearman"].median(),
                     "spearman_q1": g["spearman"].quantile(0.25),
                     "spearman_q3": g["spearman"].quantile(0.75),
                     "top5_commun_moyen": g["top5_commun"].mean(),
                     "top5_hasard_moyen": g["hasard"].mean(),
                     "p_wilcoxon_vs_hasard": stats.wilcoxon(diff).pvalue if diff.any() else 1.0})
    return per, pd.DataFrame(summ)


# --------------------------------------------------------------------------- figures
def fig_recency(tab, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in tab.columns:
        ax.plot(tab.index.astype(str), tab[m], marker="o", label=METHODS[m], color=COLORS[m])
    ax.axhline(1, ls="--", c="grey", lw=1)
    ax.set_xlabel("Ancienneté de l'interaction passée (nombre d'interactions avant la cible)")
    ax.set_ylabel("Importance relative (1 = uniforme)")
    ax.set_title("Récence : les interactions récentes pèsent-elles plus ?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_same_skill(ss, sg, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(ss))
    axes[0].bar(x - 0.2, ss["rel_meme_competence"], 0.4, label="même compétence", color="#2a9d8f")
    axes[0].bar(x + 0.2, ss["rel_autre_competence"], 0.4, label="autre compétence", color="#bbb")
    axes[0].axhline(1, ls="--", c="grey", lw=1)
    axes[0].set_xticks(x, [METHODS[m] for m in ss["methode"]], rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("Importance relative")
    axes[0].set_title("Compétence de l'interaction passée")
    axes[0].legend(fontsize=8)
    s = sg[sg["methode"] == "shap_dkt"] if "shap_dkt" in set(sg["methode"]) else sg
    lab = [f"{'même' if r.meme_competence else 'autre'} comp.\n{'réussite' if r.reussite_passee else 'échec'}"
           for r in s.itertuples()]
    axes[1].bar(range(len(s)), s["contribution_moyenne"],
                color=["#2a9d8f" if v > 0 else "#e76f51" for v in s["contribution_moyenne"]])
    axes[1].axhline(0, c="k", lw=0.8)
    axes[1].set_xticks(range(len(s)), lab, fontsize=8)
    axes[1].set_ylabel("Contribution moyenne à P(réussite)")
    axes[1].set_title(f"Sens de l'effet ({METHODS.get(s['methode'].iloc[0], '')})")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_behaviour(bh, out):
    b = bh[(bh["perimetre"] == "échecs passés") & bh["methode"].isin(["shap_dkt", "att1_sakt"])]
    if b.empty:
        return
    piv = b.pivot(index="variable", columns="methode", values="rapport")
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(piv) + 1.5))
    y = np.arange(len(piv))
    for i, m in enumerate(piv.columns):
        ax.barh(y + (i - 0.5) * 0.35, piv[m], 0.35, label=METHODS[m], color=COLORS[m])
    ax.axvline(1, c="k", lw=0.8)
    ax.set_yticks(y, piv.index, fontsize=8)
    ax.set_xlabel("Importance avec / sans la caractéristique (parmi les échecs passés)")
    ax.set_title("RQ2 : les échecs « marquants » pèsent-ils plus ?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_convergence(per, summ, out):
    pairs = list(summ["paire"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].boxplot([per.loc[per["paire"] == p, "spearman"].dropna() for p in pairs],
                    vert=False, tick_labels=[p.replace("_", " ") for p in pairs])
    axes[0].axvline(0, c="grey", ls="--")
    axes[0].set_xlabel("Corrélation de Spearman par cible")
    axes[0].set_title("Accord sur le classement des interactions")
    y = np.arange(len(pairs))
    axes[1].barh(y + 0.2, summ["top5_commun_moyen"], 0.4, label="observé", color="#2a6fdb")
    axes[1].barh(y - 0.2, summ["top5_hasard_moyen"], 0.4, label="hasard", color="#bbb")
    axes[1].set_yticks(y, [""] * len(pairs))
    axes[1].set_xlabel("Part du top 5 en commun")
    axes[1].set_title("Recouvrement du top 5")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="skillbuilder", choices=["all", "skillbuilder"])
    args = ap.parse_args()
    base = os.path.join("results", args.tag, "xai")
    out = os.path.join(base, "analysis")
    figs = os.path.join(base, "figures")
    os.makedirs(out, exist_ok=True)
    os.makedirs(figs, exist_ok=True)

    tg = pd.read_csv(os.path.join(base, "targets.csv"))
    at_all = pd.read_csv(os.path.join(base, "attributions.csv"))
    glob = tg.loc[tg["group"] == "global", "target_id"]
    at = at_all[at_all["target_id"].isin(glob)].copy()
    methods = [m for m in METHODS if m in at]
    at = relative(at, methods)
    print(f"{len(glob)} cibles globales, {len(at):,} interactions passées ; méthodes : {methods}")

    rec = recency(at, methods)
    ss = same_skill(at, methods)
    sg = signs(at, methods)
    print("Déroulement des interactions passées (données nettoyées)...")
    det = load_details(args.tag, uids=at["uid"].unique())
    bh, d = behaviour(at, det, methods)
    lg = topk_logit(d, [m for m in ["shap_dkt", "att1_sakt", "occ_dkt", "occ_sakt"] if m in methods])
    bk = bkt_link(at, tg, methods, bkt_params(args.tag))
    per, conv = convergence(at, methods)

    rec.to_csv(os.path.join(out, "recence.csv"))
    ss.to_csv(os.path.join(out, "meme_competence.csv"), index=False)
    sg.to_csv(os.path.join(out, "signes.csv"), index=False)
    bh.to_csv(os.path.join(out, "rq2_comportement.csv"), index=False)
    lg.to_csv(os.path.join(out, "rq2_regression_top5.csv"), index=False)
    bk.to_csv(os.path.join(out, "bkt_lien.csv"), index=False)
    per.to_csv(os.path.join(out, "rq3_par_cible.csv"), index=False)
    conv.to_csv(os.path.join(out, "rq3_convergence.csv"), index=False)

    fig_recency(rec, os.path.join(figs, "recence.png"))
    fig_same_skill(ss, sg, os.path.join(figs, "competence_et_signe.png"))
    fig_behaviour(bh, os.path.join(figs, "rq2_comportement.png"))
    if not conv.empty:
        fig_convergence(per, conv, os.path.join(figs, "rq3_convergence.png"))

    summary = {
        "n_cibles_globales": int(len(glob)),
        "recence_lag1": rec.iloc[0].round(3).to_dict(),
        "recence_32plus": rec.iloc[-1].round(3).to_dict(),
        "meme_competence": ss.set_index("methode").round(3).to_dict(orient="index"),
        "signe_attendu_meme_competence": sg[sg["meme_competence"] == 1]
        .groupby("methode")["signe_attendu"].mean().round(3).to_dict() if len(sg) else {},
        "rq3": conv.set_index("paire")[["spearman_median", "top5_commun_moyen",
                                        "top5_hasard_moyen", "p_wilcoxon_vs_hasard"]]
        .round(4).to_dict(orient="index") if len(conv) else {},
    }
    if "gap_dkt" in tg:
        summary["shap_dkt_ecart_additivite_median"] = round(float(tg["gap_dkt"].abs().median()), 5)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2, ensure_ascii=False,
              default=float)
    write_resume(summary, rec, ss, bh, conv, bk, os.path.join(out, "resume.md"))
    print("Analyses ->", out, "| figures ->", figs)


def _md(df, index=True):
    try:
        return df.to_markdown(index=index)
    except ImportError:                                  # tabulate absent
        return "```\n" + df.to_string(index=index) + "\n```"


def write_resume(s, rec, ss, bh, conv, bk, path):
    L = ["# Lot 4 - Résumé des analyses d'explicabilité", "",
         f"Cibles analysées (tirées au hasard dans le test) : {s['n_cibles_globales']}", "",
         "## Récence (importance relative, 1 = uniforme)", "", _md(rec.round(2)), "",
         "## Même compétence que la cible", "", _md(ss.round(3), False), ""]
    if len(bh):
        b = bh[bh["perimetre"] == "échecs passés"][["variable", "methode", "rel_avec", "rel_sans",
                                                     "rapport", "p_mannwhitney"]]
        L += ["## RQ2 - Échecs passés avec / sans la caractéristique", "",
              _md(b.round(4), False), ""]
    if len(bk):
        L += ["## Lien avec les paramètres BKT de la compétence cible", "",
              _md(bk.round(4), False), ""]
    if len(conv):
        L += ["## RQ3 - Convergence des méthodes", "",
              _md(conv.drop(columns=["spearman_q1", "spearman_q3"]).round(4), False), ""]
    open(path, "w").write("\n".join(L))


if __name__ == "__main__":
    main()
