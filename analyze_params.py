"""
Lot 2 - Analyse des paramètres BKT par compétence (prior, learn, guess, slip).

Classe chaque compétence du modèle final (entraîné sur train_full) :
  dégénérée     guess >= 0,5 ou slip >= 0,5 (Baker, Corbett & Aleven, 2008) :
                les paramètres contredisent le sens du modèle
  rare          moins de 100 interactions d'entraînement : estimation peu fiable
  interprétable ni dégénérée ni rare : seule catégorie analysée pédagogiquement
et mesure la stabilité de chaque paramètre entre les 5 folds (écart-type), indicateur
d'identifiabilité : un paramètre qui varie beaucoup d'un fold à l'autre est mal déterminé.

Entrées : results/<tag>/bkt/params_test.csv et params_fold{0..4}.csv (train_bkt.py)
          data/pybkt/<tag>/train_full.csv (taux de réussite par compétence)
          data/pykt/<tag>/keyid2idx.json + data/processed/<tag>/assist2012_clean.csv (noms)
Sorties : results/<tag>/bkt/analysis/params_annotated.csv, summary.json,
          params_distributions.png, guess_slip.png

Usage (depuis la racine du dépôt) : python src/models/bkt/analyze_params.py --tag skillbuilder
"""
import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)

import matplotlib                                                   # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import pandas as pd                                                 # noqa: E402

PARAMS = ["prior", "learn", "guess", "slip"]
RARE_MIN = 100                                                      # interactions d'entraînement
UNSTABLE_STD = 0.10                                                 # écart-type entre folds


def skill_names(tag):
    """Nom réel de chaque compétence, indexé par l'identifiant pyKT (None si indisponible)."""
    try:
        concepts = json.load(open(os.path.join("data", "pykt", tag, "keyid2idx.json")))["concepts"]
        clean = pd.read_csv(os.path.join("data", "processed", tag, "assist2012_clean.csv"),
                            usecols=["skill_id", "skill"]).drop_duplicates("skill_id")
    except (FileNotFoundError, ValueError, KeyError):
        return None
    # skill_id peut être écrit « 8 » ou « 8.0 » selon les fichiers : on normalise en entier
    orig_of = {int(float(k)): v for k, v in concepts.items()}       # id d'origine -> id pyKT
    clean["skill_id"] = clean["skill_id"].astype(float).astype(int)
    clean["pykt_id"] = clean["skill_id"].map(orig_of)
    clean = clean.dropna(subset=["pykt_id"]).astype({"pykt_id": int})
    # Certaines compétences n'ont pas de nom dans les données brutes : on l'indique clairement
    clean["skill"] = clean["skill"].astype("string").str.strip()
    missing = clean["skill"].isna() | (clean["skill"] == "")
    clean.loc[missing, "skill"] = "(sans nom, id " + clean.loc[missing, "skill_id"].astype(str) + ")"
    return clean.set_index("pykt_id")[["skill_id", "skill"]] \
        .rename(columns={"skill_id": "skill_id_orig", "skill": "skill_name"})


def fold_stability(tag):
    """Écart-type de chaque paramètre entre les folds disponibles, par compétence."""
    d = os.path.join("results", tag, "bkt")
    folds = [pd.read_csv(os.path.join(d, f"params_fold{k}.csv")).assign(fold=k)
             for k in range(5) if os.path.exists(os.path.join(d, f"params_fold{k}.csv"))]
    if len(folds) < 2:
        return None
    allf = pd.concat(folds)
    std = allf.groupby("skill_id")[PARAMS].std().add_suffix("_std_folds")
    std["n_folds"] = allf.groupby("skill_id").size()
    return std


def figures(df, out_dir):
    """Distributions des paramètres et plan guess-slip, pour le rapport."""
    ok = df[df["status"] == "interprétable"]
    fig, axes = plt.subplots(2, 2, figsize=(8, 6))
    for ax, p in zip(axes.ravel(), PARAMS):
        ax.hist(df[p], bins=20, range=(0, 1), color="lightgrey", label="toutes")
        ax.hist(ok[p], bins=20, range=(0, 1), color="tab:blue", label="interprétables")
        ax.set_title(p)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Paramètres BKT par compétence (modèle final)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "params_distributions.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.axvspan(0.5, 1, color="red", alpha=0.07)                     # zone dégénérée (guess >= 0,5)
    ax.axhspan(0.5, 1, color="red", alpha=0.07)                     # zone dégénérée (slip >= 0,5)
    colors = {"interprétable": "tab:blue", "dégénérée": "tab:red", "rare": "tab:grey"}
    for status, g in df.groupby("status"):
        ax.scatter(g["guess"], g["slip"], s=8 + 40 * g["n_train"] / df["n_train"].max(),
                   c=colors.get(status, "k"), alpha=0.7, label=f"{status} ({len(g)})")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="guess", ylabel="slip",
           title="Guess et slip par compétence (taille : volume)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "guess_slip.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Analyse des paramètres BKT - Lot 2")
    ap.add_argument("--tag", required=True, choices=["all", "skillbuilder"])
    args = ap.parse_args()
    res = os.path.join("results", args.tag, "bkt")
    out_dir = os.path.join(res, "analysis")
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(os.path.join(res, "params_test.csv")).set_index("skill_id")
    train = pd.read_csv(os.path.join("data", "pybkt", args.tag, "train_full.csv"))
    df["success_rate"] = train.groupby("skill_name")["correct"].mean()   # réussite observée

    # Classement des compétences (une compétence rare n'est pas comptée comme dégénérée)
    df["degenerate"] = (df["guess"] >= 0.5) | (df["slip"] >= 0.5)
    df["rare"] = df["n_train"] < RARE_MIN
    df["status"] = "interprétable"
    df.loc[df["degenerate"], "status"] = "dégénérée"
    df.loc[df["rare"], "status"] = "rare"
    df["beck_violation"] = df["guess"] + df["slip"] >= 1             # contrainte de Beck : G + S < 1

    stab = fold_stability(args.tag)
    if stab is not None:
        df = df.join(stab)
        df["unstable"] = df[[f"{p}_std_folds" for p in PARAMS]].max(axis=1) > UNSTABLE_STD
    names = skill_names(args.tag)
    if names is not None:
        df = df.join(names)
    df.reset_index().to_csv(os.path.join(out_dir, "params_annotated.csv"), index=False,
                            float_format="%.6f")

    # Résumé chiffré
    ok = df[df["status"] == "interprétable"]
    total = df["n_train"].sum()
    label = "skill_name" if "skill_name" in df else "n_train"

    def top(col, ascending, k=5):
        """Compétences interprétables extrêmes pour un paramètre (pour le rapport)."""
        t = ok.sort_values(col, ascending=ascending).head(k)
        return [{"skill_id": int(i), "name": (str(r[label]) if label == "skill_name" else None),
                 col: round(float(r[col]), 3), "n_train": int(r["n_train"])} for i, r in t.iterrows()]

    summary = {
        "tag": args.tag, "skills": int(len(df)),
        "by_status": {s: {"skills": int((df["status"] == s).sum()),
                          "train_share": round(float(df.loc[df["status"] == s, "n_train"].sum() / total), 4)}
                      for s in ["interprétable", "dégénérée", "rare"]},
        "degenerate_including_rare": int(df["degenerate"].sum()),
        "beck_violations": int(df["beck_violation"].sum()),
        "corbett_anderson_bounds_ok": int(((df["guess"] < 0.3) & (df["slip"] < 0.1)).sum()),
        "unstable_across_folds": (int(df["unstable"].sum()) if "unstable" in df else None),
        "unstable_by_status": ({s: int(df.loc[df["status"] == s, "unstable"].sum())
                                for s in ["interprétable", "dégénérée", "rare"]}
                               if "unstable" in df else None),
        "spearman_guess_vs_slip": round(float(ok["guess"].corr(ok["slip"], method="spearman")), 3),
        "interpretable_medians": {p: round(float(ok[p].median()), 3) for p in PARAMS},
        "interpretable_iqr": {p: [round(float(ok[p].quantile(.25)), 3), round(float(ok[p].quantile(.75)), 3)]
                              for p in PARAMS},
        "spearman_prior_vs_success": round(float(ok["prior"].corr(ok["success_rate"], method="spearman")), 3),
        "lowest_prior": top("prior", True), "highest_learn": top("learn", False),
        "highest_slip": top("slip", False),
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    figures(df, out_dir)

    b = summary["by_status"]
    print(f"[{args.tag}] {len(df)} compétences | interprétables {b['interprétable']['skills']} "
          f"({b['interprétable']['train_share']:.1%} des interactions) | dégénérées "
          f"{b['dégénérée']['skills']} | rares {b['rare']['skills']} | instables entre folds "
          f"{summary['unstable_across_folds']} (dont interprétables : "
          f"{(summary['unstable_by_status'] or {}).get('interprétable')})")
    print("Médianes (interprétables) :", summary["interpretable_medians"])
    print("Sorties :", out_dir)


if __name__ == "__main__":
    main()
