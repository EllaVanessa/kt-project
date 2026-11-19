"""
Lot 2 - Évaluation comparative commune (BKT, DKT, SAKT) sur des interactions alignées.

Pour une version (<tag>) :
  1. validation croisée : métriques par fold, puis moyenne ± écart-type ; comparaisons
     deux à deux par tests appariés sur les folds (t-test et Wilcoxon, corrigés par Holm),
     comme le demande le cahier des charges ;
  2. test : métriques, intervalles de confiance à 95 % (bootstrap par élève) ;
  3. comparaisons deux à deux sur le test : différence d'AUC, IC, p-valeur bootstrap
     corrigée par Holm (principal) et test de DeLong (secondaire) ;
  4. courbes ROC du test.

Sorties : results/<tag>/eval/{metrics_folds, metrics_cv, comparisons_cv, metrics_test,
          comparisons_test}.csv, coverage.json, roc_test.png
          (comparisons_* seulement à partir de deux modèles)

Usage (depuis la racine du dépôt) :
  python src/evaluation/run_evaluation.py --tag skillbuilder             # modèles disponibles
  python src/evaluation/run_evaluation.py --tag all --models bkt dkt --n-boot 2000
"""
import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)                                            # imports src.*

import matplotlib                                                   # noqa: E402
matplotlib.use("Agg")                                               # écriture de fichiers seulement
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402
from sklearn.metrics import roc_curve                               # noqa: E402

from src.evaluation import predictions as P                         # noqa: E402
from src.evaluation import stats as S                               # noqa: E402
from src.evaluation.align import align, available_models            # noqa: E402
from src.evaluation.metrics import scores                           # noqa: E402

FOLDS = [f"fold{k}" for k in range(5)]


NAIVE = "naif"                                                      # référence : prédiction constante


def naive_scores(y, train_rate):
    """Référence naïve : prédit pour tous le taux de réussite de l'entraînement.

    AUC = 0,5 par construction ; l'accuracy est celle de la classe majoritaire, et la
    log loss celle d'un modèle qui ne connaît que le taux de réussite moyen.
    """
    return scores(y, np.full(len(y), train_rate))


def evaluate_folds(tag, models, tv):
    """Métriques par fold sur les interactions communes aux modèles, plus la référence naïve."""
    rows, coverage = [], {}
    for split in FOLDS:
        if any(split not in _splits(tag, m) for m in models):
            continue                                                # fold incomplet : ignoré
        data, cov = align(tag, models, split)
        coverage[split] = cov
        for m in models:
            rows.append({"model": m, "fold": split, "n": len(data),
                         **scores(data["y_true"], data[f"p_{m}"])})
        rate = tv.loc[tv["fold"] != int(split[-1]), "y_true"].mean()   # taux des 4 autres folds
        rows.append({"model": NAIVE, "fold": split, "n": len(data),
                     **naive_scores(data["y_true"], rate)})
    return pd.DataFrame(rows), coverage


def compare_folds(folds, models):
    """Comparaisons deux à deux sur les folds : différence moyenne, t-test apparié, Wilcoxon, Holm."""
    rows = []
    for metric in ["auc", "accuracy", "log_loss"]:
        wide = folds.pivot(index="fold", columns="model", values=metric)   # une ligne par fold
        block = []
        for i, a in enumerate(models):
            for b in models[i + 1:]:
                d = wide[a] - wide[b]
                p_t, p_w = S.paired_folds(wide[a], wide[b])
                block.append({"metric": metric, "model_a": a, "model_b": b, "n_folds": len(d),
                              "diff_mean": d.mean(), "diff_std": d.std(),
                              "p_ttest": p_t, "p_wilcoxon": p_w})
        block = pd.DataFrame(block)
        for col in ["p_ttest", "p_wilcoxon"]:                     # Holm au sein de chaque métrique
            block[f"{col}_holm"] = S.holm(block[col].fillna(1.0))
        rows.append(block)
    return pd.concat(rows, ignore_index=True)


def _splits(tag, model):
    """Splits disponibles pour un modèle."""
    d = os.path.join("results", tag, "predictions")
    return {f[len(model) + 1:-4] for f in os.listdir(d) if f.startswith(model + "_")}


def roc_figure(data, models, out):
    """Courbes ROC du test, une par modèle."""
    fig, ax = plt.subplots(figsize=(5, 5))
    for m in models:
        fpr, tpr, _ = roc_curve(data["y_true"], data[f"p_{m}"])
        ax.plot(fpr, tpr, label=f"{m.upper()} (AUC {scores(data['y_true'], data[f'p_{m}'])['auc']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)                # hasard
    ax.set(xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs",
           title="Courbes ROC — jeu de test")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Évaluation comparative - Lot 2")
    ap.add_argument("--tag", required=True, choices=["all", "skillbuilder"])
    ap.add_argument("--models", nargs="+", help="par défaut : tous ceux qui ont un fichier test")
    ap.add_argument("--n-boot", type=int, default=1000, help="tirages du bootstrap par élève")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    models = args.models or available_models(args.tag, "test")
    if not models:
        raise SystemExit(f"Aucune prédiction de test dans results/{args.tag}/predictions/")
    out_dir = os.path.join("results", args.tag, "eval")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Validation croisée
    tv = P.explode_pykt(args.tag, "train_valid.csv")[["fold", "y_true"]]   # pour la référence naïve
    folds, coverage = evaluate_folds(args.tag, models, tv)
    if not folds.empty:
        folds.to_csv(os.path.join(out_dir, "metrics_folds.csv"), index=False, float_format="%.6f")
        cv = folds.groupby("model")[["auc", "accuracy", "log_loss"]].agg(["mean", "std"])
        cv.columns = [f"{a}_{b}" for a, b in cv.columns]
        cv.insert(0, "n_folds", folds.groupby("model").size())
        cv.reindex(models + [NAIVE]).to_csv(os.path.join(out_dir, "metrics_cv.csv"), float_format="%.6f")
        if len(models) > 1:                                         # tests appariés sur les folds
            comp_cv = compare_folds(folds, models)
            comp_cv.to_csv(os.path.join(out_dir, "comparisons_cv.csv"), index=False, float_format="%.6g")

    # 2. Test : métriques et intervalles de confiance (bootstrap par élève)
    test, coverage["test"] = align(args.tag, models, "test")
    ic, diffs = S.bootstrap(test, models, args.n_boot, args.seed)
    rows = []
    for m in models:
        s = scores(test["y_true"], test[f"p_{m}"])
        rows.append({"model": m, "n": len(test), "n_students": test["uid"].nunique(),
                     **{k: s[k] for k in s},
                     **{f"{k}_ci_low": ic[m][k][0] for k in s},
                     **{f"{k}_ci_high": ic[m][k][1] for k in s}})
    rate = tv["y_true"].mean()                                      # taux de tout l'entraînement
    rows.append({"model": NAIVE, "n": len(test), "n_students": test["uid"].nunique(),
                 **naive_scores(test["y_true"], rate)})             # pas d'IC : constante
    metrics_test = pd.DataFrame(rows)
    metrics_test.to_csv(os.path.join(out_dir, "metrics_test.csv"), index=False, float_format="%.6f")

    # 3. Comparaisons deux à deux sur l'AUC du test
    if len(models) > 1:
        comp = []
        for (a, b), d in diffs.items():
            auc_a, auc_b, diff, p_dl = S.delong(test["y_true"], test[f"p_{a}"], test[f"p_{b}"])
            comp.append({"model_a": a, "model_b": b, "auc_diff": diff,
                         "ci_low": float(np.percentile(d, 2.5)),
                         "ci_high": float(np.percentile(d, 97.5)),
                         "p_bootstrap": S.bootstrap_pvalue(d), "p_delong": p_dl})
        comp = pd.DataFrame(comp)
        comp["p_bootstrap_holm"] = S.holm(comp["p_bootstrap"])
        comp.to_csv(os.path.join(out_dir, "comparisons_test.csv"), index=False, float_format="%.6g")

    # 4. Courbes ROC et couverture
    roc_figure(test, models, os.path.join(out_dir, "roc_test.png"))
    with open(os.path.join(out_dir, "coverage.json"), "w", encoding="utf-8") as f:
        json.dump({"models": models, "n_boot": args.n_boot, "seed": args.seed,
                   "coverage": coverage}, f, indent=2)

    # Résumé à l'écran
    pd.set_option("display.width", 140)
    if not folds.empty:
        print("Validation croisée (moyenne ± écart-type) :")
        for m in models + [NAIVE]:
            f = folds[folds["model"] == m]
            print(f"  {m:5} AUC {f['auc'].mean():.4f} ± {f['auc'].std():.4f} | "
                  f"accuracy {f['accuracy'].mean():.4f} ± {f['accuracy'].std():.4f} | "
                  f"log loss {f['log_loss'].mean():.4f} ± {f['log_loss'].std():.4f} | {len(f)} folds")
        if len(models) > 1:
            print("Comparaisons sur les folds (AUC, tests appariés, Holm) :")
            for _, r in comp_cv[comp_cv["metric"] == "auc"].iterrows():
                print(f"  {r['model_a']} - {r['model_b']} : {r['diff_mean']:+.4f} ± {r['diff_std']:.4f} | "
                      f"p t apparié {r['p_ttest_holm']:.3g} | p Wilcoxon {r['p_wilcoxon_holm']:.3g}")
    print(f"Test ({len(test):,} interactions, {test['uid'].nunique():,} élèves, IC 95 % par élève) :")
    for _, r in metrics_test.iterrows():
        ci = (f"[{r['auc_ci_low']:.4f} ; {r['auc_ci_high']:.4f}]" if r["model"] != NAIVE
              else "(référence constante)")
        print(f"  {r['model']:5} AUC {r['auc']:.4f} {ci} | "
              f"accuracy {r['accuracy']:.4f} | log loss {r['log_loss']:.4f}")
    if len(models) > 1:
        print("Comparaisons (AUC, test) :")
        for _, r in comp.iterrows():
            print(f"  {r['model_a']} - {r['model_b']} : {r['auc_diff']:+.4f} "
                  f"[{r['ci_low']:+.4f} ; {r['ci_high']:+.4f}] | p bootstrap (Holm) "
                  f"{r['p_bootstrap_holm']:.3g} | p DeLong {r['p_delong']:.3g}")
    print("Sorties :", out_dir)


if __name__ == "__main__":
    main()
