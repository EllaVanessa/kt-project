"""
Lot 2 - Entraînement de la baseline BKT (pyBKT) et écriture des prédictions.

Pour chaque fold k : entraînement sur train_fold{k}, prédiction sur valid_fold{k}.
Pour le test : entraînement sur train_full, prédiction sur test.
BKT standard : un modèle par compétence, 4 paramètres (prior, learn, guess, slip).

Entrées  : data/pybkt/<tag>/*.csv (Lot 1), data/pykt/<tag>/*.csv (contrôle d'alignement)
Sorties  : results/<tag>/predictions/bkt_<split>.csv   (format commun, voir predictions.py)
           results/<tag>/bkt/params_<split>.csv        (paramètres par compétence)
           results/<tag>/bkt/run_<split>.json          (réglages, versions, contrôles)

Usage (depuis la racine du dépôt) :
  python src/models/bkt/train_bkt.py --tag skillbuilder              # 5 folds + test
  python src/models/bkt/train_bkt.py --tag all --splits test         # test seulement
"""
import argparse
import json
import os
import sys
import time
import warnings

# Racine du dépôt dans le chemin d'import (le script est lancé depuis src/models/bkt)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)

import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402
import sklearn                                                      # noqa: E402
from sklearn.metrics import roc_auc_score                           # noqa: E402

from src.evaluation import predictions as P                         # noqa: E402
from src.models.bkt.pybkt_compat import COMPILED, Model             # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)           # bruit de pyBKT/pandas


def load_pair(tag, split):
    """Fichiers pyBKT (entraînement, évaluation) d'un split."""
    d = os.path.join("data", "pybkt", tag)
    if split == "test":
        return (pd.read_csv(os.path.join(d, "train_full.csv")),
                pd.read_csv(os.path.join(d, "test.csv")))
    k = split.replace("fold", "")
    return (pd.read_csv(os.path.join(d, f"train_fold{k}.csv")),
            pd.read_csv(os.path.join(d, f"valid_fold{k}.csv")))


def params_table(model, train):
    """Paramètres par compétence, une ligne par compétence, avec le volume d'entraînement."""
    p = model.params().reset_index()
    wide = p.pivot_table(index="skill", columns="param", values="value", aggfunc="first")
    wide = wide.rename(columns={"prior": "prior", "learns": "learn",
                                "guesses": "guess", "slips": "slip", "forgets": "forget"})
    wide.index = wide.index.astype("int64")
    counts = train.groupby("skill_name").size().rename("n_train")
    counts.index = counts.index.astype("int64")
    out = wide.join(counts).reset_index().rename(columns={"skill": "skill_id"})
    return out[["skill_id", "n_train", "prior", "learn", "guess", "slip", "forget"]] \
        .sort_values("skill_id")


def run_split(tag, split, num_fits, seed):
    """Entraîne, prédit, contrôle et écrit les sorties d'un split ; renvoie le résumé."""
    t0 = time.time()
    train, evald = load_pair(tag, split)

    model = Model(seed=seed, num_fits=num_fits)                     # BKT standard (sans forget)
    model.fit(data=train)
    t_fit = time.time() - t0

    pred = model.predict(data=evald)                                 # même ordre que evald
    assert (pred["order_id"].values == evald["order_id"].values).all(), "ordre modifié"

    # Compétences absentes de l'entraînement : pyBKT renvoie 0,5 en silence -> exclues
    known = set(map(str, model.fit_model.keys()))
    is_known = evald["skill_name"].astype(str).isin(known).values

    out = pd.DataFrame({
        "uid": evald["user_id"].astype("int64").values,
        # rang dans la séquence complète : les lignes d'un élève sont dans l'ordre (Lot 1)
        "pos": evald.groupby("user_id").cumcount().values,
        "skill_id": evald["skill_name"].astype("int64").values,
        "y_true": evald["correct"].astype("int64").values,
        "y_prob": pred["correct_predictions"].astype(float).values,
    })[is_known]

    # Contrôle d'alignement avec pyKT : mêmes interactions, compétences et réponses
    ref_file = "test.csv" if split == "test" else "train_valid.csv"
    ref = P.explode_pykt(tag, ref_file)
    if split != "test":
        ref = ref[ref["fold"] == int(split.replace("fold", ""))]
    P.check_against_pykt(out, ref.drop(columns="fold", errors="ignore"), f"bkt_{split}")
    covered = len(out) / len(ref)                                     # part des interactions prédites

    path = P.save(out, tag, "bkt", split)
    res_dir = os.path.join("results", tag, "bkt")
    os.makedirs(res_dir, exist_ok=True)
    params_table(model, train).to_csv(os.path.join(res_dir, f"params_{split}.csv"),
                                      index=False, float_format="%.6f")

    summary = {
        "tag": tag, "split": split, "model": "bkt (pyBKT, standard, sans forget)",
        "pybkt_compiled": bool(COMPILED), "numpy": np.__version__,
        "scikit_learn": sklearn.__version__, "pandas": pd.__version__,
        "seed": seed, "num_fits": num_fits,
        "train_interactions": int(len(train)), "eval_interactions": int(len(evald)),
        "predicted_interactions": int(len(out)), "coverage_vs_pykt": round(covered, 6),
        "unseen_skill_interactions": int((~is_known).sum()),
        "unseen_skills": sorted(set(evald.loc[~is_known, "skill_name"].astype(int))),
        "skills_fitted": len(known), "fit_seconds": round(t_fit, 1),
        "auc_quick_check": round(float(roc_auc_score(out["y_true"], out["y_prob"])), 4),
        "predictions_file": path,
    }
    with open(os.path.join(res_dir, f"run_{split}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Baseline BKT (pyBKT) - Lot 2")
    ap.add_argument("--tag", required=True, choices=["all", "skillbuilder"])
    ap.add_argument("--splits", nargs="+", default=P.SPLITS, choices=P.SPLITS)
    ap.add_argument("--num-fits", type=int, default=5, help="initialisations aléatoires par compétence")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not COMPILED:
        print("ATTENTION : pyBKT tourne en pur Python (lent, paramètres non comparables). "
              "Voir README, section Versions.")

    for split in args.splits:
        s = run_split(args.tag, split, args.num_fits, args.seed)
        print(f"[{args.tag} | {split}] {s['predicted_interactions']:,} interactions prédites "
              f"(couverture {s['coverage_vs_pykt']:.6f}, interactions de compétences inconnues : "
              f"{s['unseen_skill_interactions']}) | AUC {s['auc_quick_check']:.4f} | "
              f"{s['fit_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
