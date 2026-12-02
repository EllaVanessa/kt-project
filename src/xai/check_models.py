"""
Lot 4 - Contrôle préalable : les modèles sauvegardés par le Lot 3 sont-ils bien ceux évalués ?

Recharge results/<tag>/{dkt,sakt}/best_model, prédit tout le jeu de test avec les fonctions
du Lot 4 (src/xai/models.py) et compare :
  - l'AUC obtenue à celle du tableau du Lot 2 (results/<tag>/eval/metrics_test.csv) ;
  - les prédictions, interaction par interaction, à celles du Lot 3
    (results/<tag>/predictions/<modèle>_test.csv) : corrélation et écart moyen.
Le Lot 3 a ré-entraîné les modèles pour les sauvegarder (save_best_models.py, même graine,
même configuration) : de petits écarts sont possibles, de gros écarts signalent un problème
(mauvaise configuration, mauvais fichier).

Usage : python src/xai/check_models.py --tag skillbuilder
"""
import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score          # noqa: E402

from src.xai.data import load_chunks                                # noqa: E402
from src.xai.models import load_model, predict_chunk               # noqa: E402


def predict_all(model, chunks):
    rows = []
    for ch in chunks.itertuples():
        if ch.length < 2:
            continue
        p = predict_chunk(model, ch.c, ch.r)
        pos = ch.start + np.arange(1, ch.length)
        rows.append(pd.DataFrame({"uid": ch.uid, "pos": pos, "y_true": ch.r[1:], "p": p}))
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="skillbuilder", choices=["all", "skillbuilder"])
    args = ap.parse_args()
    chunks = load_chunks(args.tag)
    ref_metrics = os.path.join("results", args.tag, "eval", "metrics_test.csv")
    ref = pd.read_csv(ref_metrics).set_index("model") if os.path.exists(ref_metrics) else None
    report = {}
    for name in ["dkt", "sakt"]:
        pred = predict_all(load_model(args.tag, name), chunks)
        auc = roc_auc_score(pred["y_true"], pred["p"])
        acc = accuracy_score(pred["y_true"], pred["p"] >= 0.5)
        r = {"n": len(pred), "auc_lot4": round(auc, 4), "accuracy_lot4": round(acc, 4)}
        if ref is not None and name in ref.index:
            r["auc_lot2_tableau"] = round(float(ref.loc[name, "auc"]), 4)
        lot3 = os.path.join("results", args.tag, "predictions", f"{name}_test.csv")
        if os.path.exists(lot3):
            m = pred.merge(pd.read_csv(lot3), on=["uid", "pos"], suffixes=("", "_lot3"))
            r["n_communes"] = len(m)
            r["correlation_lot3"] = round(float(np.corrcoef(m["p"], m["y_prob"])[0, 1]), 4)
            r["ecart_moyen_lot3"] = round(float((m["p"] - m["y_prob"]).abs().mean()), 4)
        report[name] = r
        print(name, r)
    out = os.path.join("results", args.tag, "xai")
    os.makedirs(out, exist_ok=True)
    json.dump(report, open(os.path.join(out, "check_models.json"), "w"), indent=2)
    print("-> results/%s/xai/check_models.json" % args.tag)


if __name__ == "__main__":
    main()
