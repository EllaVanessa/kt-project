"""
Lot 2 - Alignement des prédictions de plusieurs modèles sur les mêmes interactions.

Le cahier exige que BKT et les modèles profonds soient évalués « sur exactement les
mêmes étudiants et les mêmes interactions ». On garde donc l'intersection des clés
(uid, pos) prédites par tous les modèles, et on vérifie qu'ils s'accordent sur la
compétence et la réponse observée de chaque interaction.
"""
import os

import pandas as pd

from src.evaluation import predictions as P


def available_models(tag, split, root="results"):
    """Modèles ayant un fichier de prédictions pour ce split (ordre : bkt, dkt, sakt, autres)."""
    d = os.path.join(root, tag, "predictions")
    if not os.path.isdir(d):
        return []
    found = sorted({f[: -len(f"_{split}.csv")] for f in os.listdir(d) if f.endswith(f"_{split}.csv")})
    rank = {"bkt": 0, "dkt": 1, "sakt": 2}
    return sorted(found, key=lambda m: (rank.get(m, 9), m))


def align(tag, models, split, root="results"):
    """Jeu aligné (uid, pos, skill_id, y_true, p_<modèle>...) et rapport de couverture."""
    merged, coverage = None, {}
    for m in models:
        df = P.load(tag, m, split, root).rename(columns={"y_prob": f"p_{m}"})
        coverage[m] = {"predicted": int(len(df))}
        if merged is None:
            merged = df
            continue
        merged = merged.merge(df, on=["uid", "pos"], how="inner", suffixes=("", f"_{m}"))
        # Les modèles doivent désigner la même interaction : même compétence, même réponse
        for col in ["skill_id", "y_true"]:
            bad = int((merged[col] != merged[f"{col}_{m}"]).sum())
            if bad:
                raise ValueError(f"{split} : {bad} interactions où {m} n'a pas le même {col}")
            merged = merged.drop(columns=f"{col}_{m}")
    for m in models:
        coverage[m]["kept"] = int(len(merged))
        coverage[m]["kept_share"] = round(len(merged) / coverage[m]["predicted"], 6)
    return merged.sort_values(["uid", "pos"]).reset_index(drop=True), coverage
