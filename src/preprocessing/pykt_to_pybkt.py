"""
Lot 1 - Export du découpage pyKT au format pyBKT (alignement des données).

pyKT fait lui-même le split par étudiant (20 % test + 5 folds). Pour que BKT
soit évalué sur EXACTEMENT les mêmes étudiants et interactions, on reconstruit
les données pyBKT à partir des fichiers produits par pyKT, plutôt que de refaire
un split séparé.

Entrées (produites par `python data_preprocess.py --dataset_name=assist2012`) :
  data/pykt/assist2012/train_valid.csv   (une ligne par étudiant, colonne `fold`)
  data/pykt/assist2012/test.csv
Sorties :
  data/pybkt/train_fold{k}.csv / valid_fold{k}.csv   pour k = 0..4
  data/pybkt/train_full.csv, data/pybkt/test.csv
  results/alignment_check.json

Format pyBKT : colonnes user_id, skill_name, correct, order_id.
"""
import argparse
import json
import os

import pandas as pd


def explode(df):
    """Une ligne par étudiant (listes séparées par des virgules) -> une ligne par interaction."""
    rows = []
    for _, r in df.iterrows():
        concepts = str(r["concepts"]).split(",")
        responses = str(r["responses"]).split(",")
        if len(concepts) != len(responses):
            raise ValueError(f"Longueurs incohérentes pour l'étudiant {r['uid']}")
        for i, (c, y) in enumerate(zip(concepts, responses)):
            if y == "-1":  # padding éventuel
                continue
            rows.append((r["uid"], c, int(y), i, r.get("fold", -1)))
    return pd.DataFrame(rows, columns=["user_id", "skill_name", "correct", "pos", "fold"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pykt-dir", default="data/pykt/assist2012")
    ap.add_argument("--out-dir", default="data/pybkt")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tv_path = os.path.join(args.pykt_dir, "train_valid.csv")
    te_path = os.path.join(args.pykt_dir, "test.csv")
    for p in (tv_path, te_path):
        if not os.path.exists(p):
            raise SystemExit(f"Fichier introuvable : {p}\n"
                             "Lancer d'abord le prétraitement pyKT et vérifier les noms "
                             "des fichiers produits dans ce dossier.")

    tv = explode(pd.read_csv(tv_path))
    te = explode(pd.read_csv(te_path))

    # order_id global et croissant (requis par pyBKT pour l'ordre des interactions)
    for d in (tv, te):
        d["order_id"] = range(len(d))

    cols = ["order_id", "user_id", "skill_name", "correct"]
    for k in sorted(tv["fold"].unique()):
        tv[tv["fold"] != k][cols].to_csv(os.path.join(args.out_dir, f"train_fold{k}.csv"), index=False)
        tv[tv["fold"] == k][cols].to_csv(os.path.join(args.out_dir, f"valid_fold{k}.csv"), index=False)
    tv[cols].to_csv(os.path.join(args.out_dir, "train_full.csv"), index=False)
    te[cols].to_csv(os.path.join(args.out_dir, "test.csv"), index=False)

    # Vérifications d'alignement
    users_tv, users_te = set(tv["user_id"]), set(te["user_id"])
    check = {
        "students_train_valid": len(users_tv),
        "students_test": len(users_te),
        "students_overlap_train_test": len(users_tv & users_te),   # doit valoir 0
        "interactions_train_valid": int(len(tv)),
        "interactions_test": int(len(te)),
        "interactions_per_fold": {int(k): int(v) for k, v in tv["fold"].value_counts().sort_index().items()},
        "skills_in_test_not_in_train": len(set(te["skill_name"]) - set(tv["skill_name"])),
    }
    with open("results/alignment_check.json", "w", encoding="utf-8") as f:
        json.dump(check, f, indent=2)
    print(json.dumps(check, indent=2))
    assert check["students_overlap_train_test"] == 0, "Fuite : étudiants présents en train ET en test"
    print("\nAlignement OK. Fichiers écrits dans", args.out_dir)


if __name__ == "__main__":
    main()
