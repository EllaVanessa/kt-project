"""
Lot 1 - Prétraitement pyKT : séquences + découpage par étudiant (test 20 % + 5 folds).

On appelle directement les fonctions de pyKT (pas son script examples/), ce qui
permet de choisir nos propres chemins et de traiter les deux versions.

Entrée  : data/processed/<tag>/assist2012_clean.csv   (produit par clean.py)
Sorties : data/pykt/<tag>/   train_valid.csv, train_valid_sequences.csv,
                             test.csv, test_sequences.csv, test_window_sequences.csv,
                             keyid2idx.json, data_config.json
Le calcul se fait sur le disque local de Colab (rapide), puis les fichiers sont
copiés sur le Drive.

Usage : python src/preprocessing/run_pykt_split.py --tag all
        python src/preprocessing/run_pykt_split.py --tag skillbuilder
"""
import argparse
import json
import os
import shutil

import sys
import types

import pandas as pd

# pyKT importe par erreur `from turtle import forward` (module graphique inutile ici),
# qui plante sur les machines sans interface graphique : on fournit un module factice.
try:
    import turtle  # noqa: F401
except Exception:
    sys.modules["turtle"] = types.SimpleNamespace(forward=lambda *a, **k: None)

from pykt.preprocess.split_datasets import main as split_concept  # noqa: E402

PYKT_COLS = ["user_id", "skill_id", "start_time", "problem_id", "correct", "ms_first_response"]


def write_data_txt(df, path):
    """Équivalent de pykt.preprocess.assist2012_preprocess.read_data_from_csv.

    La version de pyKT est incompatible avec pandas >= 2 (elle écrit l'identifiant
    étudiant sous la forme "(1000,)"). Format écrit : 6 lignes par étudiant
      uid,longueur / problèmes / compétences / réponses / timestamps (ms) / temps de réponse
    """
    df = df.copy()
    df["tmp_index"] = range(len(df))
    df["start_timestamp"] = (df["start_time"].astype("int64") // 10**6).astype("int64")
    df = df.sort_values(["user_id", "start_timestamp", "tmp_index"], kind="mergesort")
    with open(path, "w") as f:
        for user, g in df.groupby("user_id", sort=False):
            f.write(f"{user},{len(g)}\n")
            for col in ["problem_id", "skill_id", "correct", "start_timestamp", "ms_first_response"]:
                f.write(",".join(str(x) for x in g[col].tolist()) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=["all", "skillbuilder", "all_sample"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--work-dir", default="/content/pykt_work")
    args = ap.parse_args()

    src = os.path.join(args.data_dir, "processed", args.tag, "assist2012_clean.csv")
    out = os.path.join(args.data_dir, "pykt", args.tag)
    work = os.path.join(args.work_dir, args.tag)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    os.makedirs(out, exist_ok=True)

    # 1. Charger les colonnes utiles des données nettoyées
    df = pd.read_csv(src, usecols=PYKT_COLS, low_memory=False)
    df["start_time"] = pd.to_datetime(df["start_time"], format="ISO8601")
    df["ms_first_response"] = df["ms_first_response"].fillna(-1).astype("int64")
    for c in ["user_id", "skill_id", "problem_id", "correct"]:
        df[c] = df[c].astype("int64")
    print(f"Entrée pyKT : {len(df):,} interactions, {df['user_id'].nunique():,} étudiants")

    # 2. Construire une séquence par étudiant (fichier data.txt, format pyKT)
    data_txt = os.path.join(work, "data.txt")
    write_data_txt(df, data_txt)
    del df

    # 3. Découpage par étudiant + séquences de longueur max 200
    configf = os.path.join(work, "data_config.json")
    open(configf, "w").close()  # pyKT attend un fichier de config existant
    split_concept(work, data_txt, f"assist2012_{args.tag}", configf,
                  min_seq_len=3, maxlen=200, kfold=5)

    # 4. Le fichier de config pointe vers le dossier de travail local : on le
    #    redirige vers le dossier final (data/pykt/<tag>, relié au Drive)
    with open(configf) as fin:
        cfg = json.load(fin)
    for v in cfg.values():
        v["dpath"] = os.path.abspath(out)
    with open(configf, "w") as fout:
        json.dump(cfg, fout, indent=4)

    # 5. Copier les résultats sur le Drive
    for f in sorted(os.listdir(work)):
        shutil.copy2(os.path.join(work, f), os.path.join(out, f))
        print("copié :", os.path.join(out, f))


if __name__ == "__main__":
    main()
