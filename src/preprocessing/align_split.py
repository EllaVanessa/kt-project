"""
Lot 1 - Aligner le découpage d'une version sur celui d'une version de référence.

Problème corrigé : run_pykt_split.py découpe chaque version indépendamment
(pyKT mélange les élèves avec random_state=1024 sur des tableaux différents),
donc un même élève peut être en test dans `skillbuilder` et en entraînement
dans `all`. Ce script réattribue à chaque élève de <tag> le rôle (test ou
fold k) qu'il a dans <ref>, puis régénère les fichiers de séquences avec les
fonctions de pyKT, exactement comme pykt.preprocess.split_datasets.main.

Les identifiants renumérotés (keyid2idx.json) et data_config.json ne changent
pas : seuls train_valid*.csv et test*.csv sont réécrits.

Usage (après run_pykt_split.py pour les deux versions) :
  python src/preprocessing/align_split.py --tag skillbuilder --ref all
  python src/preprocessing/pykt_to_pybkt.py --tag skillbuilder   # à relancer

Auteur : Yao Landry DOSSAH (revue du lot 1, 16/11/2026).
"""
import argparse
import json
import os
import sys
import types

import pandas as pd

# Même contournement que run_pykt_split.py : pyKT importe `turtle` sans raison.
try:
    import turtle  # noqa: F401
except Exception:
    sys.modules["turtle"] = types.SimpleNamespace(forward=lambda *a, **k: None)

from pykt.preprocess.split_datasets import (  # noqa: E402
    ALL_KEYS, generate_sequences, generate_window_sequences,
    generate_question_sequences, get_inter_qidx,
)


def roles(pykt_dir):
    """{user_id d'origine : 'test' ou numéro de fold} pour une version."""
    path = os.path.join(pykt_dir, "keyid2idx.json")
    uid_map = json.load(open(path))["uid"]               # id d'origine -> id pyKT
    idx2uid = {str(v): k for k, v in uid_map.items()}    # id pyKT -> id d'origine
    tv = pd.read_csv(os.path.join(pykt_dir, "train_valid.csv"),
                     usecols=["uid", "fold"], dtype=str)
    te = pd.read_csv(os.path.join(pykt_dir, "test.csv"), usecols=["uid"], dtype=str)
    out = {idx2uid[u]: int(f) for u, f in zip(tv["uid"], tv["fold"])}
    out.update({idx2uid[u]: "test" for u in te["uid"]})
    return out, idx2uid


def save(df, d, name):
    """Écrit un fichier de pyKT dans le dossier de la version, sans index."""
    df.to_csv(os.path.join(d, name), index=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="version à réaligner")
    ap.add_argument("--ref", default="all", help="version de référence")
    # mêmes valeurs que run_pykt_split.py
    ap.add_argument("--min-seq-len", type=int, default=3)
    ap.add_argument("--maxlen", type=int, default=200)
    args = ap.parse_args()
    d = os.path.join("data", "pykt", args.tag)
    msl, maxlen = args.min_seq_len, args.maxlen

    ref_roles, _ = roles(os.path.join("data", "pykt", args.ref))
    _, idx2uid = roles(d)

    # 1. Toutes les séquences complètes de la version, quel que soit leur rôle
    tv = pd.read_csv(os.path.join(d, "train_valid.csv"), dtype=str)
    te = pd.read_csv(os.path.join(d, "test.csv"), dtype=str).drop(columns=["cidxs"])
    config = [k for k in ALL_KEYS if k in tv.columns]   # colonnes écrites par pyKT
    total = pd.concat([tv, te[config]], ignore_index=True)

    # 2. Rôle repris de la référence (tout élève de <tag> doit exister dans <ref>)
    orig = total["uid"].map(idx2uid)
    missing = orig[~orig.isin(ref_roles.keys())]
    assert missing.empty, f"{len(missing)} élèves de {args.tag} absents de {args.ref}"
    role = orig.map(ref_roles)
    is_test = role == "test"

    # 3. Réécriture dans le même ordre d'opérations que split_datasets.main
    keys = set(config)                                   # contient déjà "fold"
    train_df = total[~is_test].copy()
    train_df["fold"] = role[~is_test].astype(int).values
    save(train_df[config], d, "train_valid.csv")
    tv_seqs = generate_sequences(train_df, keys, msl, maxlen)
    save(tv_seqs, d, "train_valid_sequences.csv")

    test_df = total[is_test].copy().reset_index(drop=True)
    test_df["fold"] = -1
    test_df["cidxs"] = get_inter_qidx(test_df)
    keys_t = list(keys) + ["cidxs"]
    save(generate_sequences(test_df, keys_t, msl, maxlen), d, "test_sequences.csv")
    w_seqs = generate_window_sequences(test_df, keys_t, maxlen)
    save(w_seqs, d, "test_window_sequences.csv")
    flag, q_seqs = generate_question_sequences(test_df, keys, False, msl, maxlen)
    _, qw_seqs = generate_question_sequences(test_df, keys, True, msl, maxlen)
    save(test_df[config + ["cidxs"]], d, "test.csv")
    if flag:
        save(q_seqs, d, "test_question_sequences.csv")
        save(qw_seqs, d, "test_question_window_sequences.csv")

    # 4. Trace du résultat
    folds = train_df["fold"].value_counts().sort_index().to_dict()
    print(f"{args.tag} aligné sur {args.ref} : {len(total)} élèves, "
          f"test = {is_test.sum()} ({is_test.mean():.1%}), folds = {folds}")


if __name__ == "__main__":
    main()
