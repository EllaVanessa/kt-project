"""
Lot 2 - Format commun des prédictions (BKT, DKT, SAKT).

Chaque modèle écrit ses prédictions dans un fichier par split :
  results/<tag>/predictions/<modèle>_<split>.csv
    <tag>    : all | skillbuilder
    <modèle> : bkt | dkt | sakt (minuscules, chiffres et _ uniquement)
    <split>  : fold0 ... fold4 (validation croisée) | test (évaluation finale)

Colonnes, dans cet ordre (une ligne par interaction prédite) :
  uid      identifiant pyKT de l'élève (colonne uid de data/pykt/<tag>/*.csv)
  pos      rang de l'interaction dans la séquence COMPLÈTE de l'élève (0 = première),
           tel que dans data/pykt/<tag>/train_valid.csv ou test.csv
  skill_id identifiant pyKT de la compétence (concepts)
  y_true   réponse observée (0 ou 1)
  y_prob   probabilité prédite de réussite, calculée sans voir la réponse à pos

La clé (uid, pos) aligne les modèles entre eux. Une interaction non prédite
(ex. première interaction d'une séquence pour pyKT) est simplement absente :
on ne la remplit jamais avec une valeur par défaut.
"""
import os
import re

import numpy as np
import pandas as pd

COLUMNS = ["uid", "pos", "skill_id", "y_true", "y_prob"]
SPLITS = [f"fold{k}" for k in range(5)] + ["test"]
MODEL_RE = re.compile(r"^[a-z0-9_]+$")


def path(tag, model, split, root="results"):
    """Chemin du fichier de prédictions d'un modèle pour un split."""
    if split not in SPLITS:
        raise ValueError(f"split inconnu : {split} (attendu : {SPLITS})")
    if not MODEL_RE.match(model):
        raise ValueError(f"nom de modèle invalide : {model} (minuscules, chiffres, _)")
    return os.path.join(root, tag, "predictions", f"{model}_{split}.csv")


def validate(df, name="prédictions"):
    """Vérifie le format ; lève une erreur explicite au premier défaut trouvé."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{name} : colonnes manquantes {missing}")
    df = df[COLUMNS].copy()
    if df.empty:
        raise ValueError(f"{name} : aucune ligne")
    if df.isna().any().any():
        raise ValueError(f"{name} : valeurs manquantes")
    for c in ["uid", "pos", "skill_id", "y_true"]:               # identifiants entiers
        if not np.allclose(df[c], df[c].round()):
            raise ValueError(f"{name} : la colonne {c} doit être entière")
        df[c] = df[c].astype("int64")
    if not df["y_true"].isin([0, 1]).all():
        raise ValueError(f"{name} : y_true doit valoir 0 ou 1")
    if (df["pos"] < 0).any():
        raise ValueError(f"{name} : pos doit être positif ou nul")
    if not df["y_prob"].between(0, 1).all():
        raise ValueError(f"{name} : y_prob doit être dans [0, 1]")
    if df.duplicated(["uid", "pos"]).any():                     # clé d'alignement unique
        raise ValueError(f"{name} : couples (uid, pos) en double")
    return df


def save(df, tag, model, split, root="results"):
    """Valide puis écrit les prédictions ; renvoie le chemin écrit."""
    out = path(tag, model, split, root)
    df = validate(df, f"{model}_{split}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.sort_values(["uid", "pos"]).to_csv(out, index=False, float_format="%.6f")
    return out


def load(tag, model, split, root="results"):
    """Lit et valide les prédictions d'un modèle pour un split."""
    return validate(pd.read_csv(path(tag, model, split, root)), f"{model}_{split}")


def explode_pykt(tag, split_file, root="data"):
    """Séquences complètes de pyKT -> une ligne par interaction (uid, pos, skill_id, y_true).

    split_file : "train_valid.csv" ou "test.csv". Sert de référence pour vérifier
    qu'un fichier de prédictions désigne bien les bonnes interactions.
    """
    df = pd.read_csv(os.path.join(root, "pykt", tag, split_file),
                     usecols=lambda c: c in ("uid", "fold", "concepts", "responses"))
    df["concepts"] = df["concepts"].astype(str).str.split(",")
    df["responses"] = df["responses"].astype(str).str.split(",")
    long = df.explode(["concepts", "responses"], ignore_index=True)
    long["pos"] = long.groupby("uid").cumcount()                 # rang dans la séquence
    long = long[long["responses"] != "-1"]                        # padding éventuel
    out = pd.DataFrame({"uid": long["uid"].astype("int64"),
                        "pos": long["pos"].astype("int64"),
                        "skill_id": long["concepts"].astype("int64"),
                        "y_true": long["responses"].astype("int64")})
    if "fold" in long:
        out["fold"] = long["fold"].astype("int64")
    return out


def check_against_pykt(pred, ref, name="prédictions"):
    """Chaque (uid, pos) prédit doit exister dans pyKT avec la même compétence et réponse."""
    m = pred.merge(ref, on=["uid", "pos"], how="left", suffixes=("", "_ref"), indicator=True)
    unknown = int((m["_merge"] == "left_only").sum())
    wrong = int(((m["skill_id"] != m["skill_id_ref"]) | (m["y_true"] != m["y_true_ref"]))
                [m["_merge"] == "both"].sum())
    if unknown or wrong:
        raise ValueError(f"{name} : {unknown} interactions inconnues de pyKT, "
                         f"{wrong} avec compétence ou réponse différente")
    return True
