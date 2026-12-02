"""
Lot 4 - Chargement des données utilisées par l'explicabilité.

  load_config      configuration pyKT du tag (num_c, maxlen...)
  load_chunks      séquences de test, telles que pyKT les donne aux modèles : un morceau de
                   200 interactions au plus par ligne ; `start` = position de la case 0 dans la
                   séquence complète de l'élève (même convention que src/evaluation/pykt_convert.py)
  load_details     déroulement de chaque interaction de test (indices, tentatives, temps, affect),
                   retrouvé dans les données nettoyées du Lot 1 et vérifié contre pyKT
  skill_names      nom réel de chaque compétence (identifiant pyKT -> nom)
  bkt_params       paramètres BKT par compétence (analyse du Lot 2), si disponibles

Règle D1 (README) : indices, tentatives, temps et affect DÉCRIVENT le résultat de
l'interaction en cours. Le Lot 4 ne les utilise donc que pour les interactions PASSÉES
(celles que l'on explique), jamais pour l'interaction prédite.
"""
import json
import os

import numpy as np
import pandas as pd

AFFECT = {   # colonne d'origine -> nom court utilisé dans les analyses
    "Average_confidence(FRUSTRATED)": "frustration",
    "Average_confidence(CONFUSED)": "confusion",
    "Average_confidence(CONCENTRATING)": "concentration",
    "Average_confidence(BORED)": "ennui",
}
BEHAVIOUR = ["hint_count", "bottom_hint", "attempt_count"]
TIME_COLS = ["ms_first_response_clean", "ms_first_response"]   # la première disponible
MAX_RESPONSE_MS = 60 * 60 * 1000


def load_config(tag):
    with open(os.path.join("data", "pykt", tag, "data_config.json")) as f:
        return json.load(f)[f"assist2012_{tag}"]


def _ints(s):
    return np.array([int(x) for x in str(s).split(",")], dtype=np.int64)


def load_chunks(tag, uids=None):
    """Une ligne par morceau de test : uid, start, length, c (compétences), r (réponses)."""
    seq = pd.read_csv(os.path.join("data", "pykt", tag, "test_sequences.csv"),
                      usecols=["uid", "concepts", "responses"])
    maxlen = len(str(seq["concepts"].iloc[0]).split(","))
    seq["rank"] = seq.groupby("uid").cumcount()
    if uids is not None:
        seq = seq[seq["uid"].isin(set(uids))]
    rows = []
    for uid, rank, cs, rs in zip(seq["uid"], seq["rank"], seq["concepts"], seq["responses"]):
        c, r = _ints(cs), _ints(rs)
        keep = r != -1                                   # padding pyKT
        c, r = c[keep], r[keep]
        rows.append({"uid": int(uid), "start": int(maxlen * rank), "length": len(c),
                     "c": c, "r": r})
    return pd.DataFrame(rows)


def _explode_test(tag):
    df = pd.read_csv(os.path.join("data", "pykt", tag, "test.csv"),
                     usecols=["uid", "concepts", "responses"])
    df["concepts"] = df["concepts"].astype(str).str.split(",")
    df["responses"] = df["responses"].astype(str).str.split(",")
    long = df.explode(["concepts", "responses"], ignore_index=True)
    long["pos"] = long.groupby("uid").cumcount()
    long = long[long["responses"] != "-1"]
    return pd.DataFrame({"uid": long["uid"].astype("int64"), "pos": long["pos"].astype("int64"),
                         "skill_id": long["concepts"].astype("int64"),
                         "y_true": long["responses"].astype("int64")})


def load_details(tag, uids=None):
    """Déroulement de chaque interaction de test, indexé par (uid, pos).

    Même méthode que src/evaluation/errors.py (Lot 2) : pos = rang de la ligne parmi celles
    de l'élève dans le fichier nettoyé ; on vérifie que compétence et réponse coïncident.
    """
    path = os.path.join("data", "processed", tag, "assist2012_clean.csv")
    available = pd.read_csv(path, nrows=0).columns
    behav = [c for c in BEHAVIOUR if c in available]
    affect = [c for c in AFFECT if c in available]
    time_col = next((c for c in TIME_COLS if c in available), None)
    cols = ["user_id", "skill_id", "correct"] + behav + affect + ([time_col] if time_col else [])

    ids = json.load(open(os.path.join("data", "pykt", tag, "keyid2idx.json")))
    uid_of = {int(float(k)): v for k, v in ids["uid"].items()}
    cid_of = {int(float(k)): v for k, v in ids["concepts"].items()}
    ref = _explode_test(tag)
    if uids is not None:
        ref = ref[ref["uid"].isin(set(uids))]
    wanted = set(ref["uid"])
    orig_wanted = {k for k, v in uid_of.items() if v in wanted}

    parts = []
    for chunk in pd.read_csv(path, usecols=cols, low_memory=False, chunksize=1_000_000):
        parts.append(chunk[chunk["user_id"].isin(orig_wanted)])
    clean = pd.concat(parts, ignore_index=True)
    clean["pos"] = clean.groupby("user_id", sort=False).cumcount()
    clean["uid"] = clean["user_id"].map(uid_of).astype("int64")
    clean["skill_pykt"] = pd.to_numeric(clean["skill_id"]).round().astype("Int64").map(cid_of)
    if time_col:
        t = clean.pop(time_col)
        clean["temps_s"] = t.where((t > 0) & (t <= MAX_RESPONSE_MS)) / 1000
    clean = clean.rename(columns=AFFECT).drop(columns=["skill_id", "user_id"])

    m = ref.merge(clean, on=["uid", "pos"], how="left")
    bad = (m["skill_pykt"] != m["skill_id"]) | (m["correct"] != m["y_true"])
    if bad.any():
        raise SystemExit(f"{int(bad.sum()):,} interactions de test ne correspondent pas aux "
                         "données nettoyées : ordre des séquences différent, analyse arrêtée.")
    keep = ["uid", "pos"] + behav + [AFFECT[a] for a in affect] + (["temps_s"] if time_col else [])
    return m[keep].set_index(["uid", "pos"])


def skill_names(tag):
    """{identifiant pyKT: nom de la compétence} (analyse BKT du Lot 2, sinon données nettoyées)."""
    p = os.path.join("results", tag, "bkt", "analysis", "params_annotated.csv")
    if os.path.exists(p):
        df = pd.read_csv(p, usecols=lambda c: c in ("skill_id", "skill_name"))
        if "skill_name" in df:
            return dict(zip(df["skill_id"].astype(int), df["skill_name"].astype(str)))
    ids = json.load(open(os.path.join("data", "pykt", tag, "keyid2idx.json")))["concepts"]
    clean = pd.read_csv(os.path.join("data", "processed", tag, "assist2012_clean.csv"),
                        usecols=["skill_id", "skill"]).drop_duplicates("skill_id")
    orig_of = {int(float(k)): v for k, v in ids.items()}
    return {orig_of[int(float(s))]: str(n) for s, n in zip(clean["skill_id"], clean["skill"])
            if int(float(s)) in orig_of}


def bkt_params(tag):
    p = os.path.join("results", tag, "bkt", "analysis", "params_annotated.csv")
    if not os.path.exists(p):
        return None
    return pd.read_csv(p).set_index("skill_id")
