"""Contrôle (revue lot 1, annexe A) : chaque élève de skillbuilder doit avoir
le même rôle (test ou fold) dans all. Les trois nombres doivent valoir 0."""
import json
import os

import pandas as pd


def roles(tag):
    """{user_id d'origine : 'test' ou numéro de fold} pour une version."""
    d = os.path.join("data", "pykt", tag)
    uid_map = json.load(open(os.path.join(d, "keyid2idx.json")))["uid"]
    idx2uid = {str(v): k for k, v in uid_map.items()}    # id pyKT -> id d'origine
    tv = pd.read_csv(os.path.join(d, "train_valid.csv"), usecols=["uid", "fold"], dtype=str)
    te = pd.read_csv(os.path.join(d, "test.csv"), usecols=["uid"], dtype=str)
    out = {idx2uid[u]: int(f) for u, f in zip(tv["uid"], tv["fold"])}
    out.update({idx2uid[u]: "test" for u in te["uid"]})
    return out


r_all, r_sb = roles("all"), roles("skillbuilder")
absents = sum(u not in r_all for u in r_sb)
differents = sum(r_all.get(u) != r_sb[u] for u in r_sb)
fuite = sum(r_sb[u] == "test" and r_all.get(u) not in (None, "test") for u in r_sb)
print("élèves de skillbuilder absents de all         :", absents)
print("rôle différent dans les deux versions         :", differents)
print("en test (skillbuilder), en entraînement (all) :", fuite)
