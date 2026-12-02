"""
Lot 4 - Calcul des explications (à lancer sur Colab avec GPU).

Deux ensembles de cibles (une cible = une prédiction à expliquer) :
  global   --n-targets élèves du test tirés au hasard ; pour chacun, une position t tirée
           au hasard dans son premier morceau, avec au moins --min-hist interactions passées.
           Sert à l'analyse globale (récence, compétence, RQ2, RQ3).
  cas      élèves types (cahier des charges § 7.2), choisis sur leur premier morceau
           d'au moins 50 interactions ; la cible est la dernière interaction du morceau :
             difficulte   réussite < 40 %
             progression  réussite de la 2e moitié - 1re moitié la plus forte (>= 0,25)
             maitrise     réussite >= 85 %
             erreur_dkt   DKT très confiant (p >= 0,8) et l'élève échoue (lien avec l'analyse
                          d'erreurs du Lot 2) ; cible = cette interaction
           Chaque profil reçoit un élève (graine fixée) ; changer --seed pour en voir d'autres.

Pour chaque cible et chaque interaction passée j : occlusion DKT et SAKT, SHAP DKT et SAKT
(--no-shap-sakt pour gagner du temps), attention SAKT (couches 1 et 2).

Sorties (results/<tag>/xai/) :
  targets.csv       une ligne par cible (élève, position, compétence, réponse, p_dkt, p_sakt...)
  attributions.csv  une ligne par (cible, interaction passée)

Usage (depuis la racine du dépôt) :
  python src/xai/run_xai.py --tag skillbuilder --n-targets 20          # essai rapide
  python src/xai/run_xai.py --tag skillbuilder                         # complet (400 cibles)
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402

from src.xai.attribution import occlusion, sakt_attention, shap_values   # noqa: E402
from src.xai.data import load_chunks                                # noqa: E402
from src.xai.models import load_model                               # noqa: E402

CASE_MIN_LEN = 50


def first_chunks(chunks):
    return chunks[chunks["start"] == 0].reset_index(drop=True)


def pick_global(firsts, n, min_hist, rng):
    ok = firsts[firsts["length"] > min_hist]
    pick = ok.sample(n=min(n, len(ok)), random_state=int(rng.integers(1 << 31)))
    return [(row.uid, int(rng.integers(min_hist, row.length)), "global")
            for row in pick.itertuples()]


def pick_cases(firsts, tag, rng, used):
    """Un élève par profil ; renvoie [(uid, t, profil)]."""
    f = firsts[firsts["length"] >= CASE_MIN_LEN].copy()
    f["rate"] = [r.mean() for r in f["r"]]
    f["gain"] = [r[len(r) // 2:].mean() - r[:len(r) // 2].mean() for r in f["r"]]
    f = f[~f["uid"].isin(used)]
    out = []

    def take(sub, name, t=None):
        sub = sub[~sub["uid"].isin([u for u, _, _ in out])]
        if len(sub) == 0:
            print(f"  (aucun élève pour le profil {name})")
            return
        row = sub.sample(n=1, random_state=int(rng.integers(1 << 31))).iloc[0]
        out.append((int(row["uid"]), int(row["length"] - 1 if t is None else t(row)), name))

    take(f[f["rate"] < 0.40], "difficulte")
    take(f[f["gain"] >= 0.25].nlargest(20, "gain"), "progression")
    take(f[f["rate"] >= 0.85], "maitrise")

    pred = os.path.join("results", tag, "predictions", "dkt_test.csv")
    if os.path.exists(pred):                     # erreur très confiante de DKT (Lot 2)
        p = pd.read_csv(pred)
        err = p[(p["y_true"] == 0) & (p["y_prob"] >= 0.8) & (p["pos"] >= 20)
                & (p["pos"] < firsts["length"].max())]
        err = err.merge(firsts[["uid", "length"]], on="uid")
        err = err[err["pos"] < err["length"]]
        err = err[~err["uid"].isin([u for u, _, _ in out] + list(used))]
        if len(err):
            e = err.sample(n=1, random_state=int(rng.integers(1 << 31))).iloc[0]
            out.append((int(e["uid"]), int(e["pos"]), "erreur_dkt"))
    return out


def explain(target, chunk, models, args):
    uid, t, group = target
    c, r = chunk["c"], chunk["r"]
    res = {}
    for name, m in models.items():
        p, occ = occlusion(m, c, r, t)
        res[f"p_{name}"], res[f"occ_{name}"] = p, occ
    att = sakt_attention(models["sakt"], c, r, t)
    res["att1_sakt"], res["att2_sakt"] = att[0], att[-1]
    shap_models = ["dkt"] + ([] if args.no_shap_sakt else ["sakt"])
    for name in shap_models:
        sv, gap = shap_values(models[name], c, r, t, args.npermutations, args.seed)
        res[f"shap_{name}"], res[f"gap_{name}"] = sv, gap

    tgt = {"target_id": None, "group": group, "uid": uid, "pos": int(chunk["start"] + t),
           "t": t, "skill_id": int(c[t]), "y_true": int(r[t]),
           "past_rate": float(r[:t].mean())}
    for k in ["p_dkt", "p_sakt", "gap_dkt", "gap_sakt"]:
        if k in res:
            tgt[k] = res[k]
    rows = pd.DataFrame({
        "uid": uid, "j": np.arange(t), "pos": chunk["start"] + np.arange(t),
        "lag": t - np.arange(t), "skill_id": c[:t], "correct": r[:t],
        "same_skill": (c[:t] == c[t]).astype(int)})
    for k in ["occ_dkt", "occ_sakt", "shap_dkt", "shap_sakt", "att1_sakt", "att2_sakt"]:
        if k in res:
            rows[k] = res[k]
    return tgt, rows


def main():
    ap = argparse.ArgumentParser(description="Explicabilité DKT / SAKT - Lot 4")
    ap.add_argument("--tag", default="skillbuilder", choices=["all", "skillbuilder"])
    ap.add_argument("--n-targets", type=int, default=400)
    ap.add_argument("--min-hist", type=int, default=10)
    ap.add_argument("--npermutations", type=int, default=10,
                    help="permutations SHAP par cible (coût ~ 2 x t x n évaluations)")
    ap.add_argument("--no-shap-sakt", action="store_true", help="SHAP sur DKT seulement")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out_dir = os.path.join("results", args.tag, "xai")
    os.makedirs(out_dir, exist_ok=True)

    print("Chargement des séquences de test et des modèles...")
    chunks = load_chunks(args.tag)
    firsts = first_chunks(chunks)
    models = {"dkt": load_model(args.tag, "dkt", double=True), "sakt": load_model(args.tag, "sakt", double=True)}

    targets = pick_global(firsts, args.n_targets, args.min_hist, rng)
    targets += pick_cases(firsts, args.tag, rng, used={u for u, _, _ in targets})
    by_uid = firsts.set_index("uid")
    print(f"{len(targets)} cibles : {pd.Series([g for *_, g in targets]).value_counts().to_dict()}")

    tgts, rows, t0 = [], [], time.time()
    for i, target in enumerate(targets):
        tgt, att = explain(target, by_uid.loc[target[0]], models, args)
        tgt["target_id"] = i
        att.insert(0, "target_id", i)
        tgts.append(tgt)
        rows.append(att)
        if (i + 1) % 25 == 0 or i + 1 == len(targets):
            print(f"  {i + 1}/{len(targets)} cibles ({(time.time() - t0) / 60:.1f} min)", flush=True)

    tg = pd.DataFrame(tgts)
    at = pd.concat(rows, ignore_index=True)
    tg.to_csv(os.path.join(out_dir, "targets.csv"), index=False, float_format="%.6g")
    at.to_csv(os.path.join(out_dir, "attributions.csv"), index=False, float_format="%.6g")
    with open(os.path.join(out_dir, "run.json"), "w") as f:
        json.dump(vars(args) | {"n_rows": len(at), "minutes": round((time.time() - t0) / 60, 1)},
                  f, indent=2)
    for g in ["gap_dkt", "gap_sakt"]:
        if g in tg:
            print(f"Additivité SHAP {g[4:].upper()} : écart max |gap| = {tg[g].abs().max():.2e}")
    print("Sorties ->", out_dir)


if __name__ == "__main__":
    main()
