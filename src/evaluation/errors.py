"""
Lot 2 - Analyse d'erreurs : cas où les modèles se trompent avec une forte confiance
(cahier des charges, § 6), sur le jeu de test aligné.

Erreur à forte confiance, pour un seuil s (0,8 par défaut) :
  reussite_predite_echec  le modèle prédit p >= s, l'élève échoue (y = 0)
  echec_predit_reussite   le modèle prédit p <= 1 - s, l'élève réussit (y = 1)
Chaque type est comparé à toutes les interactions de même résultat observé (tous les échecs,
toutes les réussites) selon :
  - le contexte, connu avant l'interaction : premier essai sur la compétence, aucune
    interaction passée, réussite passée de l'élève, compétence dégénérée pour BKT ;
  - le déroulement de l'interaction, lu dans les données nettoyées : indice demandé, indice
    final (qui donne la réponse), plusieurs tentatives, temps de première réponse (valeurs
    <= 0 ou > 1 h écartées). Ces variables ne sont PAS des entrées des modèles (règle D1) :
    elles servent seulement à décrire les erreurs. Dans ASSISTments, demander de l'aide compte
    comme un échec (correct = 0). Les sous-questions (scaffolding) ont été retirées au Lot 1.
Remarque : BKT prédit p = P(L)(1 - slip) + (1 - P(L)) guess, donc toujours entre guess et
1 - slip de la compétence ; ses erreurs très confiantes sont limitées par construction.

Sorties : results/<tag>/eval/errors_test.csv        profil de chaque type d'erreur, par modèle
          results/<tag>/eval/errors_cases_test.csv  les cas les plus confiants (études de cas)
Usage (depuis la racine du dépôt) : python src/evaluation/errors.py --tag skillbuilder
"""
import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import pandas as pd                                                 # noqa: E402

from src.evaluation.align import align, available_models            # noqa: E402
from src.evaluation.subgroups import features                       # noqa: E402

# Déroulement de l'interaction (données nettoyées du Lot 1) : description seulement
DETAILS = ["hint_count", "bottom_hint", "attempt_count"]
TIME_COLS = ["ms_first_response_clean", "ms_first_response"]   # la première disponible est utilisée
MAX_RESPONSE_MS = 60 * 60 * 1000                # au-delà d'1 h (ou <= 0) : temps jugé aberrant
N_CASES = 20                                    # cas conservés par modèle et par type d'erreur


def interaction_details(tag, test):
    """Déroulement de chaque interaction de test, retrouvé dans les données nettoyées.

    Les séquences pyKT suivent l'ordre du fichier nettoyé (trié par élève puis par date au
    Lot 1) : pos = rang de la ligne parmi celles de l'élève. On le vérifie sur tout le test :
    la compétence et la réponse doivent coïncider, sinon on s'arrête.
    """
    path = os.path.join("data", "processed", tag, "assist2012_clean.csv")
    available = pd.read_csv(path, nrows=0).columns
    details = [c for c in DETAILS if c in available]
    time_col = next((c for c in TIME_COLS if c in available), None)
    clean = pd.read_csv(path, usecols=["user_id", "skill_id", "correct"] + details
                        + ([time_col] if time_col else []), low_memory=False)
    if time_col:                                  # temps de première réponse, en secondes
        t = clean.pop(time_col)
        clean["temps_s"] = t.where((t > 0) & (t <= MAX_RESPONSE_MS)) / 1000
        details.append("temps_s")
    ids = json.load(open(os.path.join("data", "pykt", tag, "keyid2idx.json")))
    uid_of = {int(float(k)): v for k, v in ids["uid"].items()}            # id d'origine -> id pyKT
    cid_of = {int(float(k)): v for k, v in ids["concepts"].items()}
    clean["pos"] = clean.groupby("user_id", sort=False).cumcount()
    clean["uid"] = clean["user_id"].map(uid_of)
    clean["skill_pykt"] = pd.to_numeric(clean["skill_id"]).round().astype("Int64").map(cid_of)
    clean = clean.dropna(subset=["uid"]).astype({"uid": "int64"}).drop(columns="skill_id")

    m = test[["uid", "pos", "skill_id", "y_true"]].merge(clean, on=["uid", "pos"], how="left")
    bad = (m["skill_pykt"] != m["skill_id"]) | (m["correct"] != m["y_true"])
    if bad.any():
        raise SystemExit(f"{int(bad.sum()):,} interactions de test ne correspondent pas aux données "
                         "nettoyées : l'ordre des séquences n'est pas celui supposé, analyse arrêtée.")
    return m[["uid", "pos"] + details], details


def profile(d, details):
    """Indicateurs descriptifs d'un ensemble d'interactions (parts entre 0 et 1)."""
    out = {"premier_essai": (d["essai"] == 1).mean(),
           "sans_passe": (d["pos"] == 0).mean(),
           "reussite_passee_mediane": d["reussite_passee"].median()}
    if "statut_bkt" in d:
        out["competence_degeneree"] = (d["statut_bkt"] == "dégénérée").mean()
    if "hint_count" in details:
        out["indice_demande"] = (d["hint_count"] > 0).mean()
    if "bottom_hint" in details:
        out["indice_final"] = (d["bottom_hint"] == 1).mean()
    if "attempt_count" in details:
        out["plusieurs_tentatives"] = (d["attempt_count"] > 1).mean()
    if "temps_s" in details:
        out["temps_median_s"] = d["temps_s"].median()
    return out


def main():
    ap = argparse.ArgumentParser(description="Erreurs à forte confiance - Lot 2")
    ap.add_argument("--tag", required=True, choices=["all", "skillbuilder"])
    ap.add_argument("--models", nargs="+", help="par défaut : tous ceux qui ont un fichier test")
    ap.add_argument("--threshold", type=float, default=0.8, help="seuil de forte confiance s")
    args = ap.parse_args()
    s = args.threshold
    if not 0.5 < s < 1:
        raise SystemExit("--threshold doit être strictement entre 0,5 et 1")
    models = args.models or available_models(args.tag, "test")
    out_dir = os.path.join("results", args.tag, "eval")
    os.makedirs(out_dir, exist_ok=True)

    test, _ = align(args.tag, models, "test")
    det, details = interaction_details(args.tag, test)
    data = test.merge(features(args.tag), on=["uid", "pos"], how="left", validate="one_to_one") \
               .merge(det, on=["uid", "pos"], how="left", validate="one_to_one")
    ann = os.path.join("results", args.tag, "bkt", "analysis", "params_annotated.csv")
    if os.path.exists(ann) and "skill_name" in pd.read_csv(ann, nrows=0).columns:
        names = pd.read_csv(ann, usecols=["skill_id", "skill_name"])
        data = data.merge(names, on="skill_id", how="left")
    y, n = data["y_true"], len(data)

    rows, cases = [], []
    for m in models:
        p = data[f"p_{m}"]
        confident = (p >= s) | (p <= 1 - s)
        groups = [("predictions_confiantes", confident),
                  ("reussite_predite_echec", (p >= s) & (y == 0)), ("tous_echecs", y == 0),
                  ("echec_predit_reussite", (p <= 1 - s) & (y == 1)), ("toutes_reussites", y == 1)]
        for label, mask in groups:
            d = data[mask]
            row = {"model": m, "seuil": s, "groupe": label, "n": len(d), "part_du_test": len(d) / n,
                   "p_moyenne": d[f"p_{m}"].mean(), **profile(d, details)}
            if label == "predictions_confiantes":               # part d'erreurs parmi elles
                row["taux_erreur"] = ((d[f"p_{m}"] >= 0.5) != (d["y_true"] == 1)).mean()
            rows.append(row)
        # Cas les plus confiants de chaque type, pour les études de cas
        for kind, d in [("reussite_predite_echec", data[(p >= s) & (y == 0)].nlargest(N_CASES, f"p_{m}")),
                        ("echec_predit_reussite", data[(p <= 1 - s) & (y == 1)].nsmallest(N_CASES, f"p_{m}"))]:
            cases.append(d.assign(model=m, type=kind))

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, "errors_test.csv"), index=False, float_format="%.6f")
    keep = ["model", "type", "uid", "pos", "skill_id"] + (["skill_name"] if "skill_name" in data else []) \
        + ["y_true"] + [f"p_{m}" for m in models] + ["essai", "reussite_passee"] \
        + (["statut_bkt"] if "statut_bkt" in data else []) + details
    pd.concat(cases)[keep].to_csv(os.path.join(out_dir, "errors_cases_test.csv"), index=False,
                                  float_format="%.6f")

    # Résumé à l'écran : un bloc par modèle, indicateurs en lignes et groupes en colonnes
    short = {"reussite_predite_echec": "réussite prédite, échec", "tous_echecs": "tous les échecs",
             "echec_predit_reussite": "échec prédit, réussite", "toutes_reussites": "toutes les réussites"}
    show = [c for c in table.columns if c not in ("model", "seuil", "groupe", "taux_erreur")]
    for m in models:
        t = table[table["model"] == m].set_index("groupe")
        c = t.loc["predictions_confiantes"]
        print(f"\n{m} : {int(c['n']):,} prédictions confiantes (p >= {s:.3g} ou p <= {1 - s:.3g}, "
              f"{c['part_du_test']:.1%} du test), dont {c['taux_erreur']:.1%} d'erreurs")
        print(t.loc[list(short), show].rename(index=short).T.round(3).to_string())
    print("\nSorties :", out_dir)


if __name__ == "__main__":
    main()
