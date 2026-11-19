"""
Lot 2 - Sous-populations et analyse d'erreurs (jeu de test, interactions alignées).

Sous-populations (une interaction appartient à un groupe de chaque type) :
  historique_global interactions passées de l'élève (démarrage à froid) : 0, 1-4, 5-19, 20-49,
                    50-199, 200+
  essai_competence  rang de l'essai de l'élève sur cette compétence : 1, 2-3, 4-7, 8-15, 16+
  longueur_sequence nombre total d'interactions de l'élève dans le test : <20, 20-49, 50-199, 200+
  historique_eleve  réussite de l'élève sur ses interactions PASSÉES (règle D1 : jamais
                    l'interaction en cours) : aucune, <50 %, 50-70 %, 70-85 %, >=85 %
  volume_competence interactions d'entraînement de la compétence : <1 000, 1 000-10 000, >10 000
  statut_bkt        statut des paramètres BKT de la compétence (si l'analyse BKT existe)
Par compétence : effectif, taux de réussite et métriques de chaque modèle (skills_test.csv).
Calibration : classes de probabilité prédite et erreur de calibration attendue (ECE), par modèle.
Les erreurs à forte confiance sont analysées à part (errors.py).

Sorties : results/<tag>/eval/subgroups_test.csv, skills_test.csv, calibration_test.csv,
          calibration_test.png
Usage (depuis la racine du dépôt) : python src/evaluation/subgroups.py --tag skillbuilder
"""
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import matplotlib                                                   # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
import pandas as pd                                                 # noqa: E402

from src.evaluation import predictions as P                         # noqa: E402
from src.evaluation.align import align, available_models            # noqa: E402
from src.evaluation.metrics import scores                           # noqa: E402

GROUPS = {   # bornes et libellés, dans l'ordre d'affichage
    "historique_global": ([-1, 0, 4, 19, 49, 199, np.inf], ["0", "1-4", "5-19", "20-49", "50-199", "200+"]),
    "essai_competence": ([0, 1, 3, 7, 15, np.inf], ["1", "2-3", "4-7", "8-15", "16+"]),
    "longueur_sequence": ([0, 19, 49, 199, np.inf], ["<20", "20-49", "50-199", "200+"]),
    "historique_eleve": ([0, 0.5, 0.7, 0.85, 1.0001], ["<50 %", "50-70 %", "70-85 %", ">=85 %"]),
    "volume_competence": ([-1, 999, 10_000, np.inf], ["<1 000", "1 000-10 000", ">10 000"]),
}


def features(tag):
    """Descripteurs de chaque interaction de test, calculés sur les séquences complètes."""
    seq = P.explode_pykt(tag, "test.csv").sort_values(["uid", "pos"])
    seq["essai"] = seq.groupby(["uid", "skill_id"]).cumcount() + 1          # 1 = premier essai
    seq["longueur"] = seq.groupby("uid")["pos"].transform("size")
    past_ok = seq.groupby("uid")["y_true"].cumsum() - seq["y_true"]         # réussites passées
    seq["histo"] = (past_ok / seq["pos"]).where(seq["pos"] > 0)            # NaN : aucun passé
    vol = P.explode_pykt(tag, "train_valid.csv").groupby("skill_id").size()
    seq["volume"] = seq["skill_id"].map(vol).fillna(0)

    out = seq[["uid", "pos"]].copy()
    for name, col in [("historique_global", "pos"), ("essai_competence", "essai"),
                      ("longueur_sequence", "longueur"),
                      ("historique_eleve", "histo"), ("volume_competence", "volume")]:
        bins, labels = GROUPS[name]
        right = name != "historique_eleve"                 # historique : [0 ; 0,5[ = « <50 % »
        out[name] = pd.cut(seq[col], bins=bins, labels=labels, right=right).astype(object)
    out["historique_eleve"] = out["historique_eleve"].fillna("aucun")
    out["essai"] = seq["essai"].values                                      # valeurs brutes,
    out["reussite_passee"] = seq["histo"].values                            # utiles à errors.py

    status = os.path.join("results", tag, "bkt", "analysis", "params_annotated.csv")
    if os.path.exists(status):                                              # analyse BKT faite
        st = pd.read_csv(status, usecols=["skill_id", "status"]).set_index("skill_id")["status"]
        out["statut_bkt"] = seq["skill_id"].map(st).fillna("inconnu").values
    return out


def group_table(data, models, group_cols):
    """Métriques par modèle et par groupe (AUC seulement si les deux classes sont présentes)."""
    rows = []
    for g in group_cols:
        for label, d in data.groupby(g, sort=False):
            both = d["y_true"].nunique() == 2
            for m in models:
                s = scores(d["y_true"], d[f"p_{m}"]) if both else \
                    {"auc": np.nan, "accuracy": np.nan, "log_loss": np.nan}
                rows.append({"group_type": g, "group": label, "model": m, "n": len(d),
                             "n_students": d["uid"].nunique(),
                             "success_rate": d["y_true"].mean(), **s})
    t = pd.DataFrame(rows)
    order = {g: {lab: i for i, lab in enumerate(["aucun"] + GROUPS.get(g, ([], []))[1]
                                                + ["interprétable", "dégénérée", "rare", "inconnu"])}
             for g in group_cols}
    t["_o"] = [order[g].get(lab, 99) for g, lab in zip(t["group_type"], t["group"])]
    return t.sort_values(["group_type", "_o", "model"]).drop(columns="_o")


MIN_SKILL_N = 100      # en dessous, l'AUC d'une compétence est trop instable pour être résumée


def skill_table(data, models, tag):
    """Métriques par compétence et par modèle, avec le nom et le statut BKT de la compétence."""
    rows = []
    for skill, d in data.groupby("skill_id"):
        both = d["y_true"].nunique() == 2                  # AUC définie seulement avec les deux classes
        for m in models:
            s = scores(d["y_true"], d[f"p_{m}"]) if both else \
                {"auc": np.nan, "accuracy": np.nan, "log_loss": np.nan}
            rows.append({"skill_id": skill, "model": m, "n": len(d), "n_students": d["uid"].nunique(),
                         "success_rate": d["y_true"].mean(), **s})
    t = pd.DataFrame(rows)
    ann = os.path.join("results", tag, "bkt", "analysis", "params_annotated.csv")
    if os.path.exists(ann):
        a = pd.read_csv(ann)
        keep = [c for c in ["skill_id", "skill_name", "status"] if c in a]
        t = t.merge(a[keep].rename(columns={"status": "statut_bkt"}), on="skill_id", how="left")
    return t.sort_values(["n", "skill_id", "model"], ascending=[False, True, True])


def calibration(data, models, out_dir, n_bins=10):
    """Courbe de fiabilité et ECE : probabilité prédite contre taux de réussite observé."""
    rows = []
    edges = np.linspace(0, 1, n_bins + 1)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)                         # calibration parfaite
    for m in models:
        b = np.clip(np.digitize(data[f"p_{m}"], edges[1:-1]), 0, n_bins - 1)
        g = data.assign(bin=b).groupby("bin").agg(pred=(f"p_{m}", "mean"),
                                                  obs=("y_true", "mean"), n=("y_true", "size"))
        ece = float((g["n"] / g["n"].sum() * (g["obs"] - g["pred"]).abs()).sum())
        rows += [{"model": m, "bin": int(i), "pred_mean": r["pred"], "obs_rate": r["obs"],
                  "n": int(r["n"]), "ece_model": ece} for i, r in g.iterrows()]
        ax.plot(g["pred"], g["obs"], marker="o", label=f"{m.upper()} (ECE {ece:.3f})")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Probabilité prédite", ylabel="Réussite observée",
           title="Calibration — jeu de test")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "calibration_test.png"), dpi=150)
    plt.close(fig)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Sous-populations et analyse d'erreurs - Lot 2")
    ap.add_argument("--tag", required=True, choices=["all", "skillbuilder"])
    ap.add_argument("--models", nargs="+", help="par défaut : tous ceux qui ont un fichier test")
    args = ap.parse_args()
    models = args.models or available_models(args.tag, "test")
    out_dir = os.path.join("results", args.tag, "eval")
    os.makedirs(out_dir, exist_ok=True)

    test, _ = align(args.tag, models, "test")
    feats = features(args.tag)
    data = test.merge(feats, on=["uid", "pos"], how="left", validate="one_to_one")
    group_cols = [c for c in ["historique_global", "essai_competence", "longueur_sequence",
                              "historique_eleve",
                              "volume_competence", "statut_bkt"] if c in data]

    table = group_table(data, models, group_cols)
    table.to_csv(os.path.join(out_dir, "subgroups_test.csv"), index=False, float_format="%.6f")
    skills = skill_table(data, models, args.tag)
    skills.to_csv(os.path.join(out_dir, "skills_test.csv"), index=False, float_format="%.6f")
    calib = calibration(data, models, out_dir)
    calib.to_csv(os.path.join(out_dir, "calibration_test.csv"), index=False, float_format="%.6f")

    # Résumé : AUC par groupe et par modèle, avec effectif et taux de réussite du groupe
    pd.set_option("display.width", 160)
    for g in group_cols:
        t = table[table["group_type"] == g]
        wide = t.pivot_table(index="group", columns="model", values="auc", sort=False)
        info = t.drop_duplicates("group").set_index("group")[["n", "success_rate"]]
        print(f"\n{g} (AUC par modèle) :")
        print(info.join(wide).round(4).to_string())
    ok = skills[(skills["n"] >= MIN_SKILL_N) & skills["auc"].notna()]
    print(f"\nAUC par compétence ({MIN_SKILL_N}+ interactions de test) :")
    for m in models:
        a = ok.loc[ok["model"] == m, "auc"]
        print(f"  {m:5} {len(a)} compétences | médiane {a.median():.4f} | "
              f"quartiles [{a.quantile(.25):.4f} ; {a.quantile(.75):.4f}]")
    print("\nECE :", {m: round(float(calib.loc[calib["model"] == m, "ece_model"].iloc[0]), 4)
                      for m in models})
    print("Sorties :", out_dir)


if __name__ == "__main__":
    main()
