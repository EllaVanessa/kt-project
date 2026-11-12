"""
Lot 1 - Nettoyage du dataset ASSISTments 2012-2013.

Lit le CSV brut (ou le .zip) sans la colonne `actions`, applique les règles du
cahier des charges (section 4.3) et écrit, pour la version <tag> = all | skillbuilder
(suffixe _sample si --nrows) :
  - data/processed/<tag>/assist2012_clean.csv
  - data/pykt/<tag>/assist2012/2012-2013-data-with-predictions-4-final.csv
        (même contenu, au nom de fichier attendu par le prétraitement pyKT)
  - results/<tag>/cleaning_report.json   (statistiques à chaque étape)

Usage :
  python src/preprocessing/clean.py --raw data/raw/2012-2013-data-with-predictions-4-final.csv
  python src/preprocessing/clean.py --raw ... --mastery-only     # skill builders uniquement
  python src/preprocessing/clean.py --raw ... --nrows 200000     # essai rapide
"""
import argparse
import json
import os

import pandas as pd

# Colonnes conservées (tout sauf `actions` et `answer_text`, lourdes et inutiles ici).
USECOLS = [
    "problem_log_id", "skill", "problem_id", "user_id", "assignment_id",
    "assistment_id", "start_time", "end_time", "problem_type", "original",
    "correct", "bottom_hint", "hint_count", "attempt_count",
    "ms_first_response", "tutor_mode", "sequence_id", "student_class_id",
    "position", "type", "base_sequence_id", "skill_id", "teacher_id",
    "school_id", "overlap_time", "template_id", "first_action",
    "Average_confidence(FRUSTRATED)", "Average_confidence(CONFUSED)",
    "Average_confidence(CONCENTRATING)", "Average_confidence(BORED)",
]

DTYPES = {
    "problem_log_id": "int64", "problem_id": "int64", "user_id": "int64",
    "assignment_id": "int64", "assistment_id": "int64",
    "original": "int8", "correct": "float32", "bottom_hint": "float32",
    "hint_count": "float32", "attempt_count": "float32",
    "ms_first_response": "float64", "skill_id": "float64",
    "problem_type": "category", "tutor_mode": "category", "type": "category",
    "first_action": "category",
}

MIN_INTERACTIONS = 3
MAX_RESPONSE_MS = 60 * 60 * 1000  # 1 h : au-delà, temps considéré aberrant


def log_step(report, name, df):
    report["steps"].append({
        "step": name,
        "rows": int(len(df)),
        "students": int(df["user_id"].nunique()),
        "skills": int(df["skill_id"].nunique()),
        "problems": int(df["problem_id"].nunique()),
    })
    print(f"[{name:<32}] lignes={len(df):>10,}  étudiants={df['user_id'].nunique():>7,}  "
          f"compétences={df['skill_id'].nunique():>5,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="chemin du CSV brut")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--mastery-only", action="store_true",
                    help="ne garder que les skill builders (type == Mastery)")
    ap.add_argument("--nrows", type=int, default=None, help="limiter pour un essai")
    args = ap.parse_args()

    available = pd.read_csv(args.raw, nrows=0, encoding="ISO-8859-15").columns
    usecols = [c for c in USECOLS if c in available]
    missing = sorted(set(USECOLS) - set(usecols))
    if missing:
        print("Colonnes absentes du fichier (ignorées) :", missing)

    df = pd.read_csv(
        args.raw, usecols=usecols, nrows=args.nrows, encoding="ISO-8859-15",
        dtype={k: v for k, v in DTYPES.items() if k in usecols},
        low_memory=False,
    )
    report = {"raw_file": args.raw, "mastery_only": args.mastery_only, "steps": []}
    log_step(report, "brut", df)

    # 1. Compétence manquante
    df = df.dropna(subset=["skill_id"])
    df["skill_id"] = df["skill_id"].astype("int64")
    log_step(report, "skill_id non nul", df)

    # 2. Doublons exacts
    df = df.drop_duplicates()
    log_step(report, "sans doublons", df)

    # 3. Problèmes principaux uniquement (pas de scaffolding)
    df = df[df["original"] == 1]
    log_step(report, "original == 1", df)

    # 4. Filtre skill builder (optionnel, décision encadrants)
    if args.mastery_only:
        df = df[df["type"].astype(str).str.lower().str.contains("mastery")]
        log_step(report, "type == Mastery", df)

    # 5. Binarisation de la cible : 1 si correct == 1, sinon 0
    report["correct_non_binary_share"] = float((~df["correct"].isin([0, 1])).mean())
    df["correct"] = (df["correct"] == 1).astype("int8")
    log_step(report, "correct binarisé", df)

    # 6. Temps de réponse aberrants -> NaN (on garde l'interaction)
    bad = (df["ms_first_response"] <= 0) | (df["ms_first_response"] > MAX_RESPONSE_MS)
    report["ms_first_response_set_nan"] = int(bad.sum())
    df.loc[bad, "ms_first_response"] = float("nan")

    # 7. Ordre chronologique
    df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce", format="ISO8601")
    df = df.dropna(subset=["start_time"])
    df = df.sort_values(["user_id", "start_time", "problem_log_id"], kind="mergesort")
    log_step(report, "horodatage valide", df)

    # 8. Étudiants avec trop peu d'interactions
    counts = df.groupby("user_id")["problem_log_id"].transform("size")
    df = df[counts >= MIN_INTERACTIONS]
    log_step(report, f">= {MIN_INTERACTIONS} interactions", df)

    # Sorties : un dossier par version ("all" ou "skillbuilder")
    tag = "skillbuilder" if args.mastery_only else "all"
    if args.nrows:
        tag += "_sample"
    proc = os.path.join(args.out_dir, "processed", tag)
    pykt = os.path.join(args.out_dir, "pykt", tag, "assist2012")
    res = os.path.join("results", tag)
    for d in (proc, pykt, res):
        os.makedirs(d, exist_ok=True)

    clean_path = os.path.join(proc, "assist2012_clean.csv")
    df.to_csv(clean_path, index=False)
    df.to_csv(os.path.join(pykt, "2012-2013-data-with-predictions-4-final.csv"), index=False)

    report["final_success_rate"] = float(df["correct"].mean())
    report_path = os.path.join(res, "cleaning_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nVersion : {tag}\nÉcrit : {clean_path}\nRapport : {report_path}")


if __name__ == "__main__":
    main()
