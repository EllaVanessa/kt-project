"""Contrôles complémentaires sur les données nettoyées (revue lot 1 : points V1, V2, D1).
À lancer depuis la racine du dépôt sur Colab, après la configuration (section 0)."""
import pandas as pd  # manipulation de tableaux

# Colonnes nécessaires aux contrôles (on ne charge que celles-ci pour économiser la mémoire)
COLS = ["problem_log_id", "user_id", "problem_id", "start_time",
        "problem_type", "correct", "attempt_count"]

for tag in ["all", "skillbuilder"]:                                   # les deux versions
    df = pd.read_csv(f"data/processed/{tag}/assist2012_clean.csv",    # données nettoyées
                     usecols=COLS, low_memory=False)
    print(f"\n===== {tag} : {len(df):,} interactions")

    # V1a : une même réponse (même problem_log_id) répétée sur plusieurs lignes ?
    #       (cas d'un problème associé à plusieurs compétences)
    n_a = df["problem_log_id"].duplicated().sum()
    # V1b : même élève, même problème, même instant, mais problem_log_id différent ?
    #       (on retire d'abord les répétitions de V1a pour ne pas les compter deux fois)
    uniq = df.drop_duplicates("problem_log_id")
    n_b = uniq.duplicated(["user_id", "problem_id", "start_time"]).sum()
    print("V1a même problem_log_id sur plusieurs lignes       :", n_a)
    print("V1b même (élève, problème, début), log différent   :", n_b)

    # V2 : effectif et taux de réussite par type de problème
    #      (la doc officielle dit open_response toujours noté correct ;
    #       ici 63 % de réussite dans all, type absent de skillbuilder)
    print("V2  réussite par type de problème :")
    print(df.groupby("problem_type")["correct"].agg(["size", "mean"]).round(3).to_string())

    # D1 : réussite selon le nombre de tentatives (5 ou plus regroupées)
    print("D1  réussite selon le nombre de tentatives :")
    print(df.groupby(df["attempt_count"].clip(upper=5))["correct"]
            .agg(["mean", "size"]).round(3).to_string())
