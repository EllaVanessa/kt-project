"""Diagnostic (revue lot 1, point B1) : quels fichiers de données existent vraiment
sur le Drive ? À lancer sur Colab après la configuration (section 0)."""
import os  # parcours des dossiers

ATTENDUS = {  # fichiers que l'équipe doit trouver, par version (chemins depuis la racine du dépôt)
    "data/processed/{t}": ["assist2012_clean.csv"],
    "data/pykt/{t}": ["data_config.json", "keyid2idx.json", "train_valid.csv",
                 "train_valid_sequences.csv", "test.csv", "test_sequences.csv",
                 "test_window_sequences.csv", "test_question_sequences.csv",
                 "test_question_window_sequences.csv"],
    "data/pybkt/{t}": [f"train_fold{k}.csv" for k in range(5)]
                 + [f"valid_fold{k}.csv" for k in range(5)] + ["train_full.csv", "test.csv"],
    "results/{t}": ["cleaning_report.json", "alignment_check.json"],
}

for t in ["all", "skillbuilder"]:                                  # les deux versions
    print(f"\n===== {t}")
    for dossier, fichiers in ATTENDUS.items():
        d = dossier.format(t=t)                                    # data/ et results/ sont reliés au Drive
        for f in fichiers:
            p = os.path.join(d, f)
            if os.path.exists(p):                                  # présent : on affiche sa taille
                print(f"  OK       {os.path.getsize(p)/1e6:9.1f} Mo  {p}")
            else:                                                  # absent : à régénérer
                print(f"  MANQUANT               {p}")
