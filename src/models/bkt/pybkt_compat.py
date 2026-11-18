# Test de l'environnement du Lot 2 : pyBKT s'entraîne et s'évalue sur les fichiers du Lot 1.
# Réduit à 3 compétences : on vérifie que tout fonctionne, ce n'est pas encore l'entraînement.
import time

import pandas as pd

from src.models.bkt.pybkt_compat import Model                    # pyBKT corrigé (numpy / sklearn récents)

TAG = "skillbuilder"                                             # périmètre principal
train = pd.read_csv(f"data/pybkt/{TAG}/train_fold0.csv")         # fold 0 : entraînement
valid = pd.read_csv(f"data/pybkt/{TAG}/valid_fold0.csv")         # fold 0 : validation
print("colonnes :", train.columns.tolist())                      # attendu : order_id, user_id, skill_name, correct
print(f"entraînement : {len(train):,} lignes | validation : {len(valid):,} lignes")

# Les 3 compétences les plus fréquentes, en texte (pyBKT compare les noms comme des chaînes)
top3 = train["skill_name"].value_counts().index[:3].astype(str).tolist()

t0 = time.time()
model = Model(seed=42, num_fits=1)                               # 1 seule initialisation pour le test
model.fit(data=train, skills="|".join(top3))                     # pyBKT encadre lui-même par ^( )$
auc = model.evaluate(data=valid, metric="auc")                   # évalué sur les mêmes 3 compétences
print(f"compétences {top3} | AUC validation = {auc:.3f} | {time.time() - t0:.1f} s")
