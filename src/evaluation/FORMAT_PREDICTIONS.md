# Format commun des prédictions (Lot 2 → Lots 3 et 4)

Le module d'évaluation compare BKT, DKT et SAKT **sur exactement les mêmes interactions**.
Chaque modèle doit donc écrire ses prédictions dans le format ci-dessous.
Le code de référence est `src/evaluation/predictions.py` (fonctions `save`, `load`, `validate`).

## Fichiers

```
results/<tag>/predictions/<modèle>_<split>.csv
```

| Élément | Valeurs |
|---|---|
| `<tag>` | `skillbuilder` (principal), `all` (robustesse) |
| `<modèle>` | `bkt`, `dkt`, `sakt` (minuscules, chiffres, `_`) |
| `<split>` | `fold0` … `fold4` : prédictions sur les élèves du fold *k*, modèle entraîné sur les 4 autres folds ; `test` : prédictions sur le jeu de test, modèle entraîné sur tout `train_valid` |

## Colonnes (dans cet ordre)

| Colonne | Contenu |
|---|---|
| `uid` | identifiant pyKT de l'élève (colonne `uid` de `data/pykt/<tag>/*.csv`) |
| `pos` | rang de l'interaction dans la séquence **complète** de l'élève, à partir de 0, tel que dans `data/pykt/<tag>/train_valid.csv` ou `test.csv` |
| `skill_id` | identifiant pyKT de la compétence (`concepts`) |
| `y_true` | réponse observée (0 ou 1) |
| `y_prob` | probabilité prédite de réussite, calculée **sans** la réponse à `pos` |

## Règles

1. La clé `(uid, pos)` est unique dans un fichier.
2. Une interaction non prédite est **absente** du fichier : jamais de valeur par défaut (0,5, moyenne…).
   Le module d'évaluation ne garde que les interactions prédites par tous les modèles.
3. Écrire avec `predictions.save(df, tag, modèle, split)`, qui valide le format avant d'écrire.
4. `predictions.check_against_pykt` vérifie que chaque `(uid, pos)` correspond bien à la même
   compétence et à la même réponse dans les fichiers pyKT : à lancer avant de livrer.

## Lancer l'évaluation

```
python src/evaluation/run_evaluation.py --tag skillbuilder
```

Le script évalue tous les modèles qui ont un fichier `test`, sur les seules interactions
prédites par tous : métriques par fold et moyenne ± écart-type, métriques du test avec
intervalles de confiance à 95 % (bootstrap par élève), comparaisons deux à deux de l'AUC
(bootstrap avec correction de Holm, et test de DeLong pour référence), courbes ROC.
Sorties dans `results/<tag>/eval/`.

## Remarque pour pyKT (Lot 3)

Dans `test_sequences.csv` (et `train_valid_sequences.csv`), une séquence longue est découpée en
morceaux consécutifs de 200 interactions ; pyKT ne prédit pas la première interaction de chaque
morceau. Le morceau *j* d'un élève commence donc à `pos = 200 × j`, et la prédiction d'indice *i*
dans ce morceau correspond à `pos = 200 × j + i` (*i* ≥ 1). Un utilitaire de conversion depuis
les sorties de pyKT sera ajouté à `src/evaluation/`.
