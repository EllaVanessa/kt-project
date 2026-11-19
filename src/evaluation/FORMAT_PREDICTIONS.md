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
python src/evaluation/subgroups.py --tag skillbuilder
python src/evaluation/errors.py --tag skillbuilder
```

Les scripts évaluent tous les modèles qui ont un fichier `test`, sur les seules interactions
prédites par tous :
- `run_evaluation.py` : métriques par fold et moyenne ± écart-type, tests appariés sur les
  folds (t-test et Wilcoxon, Holm), métriques du test avec intervalles de confiance à 95 %
  (bootstrap par élève), comparaisons deux à deux de l'AUC (bootstrap avec correction de Holm,
  et test de DeLong pour référence), courbes ROC ;
- `subgroups.py` : métriques par sous-population (démarrage à froid, rang de l'essai,
  réussite passée…), par compétence, et calibration ;
- `errors.py` : erreurs à forte confiance et profil des interactions concernées.

Sorties dans `results/<tag>/eval/`. Dans le notebook du Lot 2, la section C lance les trois.

## Prédictions pyKT (Lot 3) : conversion automatique

`src/evaluation/pykt_convert.py` convertit la sortie de pyKT vers ce format, retrouve la
clé `(uid, pos)` de chaque prédiction et vérifie tout contre les fichiers pyKT.

**1. Obtenir la sortie de pyKT.** C'est le fichier écrit par
`pykt.models.evaluate_model.evaluate(model, loader, model_name, save_path=...)`, une ligne par
séquence, dans l'ordre du fichier de séquences :

- **test** : avec `save_model=False`, `train_model` de pyKT l'écrit déjà dans le dossier de
  sauvegarde (`<emb_type>_test_predictions.txt` et `<emb_type>_test_window_predictions.txt`) ;
  sinon, appeler `evaluate(...)` avec `save_path` sur le meilleur modèle ;
- **fold k** : appeler `evaluate(model, valid_loader, model_name, save_path=...)` avec le modèle
  entraîné sur les 4 autres folds (pyKT ne l'écrit pas tout seul).

**2. Convertir** (depuis la racine du dépôt) :

```
python src/evaluation/pykt_convert.py --tag skillbuilder --model dkt --split test  --pred-file <fichier>
python src/evaluation/pykt_convert.py --tag skillbuilder --model dkt --split fold0 --pred-file <fichier>
python src/evaluation/pykt_convert.py --tag skillbuilder --model dkt --split test  --pred-file <fichier> --window
```

`--window` : prédictions faites sur `test_window_sequences.csv` (fenêtres glissantes : seule la
1re interaction de chaque élève n'est pas prédite). Sans `--window` : `test_sequences.csv`
(morceaux de 200 : la 1re interaction de chaque morceau n'est pas prédite). Le choix relève du
protocole du Lot 3 ; il doit être le même pour DKT et SAKT et être indiqué dans le rapport. La
validation croisée utilise toujours les morceaux (`train_valid_sequences.csv`).

En cas d'erreur (mauvais fichier de séquences, ordre des lignes modifié), le script s'arrête
avec un message explicite au lieu d'écrire des prédictions mal alignées.
