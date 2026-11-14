# Knowledge Tracing explicable — ASSISTments 2012

PFS ENSA Marrakech — projet NAJAH-AI. Comparaison BKT / DKT / SAKT et explicabilité.

## Structure

```
data/raw/          CSV brut (non versionné)
data/processed/    données nettoyées (non versionné)
data/pykt/         entrée et sorties du prétraitement pyKT (non versionné)
data/pybkt/        split pyKT exporté au format pyBKT (non versionné)
notebooks/         EDA et analyses
src/preprocessing/ nettoyage, export pyBKT        (lot 1)
src/models/        BKT (lot 2), DKT/SAKT (lot 3)
src/evaluation/    module d'évaluation commun     (lot 2)
src/xai/           explicabilité                  (lot 4)
configs/           hyperparamètres
results/           métriques, figures, rapports de contrôle
report/            rapport LaTeX
```

## Organisation

- **Code** : ce dépôt GitHub.
- **Données** : dossier Google Drive partagé `kt-project-data/` (`raw/`, `processed/`, `pykt/`, `pybkt/`, `results/`).
- **Calcul** : Google Colab.

## Travailler sur Colab (première fois)

1. Accepter l'invitation GitHub au dépôt.
2. Dans Google Drive, *Partagés avec moi* → clic droit sur `kt-project-data` →
   **Organiser → Ajouter un raccourci → Mon Drive** (sinon Colab ne voit pas le dossier).
3. Créer un token GitHub : *Settings → Developer settings → Personal access tokens →
   Tokens (classic) → Generate new token (classic)*, cocher la case **repo**, durée 90 jours.
   (Les tokens « fine-grained » ne donnent pas accès au dépôt d'un autre utilisateur.)
4. Dans Colab, icône 🔑 (Secrets) → ajouter `GITHUB_TOKEN` avec ce token, et activer l'accès pour le notebook.
5. Ouvrir `notebooks/00_setup_colab.ipynb` et exécuter toutes les cellules.
   Copier ces cellules en tête de chaque notebook de travail.

## Pipeline données (lot 1)

À exécuter sur Colab après `00_setup_colab.ipynb` (déjà fait : les résultats sont sur le Drive).

```bash
# 1. Nettoyage (lit directement le zip brut)
python src/preprocessing/clean.py --raw data/raw/2012-2013-data-with-predictions-4-final.zip
python src/preprocessing/clean.py --raw data/raw/2012-2013-data-with-predictions-4-final.zip --mastery-only

# 2. Séquences + découpage par étudiant (pyKT : test 20 %, 5 folds, longueur max 200)
python src/preprocessing/run_pykt_split.py --tag all
python src/preprocessing/run_pykt_split.py --tag skillbuilder

# 3. Même découpage au format pyBKT + contrôle d'alignement
python src/preprocessing/pykt_to_pybkt.py --tag all
python src/preprocessing/pykt_to_pybkt.py --tag skillbuilder
```

## Données disponibles (Drive `kt-project-data/`)

| | all | skillbuilder |
|---|---|---|
| Élèves entraînement / test | 21 924 / 5 481 | 17 681 / 4 420 |
| Interactions entraînement / test | 2 119 192 / 502 182 | 1 339 933 / 319 607 |
| Compétences | 265 | 132 |
| DKT / SAKT (pyKT) | `pykt/all/` | `pykt/skillbuilder/` |
| BKT (pyBKT) | `pybkt/all/` | `pybkt/skillbuilder/` |

- `pykt/<tag>/data_config.json` : configuration à passer à pyKT (clé `assist2012_all` ou `assist2012_skillbuilder`).
- `pykt/<tag>/train_valid_sequences.csv`, `test_sequences.csv` : séquences pour DKT / SAKT.
- `pybkt/<tag>/train_fold{k}.csv`, `valid_fold{k}.csv`, `train_full.csv`, `test.csv` : colonnes `order_id, user_id, skill_name, correct`.
- Identifiants (élèves, compétences, questions) renumérotés par pyKT ; correspondance dans `pykt/<tag>/keyid2idx.json`.

## Points d'attention pour l'évaluation (lot 2)

1. **Interactions communes** : la découpe en séquences de 200 retire quelques interactions côté pyKT
   (test : 11 pour `all`, 8 pour `skillbuilder`) qui restent côté pyBKT. Calculer les métriques
   sur les interactions présentes dans les deux.
2. **Compétence non vue** : version `skillbuilder`, la compétence 127 n'apparaît qu'en test
   (1 interaction, 1 élève). L'exclure de l'évaluation pour **tous** les modèles.
3. **Écart avec le benchmark pyKT** (2 541 201 interactions annoncées pour assist2012) : nous en avons
   2 621 374, car nous conservons les interactions sans temps de réponse (non utilisé par DKT / SAKT).
4. pyKT 0.0.38 : `read_data_from_csv` d'assist2012 est incompatible avec pandas ≥ 2 ; remplacé par
   `write_data_txt` dans `run_pykt_split.py`.

## Règles de nettoyage

Colonne `actions` jamais chargée ; `skill_id` non nul ; doublons supprimés ;
`original == 1` ; `correct` binarisé (1 si = 1, sinon 0) ; temps de réponse ≤ 0
ou > 1 h mis à NaN dans `ms_first_response_clean` (colonne d'origine conservée) ; tri chronologique ; étudiants avec moins de 3 interactions retirés.
Option `--mastery-only` pour ne garder que les skill builders.

## Citation des données

Feng, Heffernan & Koedinger (2009) ; Wang, Heffernan & Heffernan (2015) si les colonnes d'affect sont utilisées.
https://sites.google.com/site/assistmentsdata/datasets/2012-13-school-data-with-affect
