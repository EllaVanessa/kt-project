# Knowledge Tracing explicable — ASSISTments 2012

PFS ENSA Marrakech — projet NAJAH-AI. Comparaison BKT / DKT / SAKT sur ASSISTments 2012
et explicabilité des prédictions (SHAP, occlusion, attention).

- **Rapport** (L6) : `Rapport_PFS_KT_v5_corrige.pdf` ; **présentation** (L7) : `Presentation_PFS_KT_v2.pdf`.
- **Code** (L3, L5) : ce dépôt, branche `main` (les branches `lot2` à `lot4` sont fusionnées).
- **Données et résultats** (L2, L4) : dossier Google Drive partagé
  [`kt-project-data`](https://drive.google.com/drive/folders/1K1jGzzXX0AZ-j0dRd1E6pnZT1XeMtRy_).

## Résultats principaux

AUC-ROC sur le jeu de test (mêmes interactions pour les trois modèles), intervalle de confiance à 95 %
par bootstrap par élève (1 000 tirages). Détail : rapport, chapitre 5, et `results/<tag>/eval/` sur le Drive.

| Périmètre | BKT | DKT | SAKT | DKT − BKT | SAKT − BKT |
|---|---|---|---|---|---|
| `skillbuilder` (principal) | 0,6790 | **0,7157** | 0,6788 | +0,037 (p ≤ 0,003) | −0,0003 (p = 0,85) |
| `all` | 0,6848 | **0,7331** | 0,7014 | +0,048 (p ≤ 0,003) | +0,017 (p ≤ 0,003) |

Explicabilité (`skillbuilder`, 400 élèves du test, rapport chapitre 6) : le dernier exercice pèse 5,6 fois
le poids uniforme selon SHAP sur DKT ; les exercices de même compétence portent 37 % de l'importance pour
22 % de l'historique ; le sens de l'effet est celui attendu pour 95 % des exercices de même compétence ;
SHAP (DKT) et l'attention (SAKT) convergent peu (Spearman médian 0,11 ; 32 % du top 5 en commun contre 23 % au hasard).

## Structure

```
data/raw/          CSV brut (non versionné, sur le Drive)
data/processed/    données nettoyées (non versionné, sur le Drive)
data/pykt/         entrée et sorties du prétraitement pyKT (non versionné, sur le Drive)
data/pybkt/        split pyKT exporté au format pyBKT (non versionné, sur le Drive)
notebooks/         un notebook Colab par lot (00 à 04)
src/preprocessing/ nettoyage, découpage, export pyBKT          (lot 1)
src/checks/        contrôles automatiques                      (lot 1)
src/models/        BKT (lot 2), DKT, SAKT, réglage, sauvegarde (lot 3)
src/evaluation/    module d'évaluation commun                  (lot 2)
src/xai/           explicabilité                               (lot 4)
configs/, report/, results/   vides dans le dépôt : configurations, résultats et figures sont sur le Drive
```

| Notebook | Contenu |
|---|---|
| `00_setup_colab.ipynb` | Montage du Drive, clonage du dépôt, installation des bibliothèques |
| `01_lot1_preparation.ipynb` | Nettoyage, analyse exploratoire, découpage par élève |
| `02_lot2_bkt_evaluation.ipynb` | BKT, analyse des paramètres, évaluation comparative |
| `03_lot3_dkt_sakt.ipynb` | DKT, SAKT, réglage des hyperparamètres, sauvegarde des modèles |
| `04_lot4_xai.ipynb` | Explications SHAP, occlusion et attention ; analyses RQ2 et RQ3 ; études de cas |

Les notebooks 02 et 04 sont enregistrés sans sorties : leurs résultats (tableaux, figures) sont dans
`results/` sur le Drive. Certains notebooks récupèrent encore le code depuis les branches `lot2` à `lot4`,
qui sont donc conservées.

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

# 3. Même découpage par élève pour les deux versions : skillbuilder reprend le rôle
#    (test ou fold) de chaque élève dans all (revue du lot 1, point I1)
python src/preprocessing/align_split.py --tag skillbuilder --ref all

# 4. Même découpage au format pyBKT + contrôle d'alignement
python src/preprocessing/pykt_to_pybkt.py --tag all
python src/preprocessing/pykt_to_pybkt.py --tag skillbuilder

# 5. Contrôles
python src/checks/check_split_alignment.py   # doit afficher trois zéros
python src/checks/check_drive_files.py       # liste les fichiers présents / manquants
python src/checks/check_lot1_review.py       # doublons, types de problèmes, tentatives
```

## BKT et évaluation (lot 2)

```bash
python src/models/bkt/train_bkt.py --tag skillbuilder        # 5 folds + test
python src/models/bkt/train_bkt.py --tag all
python src/models/bkt/analyze_params.py --tag skillbuilder   # compétences interprétables / dégénérées / rares
python src/models/bkt/analyze_params.py --tag all
```

BKT standard (pyBKT compilé) : un modèle par compétence, 5 initialisations, graine 42.
Sorties : `results/<tag>/predictions/bkt_<split>.csv` et `results/<tag>/bkt/`.

Évaluation commune des trois modèles, une fois leurs prédictions écrites :

```bash
python src/evaluation/run_evaluation.py --tag skillbuilder   # métriques, IC bootstrap, tests (Holm)
python src/evaluation/subgroups.py --tag skillbuilder        # AUC par sous-population
python src/evaluation/errors.py --tag skillbuilder           # erreurs à forte confiance
# idem avec --tag all
```

Sorties : `results/<tag>/eval/`. Format des prédictions : `src/evaluation/FORMAT_PREDICTIONS.md`.

## DKT et SAKT (lot 3)

Implémentations de pyKT 0.0.38, niveau compétence, longueur maximale 200, Adam, arrêt anticipé sur le fold 0,
graine 42. Configuration initiale des scripts : embedding 200, dropout 0,2, lr 10⁻³ (8 têtes pour SAKT).

```bash
# Réglage sur skillbuilder (6 configurations par modèle ; entraînement folds 1-4, validation fold 0)
python src/models/tune.py --model dkt
python src/models/tune.py --model sakt

# Configurations retenues sur skillbuilder
python src/models/dkt/train_dkt.py  --tag skillbuilder --emb-size 100
python src/models/sakt/train_sakt.py --tag skillbuilder --emb-size 256

# all : configuration initiale conservée (gain du réglage < 0,002 d'AUC)
python src/models/dkt/train_dkt.py  --tag all
python src/models/sakt/train_sakt.py --tag all

# Modèles sauvegardés et poids d'attention pour le lot 4
python src/models/save_best_models.py
python src/models/extract_sakt_attention.py
```

Sorties : `results/<tag>/predictions/{dkt,sakt}_<split>.csv` et `results/skillbuilder/{dkt,sakt}/best_model/`.

## Explicabilité (lot 4)

```bash
python src/xai/check_models.py --tag skillbuilder            # les modèles sauvegardés retrouvent l'AUC du lot 3
python src/xai/run_xai.py --tag skillbuilder --n-targets 20  # essai rapide
python src/xai/run_xai.py --tag skillbuilder                 # 400 élèves + 4 élèves types (86 min sur CPU)
python src/xai/analyze.py --tag skillbuilder                 # récence, compétence, signe, RQ2, RQ3
python src/xai/cases.py --tag skillbuilder                   # fiches des études de cas
```

Méthodes : SHAP par permutation (`shap.PermutationExplainer`, additivité vérifiée à 10⁻¹⁵ près, double
précision), occlusion et poids d'attention de SAKT. Détails : `src/xai/README.md`.
Sorties : `results/skillbuilder/xai/` (`targets.csv`, `attributions.csv`, `analysis/`, `figures/`).

## Données disponibles (Drive `kt-project-data/`)

> Les deux versions partagent le **même découpage par élève** : chaque élève de `skillbuilder`
> a le même rôle (test ou fold) que dans `all` (`align_split.py`, contrôle `check_split_alignment.py` = 0 / 0 / 0).

| | all | skillbuilder |
|---|---|---|
| Élèves entraînement / test | 21 924 / 5 481 | 17 738 / 4 363 |
| Interactions entraînement / test | 2 119 192 / 502 182 | 1 346 528 / 313 012 |
| Compétences | 265 | 132 |
| DKT / SAKT (pyKT) | `pykt/all/` | `pykt/skillbuilder/` |
| BKT (pyBKT) | `pybkt/all/` | `pybkt/skillbuilder/` |

- `pykt/<tag>/data_config.json` : configuration à passer à pyKT (clé `assist2012_all` ou `assist2012_skillbuilder`).
- `pykt/<tag>/train_valid_sequences.csv`, `test_sequences.csv` : séquences pour DKT / SAKT.
- `pybkt/<tag>/train_fold{k}.csv`, `valid_fold{k}.csv`, `train_full.csv`, `test.csv` : colonnes `order_id, user_id, skill_name, correct`.
- Identifiants (élèves, compétences, questions) renumérotés par pyKT ; correspondance dans `pykt/<tag>/keyid2idx.json`.

## Points d'attention pour l'évaluation (lot 2)

1. **Interactions communes** : la découpe en séquences de 200 retire quelques interactions côté pyKT
   (test : 11 pour `all`, 13 pour `skillbuilder`) qui restent côté pyBKT. pyKT ne prédit pas non plus
   la première interaction de chaque séquence ; le module d'évaluation (lot 2) fixe l'ensemble commun. Calculer les métriques
   sur les interactions présentes dans les deux.
2. **Compétences du test absentes de l'entraînement** : aucune dans les deux versions après l'alignement
   (la compétence 127 de `skillbuilder` posait problème avec l'ancien découpage indépendant).
3. **Écart avec le benchmark pyKT** (2 541 201 interactions, 27 066 élèves annoncés pour assist2012,
   contre 2 621 374 et 27 405 pour `all`). Notre version `all` n'est **pas identique** au benchmark ;
   elle en diffère sur deux points qui jouent en sens opposés :
   - pyKT supprime les interactions sans temps de réponse ; nous les conservons (temps non utilisé par DKT / SAKT) ;
   - pyKT ne lit pas la colonne `original` et conserve donc le scaffolding ; nous le retirons (88 189 lignes).
4. pyKT 0.0.38 : `read_data_from_csv` d'assist2012 est incompatible avec pandas ≥ 2 ; remplacé par
   `write_data_txt` dans `run_pykt_split.py`.

## Contrôles qualité (revue du lot 1)

| Contrôle | all | skillbuilder | Décision |
|---|---|---|---|
| V1a : même `problem_log_id` sur plusieurs lignes | 0 | 0 | rien à faire |
| V1b : même (élève, problème, début), log différent | 0 | 0 | rien à faire |
| V2 : problèmes `open_response` | 773 (0,03 %), réussite 63 % | 0 | conservés (effet négligeable, pas notés systématiquement corrects) |
| D1 : réussite si `attempt_count` ≥ 2 | ≈ 0 % | ≈ 0 % | règle ci-dessous |
| D1 : interactions avec 0 tentative | 11 438 (réussite 4,2 %) | 7 682 (0 %) | conservées, documentées |

## Règle sur les colonnes de comportement (fuite d'information)

`correct` vaut 1 seulement si l'élève répond juste **au premier essai et sans aide**. Pour l'interaction
en cours, `hint_count` (au moins 1 indice ⇒ `correct` = 0) et `attempt_count` (au moins 2 tentatives ⇒
premier essai faux) **décrivent donc le résultat**. Ces colonnes, ainsi que l'affect estimé, ne peuvent être
utilisées que pour les **interactions passées** (sous-populations, analyse d'erreurs, explicabilité).

## Périmètres d'analyse

- **Principal : `skillbuilder`** (« skill-builder dataset » du cahier de l'encadrant) : réglage des
  hyperparamètres, tests statistiques, sous-populations, explicabilité.
- **Robustesse et référence : `all`** : même découpage par élève que `skillbuilder` ; DKT et SAKT y gardent
  la configuration initiale (le réglage sur `skillbuilder` n'apporte que moins de 0,002 d'AUC) ; comparaison au benchmark pyKT.

## Règles de nettoyage

Colonne `actions` jamais chargée ; `skill_id` non nul ; doublons supprimés ;
`original == 1` ; `correct` binarisé (1 si = 1, sinon 0) ; temps de réponse ≤ 0
ou > 1 h mis à NaN dans `ms_first_response_clean` (colonne d'origine conservée) ; tri chronologique ; étudiants avec moins de 3 interactions retirés.
Option `--mastery-only` pour ne garder que les skill builders.

## Versions

Environnement Colab de référence (novembre 2026) : Python 3.13, pandas 2.2.3, numpy 2.4.6,
scikit-learn 1.6.1, torch 2.14.1 ; pyKT 0.0.38, pyBKT 1.4.3, shap 0.54.1 (figés dans `requirements.txt`).

**pyBKT doit être installé en version compilée (C++)**, environ 60 fois plus rapide que la version
pur Python installée par défaut ; les deux versions ne donnent pas exactement les mêmes paramètres.
La cellule « 4. Installer les bibliothèques manquantes » du notebook 00 s'en charge :
`pip install -q --no-build-isolation --no-binary pyBKT --force-reinstall --no-deps pyBKT==1.4.3`.
pyBKT s'importe via `src/models/bkt/pybkt_compat.py`, qui corrige deux incompatibilités de
pyBKT 1.4.3 (numpy ≥ 2.4, scikit-learn ≥ 1.8) ; la ligne affichée à l'import indique la version active.

## Citation des données

Feng, Heffernan & Koedinger (2009) ; Wang, Heffernan & Heffernan (2015) si les colonnes d'affect sont utilisées.
https://sites.google.com/site/assistmentsdata/datasets/2012-13-school-data-with-affect
