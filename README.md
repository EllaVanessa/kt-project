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

```bash
# 1. Télécharger le dataset dans data/raw/
pip install gdown
gdown 1cU6Ft4R3hLqA7G1rIGArVfelSZvc6RxY -O data/raw/
# décompresser si nécessaire -> data/raw/2012-2013-data-with-predictions-4-final.csv

# 2. Nettoyage (essai rapide puis complet)
python src/preprocessing/clean.py --raw data/raw/2012-2013-data-with-predictions-4-final.csv --nrows 200000
python src/preprocessing/clean.py --raw data/raw/2012-2013-data-with-predictions-4-final.csv

# 3. Prétraitement pyKT (séquences + split par étudiant : test 20 % + 5 folds)
git clone https://github.com/pykt-team/pykt-toolkit.git
# dans pykt-toolkit/examples/, pointer le chemin assist2012 vers data/pykt/assist2012/ puis :
python data_preprocess.py --dataset_name=assist2012

# 4. Export du même split pour pyBKT + contrôle d'alignement
python src/preprocessing/pykt_to_pybkt.py

# 5. EDA
#    notebooks/01_eda.py
```

## Règles de nettoyage

Colonne `actions` jamais chargée ; `skill_id` non nul ; doublons supprimés ;
`original == 1` ; `correct` binarisé (1 si = 1, sinon 0) ; temps de réponse ≤ 0
ou > 1 h mis à NaN ; tri chronologique ; étudiants avec moins de 3 interactions retirés.
Option `--mastery-only` pour ne garder que les skill builders.

## Citation des données

Feng, Heffernan & Koedinger (2009) ; Wang, Heffernan & Heffernan (2015) si les colonnes d'affect sont utilisées.
https://sites.google.com/site/assistmentsdata/datasets/2012-13-school-data-with-affect
