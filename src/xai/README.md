# Lot 4 — Explicabilité (`src/xai/`)

Explique les prédictions des modèles finaux du Lot 3 (`results/skillbuilder/{dkt,sakt}/best_model`)
sur le jeu de test `skillbuilder` : quelles interactions passées font monter ou baisser la
probabilité de réussite prédite ?

| Fichier | Rôle | GPU |
|---|---|---|
| `data.py` | séquences de test, déroulement des interactions (indices, tentatives, temps, affect), noms des compétences, paramètres BKT | non |
| `models.py` | chargement des modèles du Lot 3, prédiction d'une interaction cible | — |
| `attribution.py` | occlusion (DKT, SAKT), SHAP par permutation (DKT, SAKT), attention (SAKT) | — |
| `check_models.py` | contrôle : les modèles rechargés retrouvent-ils l'AUC du Lot 2 ? | conseillé |
| `run_xai.py` | calcule toutes les explications (400 cibles au hasard + 4 élèves types) | **oui** |
| `analyze.py` | récence, compétence, signe, RQ2 (comportement, affect, BKT), RQ3 (convergence) | non |
| `cases.py` | études de cas lisibles par un enseignant (figures + texte) | non |

## Ordre d'exécution (notebook `notebooks/04_lot4_xai.ipynb`)

```bash
python src/xai/check_models.py --tag skillbuilder
python src/xai/run_xai.py      --tag skillbuilder --n-targets 20     # essai (~2 min)
python src/xai/run_xai.py      --tag skillbuilder                    # complet (400 cibles)
python src/xai/analyze.py      --tag skillbuilder
python src/xai/cases.py        --tag skillbuilder
```

Sorties dans `results/skillbuilder/xai/` (Drive) : `targets.csv`, `attributions.csv`,
`analysis/` (tableaux, `summary.json`, `resume.md`, `etudes_de_cas.md`), `figures/`.

## Choix de méthode (à reprendre dans le rapport)

- **Cible** : la prédiction de l'interaction *t* d'un morceau pyKT, à partir des interactions 0 … *t*-1.
- **Occlusion** : p(complet) − p(sans l'interaction *j*). Référence « fidèle » au modèle.
- **SHAP** : valeurs de Shapley des interactions passées (`shap.PermutationExplainer`) ; une
  interaction absente est remplacée par l'interaction moyenne (moyenne de la table des
  plongements). Additivité exacte : somme = p(réel) − p(tout « moyen »).
  *GradientExplainer* (piste initiale du cahier des charges) a été testé : sur un LSTM,
  l'écart d'additivité atteignait 20 à 300 % de l'effet total même avec 500 échantillons.
- **Attention** : poids de la requête qui prédit *t*, moyennés sur les 8 têtes, couche 1
  (interactions brutes) et couche 2. Ce n'est pas un effet signé (Jain & Wallace, 2019 ;
  Wiegreffe & Pinter, 2019) : on le confronte à l'occlusion du même modèle.
- **Précision** : les explications sont calculées en `float64`. En `float32`, l'erreur
  d'arrondi s'accumule sur les 200 pas du LSTM et la sortie peut varier de plusieurs
  points selon la taille du lot.
- **Règle D1** : indices, tentatives, temps et affect ne servent que pour les interactions
  **passées**. Les modèles ne les voient pas : toute association est une association, pas une cause.
