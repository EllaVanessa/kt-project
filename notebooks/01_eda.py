# %% [markdown]
# # Lot 1 — Analyse exploratoire (ASSISTments 2012-2013, données nettoyées)
# À ouvrir dans VS Code / Jupyter (cellules `# %%`) ou à convertir :
# `jupytext --to notebook notebooks/01_eda.py`

# %%
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

VERSION = "all"   # "all" ou "skillbuilder"
ROOT = ".." if os.path.basename(os.getcwd()) == "notebooks" else "."
FIG = os.path.join(ROOT, "results", VERSION, "figures")
os.makedirs(FIG, exist_ok=True)
sns.set_theme(style="whitegrid")

df = pd.read_csv(os.path.join(ROOT, "data", "processed", VERSION, "assist2012_clean.csv"),
                 low_memory=False)
df["start_time"] = pd.to_datetime(df["start_time"], format="ISO8601")
df.shape

# %% [markdown]
# ## 1. Vue d'ensemble

# %%
overview = {
    "interactions": len(df),
    "étudiants": df["user_id"].nunique(),
    "compétences": df["skill_id"].nunique(),
    "problèmes": df["problem_id"].nunique(),
    "taux de réussite": round(df["correct"].mean(), 4),
    "période": f"{df['start_time'].min():%Y-%m-%d} → {df['start_time'].max():%Y-%m-%d}",
}
pd.Series(overview)

# %%
with open(os.path.join(ROOT, "results", VERSION, "cleaning_report.json"), encoding="utf-8") as f:
    pd.DataFrame(json.load(f)["steps"])

# %% [markdown]
# ## 2. Longueur des séquences par étudiant

# %%
seq_len = df.groupby("user_id").size()
print(seq_len.describe())
fig, ax = plt.subplots(figsize=(7, 4))
sns.histplot(seq_len, bins=60, log_scale=(True, False), ax=ax)
ax.set(xlabel="Nombre d'interactions par étudiant (échelle log)", ylabel="Étudiants")
fig.tight_layout(); fig.savefig(f"{FIG}/eda_seq_length.png", dpi=200)

# %% [markdown]
# ## 3. Compétences : fréquence et difficulté

# %%
skills = (df.groupby(["skill_id", "skill"])
            .agg(n=("correct", "size"), success=("correct", "mean"),
                 students=("user_id", "nunique"))
            .reset_index().sort_values("n", ascending=False))
skills.head(15)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(skills["n"], bins=50, log_scale=(True, False), ax=axes[0])
axes[0].set(xlabel="Interactions par compétence (log)", ylabel="Compétences")
sns.histplot(skills["success"], bins=30, ax=axes[1])
axes[1].set(xlabel="Taux de réussite par compétence", ylabel="Compétences")
fig.tight_layout(); fig.savefig(f"{FIG}/eda_skills.png", dpi=200)

# %% [markdown]
# ## 4. Comportement : tentatives, indices, temps de réponse

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(df["attempt_count"].clip(upper=10), discrete=True, ax=axes[0])
axes[0].set(xlabel="Tentatives (≥10 regroupées)")
sns.histplot(df["hint_count"].clip(upper=10), discrete=True, ax=axes[1])
axes[1].set(xlabel="Indices demandés (≥10 regroupés)")
sns.histplot(df.get("ms_first_response_clean", df["ms_first_response"]).dropna() / 1000, bins=80,
             log_scale=(True, False), ax=axes[2])
axes[2].set(xlabel="Temps de 1re réponse (s, log)")
fig.tight_layout(); fig.savefig(f"{FIG}/eda_behaviour.png", dpi=200)

# %%
# Réussite selon le comportement
df.assign(hints=df["hint_count"].clip(upper=5)).groupby("hints")["correct"].mean()

# %% [markdown]
# ## 5. Affect prédit

# %%
aff_cols = [c for c in df.columns if c.startswith("Average_confidence")]
aff = df[aff_cols + ["correct"]].dropna()
print(f"Lignes avec affect : {len(aff):,} ({len(aff)/len(df):.1%})")
aff.groupby("correct")[aff_cols].mean().T

# %%
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(aff.corr(), annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
fig.tight_layout(); fig.savefig(f"{FIG}/eda_affect_corr.png", dpi=200)

# %% [markdown]
# ## 6. Constats à reporter dans le rapport
# - Distribution très asymétrique des longueurs de séquences → impact sur DKT/SAKT (troncature) et sur l'analyse « démarrage à froid ».
# - Compétences très déséquilibrées → certaines compétences BKT auront peu de données.
# - Lien réussite / indices / tentatives → variables pertinentes pour le lot 4 (XAI).
# - Taux de couverture des variables d'affect.
