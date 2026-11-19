"""
Lot 2 - Tests statistiques pour comparer des modèles sur les mêmes interactions.

Les interactions d'un même élève ne sont pas indépendantes. On utilise donc :
  - un bootstrap par élève (principal) : on tire des élèves avec remise, toutes leurs
    interactions suivent. Intervalles de confiance et test de la différence d'AUC.
  - le test de DeLong (secondaire, pour comparaison avec la littérature) : il suppose
    les interactions indépendantes, ses p-valeurs sont donc trop optimistes ici.
"""
import numpy as np
from scipy import stats as sps
from sklearn.metrics import roc_auc_score

from src.evaluation.metrics import scores


# ---------- DeLong (Sun & Xu, 2014 : algorithme rapide) ----------
def _midrank(x):
    """Rangs moyens, base 1 (ex aequo partagés) : base de l'estimateur de DeLong."""
    return sps.rankdata(x, method="average")


def delong(y, p1, p2):
    """Test de DeLong apparié : renvoie (auc1, auc2, différence, p-valeur bilatérale)."""
    y = np.asarray(y).astype(bool)
    preds = np.vstack([p1, p2]).astype(float)
    pos, neg = preds[:, y], preds[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(r) for r in pos])        # rangs parmi les positifs
    ty = np.array([_midrank(r) for r in neg])        # rangs parmi les négatifs
    tz = np.array([_midrank(r) for r in preds[:, np.r_[np.where(y)[0], np.where(~y)[0]]]])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n                       # composantes structurelles
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = aucs[0] - aucs[1]
    z = diff / np.sqrt(var) if var > 0 else np.inf
    return aucs[0], aucs[1], diff, float(2 * sps.norm.sf(abs(z)))


# ---------- Bootstrap par élève ----------
def student_weights(uid, n_boot, seed):
    """Pour chaque tirage : poids de chaque ligne = nombre de fois où son élève est tiré."""
    codes = np.unique(np.asarray(uid), return_inverse=True)[1]
    n_students = codes.max() + 1
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        draws = np.bincount(rng.integers(0, n_students, n_students), minlength=n_students)
        yield draws[codes]                           # poids entier par interaction


def bootstrap(aligned, models, n_boot=1000, seed=42, alpha=0.05):
    """Bootstrap par élève sur un jeu aligné.

    Renvoie (ic, diffs) :
      ic    : {modèle: {métrique: (borne basse, borne haute)}}
      diffs : {(a, b): tableau des AUC(a) - AUC(b) sur les tirages}
    """
    y = aligned["y_true"].to_numpy()
    probs = {m: aligned[f"p_{m}"].to_numpy() for m in models}
    draws = {m: {"auc": [], "accuracy": [], "log_loss": []} for m in models}
    pairs = [(a, b) for i, a in enumerate(models) for b in models[i + 1:]]
    diffs = {pr: [] for pr in pairs}
    for w in student_weights(aligned["uid"], n_boot, seed):
        keep = w > 0
        yw, ww = y[keep], w[keep]
        auc_b = {}
        for m in models:
            s = scores(yw, probs[m][keep], ww)
            auc_b[m] = s["auc"]
            for k in draws[m]:
                draws[m][k].append(s[k])
        for a, b in pairs:
            diffs[(a, b)].append(auc_b[a] - auc_b[b])
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    ic = {m: {k: tuple(np.percentile(v, q)) for k, v in draws[m].items()} for m in models}
    return ic, {pr: np.asarray(v) for pr, v in diffs.items()}


def bootstrap_pvalue(d):
    """p-valeur bilatérale de H0 « différence nulle », à partir des tirages bootstrap."""
    d = np.asarray(d)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(min(1.0, max(p, 1 / len(d))))      # jamais 0 : borne par 1 / nombre de tirages


# ---------- Tests appariés sur les folds (cahier des charges, § 6) ----------
def paired_folds(x, y):
    """t-test apparié et test de Wilcoxon sur les scores par fold de deux modèles.

    Renvoie (p_ttest, p_wilcoxon), bilatérales. Deux limites à rappeler dans le rapport :
      - avec 5 folds, le Wilcoxon exact ne descend pas sous 2 / 2**5 = 0,0625 ;
      - les ensembles d'entraînement des folds se recouvrent : le t-test sous-estime
        la variance (Dietterich, 1998). Le bootstrap par élève reste le test principal.
    """
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    if np.allclose(d, 0):
        return 1.0, 1.0                                 # modèles identiques sur chaque fold
    p_t = float(sps.ttest_rel(x, y).pvalue) if np.std(d) > 0 else float("nan")
    p_w = float(sps.wilcoxon(d, alternative="two-sided").pvalue)   # exact pour peu de folds
    return p_t, p_w


def holm(pvalues):
    """Correction de Holm pour comparaisons multiples (renvoie les p-valeurs ajustées)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def auc_reference(y, p):
    """AUC de scikit-learn, pour vérifier DeLong dans les tests."""
    return roc_auc_score(y, p)
