"""
Lot 2 - Métriques du protocole d'évaluation (cahier des charges, section 6).

Principales : AUC-ROC et accuracy (seuil 0,5). Secondaire : log loss.
Les poids servent au bootstrap par élève (un élève tiré deux fois compte double).
"""
import numpy as np
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

EPS = 1e-7                                            # évite log(0) pour la log loss


def scores(y_true, y_prob, weights=None):
    """AUC, accuracy et log loss d'un jeu de prédictions."""
    y = np.asarray(y_true)
    p = np.clip(np.asarray(y_prob, dtype=float), EPS, 1 - EPS)
    return {
        "auc": float(roc_auc_score(y, p, sample_weight=weights)),
        "accuracy": float(accuracy_score(y, p >= 0.5, sample_weight=weights)),
        "log_loss": float(log_loss(y, p, sample_weight=weights, labels=[0, 1])),
    }
