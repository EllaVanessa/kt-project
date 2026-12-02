"""
Lot 4 - Chargement des modèles finaux (Lot 3) et fonctions de prédiction ciblée.

Convention : expliquer la prédiction de l'interaction t d'un morceau, c'est expliquer
P(réussite à t | interactions 0 .. t-1). Les deux modèles reçoivent les mêmes entrées
(compétence, réponse) des interactions passées ; SAKT reçoit en plus la compétence
de l'interaction à prédire (requête de l'attention), DKT la lit dans sa sortie.
"""
import os
import sys
import types

import numpy as np
import torch

# pyKT importe `turtle` (interface graphique) sans s'en servir : module factice si absent
try:
    import turtle  # noqa: F401
except Exception:
    sys.modules["turtle"] = types.SimpleNamespace(forward=lambda *a, **k: None)

from pykt.models import init_model                                  # noqa: E402

from src.xai.data import load_config                                # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Configurations retenues par le réglage du Lot 3 (src/models/save_best_models.py)
BEST = {
    "dkt": lambda one: {"emb_size": 100, "dropout": 0.2},
    "sakt": lambda one: {"seq_len": one["maxlen"], "emb_size": 256, "num_attn_heads": 8,
                         "dropout": 0.2},
}


def load_model(tag, name, double=False):
    """Modèle final sauvegardé par le Lot 3 : results/<tag>/<name>/best_model/qid_model.ckpt.

    double=True : calculs en float64, utilisé pour les explications. En float32, l'erreur
    d'arrondi s'accumule sur les 200 pas du LSTM et la sortie peut varier de plusieurs
    points selon la taille du lot ; en float64 elle est stable (vérifié), ce qui rend
    l'occlusion et SHAP reproductibles et l'additivité de SHAP exacte.
    """
    one = load_config(tag)
    model = init_model(name, BEST[name](one), one, "qid")
    path = os.path.join("results", tag, name, "best_model", "qid_model.ckpt")
    obj = torch.load(path, map_location=DEVICE)
    model.load_state_dict(obj if isinstance(obj, dict) else obj.state_dict())
    model = model.to(DEVICE).eval()
    return model.double() if double else model


def _t(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.long, device=DEVICE)


@torch.no_grad()
def predict_next(model, C, R, qnext):
    """Probabilité de réussir la compétence qnext juste après les séquences C, R.

    C, R : [B, n] (n >= 1, même longueur pour tout le lot) ; qnext : [B]. Renvoie [B].
    """
    C, R, qnext = _t(C), _t(R), _t(qnext)
    if model.model_name == "dkt":
        y = model(C, R)[:, -1, :]                                  # [B, num_c]
        return y.gather(1, qnext[:, None]).squeeze(1).cpu().numpy()
    qry = torch.cat([C[:, 1:], qnext[:, None]], dim=1)            # compétence suivante
    return model(C, R, qry)[:, -1].cpu().numpy()


@torch.no_grad()
def predict_chunk(model, c, r):
    """Prédictions de toutes les positions 1 .. L-1 d'un morceau (comme pyKT)."""
    C, R = _t(c[:-1])[None], _t(r[:-1])[None]
    nxt = _t(c[1:])[None]
    if model.model_name == "dkt":
        y = model(C, R)[0]                                         # [L-1, num_c]
        return y.gather(1, nxt[0][:, None]).squeeze(1).cpu().numpy()
    return model(C, R, nxt)[0].cpu().numpy()
