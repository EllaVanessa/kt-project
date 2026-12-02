"""
Lot 4 - Méthodes d'attribution : quelle interaction passée pèse sur une prédiction ?

Pour un morceau (c, r) et une cible t, chaque méthode renvoie un vecteur de longueur t
(une valeur par interaction passée 0 .. t-1) :

  occlusion   (DKT et SAKT) p(séquence complète) - p(séquence sans l'interaction j).
              > 0 : l'interaction j fait MONTER la probabilité de réussite prédite.
              Méthode « leave-one-out » : simple, fidèle au modèle par construction,
              sert de référence pour juger les deux autres (Jain & Wallace, 2019).
  shap        (DKT, et SAKT en option) valeurs de Shapley des interactions passées
              (Lundberg & Lee, 2017), estimées par shap.PermutationExplainer.
              Chaque interaction passée est un « joueur » ; une interaction absente est
              remplacée par l'interaction moyenne (moyenne de la table des plongements),
              sans changer la position des autres. Propriété d'efficacité garantie :
              somme des valeurs = p(séquence réelle) - p(toutes les interactions « moyennes »).
              Même signe que l'occlusion, en probabilité (× 100 = points de pourcentage).
              Choix justifié dans le rapport : GradientExplainer (gradients espérés sur les
              plongements, piste initiale du cahier des charges) a été testé ; sur un LSTM,
              l'écart d'additivité restait de 20 à 300 % de l'effet total même avec 500
              échantillons, ce qui rend ses valeurs inexploitables cible par cible.
  attention   (SAKT) poids d'attention de la requête t-1 (qui prédit t) sur les
              interactions 0 .. t-1, moyennés sur les têtes ; couche 1 (sur les
              interactions brutes) et couche 2 (sur leurs représentations mélangées).
              Toujours >= 0, somme = 1 : c'est un poids, pas un effet signé.
"""
import numpy as np
import shap
import torch
from torch import nn

from src.xai.models import _t, predict_next


# --------------------------------------------------------------------------- occlusion
def occlusion(model, c, r, t):
    """(p_complet, importance[t]) ; importance[j] = p_complet - p_sans_j."""
    C, R = np.asarray(c[:t]), np.asarray(r[:t])
    p_full = float(predict_next(model, C[None], R[None], [c[t]])[0])
    if t < 2:                       # retirer la seule interaction passée : rien à comparer
        return p_full, np.zeros(t)
    idx = np.arange(t)
    Cs = np.stack([np.delete(C, j) for j in idx])
    Rs = np.stack([np.delete(R, j) for j in idx])
    p_wo = predict_next(model, Cs, Rs, np.full(t, c[t]))
    return p_full, p_full - p_wo


# --------------------------------------------------------------------------- attention
@torch.no_grad()
def sakt_attention(model, c, r, t):
    """Poids d'attention [couches, t] de la requête qui prédit l'interaction t."""
    maps = []
    hooks = [blk.attn.register_forward_hook(lambda m, i, o: maps.append(o[1].detach()))
             for blk in model.blocks]
    try:
        C, R = _t(c[:t])[None], _t(r[:t])[None]
        qry = _t(np.append(c[1:t], c[t]))[None]
        model(C, R, qry)
    finally:
        for h in hooks:
            h.remove()
    # o[1] : [1, t, t] (moyenne des têtes) ; dernière ligne = requête de la cible
    return np.stack([m[0, -1, :].cpu().numpy() for m in maps])


@torch.no_grad()
def sakt_attention_matrix(model, c, r, t, layer=0):
    """Matrice d'attention complète [t, t] de la couche `layer` : ligne i = requête qui
    prédit l'interaction i+1, colonnes = interactions passées 0 .. i."""
    maps = []
    h = model.blocks[layer].attn.register_forward_hook(lambda m, i, o: maps.append(o[1].detach()))
    try:
        model(_t(c[:t])[None], _t(r[:t])[None], _t(np.append(c[1:t], c[t]))[None])
    finally:
        h.remove()
    return maps[0][0].cpu().numpy()


# --------------------------------------------------------------------------- SHAP
class DKTHead(nn.Module):
    """Plongements des interactions passées [B, t, E] -> P(réussite) de la cible [B]."""

    def __init__(self, dkt, target):
        super().__init__()
        self.dkt, self.target = dkt, int(target)

    def forward(self, xemb):
        h, _ = self.dkt.lstm_layer(xemb)
        return torch.sigmoid(self.dkt.out_layer(h[:, -1]))[:, self.target]


class SAKTHead(nn.Module):
    """Plongements des interactions passées (sans position) [B, t, E] -> P(réussite) [B]."""

    def __init__(self, sakt, qry):
        super().__init__()
        self.sakt = sakt
        self.register_buffer("qry", _t(qry)[None])                 # [1, t]

    def forward(self, xemb):
        B, n, _ = xemb.shape
        x = xemb + self.sakt.position_emb(torch.arange(n, device=xemb.device)[None])
        q = self.sakt.exercise_emb(self.qry).expand(B, -1, -1)
        for blk in self.sakt.blocks:
            x = blk(q, x, x)
        return torch.sigmoid(self.sakt.pred(self.sakt.dropout_layer(x[:, -1])))[:, 0]


def shap_values(model, c, r, t, npermutations=10, seed=0):
    """(valeurs de Shapley [t], écart d'additivité) pour la prédiction de l'interaction t."""
    head = (DKTHead(model, c[t]) if model.model_name == "dkt"
            else SAKTHead(model, np.append(c[1:t], c[t]))).eval()
    with torch.no_grad():
        x = model.interaction_emb(_t(c[:t]) + model.num_c * _t(r[:t]))      # [t, E]
        base = model.interaction_emb.weight.mean(0)                         # interaction moyenne

    @torch.no_grad()
    def f(masks):                     # masks [n, t] : 1 = interaction réelle, 0 = moyenne
        m = torch.as_tensor(np.asarray(masks), dtype=x.dtype, device=x.device)[..., None]
        out = []
        for k in range(0, len(m), 512):
            mk = m[k:k + 512]
            out.append(head(mk * x + (1 - mk) * base).cpu().numpy())
        return np.concatenate(out)

    masker = shap.maskers.Independent(np.zeros((1, t)), max_samples=1)
    explainer = shap.PermutationExplainer(f, masker, seed=seed)
    ex = explainer(np.ones((1, t)), max_evals=npermutations * (2 * t + 1),
                   batch_size=2 * t + 1, silent=True)
    sv = np.asarray(ex.values[0], dtype=float)
    gap = float(f(np.ones((1, t)))[0] - f(np.zeros((1, t)))[0] - sv.sum())
    return sv, gap
