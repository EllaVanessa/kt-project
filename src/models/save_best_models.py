"""
Lot 3 (#13) - Reentraine les meilleurs DKT et SAKT (skillbuilder) et SAUVEGARDE
les poids (save_model=True), pour que le Lot 4 puisse les charger.
Meme setup que les predictions de test : fold 0 = validation, train sur folds 1-4.
"""
import json, os, torch
from pykt.models import init_model, train_model
from pykt.datasets import init_dataset4train
try:
    from pykt.utils import set_seed
except Exception:
    def set_seed(s):
        import random, numpy as np
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

TAG = "skillbuilder"

def main():
    dataset_name = f"assist2012_{TAG}"
    with open(os.path.join("data", "pykt", TAG, "data_config.json")) as f:
        one = json.load(f)[dataset_name]
    data_config = {dataset_name: one}
    configs = {
        "dkt":  {"emb_size": 100, "dropout": 0.2},
        "sakt": {"seq_len": one["maxlen"], "emb_size": 256, "num_attn_heads": 8, "dropout": 0.2},
    }
    for model, mc in configs.items():
        set_seed(42)
        tl, vl, *_ = init_dataset4train(dataset_name, model, data_config, 0, 64)
        mdl = init_model(model, mc, one, "qid")
        opt = torch.optim.Adam(mdl.parameters(), lr=1e-3)
        ckpt = os.path.join("results", TAG, model, "best_model")
        os.makedirs(ckpt, exist_ok=True)
        train_model(mdl, tl, vl, 50, opt, ckpt, None, None, save_model=True)
        print(f"[{model}] modele sauvegarde -> {ckpt}")
    print("\nFichiers sauvegardes :")
    for model in configs:
        p = os.path.join("results", TAG, model, "best_model")
        print(" ", p, "->", os.listdir(p))

if __name__ == "__main__":
    main()
