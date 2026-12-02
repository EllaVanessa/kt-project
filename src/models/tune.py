"""
Lot 3 - Reglage des hyperparametres (DKT ou SAKT) sur une grille restreinte.
Pour chaque config : train sur folds 1-4, validation sur fold 0 (meme donnees
pour toutes les configs). On retient la meilleure AUC de validation.
Les modeles temporaires vont en local (/content), pas sur le Drive.
"""
import argparse, os, time
import pandas as pd
import torch
from pykt.models import init_model, train_model
from pykt.datasets import init_dataset4train
try:
    from pykt.utils import set_seed
except Exception:
    def set_seed(s):
        import random, numpy as np
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

# --- Grilles restreintes (la config "par defaut" est incluse comme reference) ---
DKT_GRID = [
    dict(emb_size=200, dropout=0.2, lr=1e-3),   # defaut
    dict(emb_size=100, dropout=0.1, lr=1e-3),
    dict(emb_size=100, dropout=0.2, lr=1e-3),
    dict(emb_size=200, dropout=0.1, lr=1e-3),
    dict(emb_size=200, dropout=0.3, lr=1e-3),
    dict(emb_size=200, dropout=0.2, lr=5e-4),
]
SAKT_GRID = [
    dict(emb_size=200, heads=8, dropout=0.2, lr=1e-3),   # defaut
    dict(emb_size=128, heads=8, dropout=0.2, lr=1e-3),
    dict(emb_size=256, heads=8, dropout=0.2, lr=1e-3),
    dict(emb_size=200, heads=4, dropout=0.2, lr=1e-3),
    dict(emb_size=200, heads=8, dropout=0.3, lr=1e-3),
    dict(emb_size=200, heads=8, dropout=0.2, lr=5e-4),
]


def make_model_config(model, cfg, one):
    if model == "dkt":
        return {"emb_size": cfg["emb_size"], "dropout": cfg["dropout"]}
    return {"seq_len": one["maxlen"], "emb_size": cfg["emb_size"],
            "num_attn_heads": cfg["heads"], "dropout": cfg["dropout"]}


def main():
    ap = argparse.ArgumentParser(description="Tuning DKT/SAKT - Lot 3")
    ap.add_argument("--model", required=True, choices=["dkt", "sakt"])
    ap.add_argument("--tag", default="skillbuilder", choices=["all", "skillbuilder"])
    ap.add_argument("--valid-fold", type=int, default=0)
    ap.add_argument("--num-epochs", type=int, default=50)   # plafond ; l'arret anticipe coupe avant
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-configs", type=int, default=None, help="limite le nb de configs (pour tester)")
    args = ap.parse_args()

    import json
    dataset_name = f"assist2012_{args.tag}"
    with open(os.path.join("data", "pykt", args.tag, "data_config.json")) as f:
        one = json.load(f)[dataset_name]
    data_config = {dataset_name: one}

    # Chargeurs construits UNE fois (memes donnees pour toutes les configs)
    set_seed(args.seed)
    train_loader, valid_loader, *_ = init_dataset4train(
        dataset_name, args.model, data_config, args.valid_fold, args.batch_size)

    grid = DKT_GRID if args.model == "dkt" else SAKT_GRID
    if args.max_configs:
        grid = grid[:args.max_configs]

    ckpt = f"/content/tune_tmp/{args.model}"   # LOCAL, pas le Drive
    os.makedirs(ckpt, exist_ok=True)

    rows = []
    for i, cfg in enumerate(grid):
        set_seed(args.seed)                     # meme graine pour chaque config (comparaison juste)
        mdl = init_model(args.model, make_model_config(args.model, cfg, one), one, "qid")
        opt = torch.optim.Adam(mdl.parameters(), lr=cfg["lr"])
        t0 = time.time()
        res = train_model(mdl, train_loader, valid_loader, args.num_epochs, opt, ckpt,
                          None, None, save_model=False)
        val_auc, best_epoch = float(res[4]), int(res[6])
        mins = round((time.time() - t0) / 60, 1)
        row = dict(cfg); row.update(valid_auc=round(val_auc, 4), best_epoch=best_epoch, minutes=mins)
        rows.append(row)
        print(f"[{i+1}/{len(grid)}] {cfg} -> valid AUC {val_auc:.4f} "
              f"(epoque {best_epoch}, {mins} min)", flush=True)

    df = pd.DataFrame(rows).sort_values("valid_auc", ascending=False)
    out_dir = os.path.join("results", args.tag, args.model)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "tuning.csv"), index=False)
    print("\n=== MEILLEURE CONFIG (" + args.model + ") ===")
    print(df.iloc[0].to_dict())
    print("tableau complet ->", os.path.join(out_dir, "tuning.csv"))


if __name__ == "__main__":
    main()
