"""
Lot 3 - Entrainement SAKT (pyKT). Jumeau de train_dkt.py : meme logique de
decoupages (folds + test) et meme conversion automatique. Seul le modele change :
SAKT (auto-attention facon Transformer) a besoin en plus de seq_len et num_attn_heads.
"""
import argparse, json, os, subprocess, sys, time
import torch
from pykt.models import init_model, train_model
from pykt.datasets import init_dataset4train, init_test_datasets
try:
    from pykt.utils import set_seed
except Exception:
    def set_seed(s):
        import random, numpy as np
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

ALL_SPLITS = ["fold0", "fold1", "fold2", "fold3", "fold4", "test"]


def run_split(split, args, data_config, one, dataset_name, model_name, emb_type):
    if split == "test":
        train_loader, valid_loader, *_ = init_dataset4train(dataset_name, model_name, data_config, 0, args.batch_size)
        test_loader, test_window_loader, _, _ = init_test_datasets(one, model_name, args.batch_size)
        if not args.window:
            test_window_loader = None
    else:
        k = int(split.replace("fold", ""))
        train_loader, valid_loader, *_ = init_dataset4train(dataset_name, model_name, data_config, k, args.batch_size)
        test_loader, test_window_loader = valid_loader, None

    # SAKT : seq_len = longueur max des sequences (200) ; num_attn_heads doit diviser emb_size
    model_config = {"seq_len": one["maxlen"], "emb_size": args.emb_size,
                    "num_attn_heads": args.heads, "dropout": args.dropout}
    model = init_model(model_name, model_config, one, emb_type)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    ckpt_path = os.path.join("results", args.tag, "sakt", split)
    os.makedirs(ckpt_path, exist_ok=True)

    t0 = time.time()
    (test_auc, test_acc, win_auc, win_acc, val_auc, val_acc, best_epoch) = train_model(
        model, train_loader, valid_loader, args.num_epochs, opt, ckpt_path,
        test_loader, test_window_loader, save_model=False)
    minutes = round((time.time() - t0) / 60, 1)

    use_window = args.window and split == "test"
    raw = os.path.join(ckpt_path, f"{emb_type}_test_window_predictions.txt" if use_window
                                  else f"{emb_type}_test_predictions.txt")
    with open(os.path.join(ckpt_path, "run.json"), "w") as f:
        json.dump({"tag": args.tag, "model": "sakt", "split": split, "emb_size": args.emb_size,
                   "num_attn_heads": args.heads, "dropout": args.dropout, "lr": args.lr,
                   "batch_size": args.batch_size, "num_epochs": args.num_epochs,
                   "best_epoch": int(best_epoch), "seed": args.seed, "window": bool(use_window),
                   "valid_auc": round(float(val_auc), 4), "pred_auc_pykt": round(float(test_auc), 4),
                   "minutes": minutes}, f, indent=2, ensure_ascii=False)
    print(f"[{args.tag}|sakt|{split}] AUC pyKT {test_auc:.4f} | epoque {best_epoch} | {minutes} min")

    if not args.no_convert:
        cmd = [sys.executable, "src/evaluation/pykt_convert.py",
               "--tag", args.tag, "--model", "sakt", "--split", split, "--pred-file", raw]
        if use_window:
            cmd.append("--window")
        subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description="SAKT (pyKT) - Lot 3")
    ap.add_argument("--tag", required=True, choices=["all", "skillbuilder"])
    ap.add_argument("--splits", nargs="+", default=ALL_SPLITS, choices=ALL_SPLITS)
    ap.add_argument("--window", action="store_true")
    ap.add_argument("--no-convert", action="store_true")
    ap.add_argument("--num-epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--emb-size",   type=int, default=200)
    ap.add_argument("--heads",      type=int, default=8)     # num_attn_heads (doit diviser emb_size)
    ap.add_argument("--dropout",    type=float, default=0.2)
    ap.add_argument("--lr",         type=float, default=1e-3)
    ap.add_argument("--seed",       type=int,   default=42)
    args = ap.parse_args()
    set_seed(args.seed)
    dataset_name = f"assist2012_{args.tag}"
    with open(os.path.join("data", "pykt", args.tag, "data_config.json")) as f:
        data_config = json.load(f)
    one = data_config[dataset_name]
    for split in args.splits:
        run_split(split, args, data_config, one, dataset_name, "sakt", "qid")


if __name__ == "__main__":
    main()
