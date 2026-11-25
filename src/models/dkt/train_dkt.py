"""
Lot 3 - Entrainement DKT (pyKT) : tous les decoupages (folds + test),
ecriture des predictions brutes ET conversion automatique au format commun.

Astuce reutilisee pour chaque decoupage : train_model(...) entraine, garde le
meilleur modele (selon la validation) puis evalue ce meilleur modele sur le
'test_loader' qu'on lui passe et ECRIT les predictions brutes. On exploite ca :
  - split 'foldk' : entrainement sur les 4 autres folds (fold k = validation) ;
    on predit le fold k en passant son valid_loader comme 'test_loader'.
  - split 'test'  : fold 0 = validation ; on predit le vrai jeu de test
    (morceaux de 200, ou fenetres glissantes avec --window).
Apres chaque split, le script appelle pykt_convert.py -> results/<tag>/predictions/dkt_<split>.csv

Decisions de protocole (a fixer avec le Lot 2, a ecrire dans le rapport) :
  - --window : test en fenetres au lieu de morceaux de 200 (les folds restent en morceaux) ;
  - modele du test : ici entraine avec fold 0 en validation (= convention du benchmark pyKT).

Usage (depuis la racine du depot) :
  python src/models/dkt/train_dkt.py --tag skillbuilder                                   # 5 folds + test
  python src/models/dkt/train_dkt.py --tag skillbuilder --splits fold0 --num-epochs 2     # test rapide d'un fold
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
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

ALL_SPLITS = ["fold0", "fold1", "fold2", "fold3", "fold4", "test"]


def run_split(split, args, data_config, one, dataset_name, model_name, emb_type):
    # --- Chargeurs selon le decoupage ---
    if split == "test":
        train_loader, valid_loader, *_ = init_dataset4train(
            dataset_name, model_name, data_config, 0, args.batch_size)   # fold 0 = validation
        test_loader, test_window_loader, _, _ = init_test_datasets(
            one, model_name, args.batch_size)
        if not args.window:
            test_window_loader = None          # pas besoin d'ecrire le fichier fenetres
    else:
        k = int(split.replace("fold", ""))
        train_loader, valid_loader, *_ = init_dataset4train(
            dataset_name, model_name, data_config, k, args.batch_size)   # fold k = validation
        test_loader, test_window_loader = valid_loader, None             # on predit le fold k

    # --- Modele + optimiseur (sur GPU si dispo) ---
    model = init_model(model_name, {"emb_size": args.emb_size, "dropout": args.dropout}, one, emb_type)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    ckpt_path = os.path.join("results", args.tag, "dkt", split)
    os.makedirs(ckpt_path, exist_ok=True)

    # --- Entrainement : ecrit qid_test_predictions.txt (et _window_ si demande) dans ckpt_path ---
    t0 = time.time()
    (test_auc, test_acc, win_auc, win_acc,
     val_auc, val_acc, best_epoch) = train_model(
        model, train_loader, valid_loader, args.num_epochs, opt, ckpt_path,
        test_loader, test_window_loader, save_model=False)
    minutes = round((time.time() - t0) / 60, 1)

    use_window = args.window and split == "test"
    raw = os.path.join(ckpt_path, f"{emb_type}_test_window_predictions.txt" if use_window
                                  else f"{emb_type}_test_predictions.txt")

    with open(os.path.join(ckpt_path, "run.json"), "w") as f:
        json.dump({"tag": args.tag, "model": "dkt", "split": split,
                   "emb_size": args.emb_size, "dropout": args.dropout, "lr": args.lr,
                   "batch_size": args.batch_size, "num_epochs": args.num_epochs,
                   "best_epoch": int(best_epoch), "seed": args.seed, "window": bool(use_window),
                   "valid_auc": round(float(val_auc), 4),
                   "pred_auc_pykt": round(float(test_auc), 4), "minutes": minutes},
                  f, indent=2, ensure_ascii=False)
    print(f"[{args.tag}|dkt|{split}] AUC pyKT {test_auc:.4f} | epoque {best_epoch} | {minutes} min")

    # --- Conversion automatique au format commun ---
    if not args.no_convert:
        cmd = [sys.executable, "src/evaluation/pykt_convert.py",
               "--tag", args.tag, "--model", "dkt", "--split", split, "--pred-file", raw]
        if use_window:
            cmd.append("--window")
        subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description="DKT (pyKT) - Lot 3")
    ap.add_argument("--tag", required=True, choices=["all", "skillbuilder"])
    ap.add_argument("--splits", nargs="+", default=ALL_SPLITS, choices=ALL_SPLITS)
    ap.add_argument("--window", action="store_true")
    ap.add_argument("--no-convert", action="store_true")
    ap.add_argument("--num-epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--emb-size",   type=int, default=200)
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
        run_split(split, args, data_config, one, dataset_name, "dkt", "qid")


if __name__ == "__main__":
    main()
