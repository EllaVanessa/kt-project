"""
Lot 2 (pour le Lot 3) - Conversion des prédictions pyKT vers le format commun.

pyKT découpe chaque séquence d'élève en lignes de 200 interactions et prédit, dans
chaque ligne, les positions i >= 1 dont le selectmask vaut 1. Ce module retrouve, pour
chaque prédiction, la clé (uid, pos) de la séquence complète, vérifie la concordance
avec les fichiers pyKT, puis écrit results/<tag>/predictions/<modèle>_<split>.csv.

Deux fichiers de séquences sont possibles (choix du protocole du Lot 3) :
  *_sequences.csv         morceaux consécutifs : la ligne j d'un élève commence à 200 x j ;
                          la 1re interaction de chaque morceau n'est pas prédite.
  test_window_sequences   fenêtres glissantes : la ligne k d'un élève commence à k ; seule
                          la 1re interaction de l'élève n'est pas prédite.

Entrée la plus simple : le fichier écrit par pykt.models.evaluate_model.evaluate(...,
save_path=...), une ligne par séquence, dans l'ordre du fichier de séquences.

Usage (depuis la racine du dépôt) :
  python src/evaluation/pykt_convert.py --tag skillbuilder --model dkt --split test \\
      --pred-file chemin/vers/sortie_evaluate.txt
  python src/evaluation/pykt_convert.py --tag skillbuilder --model dkt --split fold0 \\
      --pred-file chemin/vers/sortie_fold0.txt
"""
import argparse
import ast
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import pandas as pd                                                 # noqa: E402

from src.evaluation import predictions as P                         # noqa: E402


def load_sequences(tag, split, window=False):
    """Fichier de séquences pyKT utilisé pour prédire ce split (lignes dans l'ordre pyKT)."""
    d = os.path.join("data", "pykt", tag)
    if split == "test":
        name = "test_window_sequences.csv" if window else "test_sequences.csv"
        return pd.read_csv(os.path.join(d, name)), name
    if window:
        raise ValueError("pas de fichier fenêtre pour la validation : utiliser train_valid_sequences")
    seq = pd.read_csv(os.path.join(d, "train_valid_sequences.csv"))
    return seq[seq["fold"] == int(split.replace("fold", ""))].reset_index(drop=True), \
        "train_valid_sequences.csv"


def from_row_predictions(seq, row_preds, window=False):
    """Associe les prédictions de chaque ligne pyKT à (uid, pos).

    seq       : fichier de séquences pyKT (une ligne par morceau ou fenêtre, ordre pyKT)
    row_preds : pour chaque ligne, la liste des probabilités des positions prédites,
                dans l'ordre (c'est ce que pyKT obtient avec masked_select(y, smasks))
    """
    if len(row_preds) != len(seq):
        raise ValueError(f"{len(row_preds)} lignes de prédictions pour {len(seq)} séquences")
    rank = seq.groupby("uid").cumcount().to_numpy()                  # ligne k de l'élève
    rows = []
    for r, (uid, concepts, responses, masks) in enumerate(
            zip(seq["uid"], seq["concepts"], seq["responses"], seq["selectmasks"])):
        c = concepts.split(",")
        y = responses.split(",")
        sm = masks.split(",")
        maxlen = len(c)
        start = rank[r] if window else maxlen * rank[r]               # position de la case 0
        idx = [i for i in range(1, maxlen) if sm[i] != "-1"]          # positions prédites
        preds = row_preds[r]
        if len(preds) != len(idx):
            raise ValueError(f"ligne {r} : {len(preds)} prédictions pour {len(idx)} positions")
        rows += [(int(uid), int(start + i), int(c[i]), int(y[i]), float(p))
                 for i, p in zip(idx, preds)]
    return pd.DataFrame(rows, columns=P.COLUMNS)


NUMPY_SCALAR = re.compile(r"np\.\w+\(([^()]*)\)")                 # np.float64(0.73) -> 0.73


def read_pykt_eval_file(path):
    """Lit la sortie de evaluate(..., save_path) : [qs, rs, ds, ts, ps, labels, auc, acc] par ligne.

    Renvoie (probabilités, compétences, réponses) des positions prédites, ligne par ligne,
    pour contrôler la concordance avec le fichier de séquences.
    """
    preds, skills, trues = [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Avec numpy >= 2, pyKT écrit l'AUC sous la forme np.float64(0.73) : on retire
            # l'enveloppe ; nan (AUC impossible sur une ligne) devient None
            line = NUMPY_SCALAR.sub(r"\1", line).replace("nan", "None")
            row = ast.literal_eval(line)
            skills.append(row[2])
            trues.append(row[3])
            preds.append(row[4])
    return preds, skills, trues


def convert(tag, model, split, pred_file, window=False, root="results"):
    """Conversion complète, avec contrôles, puis écriture au format commun."""
    seq, seq_name = load_sequences(tag, split, window)
    preds, skills, trues = read_pykt_eval_file(pred_file)
    out = from_row_predictions(seq, preds, window)

    # pyKT et le fichier de séquences doivent désigner les mêmes compétences et réponses
    flat_skill = [s for row in skills for s in row]
    flat_true = [t for row in trues for t in row]
    if list(out["skill_id"]) != flat_skill or list(out["y_true"]) != flat_true:
        raise ValueError("les compétences ou réponses de pyKT ne correspondent pas au fichier "
                         f"{seq_name} : mauvais fichier de séquences ou ordre des lignes modifié")
    if out.duplicated(["uid", "pos"]).any():
        raise ValueError("positions prédites deux fois : fichier de séquences inadapté")

    ref = P.explode_pykt(tag, "test.csv" if split == "test" else "train_valid.csv")
    P.check_against_pykt(out, ref.drop(columns="fold", errors="ignore"), f"{model}_{split}")
    path = P.save(out, tag, model, split, root)
    return out, path, seq_name


def main():
    ap = argparse.ArgumentParser(description="Conversion des prédictions pyKT - Lot 2")
    ap.add_argument("--tag", required=True, choices=["all", "skillbuilder"])
    ap.add_argument("--model", required=True, help="ex. dkt, sakt")
    ap.add_argument("--split", required=True, choices=P.SPLITS)
    ap.add_argument("--pred-file", required=True, help="sortie de evaluate(..., save_path)")
    ap.add_argument("--window", action="store_true", help="prédictions sur test_window_sequences")
    args = ap.parse_args()
    out, path, seq_name = convert(args.tag, args.model, args.split, args.pred_file, args.window)
    print(f"[{args.tag} | {args.model} | {args.split}] {len(out):,} prédictions converties "
          f"depuis {seq_name}, contrôlées contre pyKT -> {path}")


if __name__ == "__main__":
    main()
