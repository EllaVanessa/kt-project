"""
Lot 3 (#13b) - Expose les poids d'attention de SAKT pour le Lot 4.
"""
import json, os
import numpy as np
import torch
from torch.nn import MultiheadAttention
from pykt.models import init_model
from pykt.datasets import init_test_datasets

TAG = "skillbuilder"
N_STUDENTS, MIN_LEN = 6, 20

def main():
    with open(f"data/pykt/{TAG}/data_config.json") as f:
        one = json.load(f)[f"assist2012_{TAG}"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. recharger SAKT tune (emb256)
    mc = {"seq_len": one["maxlen"], "emb_size": 256, "num_attn_heads": 8, "dropout": 0.2}
    model = init_model("sakt", mc, one, "qid")
    obj = torch.load(f"results/{TAG}/sakt/best_model/qid_model.ckpt", map_location=device)
    model.load_state_dict(obj) if isinstance(obj, dict) else model.load_state_dict(obj.state_dict())
    model.eval().to(device)

    # 2. hooks : capturer les poids de chaque couche d'attention
    attn_maps = []
    def hook(m, inp, out):
        attn_maps.append(out[1].detach().cpu().numpy())   # out = (sortie, poids [batch, seq, seq])
    for m in model.modules():
        if isinstance(m, MultiheadAttention):
            m.register_forward_hook(hook)

    # 3. un batch du test
    test_loader, *_ = init_test_datasets(one, "sakt", 64)
    batch = next(iter(test_loader))
    c     = batch["cseqs"].long().to(device)
    r     = batch["rseqs"].long().to(device)
    cshft = batch["shft_cseqs"].long().to(device)
    mask  = batch["masks"].cpu().numpy()

    attn_maps.clear()
    with torch.no_grad():
        model(c, r, cshft)
    print(f"{len(attn_maps)} couches capturees, forme {attn_maps[0].shape}")

    # 4. choisir des eleves varies (taux de reussite bas -> haut)
    c_np, r_np = c.cpu().numpy(), r.cpu().numpy()
    lengths = mask.sum(axis=1).astype(int)
    rates = np.array([r_np[i, :lengths[i]].mean() if lengths[i] > 0 else 0 for i in range(len(c_np))])
    cand = sorted([i for i in range(len(c_np)) if lengths[i] >= MIN_LEN], key=lambda i: rates[i])
    picks = sorted(set([cand[0], cand[len(cand)//4], cand[len(cand)//2],
                        cand[3*len(cand)//4], cand[-1]][:N_STUDENTS])) if cand else []

    # 5. sauvegarder
    out_dir = f"results/{TAG}/sakt/attention"
    os.makedirs(out_dir, exist_ok=True)
    for i in picks:
        L = lengths[i]
        np.savez(os.path.join(out_dir, f"student_{i}.npz"),
                 concepts=c_np[i, :L], responses=r_np[i, :L], success_rate=rates[i],
                 attn=np.stack([a[i, :L, :L] for a in attn_maps]))   # [couches, L, L]
        print(f"eleve {i}: {L} interactions, reussite {rates[i]:.2f} -> student_{i}.npz")
    print("Attention exportee ->", out_dir)

if __name__ == "__main__":
    main()
