"""Train blackbox + Phi-residual per env group, 3 seeds each.

Identical protocol to phase2a/train.py (30 epochs, AdamW 1e-3, cosine,
batch 512, MSE on anchor-frame futures); the ONLY difference between the two
models is the Phi input (parameter counts equal by construction). Training
keeps windows with dirty PAST (deployment queries them) and requires clean
futures (see gen_data_mu docstring).

Run: nice -n 10 python -m phase3.train_mu
"""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phase3.models import TrajNet, Normalizer, predict, count_params
from phase3.gen_data_mu import DATA_DIR, GROUPS

RES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SEEDS = (0, 1, 2)
EPOCHS = 30
BATCH = 512
LR = 1e-3


def load(group, split):
    d = dict(np.load(os.path.join(DATA_DIR, f"{group}_{split}.npz")))
    m = d["fut_clean"]
    return {k: v[m] for k, v in d.items()}


def ade(pred, fut):
    return np.hypot(*(pred - fut).transpose(2, 0, 1)).mean()


def train_one(group, kind, seed, tr, va, norm, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TrajNet(use_phi=(kind == "res")).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS,
                                                       eta_min=LR / 10)
    hist_n, ctx_n, phi_n = norm(tr["hist"], tr["ctx"], tr["phi"])
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    H, C, P, PR, Y = (t(hist_n), t(ctx_n), t(phi_n), t(tr["phi"]),
                      t(tr["fut"]))
    n = len(H)
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for i in range(0, n, BATCH):
            b = perm[i:i + BATCH]
            pred = model(H[b], C[b], P[b], PR[b])
            loss = torch.mean((pred - Y[b]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        sched.step()
    va_pred = predict(model, norm, va, device)
    va_ade = ade(va_pred, va["fut"])
    print(f"  {group} {kind} s{seed}: train mse {tot/n:.5f}, "
          f"val ADE3s {va_ade:.4f} m", flush=True)
    model_cpu = model.cpu()
    torch.save({"kind": kind, "seed": seed, "group": group,
                "state": model_cpu.state_dict(), "norm": norm.state(),
                "val_ade": va_ade},
               os.path.join(RES_DIR, f"{kind}_{group}_s{seed}.pt"))
    return va_ade


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(8)
    nb = count_params(TrajNet(use_phi=False))
    nr = count_params(TrajNet(use_phi=True))
    print(f"params: blackbox {nb}, phi-residual {nr}, device {device}")
    assert nb == nr
    t0 = time.time()
    for group in GROUPS:
        tr, va = load(group, "train"), load(group, "val")
        print(f"{group}: train {len(tr['hist'])}, val {len(va['hist'])} "
              f"(hist_dirty kept: {1 - tr['hist_clean'].mean():.2f})")
        norm = Normalizer(tr["hist"], tr["ctx"], tr["phi"])
        for kind in ("bb", "res"):
            for seed in SEEDS:
                train_one(group, kind, seed, tr, va, norm, device)
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
