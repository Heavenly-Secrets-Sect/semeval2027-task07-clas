"""Linear language-ID probe on residual-stream states (multinomial logistic regression)."""
from __future__ import annotations

import torch


@torch.enable_grad()
def fit_probe(X: torch.Tensor, y: torch.Tensor, n_classes: int, steps: int = 150, wd: float = 1e-3,
              lr: float = 0.05, val_frac: float = 0.15, seed: int = 0, device: str = "cpu") -> dict:
    """X [N,d] (any float dtype), y [N] long. Features are standardised then folded back into W,b so
    logits = x @ W + b on RAW activations. Returns dict(W [d,C] fp32, b [C], acc_val, acc_train)."""
    g = torch.Generator().manual_seed(seed)
    N = X.shape[0]
    perm = torch.randperm(N, generator=g)
    nv = max(1, int(N * val_frac))
    vi, ti = perm[:nv], perm[nv:]
    Xf = X.float()
    mu = Xf[ti].mean(0)
    sd = Xf[ti].std(0).clamp_min(1e-4)
    Z = ((Xf - mu) / sd).to(device)
    yy = y.to(device)
    W = torch.zeros(Z.shape[1], n_classes, device=device, requires_grad=True)
    b = torch.zeros(n_classes, device=device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Z[ti.to(device)] @ W + b, yy[ti.to(device)])
        loss = loss + wd * (W ** 2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = (Z @ W + b).argmax(-1)
        acc_v = (pred[vi.to(device)] == yy[vi.to(device)]).float().mean().item()
        acc_t = (pred[ti.to(device)] == yy[ti.to(device)]).float().mean().item()
        Wr = (W / sd.to(device)[:, None]).cpu()
        br = (b - (mu.to(device) / sd.to(device)) @ W).cpu()
    return {"W": Wr.float(), "b": br.float(), "acc_val": acc_v, "acc_train": acc_t}
