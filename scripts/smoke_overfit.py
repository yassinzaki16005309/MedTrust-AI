"""CPU smoke test: can the network memorize 64 random images? (Day 4 'done when' check.)

Run from the repo root:  python scripts/smoke_overfit.py
Expected: loss starts near 0.6 and falls below about 0.05. Takes a few minutes on CPU.
If it does NOT fall, the training step is broken (labels, loss, optimizer, or model wiring).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

from src.models.densenet import MedDenseNet

torch.manual_seed(0)
n, size, bs = 64, 64, 16
x = torch.randn(n, 3, size, size)
y = (torch.rand(n, 3) < 0.3).float()

model = MedDenseNet(pretrained=False, block_drop=0.0, head_drop=0.0)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
for epoch in range(60):
    model.train()
    perm = torch.randperm(n)
    total = 0.0
    for i in range(0, n, bs):
        idx = perm[i:i + bs]
        loss = F.binary_cross_entropy_with_logits(model(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    if epoch % 5 == 0 or epoch == 59:
        print(f"epoch {epoch:2d}  loss {total / n:.4f}", flush=True)
