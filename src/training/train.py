"""Training loop: masked-free BCE (NIH labels are binary), AMP, checkpoints, resume."""
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from ..data.dataset import CXRDataset, load_table, table_to_arrays
from ..data.metadata import FINDINGS
from ..models.densenet import MedDenseNet


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def per_finding_auroc(labels, logits):
    out = {}
    for j, f in enumerate(FINDINGS):
        y = labels[:, j]
        out[f] = float(roc_auc_score(y, logits[:, j])) if 0 < y.sum() < len(y) else float("nan")
    return out


@torch.no_grad()
def predict(model, loader, device, use_amp):
    """Return (logits, labels) as float32 numpy arrays, in loader order."""
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(x)
        logits.append(out.float().cpu())
        labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def make_loader(cfg, df, train, seed):
    dc, tc = cfg["data"], cfg["train"]
    rows, labels = table_to_arrays(df)
    ds = CXRDataset(dc["cache_path"], rows, labels, crop=dc["image_size"], train=train)
    g = torch.Generator().manual_seed(seed)
    nw = tc["num_workers"]
    return DataLoader(ds, batch_size=tc["batch_size"], shuffle=train, drop_last=train,
                      num_workers=nw, pin_memory=torch.cuda.is_available(),
                      persistent_workers=nw > 0, generator=g)


def fit(cfg, out_dir, device, subset=None, resume=False):
    tc, mc, dc = cfg["train"], cfg["model"], cfg["data"]
    seed = cfg["seed"]
    set_seed(seed)
    use_amp = bool(tc["amp"]) and device.type == "cuda"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    table = load_table(dc["root"], dc["splits_csv"], dc["cache_index"])
    tr, va = table[table["split"] == "train"], table[table["split"] == "val"]
    if subset:
        tr = tr.sample(n=min(subset, len(tr)), random_state=seed)
        va = va.sample(n=min(max(subset // 4, 64), len(va)), random_state=seed)
    train_loader = make_loader(cfg, tr, train=True, seed=seed)
    val_loader = make_loader(cfg, va, train=False, seed=seed)

    model = MedDenseNet(len(FINDINGS), mc["pretrained"] == "imagenet",
                        mc["block_drop"], mc["head_drop"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    total_steps = tc["epochs"] * len(train_loader)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best = 0, -1.0
    last = out_dir / "last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed from epoch {start_epoch}")

    log_path = out_dir / "log.csv"
    for epoch in range(start_epoch, tc["epochs"]):
        model.train()
        t0, n_img, run_loss = time.time(), 0, 0.0
        for step, (x, y) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            # Plain BCE, no class weights: re-weighting classes would distort the very
            # probabilities whose calibration we want to study.
            loss = F.binary_cross_entropy_with_logits(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            n_img += x.shape[0]
            run_loss += loss.item() * x.shape[0]
            if step % 100 == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.4f}", flush=True)
        train_secs = time.time() - t0

        logits, labels = predict(model, val_loader, device, use_amp)
        val_loss = float(F.binary_cross_entropy_with_logits(torch.from_numpy(logits), torch.from_numpy(labels)))
        auc = per_finding_auroc(labels, logits)
        mean_auc = float(np.nanmean(list(auc.values())))

        row = {"epoch": epoch, "train_loss": run_loss / max(n_img, 1), "val_loss": val_loss,
               **{f"val_auroc_{f}": v for f, v in auc.items()}, "val_auroc_mean": mean_auc,
               "train_img_per_sec": n_img / train_secs, "lr": sched.get_last_lr()[0]}
        new = not log_path.exists()
        with open(log_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)

        if mean_auc > best:
            best = mean_auc
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_auroc_mean": mean_auc,
                        "config": cfg}, out_dir / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best}, last)
    return best
