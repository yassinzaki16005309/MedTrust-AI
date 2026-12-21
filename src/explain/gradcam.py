"""Grad-CAM for MedDenseNet on the last dense block's output (Selvaraju et al., 2017).

cam = ReLU( sum_c  w_c * A_c ),  w_c = mean over space of d(logit_j)/d(A_c)
A = model.features(x) (1024 x 7 x 7 for a 224 px input). The forward pass is written out
step by step so we keep A; it is the same computation as model.forward (checked in tests).
"""
import torch.nn.functional as F


def gradcam(model, x, j):
    """x: (1, 3, H, W). Returns (cam HxW in [0,1] as numpy, logit float)."""
    model.eval()
    model.zero_grad(set_to_none=True)
    x = x.detach().requires_grad_(False)
    feats = model.features(x)
    feats.retain_grad()
    pooled = F.adaptive_avg_pool2d(F.relu(feats), 1).flatten(1)
    logit = model.head(pooled)[0, j]
    logit.backward()
    w = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / cam.max() if cam.max() > 0 else cam
    return cam.detach().numpy(), float(logit.detach())


def border_fraction(cam, band=20):
    """Share of CAM mass in the outer `band` pixels (where burned-in text markers usually sit).
    A uniform map gives 1 - ((H - 2*band) / H)**2 (= 0.325 for H=224, band=20)."""
    total = cam.sum()
    if total <= 0:
        return float("nan")
    inner = cam[band:-band, band:-band].sum()
    return float(1 - inner / total)
