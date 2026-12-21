import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.explain.gradcam import border_fraction, gradcam
from src.models.densenet import MedDenseNet


def test_gradcam_logit_matches_forward_and_cam_is_normalised():
    torch.manual_seed(0)
    m = MedDenseNet(3, pretrained=False).eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        ref = m(x)[0]
    for j in range(3):
        cam, logit = gradcam(m, x, j)
        assert cam.shape == (64, 64)
        assert abs(logit - float(ref[j])) < 1e-4
        assert cam.min() >= 0 and cam.max() <= 1 + 1e-6


def test_border_fraction_uniform():
    assert abs(border_fraction(np.ones((224, 224))) - (1 - (184 / 224) ** 2)) < 1e-9
