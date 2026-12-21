import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.data.dataset import CXRDataset
from src.models.densenet import MedDenseNet


def _model():
    # pretrained=False: no download needed for tests
    return MedDenseNet(pretrained=False, block_drop=0.2, head_drop=0.3)


def test_output_shape():
    m = _model().eval()
    with torch.no_grad():
        x = torch.randn(2, 3, 64, 64)
        assert m(x).shape == (2, 3)
        assert m.embed(x).shape == (2, 1024)
        assert torch.allclose(m(x), m.head(m.embed(x)))


def test_eval_is_deterministic_and_mc_mode_is_stochastic():
    m = _model().eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(m(x), m(x))
        m.enable_mc_dropout()
        assert not torch.allclose(m(x), m(x))
        # BatchNorm must stay in eval mode during MC sampling
        assert all(not mod.training for mod in m.modules() if isinstance(mod, torch.nn.BatchNorm2d))
        m.eval()
        assert torch.allclose(m(x), m(x))


def test_dataset_crops_and_normalization(tmp_path):
    path = tmp_path / "c.npy"
    np.save(path, np.full((4, 40, 40), 255, dtype=np.uint8))
    labels = np.zeros((4, 3), dtype=np.float32)
    ds = CXRDataset(path, np.arange(4), labels, crop=32, train=False)
    x, y = ds[0]
    assert x.shape == (3, 32, 32) and y.shape == (3,) and y.dtype == torch.float32
    assert torch.allclose(x[0], torch.full((32, 32), (1 - 0.485) / 0.229))
    assert torch.equal(ds[1][0], ds[1][0])                     # eval crop is deterministic
