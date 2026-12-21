"""Torch dataset over the cached uint8 array."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .metadata import FINDINGS, load_metadata

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)   # ImageNet statistics
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_table(data_dir="data/nih", splits_csv="data/splits.csv", index_csv="data/cache_index.csv"):
    """Metadata + split name + cache row for every cached image."""
    meta = load_metadata(data_dir)
    sp = pd.read_csv(splits_csv)[["image", "split"]]
    idx = pd.read_csv(index_csv)
    return meta.merge(sp, on="image").merge(idx, on="image").reset_index(drop=True)


class CXRDataset(Dataset):
    """Returns (3 x crop x crop float tensor, 3 float labels).

    train=True : random crop of the cached image (small translation augmentation).
    train=False: deterministic center crop.
    No horizontal flip: the heart sits on the left, so a flip creates anatomy that
    does not exist (and Cardiomegaly is one of our targets).
    """

    def __init__(self, cache_path, rows, labels, crop=224, train=False, corruption=None):
        self.cache_path = str(cache_path)
        self.rows = np.asarray(rows)
        self.labels = torch.as_tensor(np.asarray(labels), dtype=torch.float32)
        self.crop = crop
        self.train = train
        self.corruption = corruption  # optional fn(img_uint8, cache_row) -> img_uint8, applied before cropping
        self._cache = None  # opened lazily so DataLoader workers never pickle the array

    def __len__(self):
        return len(self.rows)

    def _open(self):
        if self._cache is None:
            self._cache = np.load(self.cache_path, mmap_mode="r")
        return self._cache

    def __getitem__(self, i):
        row = int(self.rows[i])
        arr = np.array(self._open()[row])  # copy: (S, S) uint8
        if self.corruption is not None:
            arr = self.corruption(arr, row)
        img = torch.from_numpy(arr)
        margin = img.shape[0] - self.crop
        if self.train and margin > 0:
            top, left = torch.randint(0, margin + 1, (2,)).tolist()
        else:
            top = left = margin // 2
        img = img[top:top + self.crop, left:left + self.crop]
        x = img.float().div(255.0).unsqueeze(0).expand(3, -1, -1)
        x = (x - MEAN) / STD
        return x, self.labels[i]


def table_to_arrays(df):
    return df["row"].to_numpy(), df[FINDINGS].to_numpy(dtype=np.float32)
