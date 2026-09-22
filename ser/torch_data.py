import numpy as np
import torch
from torch.utils.data import Dataset

from ser.data.cache import cache_root


def spec_augment(mel: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Two frequency masks (<=8 bands), two time masks (<=30 frames), circular time shift."""
    mel = torch.roll(mel, int(rng.integers(-30, 31)), dims=-1)
    _, n_mels, n_frames = mel.shape
    for _ in range(2):
        f = int(rng.integers(0, 9)); f0 = int(rng.integers(0, n_mels - f + 1))
        mel[:, f0:f0 + f, :] = 0
        t = int(rng.integers(0, 31)); t0 = int(rng.integers(0, n_frames - t + 1))
        mel[:, :, t0:t0 + t] = 0
    return mel


class MelDataset(Dataset):
    def __init__(self, df, classes, augment=False, seed=0):
        self.ids = list(df["utt_id"])
        self.y = [classes.index(l) for l in df["label"]]
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        mel = np.load(cache_root() / "mel" / f"{self.ids[i]}.npy").astype(np.float32)
        x = torch.from_numpy(mel).unsqueeze(0)
        return (spec_augment(x, self.rng) if self.augment else x), self.y[i]


class FeatDataset(Dataset):
    def __init__(self, df, classes, mean, std):
        feats = np.stack([np.load(cache_root() / "feat" / f"{u}.npy") for u in df["utt_id"]])
        self.x = torch.from_numpy(((feats - mean) / std).astype(np.float32))
        self.y = [classes.index(l) for l in df["label"]]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class FusionDataset(Dataset):
    def __init__(self, df, classes, mean, std, augment=False, seed=0):
        self.mel = MelDataset(df, classes, augment=augment, seed=seed)
        self.feat = FeatDataset(df, classes, mean, std)
        self.y = self.mel.y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (self.mel[i][0], self.feat[i][0]), self.y[i]


def feature_scaler(df):
    feats = np.stack([np.load(cache_root() / "feat" / f"{u}.npy") for u in df["utt_id"]])
    return feats.mean(0), feats.std(0) + 1e-6
