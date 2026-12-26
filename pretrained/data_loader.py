import random
import warnings
import numpy as np
import torch
from torch.utils.data import Dataset

warnings.filterwarnings("ignore", category=np.VisibleDeprecationWarning)

random_seed = 777
np.random.seed(random_seed)
torch.manual_seed(random_seed)
random.seed(random_seed)


class TorchDataset(Dataset):
    def __init__(self, paths, sfreq=256, rfreq=100, scaler: bool = False):
        super().__init__()
        self.sfreq = sfreq
        self.rfreq = rfreq
        self.x, self.y = self.get_data(paths, scaler)
        self.x = torch.tensor(self.x, dtype=torch.float32)
        self.y = torch.tensor(self.y, dtype=torch.long)

    @staticmethod
    def get_data(paths, scaler_flag):
        total_x, total_y = [], []
        for path in paths:
            data = np.load(path)
            x, y = data["x"].astype(np.float32), data["y"].astype(np.int64)
            if scaler_flag:
                mean = np.mean(x, axis=-1, keepdims=True)
                std = np.std(x, axis=-1, keepdims=True) + 1e-8
                x = (x - mean) / std
            total_x.append(x)
            total_y.append(y)
        return np.concatenate(total_x, axis=0), np.concatenate(total_y, axis=0)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, item):
        return self.x[item], self.y[item]