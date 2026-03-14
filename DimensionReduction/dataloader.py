import torch
import torch.utils.data as data
import numpy as np

class Dataset(torch.utils.data.Dataset):
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.data = np.load(data_dir, allow_pickle = True)
        self.data = np.float32(self.data)
        return

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return torch.from_numpy(self.data[idx])

