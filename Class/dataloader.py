import torch
import torch.utils.data as data
import numpy as np

class ClassificationDataset(torch.utils.data.Dataset):
    def __init__(self, train_x_path, train_y_path):
        self.x_full = np.load(train_x_path, allow_pickle=True)
        self.y_full = np.load(train_y_path, allow_pickle=True)[:, 0]  # Assuming UTILIZATION is the first target
        self.x_full = np.float32(self.x_full)
        self.y_full = np.float32(self.y_full)
        return

    def __len__(self):
        return self.x_full.shape[0]

    def __getitem__(self, idx):
        return torch.from_numpy(self.x_full[idx]), torch.tensor(self.y_full[idx])
