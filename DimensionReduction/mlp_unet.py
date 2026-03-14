# MLP UNet for dimensionality reduction

import torch.nn as nn
import torch.nn.functional as F


class MLPUNet(nn.Module):
    def __init__(self, input_dims, target_dims, dropout):
        super(MLPUNet, self).__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dims, int(target_dims * 4)), nn.PReLU(), nn.Dropout(dropout),
            nn.Linear(int(target_dims * 4), int(target_dims * 2.5)), nn.PReLU(), nn.Dropout(dropout),
            nn.Linear(int(target_dims * 2.5), int(target_dims * 1.5)), nn.PReLU(), nn.Dropout(dropout),
            nn.Linear(int(target_dims * 1.5), target_dims), nn.PReLU(), nn.Dropout(dropout),
            nn.Linear(target_dims, target_dims), nn.PReLU(), nn.Dropout(dropout),
            nn.Linear(target_dims, target_dims), nn.PReLU(), nn.Dropout(dropout),
            nn.Linear(target_dims, target_dims)
        )
        self.decoder = nn.Sequential(
            nn.Linear(target_dims, int(target_dims * 1.5)), nn.ReLU(),
            nn.Linear(int(target_dims * 1.5), int(target_dims * 2.5)), nn.ReLU(),
            nn.Linear(int(target_dims * 2.5), int(target_dims * 4)), nn.ReLU(),
            nn.Linear(int(target_dims * 4), input_dims)
        )
        
        return

    def forward(self, x):
        
        enc = self.encoder(x)
        x = self.decoder(enc)
        
        return x, enc