import torch.nn as nn
import torch.nn.functional as F
import torch

class MLPClass(nn.Module):
    def __init__(self, input_dims):
        super(MLPClass, self).__init__()

        self.l1_1 = nn.Linear(input_dims, input_dims)
        self.l1_2 = nn.Linear(input_dims, input_dims)
        self.l1_d = nn.Linear(input_dims, input_dims // 2)

        self.l2_1 = nn.Linear(input_dims // 2, input_dims // 2)
        self.l2_2 = nn.Linear(input_dims // 2, input_dims // 2)
        self.l2_d = nn.Linear(input_dims // 2, input_dims // 4)

        self.l3_1 = nn.Linear(input_dims // 4, input_dims // 4)
        self.l3_2 = nn.Linear(input_dims // 4, input_dims // 4)
        self.l3_d = nn.Linear(input_dims // 4, 2)  # Output layer for binary classification

        return

    def forward(self, x):

        x1 = self.l1_1(x) + x
        x2 = self.l1_2(x) + x1
        x = self.l1_d(x2)

        x1 = self.l2_1(x) + x
        x2 = self.l2_2(x) + x1
        x = self.l2_d(x2)

        x1 = self.l3_1(x) + x
        x2 = self.l3_2(x) + x1
        y = self.l3_d(x2)

        return F.log_softmax(y, dim=1)  # Log softmax for classification
