import torch
import numpy as np
from mlp_unet import MLPUNet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

net = MLPUNet(108, 64, 0.1).to(device)
net.load_state_dict(torch.load('./model_weights/net.pth')['model_state_dict'])
net.eval()

data = np.float32(np.load('./data/train_x.npy', allow_pickle = True))

data_new = np.zeros((data.shape[0], 64), np.float32)

with torch.no_grad():
    for idx in range(data.shape[0]):
        data_tensor = torch.from_numpy(data[idx])[None, ...].to(device)
        _, output = net(data_tensor)
        data_new[idx] = output.detach().cpu().numpy()
        
np.save('./data/train_x_lowdim.npy', data_new)

data = np.float32(np.load('./data/test_x.npy', allow_pickle = True))

data_new = np.zeros((data.shape[0], 64), np.float32)

with torch.no_grad():
    for idx in range(data.shape[0]):
        data_tensor = torch.from_numpy(data[idx])[None, ...].to(device)
        _, output = net(data_tensor)
        data_new[idx] = output.detach().cpu().numpy()

np.save('./data/test_x_lowdim.npy', data_new)