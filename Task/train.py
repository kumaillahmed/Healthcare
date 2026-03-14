from trainer import ModelHandle
from dataloader import Dataset
from mlp_reg import MLPREG


train_data = Dataset(
    train_x_path = './data/train_x.npy',
    train_y_path = './data/train_y.npy'
)

model_handle = ModelHandle(
    MLPREG(
        input_dims = 108               
    )
)

model_handle.train(
    train_data              = train_data,
    epochs                  = 1000,
    steps_per_epoch         = 57,
    batch_size              = 256,
    optm_param              = (0.001, (0.9, 0.999)),
    schu_param              = (0.9, 10),
    save_every_epoch        = False,
    save_weights_dir        = './model_weights',
    continue_epoch          = 0
)

del model_handle, train_data

