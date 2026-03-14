from trainer import ModelHandle
from dataloader import Dataset
from mlp_unet import MLPUNet


train_data = Dataset(
    data_dir = './data/train_x.npy'
)

model_handle = ModelHandle(
    MLPUNet(
        input_dims = 108,
        target_dims = 64,
        dropout = 0.1
    )
)

model_handle.train(
    train_data              = train_data,
    epochs                  = 1000,
    steps_per_epoch         = 115,
    batch_size              = 128,
    optm_param              = (0.001, (0.9, 0.999)),
    schu_param              = (0.5, 3),
    save_every_epoch        = False,
    save_weights_dir        = './model_weights',
    continue_epoch          = 0
)

del model_handle, train_data