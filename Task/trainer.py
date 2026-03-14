from torch.utils.data import DataLoader
import torch.utils.tensorboard as tb
import torch.optim as optim
import torch
import os


class ModelHandle:
    
    def __init__(self, net):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = net.to(self.device)
        self.writer = tb.SummaryWriter()
        return

    def _train_iter(self, X, y):
        
        self.optm.zero_grad()

        y_ = self.net(X)
        loss = self._calc_loss(y, y_)
            
        loss.backward()
        self.optm.step()

        return loss.item()

    def _calc_loss(self, y, y_):
        return torch.sqrt(torch.nn.functional.mse_loss(y_, y))
        
    def _train_epoch(self):
        
        loss, i = 0, 0
        epoch_loss = 0

        for i, (X, y) in enumerate(self.train_dataloader):
            if i == self.steps_per_epoch: break

            X = X.to(self.device)
            y = y.to(self.device)

            loss = self._train_iter(X, y)
            epoch_loss += loss
            self.writer.add_scalar('Loss', loss, self.epoch * self.steps_per_epoch + i)
        
        epoch_loss /= i + 1
        self.schu.step(epoch_loss)
        print(self.optm.param_groups[0]['lr'])
        print(epoch_loss)
        if self.save_every_epoch:
            torch.save({
                'epoch': self.epoch,
                'model_state_dict': self.net.state_dict(),
                'optimizer_state_dict': self.optm.state_dict(),
                'scheduler_state_dict': self.schu.state_dict()
            }, os.path.join(self.save_weights_dir, "Epoch_{}.pth".format(self.epoch)))
            
        else:
            torch.save({
                'epoch': self.epoch,
                'model_state_dict': self.net.state_dict(),
                'optimizer_state_dict': self.optm.state_dict(),
                'scheduler_state_dict': self.schu.state_dict()
            }, os.path.join(self.save_weights_dir, "net.pth"))
        
        return

    def train(self,
        train_data              = None,
        epochs                  = 150, 
        steps_per_epoch         = 1500,
        batch_size              = 8,
        optm_param              = (0.001, (0.9, 0.99)),
        schu_param              = (0.5, 1),
        save_every_epoch        = True,
        save_weights_dir        = './model_weights',
        continue_epoch          = 0
    ):
        
        self.save_every_epoch   = save_every_epoch
        self.save_weights_dir   = save_weights_dir
        self.batch_size         = batch_size
        self.steps_per_epoch    = steps_per_epoch

        self.optm = optim.Adam(
            params              = self.net.parameters(),
            lr                  = optm_param[0],
            betas               = optm_param[1]
        )

        self.schu = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optm, 
            mode = 'min', 
            factor = schu_param[0], 
            patience = schu_param[1],
            min_lr = 1e-10
        )

        if continue_epoch != 0:
            if self.save_every_epoch:
                gen_path = os.path.join(self.save_weights_dir, "Epoch_{}.pth".format(continue_epoch))
            else:
                gen_path = os.path.join(self.save_weights_dir, "net.pth")
            self.net.load_state_dict(torch.load(gen_path)['model_state_dict'])
            self.optm.load_state_dict(torch.load(gen_path)['optimizer_state_dict'])
            self.schu.load_state_dict(torch.load(gen_path)['scheduler_state_dict'])
        else:
            if not os.path.exists(self.save_weights_dir):
                os.makedirs(self.save_weights_dir)

        self.train_dataloader = DataLoader(
            train_data, 
            batch_size=self.batch_size, 
            shuffle=True
        )

        self.net.train(True)

        for self.epoch in range(continue_epoch+1, epochs+1):
            print("\nEpoch {}".format(self.epoch))
            self._train_epoch()
        return
    
    def load_weights(self, path):
        self.net.load_state_dict(torch.load(path)['model_state_dict'])
        return
    
    def run_inference(self):
        
        return 
    