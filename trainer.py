import torch
import torch.nn as nn
import torch.optim as optim
import os


class Trainer:
    def __init__(self, model, physics_loss, config, device):
        self.model = model
        self.physics_loss = physics_loss
        self.config = config
        self.device = device
        self.optimizer = optim.Adam(model.parameters(), lr=config.LR)
        self.loss_fn = nn.MSELoss()

    def train_epoch(self, X_train, y_train, feature_min_t, feature_max_t,
                    target_min_t, target_max_t, dt, N):
        self.model.train()
        X_in = X_train.detach().requires_grad_()

        with torch.backends.cudnn.flags(enabled=False):
            # ============ ① 开环 forward（teacher forcing）============
            pred_open, _ = self.model(X_in)  # [B,1]
            mse_open = self.loss_fn(pred_open, y_train)

            phys_open = self.physics_loss.compute_physics_loss_torch(
                T1_pred=pred_open, X_all_steps=X_in,
                feature_min=feature_min_t, feature_max=feature_max_t,
                target_min=target_min_t, target_max=target_max_t,
                dt=dt, N_total=N, model=self.model
            )

            # ============ ② 闭环 1-step forward（scheduled sampling）============
            if getattr(self.config, "CLOSED_LOOP_TRAIN", False):
                X_cl = X_in.detach().clone()  # 不让图爆炸，闭环输入不追溯到 X_in
                temp_idx = getattr(self.config, "TEMP_COL_IDX", 5)

                # 用模型自己的预测，替换“最后一个时间步”的 T_hist
                # X 形状是 [seq, B, feat]，所以最后步是 X_cl[-1, :, temp_idx]
                X_cl[-1, :, temp_idx] = pred_open.detach().view(-1)

                X_cl = X_cl.requires_grad_()  # 物理残差需要对输入求导
                pred_closed, _ = self.model(X_cl)
                mse_closed = self.loss_fn(pred_closed, y_train)

                phys_closed = self.physics_loss.compute_physics_loss_torch(
                    T1_pred=pred_closed, X_all_steps=X_cl,
                    feature_min=feature_min_t, feature_max=feature_max_t,
                    target_min=target_min_t, target_max=target_max_t,
                    dt=dt, N_total=N, model=self.model
                )

                beta = getattr(self.config, "BETA_CLOSED", 0.5)
                mse_tr = (1 - beta) * mse_open + beta * mse_closed
                phys_tr = (1 - beta) * phys_open + beta * phys_closed
            else:
                mse_tr = mse_open
                phys_tr = phys_open

            total_tr = mse_tr + self.config.LAMBDA_PHYS * phys_tr

        self.optimizer.zero_grad()
        total_tr.backward()
        self.optimizer.step()

        return total_tr.item(), mse_tr.item(), phys_tr.item()

    def validate(self, X_val, y_val):
        self.model.eval()
        with torch.no_grad():
            pred_val, _ = self.model(X_val)
            val_loss = self.loss_fn(pred_val, y_val).item()
        return val_loss

    def train(self, train_data, val_data, feature_min_t, feature_max_t,
              target_min_t, target_max_t, dt, N):
        X_train, y_train = train_data
        X_val, y_val = val_data

        losses, val_losses = [], []

        for epoch in range(self.config.EPOCHS):
            total_loss, mse_loss, phys_loss = self.train_epoch(
                X_train, y_train, feature_min_t, feature_max_t,
                target_min_t, target_max_t, dt, N
            )

            val_loss = self.validate(X_val, y_val)

            losses.append(total_loss)
            val_losses.append(val_loss)

            if (epoch + 1) % 10 == 0:
                print(f"[{epoch + 1:03d}] Train MSE: {mse_loss:.6e}, Phys: {phys_loss:.6e}, "
                      f"Total: {total_loss:.6e} | Val MSE: {val_loss:.6e}")

        return losses, val_losses