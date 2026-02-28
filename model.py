import torch
import torch.nn as nn
import numpy as np
import math

class HybridPhysicsInformedLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers)
        self.fc = nn.Linear(hidden_size, 1)

        # 物理参数
        self.log_C1 = nn.Parameter(torch.tensor(np.log(300.0)))
        self.log_h0 = nn.Parameter(torch.tensor(np.log(10.0)))
        self.epsilon = nn.Parameter(torch.tensor(0.3))
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.k_evap = nn.Parameter(torch.tensor(1.5))
        self.log_k_cond = nn.Parameter(torch.tensor(np.log(2.0)))  # 初值 2.0 W/°C，可后续自适应学

        # 物理常数
        self.gamma = 0.001
        self.A = 0.005
        self.sigma = 5.67e-8
        self.a1, self.a2, self.a3 = 6.0, 0.1, 0.02
        self.sin_amp = 0.3
        self.sin_freq = 1 / 3600

        # 物理约束网络
        self.phys_corr_net = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 5)  # C1, h0, epsilon, alpha, k_evap的修正项
        )

    # model.py

    def forward(self, x, use_phys_corr: bool = True):
        lstm_out, _ = self.lstm(x)
        lstm_pred = self.fc(lstm_out[-1])
        last_hidden = lstm_out[-1]  # [B, H]

        if use_phys_corr:
            phys_corr = self.phys_corr_net(last_hidden)

            C1 = torch.exp(self.log_C1) * (1 + torch.tanh(phys_corr[:, 0:1]) * 0.1)
            h0 = torch.exp(self.log_h0) * (1 + torch.tanh(phys_corr[:, 1:2]) * 0.1)
            epsilon = torch.clamp(self.epsilon + torch.tanh(phys_corr[:, 2:3]) * 0.05, 0.01, 0.99)
            alpha = torch.clamp(self.alpha + torch.tanh(phys_corr[:, 3:4]) * 0.05, 0.01, 0.99)
            k_evap = torch.clamp(self.k_evap + torch.tanh(phys_corr[:, 4:5]) * 0.1, 0.1, 10.0)
            k_cond = torch.exp(self.log_k_cond).expand_as(C1)

        else:
            # 关键：重估计时只用“基础参数”，不要输入相关的动态修正
            B = last_hidden.size(0)
            C1 = torch.exp(self.log_C1).expand(B, 1)
            h0 = torch.exp(self.log_h0).expand(B, 1)
            k_cond = torch.exp(self.log_k_cond).expand(B, 1)
            # 也可以 clamp：k_cond = torch.clamp(torch.exp(self.log_k_cond), 1e-3, 200.0).expand(B,1)

            epsilon = torch.clamp(self.epsilon, 0.01, 0.99).expand(B, 1)
            alpha = torch.clamp(self.alpha, 0.01, 0.99).expand(B, 1)
            k_evap = torch.clamp(self.k_evap, 0.1, 10.0).expand(B, 1)

        return lstm_pred, {"C1": C1, "h0": h0, "epsilon": epsilon, "alpha": alpha, "k_evap": k_evap, "k_cond": k_cond}

    def get_physics_params(self):
        return {
            "C1": torch.exp(self.log_C1).item(),
            "h0": torch.exp(self.log_h0).item(),
            "epsilon": torch.clamp(self.epsilon, 0.01, 0.99).item(),
            "alpha": torch.clamp(self.alpha, 0.01, 0.99).item(),
            "k_evap": torch.clamp(self.k_evap, 0.1, 10.0).item(),
            "k_cond": torch.exp(self.log_k_cond).item()

        }