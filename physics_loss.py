import torch
import numpy as np
import math


class PhysicsLoss:
    def __init__(self, rc_interp_func):
        self.rc_interp_func = rc_interp_func

    def compute_physics_loss_torch(
            self,
            T1_pred, X_all_steps,
            feature_min, feature_max, target_min, target_max,
            dt, N_total,
            model, current_phys_params=None
    ):
        x_last = X_all_steps[-1]
        I_n, T_amb_n, H_n, v_n, G_n = x_last[:, 0:1], x_last[:, 1:2], x_last[:, 2:3], x_last[:, 3:4], x_last[:, 4:5]
        t_norm = x_last[:, 6:7]

        def denorm(col_norm, idx):
            return col_norm * (feature_max[idx] - feature_min[idx] + 1e-8) + feature_min[idx]

        I = denorm(I_n, 0)
        T_amb = denorm(T_amb_n, 1)
        H = denorm(H_n, 2)
        # --- Humidity unit fix: if RH is stored as 0~1, convert to 0~100 (%) ---
        if float(H.max().detach().cpu()) <= 1.5:
            H = H * 100.0

        v = denorm(v_n, 3)
        G = denorm(G_n, 4)

        T1 = T1_pred * (target_max - target_min + 1e-8) + target_min
        t_phys = t_norm * (N_total * dt)

        # 使用当前物理参数
        if current_phys_params is not None:
            C1 = current_phys_params["C1"]
            h0 = current_phys_params["h0"]
            epsilon = current_phys_params["epsilon"]
            alpha = current_phys_params["alpha"]
            k_evap = current_phys_params["k_evap"]
            k_cond = current_phys_params["k_cond"]  # 如果 current_phys_params 不为空
        else:
            C1 = torch.exp(model.log_C1)
            h0 = torch.exp(model.log_h0)
            epsilon = torch.clamp(model.epsilon, 0.01, 0.99)
            alpha = torch.clamp(model.alpha, 0.01, 0.99)
            k_evap = torch.clamp(model.k_evap, 0.1, 10.0)
            k_cond = torch.exp(model.log_k_cond)  # 否则用模型参数

        T1_cpu = T1.detach().cpu().numpy()
        Rc_np = self.rc_interp_func(T1_cpu)
        R_T = torch.tensor(Rc_np, dtype=torch.float32, device=T1.device).unsqueeze(1)

        C1_T = C1 * (1.0 + model.gamma * (T1 - 25.0))
        Q_joule = I ** 2 * R_T
        Q_solar = alpha * model.A * G
        h_conv = h0 + model.a1 * v + model.a2 * H + model.a3 * v * H
        Q_conv = h_conv * model.A * (T1 - T_amb)
        T1_K, T_amb_K = T1 + 273.15, T_amb + 273.15
        Q_rad = epsilon * model.sigma * model.A * (T1_K ** 4 - T_amb_K ** 4)
        Q_evap = k_evap * v * H / 100.0
        Q_cond = k_cond * (T1 - T_amb)
        xi_t = model.sin_amp * torch.sin(2.0 * math.pi * model.sin_freq * t_phys)
        f_rhs = (Q_joule + Q_solar + xi_t - Q_conv - Q_rad - Q_evap - Q_cond) / C1_T


        ones = torch.ones_like(T1)
        dT_dX = torch.autograd.grad(outputs=T1, inputs=X_all_steps,
                                    grad_outputs=ones, create_graph=True, retain_graph=True, allow_unused=False)[0]
        dT_dt_norm = dT_dX[-1, :, 6:7]
        dT_dt_phys = dT_dt_norm / (N_total * dt + 1e-8)
        phys_res = dT_dt_phys - f_rhs
        return torch.mean(phys_res ** 2)

    def compute_physics_residual_discrete(
            self,
            T1_pred_seq,  # 预测温度序列(℃)，长度 L
            raw_block_np,  # raw_data_np[start:end]，形状 [L, 6] = 5特征 + temperature
            dt,
            model,
            phys_params=None
    ):
        """
        用有限差分计算 dT/dt，并用与你 physics_loss 一致的 RHS 构建残差：
        residual(t) = dT/dt - f_rhs(T, inputs, params)

        返回 dict，方便保存与画图
        """
        import numpy as np
        import math

        T1 = np.asarray(T1_pred_seq, dtype=np.float64).reshape(-1)
        block = np.asarray(raw_block_np, dtype=np.float64)
        L = len(T1)
        assert block.shape[0] == L, f"raw_block_np长度({block.shape[0]})必须等于预测序列长度({L})"

        I = block[:, 0]
        T_amb = block[:, 1]
        H = block[:, 2]
        # --- Humidity unit fix: if RH is stored as 0~1, convert to 0~100 (%) ---
        if np.nanmax(H) <= 1.5:
            H = H * 100.0

        v = block[:, 3]
        S = block[:, 4]

        t_phys = np.arange(L, dtype=np.float64) * float(dt)

        if phys_params is None:
            phys_params = model.get_physics_params()

        C1 = float(phys_params["C1"])
        h0 = float(phys_params["h0"])
        epsilon = float(phys_params["epsilon"])
        alpha = float(phys_params["alpha"])
        k_evap = float(phys_params["k_evap"])
        k_cond = float(phys_params["k_cond"])

        # Rc(T)
        Rc = self.rc_interp_func(T1.astype(np.float32)).astype(np.float64)

        C1_T = C1 * (1.0 + float(model.gamma) * (T1 - 25.0))
        Q_joule = (I ** 2) * Rc
        Q_solar = alpha * float(model.A) * S
        h_conv = h0 + float(model.a1) * v + float(model.a2) * H + float(model.a3) * v * H
        Q_conv = h_conv * float(model.A) * (T1 - T_amb)

        T1_K = T1 + 273.15
        T_amb_K = T_amb + 273.15
        Q_rad = epsilon * float(model.sigma) * float(model.A) * (T1_K ** 4 - T_amb_K ** 4)

        Q_evap = k_evap * v * H / 100.0
        Q_cond = k_cond * (T1 - T_amb)

        xi_t = float(model.sin_amp) * np.sin(2.0 * math.pi * float(model.sin_freq) * t_phys)

        rhs = (Q_joule + Q_solar + xi_t - Q_conv - Q_rad - Q_evap - Q_cond) / (C1_T + 1e-12)

        dTdt = np.zeros_like(T1)
        dTdt[1:] = (T1[1:] - T1[:-1]) / float(dt)

        residual = dTdt - rhs

        # 丢弃第一个点（差分不稳定）
        out = {
            "t_sec": t_phys[1:],
            "T_pred": T1[1:],
            "I": I[1:],
            "T_amb": T_amb[1:],
            "H": H[1:],
            "v": v[1:],
            "S": S[1:],
            "dTdt": dTdt[1:],
            "rhs": rhs[1:],
            "residual": residual[1:],
            "abs_residual": np.abs(residual[1:])
        }
        out.update({
            "Q_joule": Q_joule[1:],
            "Q_solar": Q_solar[1:],
            "Q_conv": Q_conv[1:],
            "Q_rad": Q_rad[1:],
            "Q_evap": Q_evap[1:],
            "Q_cond": Q_cond[1:],
            "C1_T": C1_T[1:],
        })

        return out
