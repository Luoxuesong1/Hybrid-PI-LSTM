import torch
import torch.nn as nn
import numpy as np
from collections import deque
import os
import json
import pandas as pd
import matplotlib.pyplot as plt  # ✅ 新增：用于保存图

class AdaptiveClosedLoopPredictor:

    def __init__(self, model, device, feature_min, feature_max,
                 target_min, target_max, dt, window_len, N_total,
                 physics_loss, gamma=0.05,delta_max=0.15):

        self.window_len = window_len
        self.model = model
        self.device = device
        self.feature_min = feature_min
        self.feature_max = feature_max
        self.target_min = target_min
        self.target_max = target_max
        self.dt = dt
        self.N_total = N_total

        self.physics_loss = physics_loss   # ✅ 保存
        self.gamma = gamma
        self.delta_max = delta_max

        self.error_threshold = 0.5
        self.monitor_window = 60
        self.reest_history_len = 200

        self.history = None
        self.error_buffer = deque(maxlen=self.monitor_window)
        self.reest_data_buffer = deque(maxlen=self.reest_history_len)
        self.param_trajectory = []

        self.gamma_min = 0.005  # 误差小的时候最低修正强度
        self.gamma_max = 0.08  # 误差大时最高修正强度
        self.err_scale = 0.50  # 误差缩放（℃），决定 gamma 增长速度
        self.bias_norm = 0.0  # 归一化温度尺度上的在线偏置
        self.prev_pred_norm = None
        self.max_jump_C = 0.15  # 每一步允许最大跳变（℃），你可以先用 0.25
        self.trace = []  # ✅ 新增：在线痕迹（每步/每次监控/每次重估计）


    def _physics_correct(self, pred_norm: torch.Tensor, X_seq: torch.Tensor) -> torch.Tensor:
        """
        pred_norm: [B,1] 归一化后的温度预测
        X_seq:     [seq,B,feat] 归一化后的输入序列（与你喂给 LSTM 的一致）
        返回：修正后的 pred_norm（仍为归一化尺度）
        """
        pred_norm = pred_norm.view(-1, 1).requires_grad_(True)

        # 物理残差（标量）
        phys = self.physics_loss.compute_physics_loss_torch(
            T1_pred=pred_norm,
            X_all_steps=X_seq,
            feature_min=torch.tensor(self.feature_min, device=self.device, dtype=torch.float32),
            feature_max=torch.tensor(self.feature_max, device=self.device, dtype=torch.float32),
            target_min=torch.tensor(self.target_min, device=self.device, dtype=torch.float32),
            target_max=torch.tensor(self.target_max, device=self.device, dtype=torch.float32),
            dt=self.dt,
            N_total=self.N_total,
            model=self.model
        )

        grad = torch.autograd.grad(phys, pred_norm, retain_graph=False, create_graph=False)[0]
        # === RMSE 友好：trust-region 自适应步长（梯度大则自动减小修正）===
        g_abs = grad.abs()
        # 归一化缩放因子：梯度越大，scale 越小（避免尖峰）
        scale = 1.0 / (1.0 + g_abs / 0.05)  # 0.05 是经验阈值，可后面再调
        delta = self.gamma * scale * grad
        # 仍保留硬限幅，双保险
        delta = torch.clamp(delta, -self.delta_max, self.delta_max)
        pred_corr = pred_norm - delta
        return pred_corr.detach()


    def _prepare_input(self, history_arr):
        feats = history_arr[:, :-1]
        T_hist = history_arr[:, -1]
        feats_norm = (feats - self.feature_min) / (self.feature_max - self.feature_min + 1e-8)
        T_hist_norm = (T_hist - self.target_min) / (self.target_max - self.target_min + 1e-8)
        time_global = np.arange(len(history_arr))
        time_norm = (time_global * self.dt).reshape(-1, 1) / (self.N_total * self.dt + 1e-8)
        input_seq = np.hstack([feats_norm, T_hist_norm.reshape(-1, 1), time_norm])
        return torch.tensor(input_seq, dtype=torch.float32, device=self.device).unsqueeze(1)

    def _reestimate_physics_params(self, step_count):
        if len(self.reest_data_buffer) < 30:
            return

        print(f"  🔁 启动物理参数重估计（Step {step_count}）...")

        was_training = self.model.training
        self.model.train()

        reconstructed_inputs = []
        targets_list = []

        for history_np, true_T_val in self.reest_data_buffer:
            feats = history_np[:, :-1]
            T_hist = history_np[:, -1]

            feats_norm = (feats - self.feature_min) / (self.feature_max - self.feature_min + 1e-8)
            T_hist_norm = (T_hist - self.target_min) / (self.target_max - self.target_min + 1e-8)

            time_global = np.arange(len(history_np))
            time_norm = (time_global * self.dt).reshape(-1, 1) / (self.N_total * self.dt + 1e-8)
            input_seq = np.hstack([feats_norm, T_hist_norm.reshape(-1, 1), time_norm])
            input_tensor = torch.tensor(
                input_seq, dtype=torch.float32, device=self.device, requires_grad=True
            ).unsqueeze(1)

            reconstructed_inputs.append(input_tensor)
            true_T_norm = (true_T_val - self.target_min) / (self.target_max - self.target_min + 1e-8)
            targets_list.append(torch.tensor([[true_T_norm]], dtype=torch.float32, device=self.device))


        targets = torch.cat(targets_list, dim=0)
        X_re = torch.cat(reconstructed_inputs, dim=1).detach().requires_grad_(True)  # [seq, B, feat]

        physics_params = []
        for name, param in self.model.named_parameters():
            if name in ['log_C1', 'log_h0', 'log_k_cond', 'epsilon', 'alpha', 'k_evap']:
                param.requires_grad = True
                physics_params.append(param)
            else:
                param.requires_grad = False

        if not physics_params:
            print(f"    ⚠️ 没有可优化的物理参数")
            return

        optimizer = torch.optim.Adam(physics_params, lr=1e-3)

        params_before = self.model.get_physics_params()

        try:
            for opt_step in range(20):
                optimizer.zero_grad()

                # ⚠️ 重估计需要 LSTM backward，所以保持 train()
                with torch.backends.cudnn.flags(enabled=False):
                    pred_norm, _ = self.model(X_re, use_phys_corr=False)  # [B,1]


                # 数据项（可选：它对物理参数几乎没梯度，但可以当监控）
                mse_loss = nn.MSELoss()(pred_norm, targets)

                # ✅ 物理项（关键：对物理参数有梯度）
                phys_loss = self.physics_loss.compute_physics_loss_torch(
                    T1_pred=pred_norm,
                    X_all_steps=X_re,
                    feature_min=torch.tensor(self.feature_min, device=self.device, dtype=torch.float32),
                    feature_max=torch.tensor(self.feature_max, device=self.device, dtype=torch.float32),
                    target_min=torch.tensor(self.target_min, device=self.device, dtype=torch.float32),
                    target_max=torch.tensor(self.target_max, device=self.device, dtype=torch.float32),
                    dt=self.dt,
                    N_total=self.N_total,
                    model=self.model
                )

                # 参数范围惩罚（你原来的保留）
                C1 = torch.exp(self.model.log_C1)
                h0 = torch.exp(self.model.log_h0)
                param_penalty = 0.0
                if C1 < 100 or C1 > 1000:
                    param_penalty += (C1 - 500) ** 2 * 1e-4
                if h0 < 1 or h0 > 50:
                    param_penalty += (h0 - 25) ** 2 * 1e-3

                # ✅ 总目标：以物理项为主，mse 给一个很小的权重（防止跑偏）
                total_loss = 0.5 * phys_loss + 0.5 * mse_loss + param_penalty

                total_loss.backward()
                if opt_step == 0:
                    gC1 = None if self.model.log_C1.grad is None else float(self.model.log_C1.grad.abs().mean().item())
                    gh0 = None if self.model.log_h0.grad is None else float(self.model.log_h0.grad.abs().mean().item())
                    print(f"    grad|log_C1|={gC1}, grad|log_h0|={gh0}")

                torch.nn.utils.clip_grad_norm_(physics_params, max_norm=1.0)
                optimizer.step()

            params_after = self.model.get_physics_params()

            with torch.no_grad():
                # 用当前参数在重估计窗口上跑一次预测
                with torch.backends.cudnn.flags(enabled=False):
                    pred_norm, _ = self.model(X_re, use_phys_corr=False)  # [B,1]

                with torch.no_grad():
                    with torch.backends.cudnn.flags(enabled=False):
                        pred_norm, _ = self.model(X_re, use_phys_corr=False)  # [B,1]

                    err = (pred_norm - targets).view(-1)  # [B]

                    # ① 漂移判定：误差同号比例够高才认为是“系统漂移”
                    same_sign_ratio = float((err > 0).float().mean().item())
                    drift = (same_sign_ratio > 0.75) or (same_sign_ratio < 0.25)

                    if drift:
                        bias_new = float(err.mean().item())

                        # ② 限幅：单次 bias 更新幅度不要太大（归一化尺度）
                        max_step = 0.03
                        delta = bias_new - float(self.bias_norm)
                        delta = float(np.clip(delta, -max_step, max_step))

                        # ③ EMA 更新（更保守，减少抖动尖峰）
                        self.bias_norm = float(self.bias_norm) + 0.1 * delta
                        print(
                            f"    → 更新bias_norm: {self.bias_norm:+.5f} (norm), drift=True, same_sign={same_sign_ratio:.2f}")
                    else:
                        print(f"    → bias不更新: drift=False, same_sign={same_sign_ratio:.2f}")

            print(f"    → 更新bias_norm: {self.bias_norm:+.5f} (norm)")

            loss_after = float(total_loss.item())

            record = {
                "step": step_count,
                "loss_after": loss_after,
                **params_after
            }
            self.param_trajectory.append(record)

            param_changed = False
            for key in ['C1', 'h0']:
                if abs(params_before[key] - params_after[key]) > 1e-3:
                    param_changed = True
                    break

            if param_changed:
                print(f"    → 更新参数: C1={params_after['C1']:.4f}, h0={params_after['h0']:.4f}")
            else:
                print(f"    → 参数未发生显著变化: C1={params_after['C1']:.4f}, h0={params_after['h0']:.4f}")

        except Exception as e:
            print(f"    ⚠️ 重估计失败: {e}")
        finally:
            for param in self.model.parameters():
                param.requires_grad = True
            if was_training:
                self.model.train()
            else:
                self.model.eval()

    def run(self, raw_data, start_idx, end_idx, log_dir=None):
        self.history = deque(maxlen=self.window_len)
        for i in range(start_idx - self.window_len, start_idx):
            self.history.append(raw_data[i].copy())

        y_true_list, y_pred_list = [], []
        self.error_buffer.clear()
        self.reest_data_buffer.clear()
        self.param_trajectory = []

        os.makedirs(log_dir, exist_ok=True)
        log_file = open(os.path.join(log_dir, "adaptive_log.txt"), "w", encoding="utf-8")

        self.model.eval()

        self.prev_pred_norm = None

        for t in range(start_idx, end_idx):
            # 0) 先准备窗口输入
            win_arr = np.array(self.history)
            input_tensor = self._prepare_input(win_arr)
            input_tensor = input_tensor.detach().requires_grad_(True)
            # ——物理修正需要 backward，因此 cuDNN RNN 必须在 train()——
            was_training = self.model.training
            self.model.train()

            # 注意：只对当前步的 input 计算梯度，避免图累积
            input_tensor = input_tensor.detach().requires_grad_(True)

            pred_T_norm_tensor, _ = self.model(input_tensor)  # LSTM 输出（归一化）

            # 用最近监控窗口的平均误差来调节 gamma（没有历史时用 0）
            avg_error_est = float(np.mean(self.error_buffer)) if len(self.error_buffer) > 0 else 0.0

            # gamma 随误差从 gamma_min 增加到 gamma_max（sigmoid / 线性都行，这里用平滑的饱和形式）
            ratio = avg_error_est / (self.err_scale + 1e-8)
            ratio = max(0.0, min(1.0, ratio))  # 限制在 [0,1]
            self.gamma = self.gamma_min + (self.gamma_max - self.gamma_min) * ratio

            pred_T_norm_corr = self._physics_correct(pred_T_norm_tensor, input_tensor)

            # 恢复回原模式（通常外面是 eval）
            if was_training:
                self.model.train()
            else:
                self.model.eval()

            pred_T_norm = float(pred_T_norm_corr.item()) - float(self.bias_norm)

            # ✅ 防止归一化温度越界：越界会导致反归一化出现负温度/闭环发散
            pred_T_norm = float(np.clip(pred_T_norm, 0.0, 1.0))

            # ===== 关键：每步最大跳变限幅（专治 RMSE 尖峰）=====
            jump_norm = self.max_jump_C / (self.target_max - self.target_min + 1e-8)
            if self.prev_pred_norm is None:
                self.prev_pred_norm = pred_T_norm
            else:
                delta = pred_T_norm - self.prev_pred_norm
                if delta > jump_norm:
                    pred_T_norm = self.prev_pred_norm + jump_norm
                elif delta < -jump_norm:
                    pred_T_norm = self.prev_pred_norm - jump_norm
                self.prev_pred_norm = pred_T_norm

            pred_T = pred_T_norm * (self.target_max - self.target_min) + self.target_min

            true_T = raw_data[t, -1]
            error = abs(pred_T - true_T)
            self.error_buffer.append(error)

            y_true_list.append(true_T)
            y_pred_list.append(pred_T)

            self.reest_data_buffer.append((np.array(self.history).copy(), true_T))

            next_sample = np.array([
                raw_data[t, 0], raw_data[t, 1], raw_data[t, 2],
                raw_data[t, 3], raw_data[t, 4], pred_T
            ])
            self.history.append(next_sample)

            step_count = t - start_idx + 1
            if step_count % self.monitor_window == 0:
                avg_error = np.mean(self.error_buffer)
                log_msg = f"Step {step_count}: Avg Error = {avg_error:.3f}°C"
                print(log_msg)
                log_file.write(log_msg + "\n")

                if avg_error > self.error_threshold:
                    log_msg = f"  ⚠️ 触发参数重估计..."
                    print(log_msg)
                    log_file.write(log_msg + "\n")
                    self._reestimate_physics_params(step_count)
                    self.error_buffer.clear()

                if step_count % 200 == 0:
                    log_msg = f"  🔄 定时强制重估计（每200步）..."
                    print(log_msg)
                    log_file.write(log_msg + "\n")
                    self._reestimate_physics_params(step_count)
                    self.error_buffer.clear()

        log_file.close()
        return np.array(y_true_list), np.array(y_pred_list)


class StandardClosedLoopPredictor:
    @staticmethod
    def run(model, data_raw, start_idx, end_idx, window_len,
            feature_min, feature_max, target_min, target_max, dt, N_total, device):
        history = deque(maxlen=window_len)
        for i in range(start_idx - window_len, start_idx):
            history.append(data_raw[i].copy())

        y_true_list, y_pred_list = [], []
        model.eval()

        for t in range(start_idx, end_idx):
            win_arr = np.array(history)
            feats = win_arr[:, :-1]
            T_hist = win_arr[:, -1]
            feats_norm = (feats - feature_min) / (feature_max - feature_min + 1e-8)
            T_hist_norm = (T_hist - target_min) / (target_max - target_min + 1e-8)
            time_global = np.arange(t - window_len, t)
            time_norm = (time_global * dt).reshape(-1, 1) / (N_total * dt + 1e-8)
            input_seq = np.hstack([feats_norm, T_hist_norm.reshape(-1, 1), time_norm])
            input_tensor = torch.tensor(input_seq, dtype=torch.float32, device=device).unsqueeze(1)

            with torch.no_grad():
                pred_T_norm, _ = model(input_tensor)
                pred_T_norm = float(pred_T_norm.item())
            pred_T = pred_T_norm * (target_max - target_min) + target_min

            y_true_list.append(data_raw[t, -1])
            y_pred_list.append(pred_T)

            next_sample = np.array([
                data_raw[t, 0], data_raw[t, 1], data_raw[t, 2],
                data_raw[t, 3], data_raw[t, 4], pred_T
            ])
            history.append(next_sample)

        return np.array(y_true_list), np.array(y_pred_list)