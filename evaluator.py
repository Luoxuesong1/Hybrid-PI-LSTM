import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import os
import torch  # 添加 torch 导入
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

class Evaluator:
    def __init__(self, config, show_plots=True):
        self.config = config
        self.show_plots = show_plots

    def _savefig(self, path):
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()

    def plot_loss_curve(self, losses, val_losses, save_dir):

        os.makedirs(save_dir, exist_ok=True)

        # ✅ 保存 xlsx（loss 曲线数据）
        df = pd.DataFrame({
            "epoch": np.arange(1, len(losses) + 1),
            "train_total_loss": np.asarray(losses, dtype=float),
            "val_mse": np.asarray(val_losses, dtype=float),
        })
        df.to_excel(os.path.join(save_dir, "loss.xlsx"), index=False)

        # ✅ 画图
        plt.figure(figsize=(8, 3.2))
        plt.plot(losses, label='Train Total Loss')
        plt.plot(val_losses, label='Val MSE')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training/Validation Loss')
        plt.grid(True)
        plt.legend()
        self._savefig(os.path.join(save_dir, "loss.png"))

    def plot_prediction_vs_real(self, y_real, y_pred, split_points, save_dir, title_suffix=""):

        os.makedirs(save_dir, exist_ok=True)

        y_real = np.asarray(y_real).reshape(-1)
        y_pred = np.asarray(y_pred).reshape(-1)
        abs_err = np.abs(y_real - y_pred)

        filename = "prediction_vs_real_split" if split_points else "prediction_vs_real"

        # ✅ 保存 xlsx（时序曲线数据）
        train_end, val_end = (None, None)
        if split_points:
            train_end, val_end = split_points

        df = pd.DataFrame({
            "index": np.arange(len(y_real)),
            "real": y_real,
            "pred": y_pred,
            "abs_error": abs_err,
            "train_end": train_end,
            "val_end": val_end
        })
        df.to_excel(os.path.join(save_dir, f"{filename}{title_suffix}.xlsx"), index=False)

        # ✅ 画图
        plt.figure(figsize=(10, 4))
        plt.plot(y_real, label='Real')
        plt.plot(y_pred, label='Prediction')

        if split_points:
            plt.axvline(x=train_end - 1, color='purple', linestyle='--', linewidth=2, label='Train/Val Split')
            plt.axvline(x=val_end - 1, color='green', linestyle='--', linewidth=2, label='Val/Test Split')

        plt.title(f"Prediction vs Real Temperature {title_suffix}")
        plt.xlabel("Sample Index")
        plt.ylabel("Temperature (°C)")
        plt.legend()
        plt.grid(True)

        self._savefig(os.path.join(save_dir, f"{filename}{title_suffix}.png"))

    def plot_error_curve(self, y_real, y_pred, save_dir, title_suffix=""):

        os.makedirs(save_dir, exist_ok=True)

        y_real = np.asarray(y_real).reshape(-1)
        y_pred = np.asarray(y_pred).reshape(-1)
        abs_err = np.abs(y_real - y_pred)

        # ✅ 保存 xlsx（误差曲线数据）
        df = pd.DataFrame({
            "index": np.arange(len(abs_err)),
            "real": y_real,
            "pred": y_pred,
            "abs_error": abs_err
        })
        df.to_excel(os.path.join(save_dir, f"error_curve{title_suffix}.xlsx"), index=False)

        # ✅ 画图
        plt.figure(figsize=(10, 3.2))
        plt.plot(abs_err, label='|Error|')
        plt.xlabel('Sample Index')
        plt.ylabel('Abs Error (°C)')
        plt.title(f'Absolute Error Curve {title_suffix}')
        plt.grid(True)
        plt.legend()
        self._savefig(os.path.join(save_dir, f"error_curve{title_suffix}.png"))

    def plot_pred_vs_actual_scatter(self, y_real, y_pred, save_dir, title_suffix=""):
        """
        预测 vs 实际散点图（y=x参考线），并保存对应xlsx数据表
        """
        import numpy as np
        import pandas as pd
        import os
        import matplotlib.pyplot as plt

        os.makedirs(save_dir, exist_ok=True)

        y_real = np.asarray(y_real).reshape(-1)
        y_pred = np.asarray(y_pred).reshape(-1)
        err = y_pred - y_real

        # ✅ 1) 保存 xlsx（散点图数据）
        df = pd.DataFrame({
            "real": y_real,
            "pred": y_pred,
            "error(pred-real)": err,
            "abs_error": np.abs(err),
        })
        df.to_excel(os.path.join(save_dir, f"pred_vs_actual_scatter{title_suffix}.xlsx"),
                    index=False)

        # ✅ 2) 画散点图
        plt.figure(figsize=(5.2, 5.2))
        plt.scatter(y_real, y_pred, s=18, alpha=0.65)

        # y=x 参考线
        vmin = float(min(y_real.min(), y_pred.min()))
        vmax = float(max(y_real.max(), y_pred.max()))
        plt.plot([vmin, vmax], [vmin, vmax], linestyle="--", linewidth=1.8)

        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.title(f"Prediction Correlation {title_suffix}".strip())
        plt.grid(True, alpha=0.35)

        self._savefig(os.path.join(save_dir, f"pred_vs_actual_scatter{title_suffix}.png"))

    def calculate_metrics(self, y_real, y_pred):
        mae = mean_absolute_error(y_real, y_pred)
        mse = mean_squared_error(y_real, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_real, y_pred)
        mape = np.mean(np.abs((y_real - y_pred) / (y_real + 1e-8))) * 100

        return {
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2": float(r2),
            "MAPE(%)": float(mape)
        }

    def save_metrics(self, metrics, save_path):
        # 1) json（保持你原来的）
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)

        # 2) ✅ 同步保存 xlsx（同名替换后缀）
        try:
            import pandas as pd
            xlsx_path = save_path.rsplit(".", 1)[0] + ".xlsx"
            pd.DataFrame([metrics]).to_excel(xlsx_path, index=False)
        except Exception as e:
            print(f"⚠️ save_metrics xlsx failed: {e}")

    def save_predictions(self, y_real, y_pred, save_path):
        abs_err = np.abs(y_real - y_pred)
        df = pd.DataFrame({
            "index": np.arange(len(y_real)),
            "real_temperature": y_real,
            "pred_temperature": y_pred,
            "abs_error": abs_err
        })
        df.to_excel(save_path, index=False)

    def horizon_analysis(self, model, X_all_t, y_all_t, target_min_t, target_max_t,
                         horizon_list, save_dir):
        metrics_by_horizon = {}
        length_all = int(X_all_t.shape[1])

        for L in horizon_list:
            L_eff = min(L, length_all)
            X_sub = X_all_t[:, -L_eff:, :]
            y_sub = y_all_t[-L_eff:, :]

            with torch.no_grad():  # 现在 torch 已经正确导入
                y_pred_sub_norm, _ = model(X_sub)
                y_pred_sub_norm = y_pred_sub_norm.view(-1)
            y_real_sub_norm = y_sub.view(-1)

            y_pred_sub = y_pred_sub_norm * (target_max_t - target_min_t) + target_min_t
            y_real_sub = y_real_sub_norm * (target_max_t - target_min_t) + target_min_t
            y_pred_sub = y_pred_sub.detach().cpu().numpy()
            y_real_sub = y_real_sub.detach().cpu().numpy()

            metrics = self.calculate_metrics(y_real_sub, y_pred_sub)
            metrics_by_horizon[L_eff] = metrics

        # 绘图
        L_keys = sorted(metrics_by_horizon.keys())
        RMSE_list = [metrics_by_horizon[L]["RMSE"] for L in L_keys]
        MAE_list = [metrics_by_horizon[L]["MAE"] for L in L_keys]
        R2_list = [metrics_by_horizon[L]["R2"] for L in L_keys]

        plt.figure(figsize=(7, 3.5))
        plt.plot(L_keys, RMSE_list, marker='o', label='RMSE')
        plt.plot(L_keys, MAE_list, marker='s', label='MAE')
        plt.xlabel("Forecast Horizon Length (samples)")
        plt.ylabel("Error")
        plt.title("Error vs Forecast Horizon Length")
        plt.grid(True)
        plt.legend()
        self._savefig(os.path.join(save_dir, "performance_vs_horizon_errors.png"))

        plt.figure(figsize=(7, 3.5))
        plt.plot(L_keys, R2_list, marker='^', label='R²')
        plt.xlabel("Forecast Horizon Length (samples)")
        plt.ylabel("R²")
        plt.title("R² vs Forecast Horizon Length")
        plt.grid(True)
        plt.legend()
        self._savefig(os.path.join(save_dir, "performance_vs_horizon_r2.png"))

    def rollout_horizon_analysis(self, y_true, y_pred_dict, horizon_list, save_dir, title_prefix="Rollout"):
        """
        真·预测步长敏感性：基于“滚动预测曲线”，看误差随预测步长H增长如何累积
        y_pred_dict: {"closed": y_pred_cl, "adaptive": y_pred_ad, ...}
        """

        y_true = np.asarray(y_true).reshape(-1)
        max_len = len(y_true)

        metrics_by_h = {k: {} for k in y_pred_dict.keys()}
        H_keys = []

        for H in horizon_list:
            H_eff = int(min(H, max_len))
            if H_eff <= 1:
                continue
            H_keys.append(H_eff)

            y_true_sub = y_true[:H_eff]
            for name, y_pred in y_pred_dict.items():
                y_pred = np.asarray(y_pred).reshape(-1)[:H_eff]
                metrics_by_h[name][H_eff] = self.calculate_metrics(y_true_sub, y_pred)

        # 画 RMSE / MAE 曲线
        plt.figure(figsize=(7.2, 3.6))
        for name in y_pred_dict.keys():
            rmse_list = [metrics_by_h[name][H]["RMSE"] for H in H_keys]
            mae_list = [metrics_by_h[name][H]["MAE"] for H in H_keys]
            plt.plot(H_keys, rmse_list, marker='o', label=f"{name}-RMSE")
            plt.plot(H_keys, mae_list, marker='s', linestyle='--', label=f"{name}-MAE")
        plt.xlabel("Rollout Horizon H (samples)")
        plt.ylabel("Error")
        plt.title(f"{title_prefix}: Error vs Horizon")
        plt.grid(True)
        plt.legend()
        self._savefig(os.path.join(save_dir, "rollout_horizon_errors.png"))

        # 画 R2 曲线
        plt.figure(figsize=(7.2, 3.6))
        for name in y_pred_dict.keys():
            r2_list = [metrics_by_h[name][H]["R2"] for H in H_keys]
            plt.plot(H_keys, r2_list, marker='^', label=f"{name}-R²")
        plt.xlabel("Rollout Horizon H (samples)")
        plt.ylabel("R²")
        plt.title(f"{title_prefix}: R² vs Horizon")
        plt.grid(True)
        plt.legend()
        self._savefig(os.path.join(save_dir, "rollout_horizon_r2.png"))

        # ✅ 保存 rollout 曲线数据为 xlsx（两张图各自一张sheet）

        os.makedirs(save_dir, exist_ok=True)

        # sheet1: RMSE/MAE
        # ✅ 一个 sheet 同时保存：RMSE / MAE / R2 / MAPE(%)
        rows_all = []
        for H in H_keys:
            row = {"H": H}
            for name in y_pred_dict.keys():
                row[f"{name}_RMSE"] = metrics_by_h[name][H]["RMSE"]
                row[f"{name}_MAE"] = metrics_by_h[name][H]["MAE"]
                row[f"{name}_R2"] = metrics_by_h[name][H]["R2"]
                row[f"{name}_MAPE(%)"] = metrics_by_h[name][H]["MAPE(%)"]
            rows_all.append(row)

        df_all = pd.DataFrame(rows_all)

        xlsx_path = os.path.join(save_dir, "rollout_horizon_metrics.xlsx")
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            df_all.to_excel(writer, sheet_name="metrics_all", index=False)

        # 返回便于写论文表格
        return metrics_by_h

    def calculate_timeseries_extra_metrics(self, y_real, y_pred, thr_list=(0.2, 0.5, 1.0)):
        """
        额外时序指标：Bias/尾部/P95/最大误差/累计误差/连续超阈值最长长度
        """
        y_real = np.asarray(y_real).reshape(-1)
        y_pred = np.asarray(y_pred).reshape(-1)
        err = y_pred - y_real
        abs_err = np.abs(err)

        out = {
            "Bias(mean_error)": float(err.mean()),
            "Std(error)": float(err.std()),
            "P95(|error|)": float(np.percentile(abs_err, 95)),
            "Max(|error|)": float(abs_err.max()),
            "CAE(final)": float(np.sum(abs_err))
        }

        def longest_run(mask: np.ndarray) -> int:
            best = cur = 0
            for v in mask:
                if v:
                    cur += 1
                    best = max(best, cur)
                else:
                    cur = 0
            return int(best)

        for thr in thr_list:
            mask = abs_err > thr
            out[f"LongestRun(|e|>{thr})"] = longest_run(mask)
            out[f"Frac(|e|>{thr})"] = float(mask.mean())

        return out

    def save_extra_metrics(self, metrics_open_extra, metrics_cl_extra, metrics_ad_extra, save_dir):
        os.makedirs(save_dir, exist_ok=True)

        # 1) 继续保存 json（保持你原来的行为）
        payload = {
            "open_loop_extra": metrics_open_extra,
            "closed_loop_extra": metrics_cl_extra,
            "adaptive_extra": metrics_ad_extra
        }
        json_path = os.path.join(save_dir, "extra_timeseries_metrics.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        # 2) ✅ 同步保存 xlsx（summary + 三个模式各一张 sheet）
        #    summary：一行一个指标，三列分别是 open/closed/adaptive，最适合论文表格
        keys = sorted(set(metrics_open_extra.keys()) | set(metrics_cl_extra.keys()) | set(metrics_ad_extra.keys()))
        rows = []
        for k in keys:
            rows.append({
                "metric": k,
                "open_loop": metrics_open_extra.get(k, None),
                "closed_loop": metrics_cl_extra.get(k, None),
                "adaptive": metrics_ad_extra.get(k, None),
            })
        df_summary = pd.DataFrame(rows)

        df_open = pd.DataFrame([metrics_open_extra])
        df_cl = pd.DataFrame([metrics_cl_extra])
        df_ad = pd.DataFrame([metrics_ad_extra])

        xlsx_path = os.path.join(save_dir, "extra_timeseries_metrics.xlsx")
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            df_summary.to_excel(writer, sheet_name="summary", index=False)
            df_open.to_excel(writer, sheet_name="open_loop", index=False)
            df_cl.to_excel(writer, sheet_name="closed_loop", index=False)
            df_ad.to_excel(writer, sheet_name="adaptive", index=False)

    def plot_overview_comparison(self, y_true, y_pred_open, y_pred_cl, y_pred_ad, save_dir, title="Overview Comparison"):
        """
        一张总览图：True vs Open-loop vs Closed-loop vs Adaptive
        """
        os.makedirs(save_dir, exist_ok=True)
        y_true = np.asarray(y_true).reshape(-1)
        y_pred_open = np.asarray(y_pred_open).reshape(-1)
        y_pred_cl = np.asarray(y_pred_cl).reshape(-1)
        y_pred_ad = np.asarray(y_pred_ad).reshape(-1)

        plt.figure(figsize=(12, 4.8))
        plt.plot(y_true, label="True", linewidth=2.2)
        plt.plot(y_pred_open, label="Open-loop", linestyle=":", alpha=0.95)
        plt.plot(y_pred_cl, label="Closed-loop", linestyle="--", alpha=0.9)
        plt.plot(y_pred_ad, label="Adaptive", linestyle="-.", alpha=0.9)
        plt.xlabel("Sample Index")
        plt.ylabel("Temperature (°C)")
        plt.title(title)
        plt.grid(True)
        plt.legend()
        # ✅ 保存 xlsx：overview_comparison.xlsx
        df = pd.DataFrame({
            "index": np.arange(len(y_true)),
            "true": y_true,
            "open_loop": y_pred_open,
            "closed_loop": y_pred_cl,
            "adaptive": y_pred_ad
        })
        df.to_excel(os.path.join(save_dir, "overview_comparison.xlsx"), index=False)

        self._savefig(os.path.join(save_dir, "overview_comparison.png"))

    def plot_abs_error_compare(self, y_true, y_pred_open, y_pred_cl, y_pred_ad, save_dir):
        """
        图1：|Error| 随时间（Open vs Closed vs Adaptive）
        """
        os.makedirs(save_dir, exist_ok=True)
        y_true = np.asarray(y_true).reshape(-1)
        e_open = np.abs(np.asarray(y_pred_open).reshape(-1) - y_true)
        e_cl = np.abs(np.asarray(y_pred_cl).reshape(-1) - y_true)
        e_ad = np.abs(np.asarray(y_pred_ad).reshape(-1) - y_true)

        plt.figure(figsize=(12, 3.8))
        plt.plot(e_open, label="|Error| Open-loop", alpha=0.9)
        plt.plot(e_cl, label="|Error| Closed-loop", alpha=0.9)
        plt.plot(e_ad, label="|Error| Adaptive", alpha=0.9)
        plt.xlabel("Sample Index")
        plt.ylabel("|Pred - True| (°C)")
        plt.title("|Error| over Time (Open vs Closed vs Adaptive)")
        plt.grid(True)
        plt.legend()
        # ✅ 保存 xlsx：ts_abs_error_over_time.xlsx
        df = pd.DataFrame({
            "index": np.arange(len(y_true)),
            "abs_error_open": e_open,
            "abs_error_closed": e_cl,
            "abs_error_adaptive": e_ad
        })
        df.to_excel(os.path.join(save_dir, "ts_abs_error_over_time.xlsx"), index=False)

        self._savefig(os.path.join(save_dir, "ts_abs_error_over_time.png"))

    def plot_cae_compare(self, y_true, y_pred_open, y_pred_cl, y_pred_ad, save_dir):
        """
        图2：累计绝对误差 CAE（Open vs Closed vs Adaptive）
        """
        os.makedirs(save_dir, exist_ok=True)
        y_true = np.asarray(y_true).reshape(-1)
        e_open = np.abs(np.asarray(y_pred_open).reshape(-1) - y_true)
        e_cl = np.abs(np.asarray(y_pred_cl).reshape(-1) - y_true)
        e_ad = np.abs(np.asarray(y_pred_ad).reshape(-1) - y_true)

        cae_open = np.cumsum(e_open)
        cae_cl = np.cumsum(e_cl)
        cae_ad = np.cumsum(e_ad)

        plt.figure(figsize=(12, 3.8))
        plt.plot(cae_open, label="CAE Open-loop", alpha=0.9)
        plt.plot(cae_cl, label="CAE Closed-loop", alpha=0.9)
        plt.plot(cae_ad, label="CAE Adaptive", alpha=0.9)
        plt.xlabel("Sample Index")
        plt.ylabel("Cumulative |Error|")
        plt.title("Cumulative Absolute Error (CAE)")
        plt.grid(True)
        plt.legend()
        # ✅ 保存 xlsx：ts_cae.xlsx
        df = pd.DataFrame({
            "index": np.arange(len(y_true)),
            "cae_open": cae_open,
            "cae_closed": cae_cl,
            "cae_adaptive": cae_ad,
            "abs_error_open": e_open,
            "abs_error_closed": e_cl,
            "abs_error_adaptive": e_ad
        })
        df.to_excel(os.path.join(save_dir, "ts_cae.xlsx"), index=False)

        self._savefig(os.path.join(save_dir, "ts_cae.png"))

    def plot_error_distribution_compare(self, y_true, y_pred_open, y_pred_cl, y_pred_ad, save_dir):
        """
        图3：误差分布对比（直方图 + 箱线图）
        """
        os.makedirs(save_dir, exist_ok=True)
        y_true = np.asarray(y_true).reshape(-1)
        err_open = np.asarray(y_pred_open).reshape(-1) - y_true
        err_cl = np.asarray(y_pred_cl).reshape(-1) - y_true
        err_ad = np.asarray(y_pred_ad).reshape(-1) - y_true

        # ✅ 保存 xlsx：ts_error_hist_compare.xlsx（统一 bins 的计数）
        all_err = np.concatenate([err_open, err_cl, err_ad])
        bins = np.linspace(all_err.min(), all_err.max(), 51)  # 50 bins

        cnt_open, _ = np.histogram(err_open, bins=bins)
        cnt_cl, _ = np.histogram(err_cl, bins=bins)
        cnt_ad, _ = np.histogram(err_ad, bins=bins)

        bin_left = bins[:-1]
        bin_right = bins[1:]
        bin_center = 0.5 * (bin_left + bin_right)

        df_hist = pd.DataFrame({
            "bin_left": bin_left,
            "bin_right": bin_right,
            "bin_center": bin_center,
            "open_count": cnt_open,
            "closed_count": cnt_cl,
            "adaptive_count": cnt_ad
        })

        # ✅ 新增：逐样本误差（真正“可随便重画/自适应分箱”的数据）
        df_raw = pd.DataFrame({
            "err_open": err_open,
            "err_closed": err_cl,
            "err_adaptive": err_ad
        })

        xlsx_path = os.path.join(save_dir, "ts_error_hist_compare.xlsx")
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            df_raw.to_excel(writer, sheet_name="raw", index=False)  # 你要的“真正能直接画”的数据
            df_hist.to_excel(writer, sheet_name="hist", index=False)  # 保留旧的固定bins结果（可选）

        plt.figure(figsize=(10, 4))
        plt.hist(err_open, bins=50, alpha=0.55, label="Open-loop")
        plt.hist(err_cl, bins=50, alpha=0.6, label="Closed-loop")
        plt.hist(err_ad, bins=50, alpha=0.6, label="Adaptive")
        plt.xlabel("Error (Pred - True)")
        plt.ylabel("Count")
        plt.title("Error Histogram Comparison")
        plt.grid(True)
        plt.legend()
        self._savefig(os.path.join(save_dir, "ts_error_hist_compare.png"))

        # ✅ 保存 xlsx：ts_error_boxplot_compare.xlsx（summary + raw 两张表）
        def _summ(x):
            x = np.asarray(x).reshape(-1)
            return {
                "mean": float(x.mean()),
                "std": float(x.std()),
                "min": float(x.min()),
                "p5": float(np.percentile(x, 5)),
                "q1": float(np.percentile(x, 25)),
                "median": float(np.percentile(x, 50)),
                "q3": float(np.percentile(x, 75)),
                "p95": float(np.percentile(x, 95)),
                "max": float(x.max()),
            }

        df_sum = pd.DataFrame([
            {"mode": "open_loop", **_summ(err_open)},
            {"mode": "closed_loop", **_summ(err_cl)},
            {"mode": "adaptive", **_summ(err_ad)},
        ])

        df_raw = pd.DataFrame({
            "err_open": err_open,
            "err_closed": err_cl,
            "err_adaptive": err_ad
        })

        xlsx_path = os.path.join(save_dir, "ts_error_boxplot_compare.xlsx")
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            df_sum.to_excel(writer, sheet_name="summary", index=False)
            df_raw.to_excel(writer, sheet_name="raw", index=False)

        plt.figure(figsize=(6.5, 4))
        plt.boxplot([err_open, err_cl, err_ad], labels=["Open-loop", "Closed-loop", "Adaptive"], showfliers=True)
        plt.ylabel("Error (Pred - True)")
        plt.title("Error Boxplot Comparison")
        plt.grid(True)
        self._savefig(os.path.join(save_dir, "ts_error_boxplot_compare.png"))


    def conformal_calibrate(self, y_calib_real, y_calib_pred, alphas=(0.10, 0.05)):
        """
        Split Conformal 定标：用校准集(验证集)绝对残差的分位数给出区间半宽 q_alpha
        返回：{alpha: q}
        """
        y_calib_real = np.asarray(y_calib_real).reshape(-1)
        y_calib_pred = np.asarray(y_calib_pred).reshape(-1)
        abs_err = np.abs(y_calib_real - y_calib_pred)

        q_dict = {}
        for a in alphas:
            # 分位数：例如 alpha=0.10 => 90%区间 => q取0.90分位
            q = float(np.quantile(abs_err, 1.0 - a))
            q_dict[float(a)] = q
        return q_dict

    def build_intervals(self, y_pred, q):
        """给定预测和半宽q，构造 [lower, upper]"""
        y_pred = np.asarray(y_pred).reshape(-1)
        lower = y_pred - q
        upper = y_pred + q
        return lower, upper

    def interval_metrics(self, y_real, lower, upper):
        """
        预测区间指标：
        - PICP: coverage（覆盖率）
        - MPIW: mean interval width（平均区间宽度）
        """
        y_real = np.asarray(y_real).reshape(-1)
        lower = np.asarray(lower).reshape(-1)
        upper = np.asarray(upper).reshape(-1)

        covered = (y_real >= lower) & (y_real <= upper)
        picp = float(np.mean(covered))
        mpiw = float(np.mean(upper - lower))
        return {"PICP": picp, "MPIW": mpiw}

    def plot_prediction_intervals(self, y_real, y_pred, interval_dict, save_dir, title="Prediction Interval"):
        """
        interval_dict: { "90%": (lower, upper), "95%": (lower, upper) }
        """
        import os
        import numpy as np
        import matplotlib.pyplot as plt

        os.makedirs(save_dir, exist_ok=True)
        y_real = np.asarray(y_real).reshape(-1)
        y_pred = np.asarray(y_pred).reshape(-1)

        plt.figure(figsize=(12, 4.2))

        # ✅ 线条更清晰：真实值深蓝、预测橙色
        plt.plot(y_real, label="Real", linewidth=2.2, color="#1f77b4", zorder=3)  # 深蓝
        plt.plot(y_pred, label="Prediction", linewidth=1.8, color="#ff7f0e", zorder=4)  # 橙色

        # ✅ 区间带颜色区分明显：90%绿、95%橙（透明度不同）
        #    同时加边界线，肉眼更容易区分
        if "95%" in interval_dict:
            l95, u95 = interval_dict["95%"]
            l95 = np.asarray(l95).reshape(-1)
            u95 = np.asarray(u95).reshape(-1)
            plt.fill_between(np.arange(len(y_pred)), l95, u95, alpha=0.18, color="#ff7f0e", label="95% PI", zorder=1)
            plt.plot(l95, linewidth=0.8, color="#ff7f0e", alpha=0.9, zorder=2)
            plt.plot(u95, linewidth=0.8, color="#ff7f0e", alpha=0.9, zorder=2)


        plt.xlabel("Sample Index")
        plt.ylabel("Temperature (°C)")
        plt.title(title)
        plt.grid(True, alpha=0.35)
        plt.legend(loc="upper right")
        plt.tight_layout()

        self._savefig(os.path.join(save_dir, "interval_timeline.png"))

        # ✅ 关键：防止“打开太多图”的警告
        plt.close()

    def save_interval_predictions(self, y_real, y_pred, lower, upper, save_path):
        """保存每点区间与是否覆盖，便于论文表格/复盘"""
        y_real = np.asarray(y_real).reshape(-1)
        y_pred = np.asarray(y_pred).reshape(-1)
        lower = np.asarray(lower).reshape(-1)
        upper = np.asarray(upper).reshape(-1)
        covered = ((y_real >= lower) & (y_real <= upper)).astype(int)

        df = pd.DataFrame({
            "index": np.arange(len(y_real)),
            "real_temperature": y_real,
            "pred_temperature": y_pred,
            "lower": lower,
            "upper": upper,
            "covered": covered
        })
        df.to_excel(save_path, index=False)

    def save_physics_residual_report(self, res_dict, save_dir, title_prefix):
        os.makedirs(save_dir, exist_ok=True)

        # 明细表
        df = pd.DataFrame(res_dict)
        df.to_excel(os.path.join(save_dir, "physics_residual_detail.xlsx"), index=False)

        r = df["residual"].values
        ar = df["abs_residual"].values

        stats = {
            "mean": float(np.mean(r)),
            "std": float(np.std(r)),
            "mae": float(np.mean(np.abs(r))),
            "rmse": float(np.sqrt(np.mean(r ** 2))),
            "p95_abs": float(np.quantile(ar, 0.95)),
            "p99_abs": float(np.quantile(ar, 0.99)),
        }
        with open(os.path.join(save_dir, "physics_residual_stats.json"), "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)

        # 时间序列图
        plt.figure(figsize=(12, 3.6))
        plt.plot(df["t_sec"].values, r, linewidth=1.4)
        plt.title(f"{title_prefix} Physics Residual vs Time")
        plt.xlabel("Time (s)")
        plt.ylabel("dT/dt - f_rhs  (°C/s)")
        plt.grid(True, alpha=0.35)
        self._savefig(os.path.join(save_dir, "physics_residual_timeseries.png"))

        # 分布图
        plt.figure(figsize=(6.8, 3.6))
        plt.hist(r, bins=60)
        plt.title(f"{title_prefix} Physics Residual Histogram")
        plt.xlabel("Residual (°C/s)")
        plt.ylabel("Count")
        plt.grid(True, alpha=0.35)
        self._savefig(os.path.join(save_dir, "physics_residual_hist.png"))

        return stats



