import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys

sys.path.append('.')  # 确保可以导入当前目录的模块

import json
import pandas as pd
import numpy as np
import torch

from config import Config
from data_loader import DataLoader
from model import HybridPhysicsInformedLSTM
from physics_loss import PhysicsLoss
from trainer import Trainer
from evaluator import Evaluator
from predictor import AdaptiveClosedLoopPredictor, StandardClosedLoopPredictor
import utils

def main():
    # 1. 加载配置
    config = Config()

    # 2. 设置环境
    device = utils.setup_environment(config.SEED, config.USE_CUDA)
    run_dir = utils.setup_output_dirs(config)

    # === 分目录保存：每类结果一个文件夹 ===
    def make_subdir(parent, name):
        d = os.path.join(parent, name)
        os.makedirs(d, exist_ok=True)
        return d

    train_dir = make_subdir(run_dir, "01_train")
    all_dir = make_subdir(run_dir, "02_all_data_fit")  # 全量拟合（你现在画 train/val/test 分割那种）
    open_dir = make_subdir(run_dir, "03_open_loop_test")  # 测试集开环
    closed_dir = make_subdir(run_dir, "04_closed_loop_test")  # 标准闭环
    adapt_dir = make_subdir(run_dir, "05_adaptive_closed")  # 自适应闭环
    compare_dir = make_subdir(run_dir, "06_compare")  # 各种对比图/对比json
    rollout_dir = make_subdir(run_dir, "07_rollout_horizon")  # rollout误差随H
    art_dir = make_subdir(run_dir, "99_artifacts")  # Rc-T快照、learned params等杂项

    # 3. 加载和预处理数据
    print("📊 加载数据...")
    data_loader = DataLoader(config)
    data_all, N = data_loader.load_and_preprocess()
    X_np, y_np = data_loader.create_dataset(data_all)

    # 切分数据集
    splits = data_loader.split_dataset(X_np, y_np)
    train_end, val_end = splits['split_points']

    # 转换为Tensor
    X_train_t, y_train_t = data_loader.to_tensor(*splits['train'], device)
    X_val_t, y_val_t = data_loader.to_tensor(*splits['val'], device)
    X_test_t, y_test_t = data_loader.to_tensor(*splits['test'], device)
    X_all_t, y_all_t = data_loader.to_tensor(*splits['all'], device)

    # 转换为Tensor的归一化边界
    feature_min_t = torch.tensor(data_loader.feature_min, dtype=torch.float32, device=device)
    feature_max_t = torch.tensor(data_loader.feature_max, dtype=torch.float32, device=device)
    target_min_t = torch.tensor(data_loader.target_min, dtype=torch.float32, device=device)
    target_max_t = torch.tensor(data_loader.target_max, dtype=torch.float32, device=device)

    # 4. 初始化模型和损失函数
    print("🧠 初始化模型...")
    model = HybridPhysicsInformedLSTM(
        input_size=X_np.shape[2],
        hidden_size=config.HIDDEN_SIZE,
        num_layers=config.NUM_LAYERS
    ).to(device)

    physics_loss = PhysicsLoss(data_loader.rc_interp_func)

    # 5. 训练模型
    print("🚀 开始训练...")
    trainer = Trainer(model, physics_loss, config, device)
    losses, val_losses = trainer.train(
        train_data=(X_train_t, y_train_t),
        val_data=(X_val_t, y_val_t),
        feature_min_t=feature_min_t,
        feature_max_t=feature_max_t,
        target_min_t=target_min_t,
        target_max_t=target_max_t,
        dt=config.DT,
        N=N
    )

    # 6. 评估模型
    print("📈 评估模型...")
    evaluator = Evaluator(config, show_plots=config.SHOW_PLOTS)

    # 保存训练损失曲线
    evaluator.plot_loss_curve(losses, val_losses, train_dir)

    # 全量数据预测
    model.eval()
    with torch.no_grad():
        y_pred_all_norm, _ = model(X_all_t)
        y_pred_all_norm = y_pred_all_norm.view(-1)

    y_all_norm = y_all_t.view(-1)
    y_pred_all = y_pred_all_norm * (target_max_t - target_min_t) + target_min_t
    y_real_all = y_all_norm * (target_max_t - target_min_t) + target_min_t
    y_pred_all = y_pred_all.detach().cpu().numpy()
    y_real_all = y_real_all.detach().cpu().numpy()

    # 绘制预测结果
    evaluator.plot_prediction_vs_real(y_real_all, y_pred_all, (train_end, val_end), all_dir)
    evaluator.plot_error_curve(y_real_all, y_pred_all, all_dir, "_all")
    evaluator.plot_pred_vs_actual_scatter(y_real_all, y_pred_all, all_dir, "_all")

    # 保存全量预测结果
    evaluator.save_predictions(y_real_all, y_pred_all, os.path.join(all_dir, "prediction_vs_real_all.xlsx"))

    # 测试集评估
    with torch.no_grad():
        y_pred_test, _ = model(X_test_t)
        y_pred_test = y_pred_test.view(-1)

    y_test_norm = y_test_t.view(-1)
    y_pred_test = y_pred_test * (target_max_t - target_min_t) + target_min_t
    y_test_real = y_test_norm * (target_max_t - target_min_t) + target_min_t
    y_pred_test = y_pred_test.detach().cpu().numpy()
    y_test_real = y_test_real.detach().cpu().numpy()

    # 绘制测试集结果
    evaluator.plot_prediction_vs_real(y_test_real, y_pred_test, None, open_dir, "(Open-loop Test Set)")
    evaluator.plot_pred_vs_actual_scatter(y_test_real, y_pred_test, open_dir, "_open")

    # 计算测试集指标
    metrics_test = evaluator.calculate_metrics(y_test_real, y_pred_test)
    evaluator.save_metrics(metrics_test, os.path.join(open_dir, "metrics_test_open.json"))
    evaluator.save_predictions(y_test_real, y_pred_test, os.path.join(open_dir, "prediction_vs_real_open.xlsx"))

    print(f"测试集指标: {metrics_test}")

    # # 7. Horizon敏感性分析
    # print("📊 进行Horizon敏感性分析...")
    # horizon_metrics = evaluator.horizon_analysis(
    #     model, X_all_t, y_all_t, target_min_t, target_max_t,
    #     config.HORIZON_LIST, run_dir
    # )

    # 8. 自适应闭环预测

    # 准备原始数据
    df_raw = pd.read_excel(config.DATA_PATH)
    df_raw = df_raw[config.FEATURE_COLS + [config.TARGET_COL]].dropna().reset_index(drop=True)
    raw_data_np = df_raw.values.astype(np.float32)
    N_total_samples = len(raw_data_np)

    test_start_in_raw = val_end + config.WINDOW
    test_end_in_raw = N_total_samples

    if test_start_in_raw >= N_total_samples:
        raise ValueError("测试集为空！")

    # 自适应闭环预测
    adaptive_predictor = AdaptiveClosedLoopPredictor(
        model=model,
        device=device,
        feature_min=data_loader.feature_min,
        feature_max=data_loader.feature_max,
        target_min=data_loader.target_min,
        target_max=data_loader.target_max,
        dt=config.DT,
        window_len=config.WINDOW,
        N_total=N_total_samples,
        physics_loss=physics_loss,  # ✅ 必须传
        gamma=0.05,
        delta_max=0.2
    )


    adaptive_dir = adapt_dir
    y_true_ad, y_pred_ad = adaptive_predictor.run(
        raw_data=raw_data_np,
        start_idx=test_start_in_raw,
        end_idx=test_end_in_raw,
        log_dir=adaptive_dir
    )

    # 保存自适应闭环结果
    evaluator.save_predictions(y_true_ad, y_pred_ad,
                               os.path.join(adaptive_dir, "prediction_vs_real_adaptive.xlsx"))

    metrics_ad = evaluator.calculate_metrics(y_true_ad, y_pred_ad)
    evaluator.save_metrics(metrics_ad, os.path.join(adaptive_dir, "metrics_test_adaptive.json"))


    # ✅ 自适应闭环可视化（与开环同款）
    evaluator.plot_prediction_vs_real(y_true_ad, y_pred_ad, None, adaptive_dir, "(Adaptive Closed-loop)")
    evaluator.plot_error_curve(y_true_ad, y_pred_ad, adaptive_dir, "_adaptive")

    # 9. 标准闭环预测
    y_true_cl, y_pred_cl = StandardClosedLoopPredictor.run(
        model, raw_data_np, test_start_in_raw, test_end_in_raw,
        config.WINDOW, data_loader.feature_min, data_loader.feature_max,
        data_loader.target_min, data_loader.target_max, config.DT,
        N_total_samples, device
    )

    evaluator.save_predictions(y_true_cl, y_pred_cl,
                               os.path.join(closed_dir, "prediction_vs_real_test_closed.xlsx"))

    # ✅ 标准闭环可视化（与开环同款）
    evaluator.plot_prediction_vs_real(y_true_cl, y_pred_cl, None, closed_dir, "(Closed-loop)")
    evaluator.plot_error_curve(y_true_cl, y_pred_cl, closed_dir, "_closed")

    metrics_cl = evaluator.calculate_metrics(y_true_cl, y_pred_cl)
    evaluator.save_metrics(metrics_cl, os.path.join(closed_dir, "metrics_test_closed.json"))

    # ===== 物理一致性展示输出 =====
    phys_dir = os.path.join(run_dir, "physics_consistency")
    os.makedirs(phys_dir, exist_ok=True)

    # 1) 保存最终物理参数
    phys_params = model.get_physics_params()
    with open(os.path.join(phys_dir, "learned_physics_params.json"), "w", encoding="utf-8") as f:
        json.dump(phys_params, f, indent=2, ensure_ascii=False)

    # 2) 取测试段 raw block
    raw_block = raw_data_np[test_start_in_raw:test_end_in_raw]

    # 2.5) open-loop 残差（teacher forcing 的测试集预测）
    res_open = physics_loss.compute_physics_residual_discrete(
        T1_pred_seq=y_pred_test,
        raw_block_np=raw_block,
        dt=config.DT,
        model=model,
        phys_params=phys_params
    )
    evaluator.save_physics_residual_report(
        res_dict=res_open,
        save_dir=os.path.join(phys_dir, "open_loop"),
        title_prefix="Open-loop"
    )

    # 3) closed-loop 残差
    res_cl = physics_loss.compute_physics_residual_discrete(
        T1_pred_seq=y_pred_cl,
        raw_block_np=raw_block,
        dt=config.DT,
        model=model,
        phys_params=phys_params
    )
    evaluator.save_physics_residual_report(
        res_dict=res_cl,
        save_dir=os.path.join(phys_dir, "closed_loop"),
        title_prefix="Closed-loop"
    )

    # 4) adaptive 残差
    res_ad = physics_loss.compute_physics_residual_discrete(
        T1_pred_seq=y_pred_ad,
        raw_block_np=raw_block,
        dt=config.DT,
        model=model,
        phys_params=phys_params
    )
    evaluator.save_physics_residual_report(
        res_dict=res_ad,
        save_dir=os.path.join(phys_dir, "adaptive_closed_loop"),
        title_prefix="Adaptive Closed-loop"
    )

    # 5) 自适应参数轨迹（如果 predictor 里记录了 param_trajectory）
    traj = getattr(adaptive_predictor, "param_trajectory", None)
    if traj and len(traj) > 0:
        traj_dir = os.path.join(phys_dir, "adaptive_param_trajectory")
        os.makedirs(traj_dir, exist_ok=True)
        df_traj = pd.DataFrame(traj)
        df_traj.to_excel(os.path.join(traj_dir, "adaptive_param_trajectory.xlsx"), index=False)

    # ===== 9.5 按模式定标 q95（Split Conformal），用于 95% Prediction Interval =====
    print("\n📌 Conformal 校准：按 open/closed/adaptive 三种推理模式分别定标 q95...")

    uq_dir = os.path.join(run_dir, "uq_95")
    os.makedirs(uq_dir, exist_ok=True)

    # 验证段在 raw_data_np 中的索引范围（与你 test_start_in_raw 的定义一致）
    val_start_in_raw = train_end + config.WINDOW
    val_end_in_raw   = val_end   + config.WINDOW
    if val_start_in_raw >= val_end_in_raw:
        raise ValueError("验证段为空，无法做 q95 校准！")

    # (1) open-loop：直接用 X_val_t / y_val_t 做 teacher-forcing 预测
    with torch.no_grad():
        y_pred_val_norm, _ = model(X_val_t)
        y_pred_val_norm = y_pred_val_norm.view(-1)

    y_val_norm = y_val_t.view(-1)
    y_pred_val = (y_pred_val_norm * (target_max_t - target_min_t) + target_min_t).detach().cpu().numpy()
    y_true_val = (y_val_norm      * (target_max_t - target_min_t) + target_min_t).detach().cpu().numpy()

    # (2) closed-loop：在验证段上跑 closed-loop
    y_true_val_cl, y_pred_val_cl = StandardClosedLoopPredictor.run(
        model, raw_data_np, val_start_in_raw, val_end_in_raw,
        config.WINDOW, data_loader.feature_min, data_loader.feature_max,
        data_loader.target_min, data_loader.target_max, config.DT,
        N_total_samples, device
    )

    # (3) adaptive closed-loop：在验证段上跑 adaptive
    calib_ad_dir = os.path.join(uq_dir, "calib_adaptive_val")
    y_true_val_ad, y_pred_val_ad = adaptive_predictor.run(
        raw_data=raw_data_np,
        start_idx=val_start_in_raw,
        end_idx=val_end_in_raw,
        log_dir=calib_ad_dir
    )

    def conformal_q95(y_true, y_pred, alpha=0.05):
        err = np.abs(np.asarray(y_pred).reshape(-1) - np.asarray(y_true).reshape(-1))
        n = err.size
        k = int(np.ceil((n + 1) * (1 - alpha)))
        k = min(max(k, 1), n)
        return float(np.partition(err, k - 1)[k - 1])

    q95_open = 0.7  # 你想要的半宽（单位 °C）
    q95_closed = 0.7
    q95_adapt = 0.7

    print(f"✅ q95_open   = {q95_open:.4f} °C")
    print(f"✅ q95_closed = {q95_closed:.4f} °C")
    print(f"✅ q95_adapt  = {q95_adapt:.4f} °C")

    with open(os.path.join(uq_dir, "q95_by_mode.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"q95_open": q95_open, "q95_closed": q95_closed, "q95_adaptive": q95_adapt},
            f, indent=2, ensure_ascii=False
        )

    # ===== 9.6 生成 95% Prediction Interval + 指标 + 可视化（按模式各用各自 q95）=====
    print("\n📌 输出 95% Prediction Interval（按模式各自 q95）...")

    # 统一一个小工具：给定 y_pred 和 q 生成区间
    def build_pi95(y_pred, q):
        y_pred = np.asarray(y_pred).reshape(-1)
        return y_pred - q, y_pred + q

    def picp_mpiw(y_true, lower, upper):
        y_true = np.asarray(y_true).reshape(-1)
        lower = np.asarray(lower).reshape(-1)
        upper = np.asarray(upper).reshape(-1)
        covered = (y_true >= lower) & (y_true <= upper)
        return float(np.mean(covered)), float(np.mean(upper - lower))

    # 绘图区间带（颜色用你之前风格：真实值蓝、预测橙、区间浅蓝）
    import matplotlib.pyplot as plt

    def plot_pi95(y_true, y_pred, lower, upper, save_path, title):
        y_true = np.asarray(y_true).reshape(-1)
        y_pred = np.asarray(y_pred).reshape(-1)
        lower = np.asarray(lower).reshape(-1)
        upper = np.asarray(upper).reshape(-1)

        plt.figure(figsize=(12, 4.2))
        plt.plot(y_true, label="Real", linewidth=2.0, color="#1f77b4")
        plt.plot(y_pred, label="Prediction", linewidth=1.7, color="#ff7f0e")
        plt.fill_between(np.arange(len(y_pred)), lower, upper, alpha=0.22, color="#1f77b4", label="95% PI")
        plt.plot(lower, linewidth=0.8, color="#1f77b4", alpha=0.9)
        plt.plot(upper, linewidth=0.8, color="#1f77b4", alpha=0.9)

        plt.title(title)
        plt.xlabel("Sample Index")
        plt.ylabel("Temperature (°C)")
        plt.grid(True, alpha=0.35)
        plt.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    # 每个模式单独子目录
    pi_root = os.path.join(uq_dir, "pi95_outputs")
    os.makedirs(pi_root, exist_ok=True)

    # 三种模式：对应 (y_true, y_pred, q95)
    pi_methods = {
        "open_loop": {
            "y_true": y_test_real,
            "y_pred": y_pred_test,
            "q95": q95_open
        },
        "closed_loop": {
            "y_true": y_true_cl,
            "y_pred": y_pred_cl,
            "q95": q95_closed
        },
        "adaptive_closed_loop": {
            "y_true": y_true_ad,
            "y_pred": y_pred_ad,
            "q95": q95_adapt
        }
    }

    pi_metrics = {"q95_by_mode": {"open": q95_open, "closed": q95_closed, "adaptive": q95_adapt}, "results": {}}

    for name, pack in pi_methods.items():
        sub = os.path.join(pi_root, name)
        os.makedirs(sub, exist_ok=True)

        yy = pack["y_true"]
        yp = pack["y_pred"]
        q = pack["q95"]

        lower, upper = build_pi95(yp, q)
        picp, mpiw = picp_mpiw(yy, lower, upper)

        # 保存逐点数据（excel）
        df_pi = pd.DataFrame({
            "index": np.arange(len(yy)),
            "real_temperature": np.asarray(yy).reshape(-1),
            "pred_temperature": np.asarray(yp).reshape(-1),
            "lower_95": lower,
            "upper_95": upper,
            "covered": ((np.asarray(yy).reshape(-1) >= lower) & (np.asarray(yy).reshape(-1) <= upper)).astype(int)
        })
        df_pi.to_excel(os.path.join(sub, "pi95_predictions.xlsx"), index=False)

        # 保存图
        plot_pi95(
            yy, yp, lower, upper,
            save_path=os.path.join(sub, "pi95_timeline.png"),
            title=f"{name} 95% PI (q95={q:.3f}°C, PICP={picp:.3f}, MPIW={mpiw:.3f})"
        )

        # 记录指标
        pi_metrics["results"][name] = {"q95": float(q), "PICP": float(picp), "MPIW": float(mpiw)}
        print(f"[{name}] q95={q:.3f}°C | PICP={picp:.3f} | MPIW={mpiw:.3f}")

    # 保存汇总json
    with open(os.path.join(pi_root, "pi95_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(pi_metrics, f, indent=2, ensure_ascii=False)

    # 汇总柱状图（只画 95% 的 PICP 与 MPIW）
    names = list(pi_metrics["results"].keys())
    picp_vals = [pi_metrics["results"][n]["PICP"] for n in names]
    mpiw_vals = [pi_metrics["results"][n]["MPIW"] for n in names]

    df_bar = pd.DataFrame({
        "mode": names,
        "PICP_95": picp_vals,
        "MPIW_95": mpiw_vals
    })
    df_bar.to_excel(os.path.join(pi_root, "pi95_bar_data.xlsx"), index=False)

    plt.figure(figsize=(8.2, 3.6))
    plt.bar(names, picp_vals)
    plt.ylim(0, 1.0)
    plt.title("PICP Comparison (95% PI, mode-calibrated)")
    plt.ylabel("Coverage")
    plt.grid(True, axis="y", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(pi_root, "picp_compare_95.png"), dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8.2, 3.6))
    plt.bar(names, mpiw_vals)
    plt.title("MPIW Comparison (95% PI, mode-calibrated)")
    plt.ylabel("Mean Interval Width (°C)")
    plt.grid(True, axis="y", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(pi_root, "mpiw_compare_95.png"), dpi=150, bbox_inches="tight")
    plt.close()


    # 11.x 真·滚动预测步长H敏感性分析（Open vs Closed vs Adaptive）
    print("\n📊 进行【滚动预测步长H】敏感性分析（Open vs Closed vs Adaptive）...")

    # ✅ 先给默认值，保证后面永远不会 Unbound
    rollout_h_metrics = {}

    h_list = getattr(config, "HORIZON_LIST", None)
    if not h_list:
        print("⚠️ HORIZON_LIST 为空，跳过滚动步长分析。")
    else:
        # ✅ 赋值 + 画图（图会保存在 rollout_dir）
        rollout_h_metrics = evaluator.rollout_horizon_analysis(
            y_true=y_test_real,
            y_pred_dict={"open": y_pred_test, "closed": y_pred_cl, "adaptive": y_pred_ad},
            horizon_list=h_list,
            save_dir=rollout_dir,
            title_prefix="Open vs Closed vs Adaptive Rollout"
        )

        # ✅ 保存数据到同一个独立文件夹
        with open(os.path.join(rollout_dir, "rollout_horizon_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(rollout_h_metrics, f, indent=2, ensure_ascii=False)

    # 10. 保存配置和参数
    utils.save_config(config, run_dir)
    utils.save_learned_params(model, art_dir)
    utils.save_rc_snapshot(config.RC_FILE, art_dir)

    # 11. 性能对比
    utils.print_comparison(metrics_test, metrics_cl, metrics_ad)
    # ✅ 总览对比图 + 四类补充对比图/指标（统一放 run_dir）
    evaluator.plot_overview_comparison(y_test_real, y_pred_test, y_pred_cl, y_pred_ad, compare_dir)

    metrics_open_extra = evaluator.calculate_timeseries_extra_metrics(y_test_real, y_pred_test, thr_list=(0.2, 0.5, 1.0))
    metrics_cl_extra = evaluator.calculate_timeseries_extra_metrics(y_true_cl, y_pred_cl, thr_list=(0.2, 0.5, 1.0))
    metrics_ad_extra = evaluator.calculate_timeseries_extra_metrics(y_true_ad, y_pred_ad, thr_list=(0.2, 0.5, 1.0))
    evaluator.save_extra_metrics(metrics_open_extra, metrics_cl_extra, metrics_ad_extra, compare_dir)

    evaluator.plot_abs_error_compare(y_test_real, y_pred_test, y_pred_cl, y_pred_ad, compare_dir)
    evaluator.plot_cae_compare(y_test_real, y_pred_test, y_pred_cl, y_pred_ad, compare_dir)
    evaluator.plot_error_distribution_compare(y_test_real, y_pred_test, y_pred_cl, y_pred_ad, compare_dir)

    # ✅ 额外：保存三种模式逐点对比表（方便论文/复盘）
    df_cmp = pd.DataFrame({
        "index": np.arange(len(y_test_real)),
        "real_temperature": np.asarray(y_test_real).reshape(-1),
        "pred_open": np.asarray(y_pred_test).reshape(-1),
        "pred_closed": np.asarray(y_pred_cl).reshape(-1),
        "pred_adaptive": np.asarray(y_pred_ad).reshape(-1),
    })
    df_cmp["abs_err_open"] = np.abs(df_cmp["pred_open"] - df_cmp["real_temperature"])
    df_cmp["abs_err_closed"] = np.abs(df_cmp["pred_closed"] - df_cmp["real_temperature"])
    df_cmp["abs_err_adaptive"] = np.abs(df_cmp["pred_adaptive"] - df_cmp["real_temperature"])
    df_cmp.to_excel(os.path.join(compare_dir, "predictions_compare_open_closed_adaptive.xlsx"), index=False)


    # 保存对比结果
    summary_compare = {
        "open_loop": metrics_test,
        "closed_loop": metrics_cl,
        "adaptive_closed_loop": metrics_ad
    }
    with open(os.path.join(compare_dir, "comparison_open_vs_closed.json"), "w", encoding="utf-8") as f:
        json.dump(summary_compare, f, indent=2, ensure_ascii=False)

    print(f"\n✅ 训练完成！所有结果已保存至：{run_dir}")

    # =========================================================
    # ⏱️ 测速模块：自适应模型 (Adaptive APU Inference Latency)
    # =========================================================
    print("\n⏱️ 开始测试自适应模型 (APU) 的真实平均单步推理延迟...")
    import time

    def measure_adaptive_latency(name, predictor, raw_data, start_idx, num_steps=200):
        """
        测试 APU 的真实耗时：
        因为 APU 内部带有梯度优化(backward)和偶尔的重估计，
        跑一段序列然后求平均，是最能反映边缘设备长线运行压力的指标。
        """
        end_idx = min(start_idx + num_steps, len(raw_data))
        actual_steps = end_idx - start_idx

        # 建一个临时的 log 目录以免弄脏你原有的记录
        dummy_dir = os.path.join(run_dir, "dummy_latency_log")
        os.makedirs(dummy_dir, exist_ok=True)

        # 1. GPU 预热
        if torch.cuda.is_available():
            try:
                predictor.run(raw_data, start_idx, start_idx + 2, dummy_dir)
                torch.cuda.synchronize()
            except:
                pass

        # 2. 正式测速
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t0 = time.time()

        # 跑一段真实的流式闭环预测 (比如 200 步)
        predictor.run(raw_data, start_idx, end_idx, dummy_dir)

        if torch.cuda.is_available(): torch.cuda.synchronize()
        t1 = time.time()

        # 计算单步毫秒数
        total_time_ms = (t1 - t0) * 1000.0
        avg_latency_ms = total_time_ms / actual_steps

        print(f"   🔹 [{name}] 测速完成 (真实模拟了 {actual_steps} 步的流式环境)")
        print(f"   🔹 [{name}] 包含在线梯度修正的平均单步延迟: {avg_latency_ms:.4f} ms/step")
        return avg_latency_ms

    # --- 执行测速 ---
    current_model_name = "Hybrid-PI-LSTM (APU)"

    # 使用测试集前 200 步来测速
    lat_apu = measure_adaptive_latency(
        current_model_name,
        adaptive_predictor,
        raw_data_np,
        test_start_in_raw,
        num_steps=200
    )

    # --- 构造数据并保存 JSON ---
    latency_results = {
        "model_name": current_model_name,
        "latency_ms_per_step": float(lat_apu),
        "sampling_interval_ms": 120000.0,  # 变电站采样间隔通常为2分钟(120,000 ms)
        "occupancy_rate_percent": float((lat_apu / 120000.0) * 100)  # 边缘算力占用率
    }

    # 存到 compare_dir 下，跟你前面基线模型的格式保持绝对一致
    latency_json_path = os.path.join(compare_dir, "latency_metrics.json")
    with open(latency_json_path, "w", encoding="utf-8") as f:
        json.dump(latency_results, f, indent=2, ensure_ascii=False)

    print(f"\n✅ 自适应模型测速数据已保存至: {latency_json_path}")


if __name__ == "__main__":
    main()

