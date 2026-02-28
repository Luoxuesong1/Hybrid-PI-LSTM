import os
import random
import numpy as np
import torch
import json
import pandas as pd
import matplotlib.pyplot as plt


def setup_environment(seed=1, use_cuda=True):
    """设置随机种子和运行环境"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device('cuda' if (use_cuda and torch.cuda.is_available()) else 'cpu')
    return device


def setup_output_dirs(config):
    """创建输出目录"""
    extra_dir = os.path.join(config.OUT_ROOT, config.EXTRA_TAG) if config.EXTRA_TAG else None
    run_dir = os.path.join(config.OUT_ROOT, config.RUN_TAG)

    os.makedirs(config.OUT_ROOT, exist_ok=True)
    if extra_dir:
        os.makedirs(extra_dir, exist_ok=True)
    os.makedirs(run_dir, exist_ok=True)

    return run_dir


def save_config(config, save_dir):
    """保存配置到文件"""
    cfg_dict = {
        "seed": config.SEED,
        "use_cuda": config.USE_CUDA,
        "run_tag": config.RUN_TAG,
        "extra_tag": config.EXTRA_TAG,
        "window": config.WINDOW,
        "dt": config.DT,
        "epochs": config.EPOCHS,
        "lr": config.LR,
        "lambda_phys": config.LAMBDA_PHYS,
        "split_ratio": config.SPLIT_RATIO,
        "feature_cols": config.FEATURE_COLS,
        "target_col": config.TARGET_COL,
        "model": {
            "hidden_size": config.HIDDEN_SIZE,
            "num_layers": config.NUM_LAYERS
        }
    }

    with open(os.path.join(save_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, ensure_ascii=False, indent=2)


def save_learned_params(model, save_dir):
    """保存学到的物理参数"""
    learned_params = model.get_physics_params()
    with open(os.path.join(save_dir, "learned_physics_params.json"), "w", encoding="utf-8") as f:
        json.dump(learned_params, f, indent=2)

    print("\n🎯 学到的物理参数:")
    for k, v in learned_params.items():
        print(f"  {k}: {v:.6g}")

    return learned_params


def save_rc_snapshot(rc_file, save_dir):
    """保存Rc表快照"""
    rc_snapshot = pd.read_excel(rc_file)
    rc_snapshot.to_excel(os.path.join(save_dir, "Rc-T_snapshot.xlsx"), index=False)


def print_comparison(metrics_open, metrics_cl, metrics_ad):
    print("=" * 60)