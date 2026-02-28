import numpy as np
import pandas as pd
import torch
from scipy.interpolate import interp1d


class DataLoader:
    def __init__(self, config):
        self.config = config
        self.feature_cols = config.FEATURE_COLS
        self.target_col = config.TARGET_COL
        self.window = config.WINDOW
        self.dt = config.DT
        self.split_ratio = config.SPLIT_RATIO

        # 加载Rc插值函数
        self.rc_interp_func = self._load_rc_interp(config.RC_FILE)

    def _load_rc_interp(self, rc_file):
        df = pd.read_excel(rc_file)
        temps = df['temperature'].values.astype(np.float32)
        rcs_uohm = df['resistance'].values.astype(np.float32)  # 单位：微欧
        rcs_ohm = rcs_uohm * 1e-6  # 转为欧姆
        rc_interp = interp1d(temps, rcs_ohm, kind='linear', fill_value='extrapolate')
        return rc_interp

    def load_and_preprocess(self):
        # 读取数据
        df = pd.read_excel(self.config.DATA_PATH)
        df = df[self.feature_cols + [self.target_col]].dropna()

        features = df[self.feature_cols].astype('float32').values  # [N, 5]
        target = df[self.target_col].astype('float32').values  # [N,]

        # 归一化
        eps = 1e-8
        self.feature_min = features.min(axis=0)
        self.feature_max = features.max(axis=0)
        self.target_min = target.min()
        self.target_max = target.max()

        features_norm = (features - self.feature_min) / (self.feature_max - self.feature_min + eps)
        target_norm = (target - self.target_min) / (self.target_max - self.target_min + eps)

        # 时间戳（归一化）
        N = len(features)
        time_col = (np.arange(N).reshape(-1, 1) * self.dt) / (N * self.dt + eps)

        # 拼接数据
        data_all = np.hstack((features_norm, target_norm.reshape(-1, 1), time_col))
        return data_all, N

    def create_dataset(self, data_all, target_index=5):
        X, y = [], []
        for i in range(len(data_all) - self.window):
            X.append(data_all[i:i + self.window])
            y.append(data_all[i + self.window, target_index])
        return np.array(X), np.array(y)

    def split_dataset(self, X, y):
        r_train, r_val, r_test = self.split_ratio
        r_sum = r_train + r_val + r_test
        train_end = int(len(X) * r_train / r_sum)
        val_end = int(len(X) * (r_train + r_val) / r_sum)

        splits = {
            'train': (X[:train_end], y[:train_end]),
            'val': (X[train_end:val_end], y[train_end:val_end]),
            'test': (X[val_end:], y[val_end:]),
            'all': (X, y),
            'split_points': (train_end, val_end)
        }
        return splits

    def to_tensor(self, X, y, device):
        # 转置为 [seq, B, feat]
        X_t = torch.tensor(np.transpose(X, (1, 0, 2)), dtype=torch.float32, device=device)
        y_t = torch.tensor(y.reshape(-1, 1), dtype=torch.float32, device=device)
        return X_t, y_t