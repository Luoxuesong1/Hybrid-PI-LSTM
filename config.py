# config.py
class Config:
    def __init__(self):
        # =========================================
        #            全局参数配置
        # =========================================
        self.SEED = 278  # 随机种子
        self.USE_CUDA = True  # 是否启用 GPU

        # 数据配置
        self.DATA_PATH = "时序数据.xlsx"  # Excel 路径
        self.RC_FILE = "Rc-T.xlsx"  # Rc-T 表路径
        self.FEATURE_COLS = ['current', 'env_temperature', 'env_humidity', 'env_wind', 'solar_radiation']
        self.TARGET_COL = 'temperature'
        self.WINDOW = 6  # 时间窗长度
        self.DT = 120.0  # 采样间隔（秒）

        # 数据集切分（按时间顺序，5:1:1）
        self.SPLIT_RATIO = (5, 1, 1)  # (train, val, test)

        # 模型配置
        self.HIDDEN_SIZE = 32
        self.NUM_LAYERS = 1

        # 训练配置
        # ===== 闭环训练（Scheduled Sampling）=====
        self.CLOSED_LOOP_TRAIN = True  # 开关
        self.BETA_CLOSED = 0.5  # 闭环loss权重：0=纯开环训练，1=纯闭环训练
        self.TEMP_COL_IDX = 5  # 输入特征里“历史温度”所在列：features(0-4) + T_hist(5) + time(6)

        self.EPOCHS = 100
        self.LR = 1e-3
        self.LAMBDA_PHYS = 1e-3  # 物理损失权重
        self.SHOW_PLOTS = True  # 是否屏幕显示图

        # 输出目录配置
        self.OUT_ROOT = "output"  # 总输出目录
        self.RUN_TAG = f"seed_{self.SEED}"  # 本次运行目录名
        self.EXTRA_TAG = "abs_seed_5_H6"  # 额外标签目录（可设 "" / None 关闭）

        # 预测区间长度敏感性分析
        self.HORIZON_LIST = [180, 360, 540, 720]  # 可自由增删

    def update(self, **kwargs):
        """更新配置参数"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise AttributeError(f"Config has no attribute '{key}'")

    def to_dict(self):
        """转换为字典"""
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}