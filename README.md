# LeNet-5 手写数字识别复现（PyTorch）

在 RTX 5060 笔记本上复现 LeCun et al. (1998) 的 LeNet-5，训练 MNIST 手写数字分类模型，
并配一个鼠标手写实时识别的验证界面。

## 结果

| 指标 | 数值 |
|---|---|
| 测试集准确率 | **98.79%** |
| 测试集错误率 | 1.21%（10000 张错 121 张） |
| 可训练参数 | 61,750（原文 60,000） |
| 训练耗时 | 10 epoch，单轮约 24.6 秒（RTX 5060 Laptop） |

## 与原文的差异

1. **C3**：稀疏连接（60 组）→ 普通卷积 6→16，参数 1,516 → 2,416
2. **输出层**：固定 +1/−1 模板的平方欧氏距离 → 84→10 全连接 + Softmax，参数 0 → 850
3. **激活函数**：保留原文的 scaled tanh（`1.7159·tanh(2x/3)`），可切换 ReLU 做对照
4. **池化层**：保留原文的可学习系数 + 偏置，可退化为纯平均池化

> 注：原文的 0.95% 错误率基于不同的人群划分数据与形变数据增强，本实现未做增强，数字不可直接比较。

## 目录结构

```
LeNet_shuzishibie/
├── model.py          # 网络结构（含原文的自定义下采样层）
├── train.py          # 训练脚本（含参数解析、学习率调度、曲线绘制）
├── eval.py           # 评估脚本（混淆矩阵、每类指标、错例图）
├── app.py            # 手写验证台（tkinter，鼠标写数字实时识别）
├── requirements.txt  # 依赖版本锁定
├── README.md         # 原文结构 vs 实现的详细对照
├── data/             # MNIST 数据（自动下载，未入库）
└── results/          # 模型与训练产物
```

## 快速开始

```bash
# 1. 安装依赖（torch 的 cu128 版本需要额外索引）
pip install -r LeNet_shuzishibie/requirements.txt \
    --extra-index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu128

# 2. 训练（首次运行会自动下载 MNIST 到 data/）
cd LeNet_shuzishibie
python train.py

# 3. 评估，生成混淆矩阵与错例图
python eval.py

# 4. 手写验证
python app.py
```

## 环境

- Python 3.11
- PyTorch 2.9.0+cu128 / torchvision 0.24.0+cu128
- matplotlib / numpy / pillow

## 主要文件说明

| 文件 | 说明 |
|---|---|
| `model.py` | LeNet5 主体，含 `ScaledTanh` 与 `LearnableSubsample` 两个原文特有结构 |
| `train.py` | SGD + momentum 0.9，lr 0.01，第 5/8 轮衰减 10 倍 |
| `eval.py` | 输出 `eval_metrics.json`、`per_class.csv`、混淆矩阵与错例网格 |
| `app.py` | 手写画板，预处理复刻 MNIST 的「20×20 居中 + 补边 32×32」 |
