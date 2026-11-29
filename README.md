# CV 学习工作区

这个仓库是我学计算机视觉的实践记录。**每个子文件夹 = 一个独立任务**，从论文复现到自定义项目，
内容会随着学习进度持续增加。
由于代码能力较弱，会使用AI辅助，具体规则见AICollaborationRule

---

## 目录结构

```
CVProject/
├── README.md                  ← 本文件：总索引 + 约定
├── .gitignore                 ← 忽略数据集、缓存、临时文件
├── .vscode/settings.json      ← 统一解释器（conda 的 cv 环境）
│
└── LeNet_shuzishibie/          ← 项目 01：LeNet-5 手写数字识别
    ├── README.md               ← 该项目的详细说明（原文结构对照 + 改动清单）
    ├── model.py                ← 网络结构
    ├── train.py                ← 训练脚本
    ├── eval.py                 ← 评估脚本（混淆矩阵、每类指标、错例图）
    ├── app.py                  ← 手写验证台
    ├── requirements.txt        ← 依赖版本
    ├── data/                   ← MNIST（自动下载，不入库）
    └── results/                ← 模型与训练产物
```

---

## 项目索引

| 编号 | 项目 | 任务类型 | 数据集 | 结果 | 关键技术 |
|---|---|---|---|---|---|
| 01 | [LeNet_shuzishibie](LeNet_shuzishibie/README.md) | 图像分类 | MNIST（6 万训练 / 1 万测试） | 准确率 **98.79%** | CNN、论文复现、PyTorch 训练流程 |

> 新项目会按 `02_xxx`、`03_xxx` 的编号继续往下加，保持顺序一眼可读。

---

## 每个项目的约定结构

以后新增的任务都按这个模板放，找东西不用猜：

| 文件/目录 | 放什么 |
|---|---|
| `README.md` | 这个任务的目标、方法、结果、与参考实现的差异 |
| `model.py` | 只放网络结构，不掺训练逻辑 |
| `train.py` | 训练入口，参数通过命令行传入 |
| `eval.py` | 评估入口，产出指标文件与图 |
| `app.py` | 演示界面（可选） |
| `requirements.txt` | 该项目的依赖版本 |
| `data/` | 数据集，**不入库**（体积大、可自动下载） |
| `results/` | 模型权重、曲线、混淆矩阵等产物，适度入库 |

**两条硬性约定**

1. 数据集一律不进 Git，靠脚本自动下载或本地放置；
2. 每个项目自带 `README.md`，根目录这份只做索引，不写细节。

---

## 环境

所有项目共用同一个 conda 环境 `cv`：

| 项 | 版本 |
|---|---|
| Python | 3.11.16 |
| PyTorch | 2.9.0+cu128 |
| torchvision | 0.24.0+cu128 |
| numpy / pillow / matplotlib | 2.4.6 / 13.0.0 / 3.11.2 |
| GPU | RTX 5060 Laptop（8 GB，sm_120） |

安装依赖：

```bash
pip install -r LeNet_shuzishibie/requirements.txt \
    --extra-index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu128
```

运行脚本（加 `--live-stream` 才能看到实时输出）：

```bash
conda run --live-stream -n cv python train.py
```

> VSCode 里直接点 ▶️ 也行，解释器已在 `.vscode/settings.json` 里锁定为 `cv` 环境。

---

## 新增一个项目的流程

1. 建文件夹：`02_任务名/`（数字递增，名字用英文或拼音，避免空格）
2. 复制上面的约定结构：`README.md`、`model.py`、`train.py`、`eval.py`
3. 跑通最小闭环：能加载数据 → 能训 1 个 epoch → 能算指标
4. 把结果填进本文件下面的项目索引表
5. 提交：`git add . && git commit -m "新增 02_xxx" && git push`

---

## 学习路线

| 阶段 | 内容 | 状态 |
|---|---|---|
| 基础 | 图像分类全流程（数据 → 模型 → 训练 → 评估 → 部署） | ✅ 已完成 |
| 复现 | 读论文并复现经典网络（LeNet-5） | ✅ 已完成 |
| 进阶 | 数据增强、学习率调度、正则化 | ⬜ 待做 |
| 进阶 | 迁移学习（ResNet 等预训练模型） | ⬜ 待做 |
| 检测 | 目标检测（YOLO 系列） | ⬜ 待做 |
| 分割 | 语义分割（U-Net 等） | ⬜ 待做 |
| 部署 | 模型量化、ONNX、推理加速 | ⬜ 待做 |

---

## 说明

- 仓库里的所有数据集均可公开获取，训练脚本首次运行会自动下载；
- 训练结果（`results/`）保留模型权重与图表，方便对照与复现；
- 每个项目的数值结论都写在各自的 `README.md` 里，根目录只做索引。
