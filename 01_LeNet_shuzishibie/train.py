# -*- coding: utf-8 -*-
"""
LeNet-5 在 MNIST 上的训练脚本。

做的事情，按顺序：
  1. 解析命令行参数（epoch、batch、学习率、激活函数、池化方式等）；
  2. 准备数据：MNIST 28x28 -> 四周补 0 到 32x32 -> 归一化；
  3. 建模型、搬上 GPU、定义损失和优化器、定义学习率调度；
  4. 逐 epoch 训练 + 在测试集上评估，记录准确率；
  5. 保存最好的模型、训练历史（JSON）、训练曲线（PNG）。

运行示例：
    conda run -n cv python train.py                      # 默认 10 个 epoch
    conda run -n cv python train.py --quick              # 冒烟测试，几十秒跑完
    conda run -n cv python train.py --epochs 15 --lr 0.01
"""

import argparse                     # 解析命令行参数
import json                         # 把训练历史存成 json 文件
import time                         # 计时，看每个 epoch 花了多久
from pathlib import Path            # 跨平台处理路径

import matplotlib                   # 画图库
matplotlib.use("Agg")               # 用不弹窗的后端，直接存图片文件
import matplotlib.pyplot as plt     # 画图接口
import numpy as np                  # 数值计算（这里主要用来设随机种子）
import torch                        # 深度学习框架
import torch.nn as nn               # 损失函数等
from torch.utils.data import DataLoader, Subset   # 数据加载器、子集（--quick 用）
from torchvision import datasets, transforms      # MNIST 数据集、图像变换

from model import LeNet5            # 复用 model.py 里的网络定义

# MNIST 官方统计出来的全体像素均值和标准差，标准化时照抄即可
MEAN = 0.1307                       # 均值
STD = 0.3081                        # 标准差


def parse_args() -> argparse.Namespace:
    """定义并解析所有命令行参数。所有默认值都对应「跟原文最接近」的配置。"""
    p = argparse.ArgumentParser(description="LeNet-5 / MNIST 训练脚本")

    # ---------- 数据相关 ----------
    p.add_argument("--data-dir", type=str, default="data",
                   help="MNIST 下载/缓存目录")
    p.add_argument("--batch-size", type=int, default=128,
                   help="每个 batch 的图片数（8G 显存可以放心用 256）")
    p.add_argument("--num-workers", type=int, default=0,
                   help="数据加载子进程数；Windows 上建议保持 0，避免多进程报错")

    # ---------- 训练相关 ----------
    p.add_argument("--epochs", type=int, default=10,
                   help="训练轮数；10 轮足够到 99% 左右")
    p.add_argument("--lr", type=float, default=0.01,
                   help="初始学习率；SGD 下 0.01 是经典 LeNet 配方")
    p.add_argument("--momentum", type=float, default=0.9,
                   help="SGD 动量，帮助冲过局部平台")
    p.add_argument("--weight-decay", type=float, default=0.0,
                   help="权重衰减（L2 正则）；想加正则可以设 5e-4")
    p.add_argument("--seed", type=int, default=0,
                   help="随机种子，保证结果可复现")

    # ---------- 模型结构相关 ----------
    p.add_argument("--act", type=str, default="tanh", choices=["tanh", "relu"],
                   help="激活函数：tanh=原文缩放版，relu=现代版")
    p.add_argument("--pool", type=str, default="learnable", choices=["learnable", "avg"],
                   help="池化方式：learnable=原文可学习系数，avg=纯平均池化")

    # ---------- 输出 / 调试 ----------
    p.add_argument("--out-dir", type=str, default="results",
                   help="模型、日志、曲线的保存目录")
    p.add_argument("--quick", action="store_true",
                   help="冒烟测试：只用 5000 张训练图跑 1 个 epoch，验证代码能通")   # 只验证流程，不追求精度

    return p.parse_args()           # 返回解析好的参数对象


def build_loaders(args: argparse.Namespace):
    """构建训练集和测试集的 DataLoader。"""

    # 图像预处理流水线，按顺序执行：
    #   ToTensor   : 把 PIL 图片变成 0~1 的 float 张量，形状 (1,28,28)
    #   Pad(2)     : 四周各补 2 像素 0（黑边），28x28 -> 32x32，这是原文的输入尺寸
    #   Normalize  : 用 MNIST 的均值和标准差做标准化，让输入分布更接近 0 均值
    transform = transforms.Compose([
        transforms.ToTensor(),                                   # 图片 -> 张量
        transforms.Pad(2, fill=0),                               # 补边到 32x32
        transforms.Normalize((MEAN,), (STD,)),                   # 标准化
    ])

    # 训练集：6 万张，第一次运行会自动下载到 args.data_dir
    train_set = datasets.MNIST(root=args.data_dir, train=True,
                               download=True, transform=transform)
    # 测试集：1 万张，只用来评估，不参与训练
    test_set = datasets.MNIST(root=args.data_dir, train=False,
                              download=True, transform=transform)

    # --quick 时只取一小部分样本，几十秒就能验证整条流水线
    if args.quick:
        train_set = Subset(train_set, range(5000))               # 训练只用 5000 张
        test_set = Subset(test_set, range(1000))                 # 测试只用 1000 张

    # 训练集要打乱顺序，否则模型会学到「样本排列顺序」这种无关信息
    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers)
    # 测试集不需要打乱，结果才稳定可复现
    test_loader = DataLoader(test_set, batch_size=512,
                             shuffle=False, num_workers=args.num_workers)

    return train_loader, test_loader, len(train_set), len(test_set)


@torch.no_grad()                    # 评估阶段不需要梯度，省显存、速度快
def evaluate(model, loader, loss_fn, device):
    """在测试集上跑一遍，返回平均损失、准确率和预测结果列表。"""
    model.eval()                    # 切到评估模式：关掉 Dropout、固定 BatchNorm 统计量
    total_loss = 0.0                # 累计损失（用 sum，最后再除样本数）
    correct = 0                     # 预测正确的样本数
    total = 0                       # 样本总数
    all_preds, all_labels = [], []  # 收集预测值和真实标签，后面算混淆矩阵用

    for x, y in loader:                                   # 逐 batch 取数据
        x = x.to(device)                                  # 图片搬到 GPU
        y = y.to(device)                                  # 标签搬到 GPU
        logits = model(x)                                 # 前向，得到 10 个类别的分数
        total_loss += loss_fn(logits, y).item() * y.size(0)   # 损失乘以样本数，便于最后求平均
        preds = logits.argmax(dim=1)                      # 分数最大的那一类就是预测结果
        correct += (preds == y).sum().item()              # 统计这一批猜对多少个
        total += y.size(0)                                # 累计样本数
        all_preds.extend(preds.tolist())                  # 记录预测值（转成 Python 列表）
        all_labels.extend(y.tolist())                     # 记录真实标签

    return total_loss / total, correct / total, all_preds, all_labels


def main() -> None:
    """主流程：准备 -> 训练 -> 评估 -> 保存。"""
    args = parse_args()                                   # 读命令行参数
    if args.quick:                                        # 冒烟测试模式
        args.epochs = 1                                   # 强制只跑 1 轮，几十秒结束

    # ---------- 0. 固定随机种子，保证每次跑结果一致 ----------
    torch.manual_seed(args.seed)                          # CPU 上的随机种子
    np.random.seed(args.seed)                             # numpy 的随机种子
    torch.cuda.manual_seed_all(args.seed)                 # 所有 GPU 的随机种子

    # ---------- 1. 选设备 ----------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # 有 GPU 就用 GPU
    print(f"设备        : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # ---------- 2. 数据 ----------
    train_loader, test_loader, n_train, n_test = build_loaders(args)
    print(f"训练集/测试集: {n_train} / {n_test}")

    # ---------- 3. 模型 ----------
    model = LeNet5(act=args.act, pool=args.pool).to(device)   # 建模型并搬到 GPU
    print(f"参数量      : {model.count_parameters():,}")      # 和原文的 60,000 对比

    # ---------- 4. 损失函数与优化器 ----------
    loss_fn = nn.CrossEntropyLoss()                           # 多分类标准损失（内部含 log_softmax）
    optimizer = torch.optim.SGD(                              # 原文用的就是随机梯度下降
        model.parameters(),                                   # 要优化的参数
        lr=args.lr,                                           # 初始学习率
        momentum=args.momentum,                               # 动量
        weight_decay=args.weight_decay,                       # L2 正则（默认 0）
    )
    # 学习率调度：在第 5、8 个 epoch 结束时把学习率乘以 0.1，让后期收敛更稳
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[5, 8], gamma=0.1
    )

    # ---------- 5. 输出目录 ----------
    out_dir = Path(args.out_dir)                              # 结果保存目录
    out_dir.mkdir(parents=True, exist_ok=True)                # 不存在就创建（含父目录）

    # ---------- 6. 训练循环 ----------
    history = {"epoch": [], "train_loss": [], "train_acc": [],   # 记录每轮的历史指标
               "test_loss": [], "test_acc": [], "lr": [], "seconds": []}
    best_acc = 0.0                                            # 记录历史最好测试准确率
    t_start = time.time()                                     # 整个训练的开始时间

    for epoch in range(1, args.epochs + 1):                   # 逐轮训练
        model.train()                                         # 切训练模式：启用 Dropout
        run_loss = 0.0                                        # 本轮累计损失
        run_correct = 0                                       # 本轮累计正确数
        seen = 0                                              # 本轮累计样本数
        t_epoch = time.time()                                 # 本轮的起始时间

        for step, (x, y) in enumerate(train_loader, start=1):  # 逐 batch 迭代
            x = x.to(device, non_blocking=True)               # 图片搬到 GPU（异步拷贝）
            y = y.to(device, non_blocking=True)               # 标签搬到 GPU

            optimizer.zero_grad()                             # 清空上一步残留的梯度
            logits = model(x)                                 # 前向：算 10 个类别的分数
            loss = loss_fn(logits, y)                         # 算这一批的损失
            loss.backward()                                   # 反向：求每个参数的梯度
            optimizer.step()                                  # 按梯度更新参数

            run_loss += loss.item() * y.size(0)               # 累计损失（乘样本数）
            run_correct += (logits.argmax(1) == y).sum().item()   # 累计这一批猜对的数量
            seen += y.size(0)                                 # 累计样本数

            if step % 100 == 0:                               # 每 100 步打印一次进度
                print(f"  epoch {epoch} | step {step}/{len(train_loader)} "
                      f"| loss {run_loss / seen:.4f} "
                      f"| acc {run_correct / seen:.4f}", flush=True)

        scheduler.step()                                      # 一轮结束，按调度器调整学习率
        train_loss = run_loss / seen                          # 本轮平均训练损失
        train_acc = run_correct / seen                        # 本轮训练准确率

        test_loss, test_acc, _, _ = evaluate(model, test_loader, loss_fn, device)   # 在测试集上评估
        secs = time.time() - t_epoch                          # 本轮耗时

        # 把本轮指标记进历史
        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 6))
        history["train_acc"].append(round(train_acc, 6))
        history["test_loss"].append(round(test_loss, 6))
        history["test_acc"].append(round(test_acc, 6))
        history["lr"].append(optimizer.param_groups[0]["lr"])
        history["seconds"].append(round(secs, 2))

        print(f"epoch {epoch:2d}/{args.epochs} | "
              f"train_loss {train_loss:.4f} | train_acc {train_acc * 100:.2f}% | "
              f"test_loss {test_loss:.4f} | test_acc {test_acc * 100:.2f}% | "
              f"lr {optimizer.param_groups[0]['lr']:.4f} | {secs:.1f}s", flush=True)

        if test_acc > best_acc:                               # 只有刷新最好成绩才保存
            best_acc = test_acc                               # 更新最好成绩
            torch.save({                                      # 保存检查点（只存参数，不存整个模型对象）
                "state_dict": model.state_dict(),             # 网络参数
                "test_acc": test_acc,                         # 对应的测试准确率
                "epoch": epoch,                               # 第几轮达到的
                "args": vars(args),                           # 当时的命令行参数，便于复现
            }, out_dir / "best.pt")
            print(f"  -> 保存新最优模型（test_acc {test_acc * 100:.2f}%）", flush=True)

    total_time = time.time() - t_start                        # 总耗时
    print("-" * 70)
    print(f"训练完成，总耗时 {total_time:.1f}s")
    print(f"最佳测试准确率 {best_acc * 100:.2f}%（错误率 {(1 - best_acc) * 100:.2f}%）")
    print("原文报告的错误率 0.95%（数据划分与现在不同，仅供参考）")

    # ---------- 7. 保存历史与曲线 ----------
    (out_dir / "history.json").write_text(                    # 历史指标存成 json
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)  # 左右两张子图
    axes[0].plot(history["epoch"], history["train_loss"], "o-", label="train loss")   # 训练损失曲线
    axes[0].plot(history["epoch"], history["test_loss"], "s--", label="test loss")    # 测试损失曲线
    axes[0].set_xlabel("epoch")                               # 横轴：轮数
    axes[0].set_ylabel("loss")                                # 纵轴：损失
    axes[0].legend()                                          # 显示图例
    axes[0].set_title("Loss")                                 # 子图标题

    axes[1].plot(history["epoch"], [a * 100 for a in history["train_acc"]], "o-", label="train acc")  # 训练准确率
    axes[1].plot(history["epoch"], [a * 100 for a in history["test_acc"]], "s--", label="test acc")   # 测试准确率
    axes[1].set_xlabel("epoch")                               # 横轴：轮数
    axes[1].set_ylabel("accuracy (%)")                        # 纵轴：准确率百分比
    axes[1].legend()                                          # 显示图例
    axes[1].set_title("Accuracy")                             # 子图标题

    fig.tight_layout()                                        # 自动调整布局，避免文字被裁掉
    fig.savefig(out_dir / "training_curve.png")               # 存成图片文件
    plt.close(fig)                                            # 释放画布，避免内存泄漏

    print(f"结果已保存到 {out_dir.resolve()}")


if __name__ == "__main__":
    main()                                                    # 作为脚本直接运行时，从 main 开始