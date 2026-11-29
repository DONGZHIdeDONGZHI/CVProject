# -*- coding: utf-8 -*-
"""
LeNet-5 的评估脚本：加载训练好的模型，在测试集上算指标、画图。

产出（都放在 results/ 下）：
  eval_metrics.json     总体准确率、错误率、每类指标
  per_class.csv         每个数字的 precision / recall / F1
  confusion_matrix.png  10x10 混淆矩阵（带数字）
  misclassified.png     被认错的样本网格（真实值 -> 预测值）

运行：
    conda run -n cv python eval.py
    conda run -n cv python eval.py --ckpt results/best.pt
"""

import argparse                     # 解析命令行参数
import csv                          # 写 CSV 表格
import json                         # 写 JSON 指标文件
from pathlib import Path            # 路径处理

import matplotlib                   # 画图库
matplotlib.use("Agg")               # 不弹窗，直接存图
import matplotlib.pyplot as plt     # 画图接口
import numpy as np                  # 矩阵运算、混淆矩阵统计
import torch                        # 框架
from torch.utils.data import DataLoader   # 批量加载数据
from torchvision import datasets, transforms   # 数据集与图像变换

from model import LeNet5            # 网络结构，必须和训练时一致

MEAN = 0.1307                       # 和训练时完全一致的均值
STD = 0.3081                        # 和训练时完全一致的标准差
CLASS_NAMES = [str(i) for i in range(10)]   # 类别名：0~9


def parse_args() -> argparse.Namespace:
    """命令行参数。"""
    p = argparse.ArgumentParser(description="LeNet-5 / MNIST 评估脚本")
    p.add_argument("--ckpt", type=str, default="results/best.pt",
                   help="训练保存的检查点路径")
    p.add_argument("--data-dir", type=str, default="data",
                   help="MNIST 数据目录（和训练时用同一个）")
    p.add_argument("--out-dir", type=str, default="results",
                   help="图表和指标的输出目录")
    p.add_argument("--batch-size", type=int, default=512,
                   help="评估时的 batch 大小，不影响结果，只影响速度")
    p.add_argument("--num-workers", type=int, default=0,
                   help="数据加载进程数，Windows 上建议 0")
    return p.parse_args()           # 返回参数


def build_test_loader(data_dir: str, batch_size: int, num_workers: int):
    """构建测试集加载器，预处理必须和训练时一模一样，否则准确率会莫名下降。"""
    transform = transforms.Compose([
        transforms.ToTensor(),                       # 图片 -> 0~1 的张量 (1,28,28)
        transforms.Pad(2, fill=0),                   # 补黑边到 32x32，和训练保持一致
        transforms.Normalize((MEAN,), (STD,)),       # 用同样的均值方差标准化
    ])
    test_set = datasets.MNIST(root=data_dir, train=False,   # 只用测试集
                              download=True, transform=transform)
    return DataLoader(test_set, batch_size=batch_size,      # 包成 DataLoader
                      shuffle=False, num_workers=num_workers), test_set


def load_model(ckpt_path: Path, device: torch.device):
    """从检查点还原模型，返回 (model, 检查点信息)。"""
    if not ckpt_path.exists():                       # 找不到模型就直接退出，并给出提示
        raise SystemExit(f"找不到检查点 {ckpt_path}，先运行 train.py")

    # weights_only=False：检查点里除了张量还有 args 字典等 Python 对象
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved_args = ckpt.get("args", {})                # 取出训练时的参数，保证结构一致

    model = LeNet5(                                  # 用训练时的配置重建网络
        act=saved_args.get("act", "tanh"),           # 激活函数一致
        pool=saved_args.get("pool", "learnable"),    # 池化方式一致
    ).to(device)                                     # 搬到同一个设备上
    model.load_state_dict(ckpt["state_dict"])        # 载入训练好的权重
    model.eval()                                     # 切评估模式：关掉 Dropout
    return model, ckpt                               # 返回模型和检查点信息


@torch.no_grad()                                     # 评估不需要梯度
def run_inference(model, loader, device):
    """把测试集跑一遍，收集所有预测和概率。"""
    all_preds, all_probs, all_labels = [], [], []    # 三个容器装结果
    for x, y in loader:                              # 逐批取数据
        x = x.to(device)                             # 图片搬到 GPU
        logits = model(x)                            # 前向，得到 10 个分数
        probs = torch.softmax(logits, dim=1)         # 转成概率，便于看置信度
        all_probs.append(probs.cpu())                # 概率收回 CPU（显存更省）
        all_preds.append(probs.argmax(dim=1).cpu())  # 概率最大的类别即预测
        all_labels.append(y)                         # 真实标签
    return (torch.cat(all_preds).numpy(),            # 拼成一个数组
            torch.cat(all_probs).numpy(),
            torch.cat(all_labels).numpy())


def compute_confusion(labels: np.ndarray, preds: np.ndarray) -> np.ndarray:
    """手写混淆矩阵：第 i 行第 j 列 = 真实是 i、却被预测成 j 的样本数。"""
    cm = np.zeros((10, 10), dtype=np.int64)          # 10x10 全零矩阵
    for t, p in zip(labels, preds):                  # 逐样本累加
        cm[t, p] += 1                                # 对应格子 +1
    return cm                                        # 返回矩阵


def per_class_metrics(cm: np.ndarray):
    """由混淆矩阵算每个类别的 precision / recall / F1。"""
    rows = []                                        # 存放每类的指标
    for i in range(10):                              # 遍历 10 个类别
        tp = cm[i, i]                                # 正确预测为该类的数量
        fn = cm[i].sum() - tp                        # 该类的样本被错分成别类的数量
        fp = cm[:, i].sum() - tp                     # 别的类被错分成该类的数量
        precision = tp / (tp + fp) if tp + fp else 0.0   # 精确率：预测对的 / 预测成该类的总数
        recall = tp / (tp + fn) if tp + fn else 0.0      # 召回率：预测对的 / 该类真实总数
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0   # 调和平均
        rows.append({                                # 每类一条记录
            "class": CLASS_NAMES[i],                 # 类别名
            "support": int(cm[i].sum()),             # 该类在测试集中有多少张
            "precision": round(precision, 4),        # 精确率
            "recall": round(recall, 4),              # 召回率
            "f1": round(f1, 4),                      # F1
        })
    return rows                                      # 返回列表


def top_confusions(cm: np.ndarray, k: int = 10):
    """找出最常被搞混的类别对，比如「4 被认成 9」。"""
    pairs = []                                       # 存 (真实, 预测, 次数)
    for i in range(10):                              # 遍历真实类别
        for j in range(10):                          # 遍历预测类别
            if i != j and cm[i, j] > 0:              # 只看错分且发生过的格子
                pairs.append((i, j, int(cm[i, j])))  # 记录一条
    pairs.sort(key=lambda t: t[2], reverse=True)     # 按次数从多到少排序
    return pairs[:k]                                 # 取前 k 个


def plot_confusion(cm: np.ndarray, path: Path, acc: float) -> None:
    """画混淆矩阵热力图，格子里的数字是样本数。"""
    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=150)   # 建画布
    im = ax.imshow(cm, cmap="Blues")                      # 用蓝色深浅表示数量
    ax.set_xticks(range(10))                              # x 轴刻度 0~9
    ax.set_yticks(range(10))                              # y 轴刻度 0~9
    ax.set_xticklabels(CLASS_NAMES)                       # x 轴标签：预测类别
    ax.set_yticklabels(CLASS_NAMES)                       # y 轴标签：真实类别
    ax.set_xlabel("Predicted")                            # x 轴标题
    ax.set_ylabel("True")                                 # y 轴标题
    ax.set_title(f"Confusion matrix (acc {acc * 100:.2f}%)")   # 标题里带上准确率

    threshold = cm.max() * 0.45                           # 深色格子里用白字，浅色用黑字
    for i in range(10):                                   # 遍历每一行
        for j in range(10):                               # 遍历每一列
            if cm[i, j] > 0:                              # 0 的格子不用标数字，太乱
                ax.text(j, i, str(cm[i, j]),              # 在格子中心写数量
                        ha="center", va="center",         # 水平垂直居中
                        fontsize=7,                       # 字号小一点避免重叠
                        color="white" if cm[i, j] > threshold else "black")   # 按深浅选字色

    fig.colorbar(im, ax=ax)                               # 右侧加颜色条
    fig.tight_layout()                                    # 自动排版
    fig.savefig(path)                                     # 保存图片
    plt.close(fig)                                        # 关闭画布释放内存


def plot_misclassified(test_set, labels, preds, probs, path: Path, max_show: int = 24) -> None:
    """把预测错误的样本画成网格，标题写「真实 -> 预测 (置信度)」。"""
    wrong_idx = np.where(labels != preds)[0]              # 找到所有预测错误的样本下标
    if len(wrong_idx) == 0:                               # 全对的话就不用画了
        print("没有错例，跳过错例图")
        return

    pick = wrong_idx[:max_show]                           # 最多取前 24 个
    cols = 6                                              # 每行 6 张
    rows = (len(pick) + cols - 1) // cols                 # 计算需要几行
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.9), dpi=150)
    axes = np.atleast_1d(axes).ravel()                    # 统一拉平成一维，方便循环

    for ax in axes:                                       # 先把所有格子隐藏
        ax.axis("off")

    for ax, idx in zip(axes, pick):                       # 逐个画错例
        img, _ = test_set[idx]                            # 取出第 idx 张图（含预处理）
        # 反标准化：x * std + mean，把张量还原成人眼能看的 0~1 灰度图
        img = (img.squeeze(0) * STD + MEAN).clamp(0, 1).numpy()
        ax.imshow(img, cmap="gray")                       # 显示图片
        ax.set_title(f"{labels[idx]}->{preds[idx]} {probs[idx][preds[idx]] * 100:.0f}%",
                     color="crimson", fontsize=8)         # 标题：真实->预测 置信度
        ax.axis("off")                                    # 关掉坐标轴

    fig.suptitle("Misclassified samples (true -> pred)", fontsize=11)   # 总标题
    fig.tight_layout()                                    # 自动排版
    fig.savefig(path)                                     # 保存
    plt.close(fig)                                        # 关闭


def main() -> None:
    """评估主流程。"""
    args = parse_args()                                   # 读参数
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # 选设备
    out_dir = Path(args.out_dir)                          # 输出目录
    out_dir.mkdir(parents=True, exist_ok=True)            # 不存在就创建

    model, ckpt = load_model(Path(args.ckpt), device)     # 载入模型
    print(f"检查点      : {args.ckpt}")                    # 打印来源
    print(f"训练时准确率: {ckpt.get('test_acc', 0) * 100:.2f}%")   # 打印训练时记录的准确率

    loader, test_set = build_test_loader(args.data_dir, args.batch_size, args.num_workers)
    print(f"测试样本数  : {len(test_set)}")                # 1 万张

    preds, probs, labels = run_inference(model, loader, device)   # 跑一遍推理
    acc = (preds == labels).mean()                        # 准确率 = 猜对数 / 总数
    err = 1 - acc                                         # 错误率

    print("-" * 60)
    print(f"测试准确率  : {acc * 100:.2f}%")               # 主指标
    print(f"测试错误率  : {err * 100:.2f}%")               # 和原文 0.95% 对比
    print(f"原文错误率  : 0.95%（数据划分不同，仅供参考）")    # 打个预防针

    cm = compute_confusion(labels, preds)                 # 算混淆矩阵
    rows = per_class_metrics(cm)                          # 算每类指标

    print("-" * 60)
    print(f"{'类别':<6}{'样本数':>8}{'精确率':>10}{'召回率':>10}{'F1':>10}")   # 表头
    for r in rows:                                        # 逐类打印
        print(f"{r['class']:<6}{r['support']:>8}{r['precision']:>10.4f}"
              f"{r['recall']:>10.4f}{r['f1']:>10.4f}")

    print("-" * 60)
    print("最常被搞混的类别对（真实 -> 预测 : 次数）：")     # 错分热点
    for t, p, n in top_confusions(cm):                    # 打印前 10 个
        print(f"  {t} -> {p} : {n}")

    # ---------- 保存产物 ----------
    metrics = {                                           # 汇总指标
        "checkpoint": str(Path(args.ckpt).resolve()),     # 用了哪个模型
        "num_test": int(len(test_set)),                   # 测试样本数
        "accuracy": round(float(acc), 6),                 # 准确率
        "error_rate": round(float(err), 6),               # 错误率
        "train_test_acc": round(float(ckpt.get("test_acc", 0)), 6),   # 训练时记录的准确率
        "per_class": rows,                                # 每类指标
        "top_confusions": [{"true": t, "pred": p, "count": n} for t, p, n in top_confusions(cm)],
    }
    (out_dir / "eval_metrics.json").write_text(           # 写 JSON
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    with open(out_dir / "per_class.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "support", "precision", "recall", "f1"])
        writer.writeheader()                              # 写表头
        writer.writerows(rows)                            # 写每类数据

    plot_confusion(cm, out_dir / "confusion_matrix.png", acc)          # 混淆矩阵图
    plot_misclassified(test_set, labels, preds, probs,
                       out_dir / "misclassified.png")                  # 错例网格图

    print("-" * 60)
    print(f"已生成：{out_dir / 'confusion_matrix.png'}")
    print(f"        {out_dir / 'misclassified.png'}")
    print(f"        {out_dir / 'eval_metrics.json'}")
    print(f"        {out_dir / 'per_class.csv'}")


if __name__ == "__main__":
    main()                                                # 入口