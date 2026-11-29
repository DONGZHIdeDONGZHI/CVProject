# -*- coding: utf-8 -*-
"""
手写数字验证台：在窗口里用鼠标写一个数字，加载训练好的模型实时识别。

用途：验证 results/best.pt 这个模型在「真人手写」上的表现，
而不只是在 MNIST 测试集上的 99%。

运行：
    conda run -n cv python app.py
    conda run -n cv python app.py --ckpt results/best.pt
"""

import argparse                     # 解析命令行参数
from pathlib import Path            # 路径处理

import numpy as np                  # 数组运算
import torch                        # 框架
import tkinter as tk                # Python 自带的 GUI 库
from PIL import Image, ImageDraw, ImageTk   # 画图、显示图片

from model import LeNet5            # 网络结构

# 训练时的标准化参数，必须一模一样
MEAN = 0.1307
STD = 0.3081

BASE_DIR = Path(__file__).resolve().parent   # 本文件所在目录，用来拼默认路径
CANVAS = 320                                 # 画板边长（像素）
BRUSH = 16                                   # 画笔粗细（像素）
RENDER = 280                                 # 笔迹渲染的内部尺寸，比画板小一点，缩放更平滑


def enable_dpi_awareness() -> None:
    """告诉 Windows：这个程序自己处理高分屏缩放。

    不加这一句，在 125%/150%/200% 缩放的屏幕上，系统会把整个窗口再放大一遍，
    结果就是窗口超出屏幕、被系统自动最大化，画板看着"顶满全屏"。
    """
    try:
        import ctypes                                  # 只在 Windows 下可用
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # 2 = 按显示器级 DPI 感知
    except Exception:                                   # 老系统没有 shcore
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()  # 退回旧接口
        except Exception:
            pass                                        # 其他平台直接跳过


def fit_to_28(img: Image.Image) -> Image.Image:
    """把任意大小的笔迹图，整理成 MNIST 那种「20x20 居中的 28x28」。

    MNIST 的每张图都是：数字缩放到最长边 20 像素，按质心放在 28x28 正中，
    四周留 4 像素黑边。手写板如果直接缩到 28x28，写小或写偏就会掉点。
    """
    arr = np.asarray(img.convert("L"), dtype=np.uint8)   # 转灰度数组
    ys, xs = np.nonzero(arr > 30)                        # 找到所有"有笔迹"的像素
    if len(xs) == 0:                                     # 空画板
        return Image.new("L", (28, 28), 0)

    digit = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))   # 裁掉四周空白
    w, h = digit.size                                    # 裁剪后的宽高
    scale = 20.0 / max(w, h)                             # 最长边缩到 20 像素
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    digit = digit.resize((nw, nh), Image.LANCZOS)        # 等比缩放

    canvas = Image.new("L", (28, 28), 0)                 # 28x28 黑底
    canvas.paste(digit, ((28 - nw) // 2, (28 - nh) // 2))   # 先按外框居中

    a = np.asarray(canvas, dtype=np.float32)             # 转数组算质心
    total = a.sum()                                      # 总亮度
    if total > 0:
        ys, xs = np.mgrid[0:28, 0:28]                    # 坐标网格
        cy = (a * ys).sum() / total                      # 质心 y
        cx = (a * xs).sum() / total                      # 质心 x
        dy, dx = int(round(13.5 - cy)), int(round(13.5 - cx))   # 需要平移多少
        if dy or dx:
            canvas = Image.fromarray(np.roll(a, (dy, dx), axis=(0, 1)).astype(np.uint8))
    return canvas


def image_to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL 灰度图 -> (1,1,32,32) 张量，流程和训练时完全一致。"""
    img28 = fit_to_28(img)                               # 先整理成 28x28
    x = torch.from_numpy(np.asarray(img28, dtype=np.float32) / 255.0)   # 0~1
    x = x.unsqueeze(0).unsqueeze(0)                      # (1,1,28,28)
    x = torch.nn.functional.pad(x, (2, 2, 2, 2), value=0)   # 四周补 2 像素 -> 32x32
    x = (x - MEAN) / STD                                 # 和训练一致的标准化
    return x


def render_strokes(strokes) -> Image.Image:
    """把鼠标轨迹画成一张黑底白字的图。strokes 里是 0~1 的归一化坐标。"""
    img = Image.new("L", (RENDER, RENDER), 0)            # 黑底
    draw = ImageDraw.Draw(img)                           # 画笔
    w = max(2, BRUSH * RENDER // CANVAS)                 # 按比例换算笔宽
    for stroke in strokes:                               # 逐条笔画
        pts = [(int(x * RENDER), int(y * RENDER)) for x, y in stroke]   # 换算成像素坐标
        if len(pts) == 1:                                # 只点了一下，画个圆点
            x, y = pts[0]
            draw.ellipse([x - w // 2, y - w // 2, x + w // 2, y + w // 2], fill=255)
        else:                                            # 正常笔画
            draw.line(pts, fill=255, width=w, joint="curve")
    return img


class DigitApp:
    """界面：左边画板，右边显示识别结果。"""

    def __init__(self, root: tk.Tk, model: torch.nn.Module, acc: float) -> None:
        self.root = root
        self.model = model
        self.strokes: list[list[tuple[float, float]]] = []   # 所有笔画
        self.current: list[tuple[float, float]] = []         # 当前这一笔
        self.preview_img = None                              # 防止图片被回收

        root.title("LeNet-5 手写数字验证")                    # 窗口标题
        root.configure(bg="#16161a")                         # 深色背景
        root.resizable(False, False)                         # 禁止拉伸，布局固定

        # ---------- 左侧：画板 ----------
        left = tk.Frame(root, bg="#16161a")
        left.grid(row=0, column=0, padx=(16, 8), pady=14)

        tk.Label(left, text="用鼠标写一个数字（0-9）", bg="#16161a", fg="#8b8b99",
                 font=("Microsoft YaHei UI", 10)).pack(anchor="w", pady=(0, 6))

        self.canvas = tk.Canvas(left, width=CANVAS, height=CANVAS, bg="black",
                                highlightthickness=1, highlightbackground="#33333d",
                                cursor="pencil")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_press)        # 按下开始一笔
        self.canvas.bind("<B1-Motion>", self.on_drag)        # 拖动时画线
        self.canvas.bind("<ButtonRelease-1>", self.on_release)   # 松开就识别

        btns = tk.Frame(left, bg="#16161a")
        btns.pack(fill="x", pady=(10, 0))
        self._btn(btns, "清空 (Esc)", self.clear).pack(side="left")
        self._btn(btns, "重新识别 (Enter)", self.predict).pack(side="left", padx=8)

        # ---------- 右侧：结果 ----------
        right = tk.Frame(root, bg="#16161a")
        right.grid(row=0, column=1, padx=(8, 16), pady=14, sticky="n")

        box = tk.Frame(right, bg="#1f1f26", width=260, height=200)
        box.pack(fill="x")
        box.pack_propagate(False)
        tk.Label(box, text="识别结果", bg="#1f1f26", fg="#8b8b99",
                 font=("Microsoft YaHei UI", 10)).pack(pady=(10, 0))
        self.result = tk.Label(box, text="–", bg="#1f1f26", fg="#4ade80",
                               font=("Consolas", 64, "bold"))
        self.result.pack()
        self.conf = tk.Label(box, text="", bg="#1f1f26", fg="#8b8b99",
                             font=("Microsoft YaHei UI", 10))
        self.conf.pack(pady=(0, 8))

        tk.Label(right, text="概率前三", bg="#16161a", fg="#8b8b99",
                 font=("Microsoft YaHei UI", 10)).pack(anchor="w", pady=(12, 4))
        self.bars = tk.Canvas(right, width=260, height=96, bg="#16161a",
                              highlightthickness=0)
        self.bars.pack()

        tk.Label(right, text="模型看到的 28×28", bg="#16161a", fg="#8b8b99",
                 font=("Microsoft YaHei UI", 10)).pack(anchor="w", pady=(12, 4))
        # 用 Canvas 而不是 Label：Label 的 width/height 单位是"字符数"，会把窗口撑爆
        self.preview = tk.Canvas(right, width=112, height=112, bg="black",
                                 highlightthickness=1, highlightbackground="#33333d")
        self.preview.pack(anchor="w")
        self.preview_item = None                              # 画布上那张图的编号

        self.status = tk.Label(root,
                               text=f"模型：results/best.pt · 测试集准确率 {acc * 100:.2f}%",
                               bg="#16161a", fg="#8b8b99",
                               font=("Microsoft YaHei UI", 9))
        self.status.grid(row=1, column=0, columnspan=2, sticky="w", padx=16, pady=(0, 10))

        root.bind("<Escape>", lambda e: self.clear())        # Esc 清空
        root.bind("<Return>", lambda e: self.predict())      # 回车再识别一次

    def _btn(self, parent, text, cmd):
        """统一样式的按钮。"""
        return tk.Button(parent, text=text, command=cmd, bg="#1f1f26", fg="#f2f2f5",
                         font=("Microsoft YaHei UI", 10), relief="flat", bd=0,
                         padx=12, pady=6, cursor="hand2",
                         activebackground="#33333d", activeforeground="#f2f2f5")

    # ---------- 画板事件 ----------
    def on_press(self, e):
        self.current = [(e.x / CANVAS, e.y / CANVAS)]        # 记录起点

    def on_drag(self, e):
        if not self.current:                                 # 防止没按下就移动
            self.current = [(e.x / CANVAS, e.y / CANVAS)]
            return
        px, py = self.current[-1]                            # 上一个点
        x, y = e.x / CANVAS, e.y / CANVAS                    # 当前点
        self.current.append((x, y))
        self.strokes.append([(px, py), (x, y)])              # 存成一小段线段
        self.canvas.create_line(px * CANVAS, py * CANVAS, e.x, e.y,
                                fill="white", width=BRUSH,
                                capstyle="round", smooth=True)   # 屏幕上画出来

    def on_release(self, e):
        self.root.after(80, self.predict)                    # 松手 80ms 后识别，避免抖动

    def clear(self):
        self.canvas.delete("all")                            # 清空画板
        self.strokes.clear()
        self.current = []
        self.result.config(text="–")
        self.conf.config(text="")
        self.bars.delete("all")
        self.preview.delete("all")                           # 清掉预览图
        self.preview_item = None

    # ---------- 识别 ----------
    def predict(self):
        if not self.strokes:                                 # 空画板不识别
            return
        img = render_strokes(self.strokes)                   # 笔迹 -> 图片
        x = image_to_tensor(img)                             # (1,1,32,32)，在 CPU 上
        # 模型可能被搬到了 GPU，输入必须跟着搬到同一个设备，否则会报 device 不一致
        x = x.to(next(self.model.parameters()).device)

        with torch.no_grad():                                # 推理不需要梯度
            prob = torch.softmax(self.model(x), dim=1)[0]    # 10 个类别的概率
        top = torch.topk(prob, 3)                            # 取概率最高的 3 个

        self.result.config(text=str(top.indices[0].item()))  # 显示最大概率的数字
        self.conf.config(text=f"置信度 {top.values[0].item() * 100:.1f}%")

        self.bars.delete("all")                              # 重画概率条
        for i, (p, d) in enumerate(zip(top.values.tolist(), top.indices.tolist())):
            y = 18 + i * 30
            self.bars.create_text(10, y, text=str(d), fill="#f2f2f5",
                                  font=("Consolas", 12, "bold"))
            self.bars.create_rectangle(28, y - 8, 208, y + 8, fill="#2a2a33", outline="")
            self.bars.create_rectangle(28, y - 8, 28 + int(180 * p), y + 8,
                                       fill="#4ade80", outline="")
            self.bars.create_text(256, y, text=f"{p * 100:4.1f}%", fill="#8b8b99",
                                  font=("Consolas", 9), anchor="e")

        # 把模型真正看到的 28x28 显示出来，方便排查预处理问题
        vis = fit_to_28(img).resize((112, 112), Image.NEAREST)
        self.preview_img = ImageTk.PhotoImage(vis)           # 必须先存成属性，否则会被回收
        if self.preview_item is None:                        # 第一次画：创建图片项
            self.preview_item = self.preview.create_image(0, 0, anchor="nw",
                                                          image=self.preview_img)
        else:                                                # 之后只换图片，不重建
            self.preview.itemconfig(self.preview_item, image=self.preview_img)


def load_model(ckpt_path: Path, device: torch.device):
    """加载检查点，并按训练时的配置重建网络。"""
    if not ckpt_path.exists():                               # 没有模型就直接报错
        raise SystemExit(f"找不到模型 {ckpt_path}，请先运行 train.py")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved = ckpt.get("args", {})                             # 训练时的参数
    model = LeNet5(act=saved.get("act", "tanh"),             # 激活函数要一致
                   pool=saved.get("pool", "learnable")).to(device)
    model.load_state_dict(ckpt["state_dict"])                # 载入权重
    model.eval()                                             # 评估模式
    return model, ckpt.get("test_acc", 0.0)


def main():
    ap = argparse.ArgumentParser(description="手写数字验证台")
    ap.add_argument("--ckpt", type=str, default=str(BASE_DIR / "results" / "best.pt"),
                    help="模型检查点路径，默认项目里的 results/best.pt")
    args = ap.parse_args()                                   # 解析参数

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, acc = load_model(Path(args.ckpt), device)         # 加载模型
    print(f"已加载 {args.ckpt}（准确率 {acc * 100:.2f}%，设备 {device}）")

    enable_dpi_awareness()                                   # 先处理高分屏缩放，再建窗口

    root = tk.Tk()                                           # 创建主窗口
    root.tk.call("tk", "scaling", 1.5)                       # 统一字号缩放，避免 200% 屏上字巨大

    # 按屏幕尺寸算画板大小和窗口大小，保证一定能完整显示在屏幕里
    global CANVAS, BRUSH                                     # 这两个是全局常量，这里按屏幕重算
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    CANVAS = max(260, min(400, sh - 320, sw - 380))          # 画板边长，最大 400
    BRUSH = max(12, CANVAS // 20)                            # 画笔粗细跟着画板走

    win_w, win_h = CANVAS + 330, CANVAS + 150                # 窗口 = 画板 + 右侧面板
    x = max(0, (sw - win_w) // 2)                            # 水平居中
    y = max(0, (sh - win_h) // 2 - 20)                       # 垂直略偏上
    root.geometry(f"{win_w}x{win_h}+{x}+{y}")                # 固定初始位置和大小

    DigitApp(root, model, acc)                               # 挂上界面
    root.mainloop()                                          # 进入事件循环


if __name__ == "__main__":
    main()
