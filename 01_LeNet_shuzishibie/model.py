# -*- coding: utf-8 -*-
"""
LeNet-5 简化复现（PyTorch）

与原文（LeCun et al., 1998）的差异，共 4 处，写报告时要照抄：
  1. C3 用普通的全连接卷积（6->16），不再用原文的稀疏连接表；
  2. 输出层用 84->10 全连接 + Softmax，不再用固定的 +1/-1 模板算欧氏距离；
  3. 激活函数可切换：默认原文的 scaled tanh，可选 ReLU；
  4. 池化层默认保留原文的「可学习系数 + 偏置」，也可退回纯平均池化。

输入约定：MNIST 的 28x28 图先在四周各补 2 像素黑边，变成 32x32，再送入网络。
"""

import torch                     # 张量计算、自动求导
import torch.nn as nn            # 网络层（卷积、全连接、激活等）
import torch.nn.functional as F  # 无参数的函数式接口（池化等）


class ScaledTanh(nn.Module):
    """原文使用的「缩放 tanh」：1.7159 * tanh(2x/3)。

    加 1.7159 这个系数，是为了让激活值落在 [-1.7159, 1.7159]，
    使二阶导数在 1 附近取最大值，训练时收敛更稳（原文第 II 节有推导）。
    """

    def __init__(self, a: float = 1.7159, b: float = 2.0 / 3.0) -> None:
        super().__init__()        # 初始化父类，注册参数容器
        self.a = a                # 幅度系数
        self.b = b                # 斜率系数

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.a * torch.tanh(self.b * x)   # 逐元素计算缩放 tanh


class LearnableSubsample(nn.Module):
    """原文的 S2 / S4 下采样层：2x2 求平均 -> 乘可学习系数 -> 加偏置 -> 过激活。

    原文把这一步写成「可训练系数 × 求和 + 可训练偏置，再过 sigmoid」，
    所以这两个参数是跟着反向传播一起学的，不是写死的超参。
    每个通道各有一套系数和偏置：S2 是 6×2=12 个参数，S4 是 16×2=32 个。
    """

    def __init__(self, channels: int, act: nn.Module) -> None:
        super().__init__()                                    # 初始化父类
        self.weight = nn.Parameter(torch.ones(channels))      # 每个通道一个缩放系数，初始为 1
        self.bias = nn.Parameter(torch.zeros(channels))       # 每个通道一个偏置，初始为 0
        self.act = act                                        # 下采样后要过的激活函数

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.avg_pool2d(x, kernel_size=2, stride=2)          # 每个 2x2 区域取平均，尺寸减半
        shape = (1, -1, 1, 1)                                 # 把 (C,) 形状改成 (1,C,1,1)，方便广播
        x = x * self.weight.view(shape) + self.bias.view(shape)  # 逐通道缩放并加偏置
        return self.act(x)                                    # 过激活函数，输出本层特征图


class LeNet5(nn.Module):
    """LeNet-5 主体。默认配置 = 32x32 输入 + 普通卷积 C3 + scaled tanh + 可学习池化。"""

    # 用类属性把结构常量集中放在一处，后面建层时直接引用，避免写错数字
    C1_OUT = 6      # C1 输出 6 个特征图
    C3_OUT = 16     # C3 输出 16 个特征图
    C5_OUT = 120    # C5 输出 120 维
    F6_OUT = 84     # F6 输出 84 维

    def __init__(
        self,
        num_classes: int = 10,     # 分类数，MNIST 是 0~9 共 10 类
        act: str = "tanh",         # 激活函数："tanh" = 原文缩放 tanh，"relu" = 现代 ReLU
        pool: str = "learnable",   # 池化方式："learnable" = 原文可学习系数，"avg" = 纯平均池化
    ) -> None:
        super().__init__()         # 初始化父类，之后所有子模块都会被自动注册

        # 根据字符串选激活函数；两个池化层各用一个独立实例，
        # 因为它们是带参数的层，不能共用同一个对象
        def make_act() -> nn.Module:
            return ScaledTanh() if act == "tanh" else nn.ReLU()

        # ---------------- C1：卷积层，1x32x32 -> 6x28x28 ----------------
        # 6 个 5x5 卷积核，无 padding，所以每边缩掉 4 像素：32-5+1=28
        # 参数量 = 1*6*5*5 + 6 = 156
        self.C1 = nn.Conv2d(in_channels=1, out_channels=self.C1_OUT, kernel_size=5)
        self.act1 = make_act()     # C1 之后的激活

        # ---------------- S2：下采样，6x28x28 -> 6x14x14 ----------------
        # 原文用「可学习系数 + 偏置」，这里默认照做；想简化可传 pool="avg"
        if pool == "learnable":
            self.S2 = LearnableSubsample(self.C1_OUT, make_act())
        else:
            self.S2 = nn.Sequential(nn.AvgPool2d(2, 2), make_act())

        # ---------------- C3：卷积层，6x14x14 -> 16x10x10 ----------------
        # 【改动 1】原文是稀疏连接（16 个图各只连 3~6 个输入通道），这里改成全连接卷积
        # 参数量 = 6*16*5*5 + 16 = 2416（原文稀疏版是 1516，多出 900）
        self.C3 = nn.Conv2d(in_channels=self.C1_OUT, out_channels=self.C3_OUT, kernel_size=5)
        self.act3 = make_act()     # C3 之后的激活

        # ---------------- S4：下采样，16x10x10 -> 16x5x5 ----------------
        if pool == "learnable":
            self.S4 = LearnableSubsample(self.C3_OUT, make_act())
        else:
            self.S4 = nn.Sequential(nn.AvgPool2d(2, 2), make_act())

        # ---------------- C5：卷积层，16x5x5 -> 120x1x1 ----------------
        # 卷积核大小正好等于输入尺寸，所以输出是 1x1，等价于全连接
        # 参数量 = 16*120*5*5 + 120 = 48120，是整个网络参数最多的一层
        self.C5 = nn.Conv2d(in_channels=self.C3_OUT, out_channels=self.C5_OUT, kernel_size=5)
        self.act5 = make_act()     # C5 之后的激活

        # ---------------- F6：全连接，120 -> 84 ----------------
        # 84 = 7*12，原文选这个数是为了配合 ASCII 字符点阵的输出编码
        # 参数量 = 120*84 + 84 = 10164
        self.F6 = nn.Linear(self.C5_OUT, self.F6_OUT)
        self.act6 = make_act()     # F6 之后的激活

        # ---------------- 输出层：84 -> 10 ----------------
        # 【改动 2】原文在这里用固定的 +1/-1 模板算平方欧氏距离（无可训练参数），
        # 这里改成普通的线性层，训练时配合 CrossEntropyLoss 使用
        # 参数量 = 84*10 + 10 = 850
        self.out = nn.Linear(self.F6_OUT, num_classes)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        """前向传播。

        x: (N, 1, 32, 32) 的输入张量
        return_features=True 时额外返回 84 维特征，方便对比「RBF vs softmax」的差异
        """
        x = self.act1(self.C1(x))          # C1 卷积 + 激活      -> (N, 6, 28, 28)
        x = self.S2(x)                     # S2 下采样            -> (N, 6, 14, 14)
        x = self.act3(self.C3(x))          # C3 卷积 + 激活      -> (N, 16, 10, 10)
        x = self.S4(x)                     # S4 下采样            -> (N, 16, 5, 5)
        x = self.act5(self.C5(x))          # C5 卷积 + 激活      -> (N, 120, 1, 1)
        x = torch.flatten(x, 1)            # 拉平成一维向量       -> (N, 120)
        x = self.act6(self.F6(x))          # F6 全连接 + 激活     -> (N, 84)
        feats = x                          # 保存 84 维特征备用
        x = self.out(x)                    # 输出层               -> (N, 10) 的 logits

        # 注意：这里返回的是 logits，不是概率。
        # 因为 CrossEntropyLoss 内部自带 log_softmax，若在这里再 softmax 一次就重复了。
        if return_features:
            return x, feats
        return x

    @torch.no_grad()                       # 推理不需要梯度，省显存也更快
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """推理用：返回每个类别的概率（已经在最后一维做过 softmax）。

        注意：这里不负责切换 eval/train 模式，调用前请自己先 model.eval()。
        原因是在方法里调用 self.eval() 会永久改变模型状态，
        如果在训练循环中误调用，Dropout 会被一直关掉，影响后续训练。
        """
        return torch.softmax(self.forward(x), dim=1)   # logits 转概率

    def count_parameters(self) -> int:
        """统计可训练参数总量，用来和原文的 60,000 做对比。"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    """自检脚本：不训练，只检查形状和参数量是否符合预期。"""

    model = LeNet5()                                        # 用默认配置建一个模型
    print(model)                                            # 打印完整网络结构
    print("-" * 60)

    x = torch.randn(1, 1, 32, 32)                           # 造一个假输入：1 张 32x32 灰度图
    logits, feats = model(x, return_features=True)          # 跑一次前向，同时拿 84 维特征
    print(f"输入形状      : {tuple(x.shape)}")               # 期望 (1, 1, 32, 32)
    print(f"84 维特征形状 : {tuple(feats.shape)}")           # 期望 (1, 84)
    print(f"输出 logits   : {tuple(logits.shape)}")          # 期望 (1, 10)

    prob = model.predict_proba(x)                           # 走一遍推理接口
    print(f"概率和        : {prob.sum().item():.4f}")        # 期望约等于 1.0
    print(f"预测类别      : {prob.argmax(1).item()}")         # 随机权重下随便猜一个

    total = model.count_parameters()                        # 统计参数量
    print("-" * 60)
    print(f"可训练参数总量: {total:,}")                       # 默认配置下应为 61,750
    print(f"原文参数量    : 60,000（稀疏 C3 + 固定输出模板）")   # 用作对比