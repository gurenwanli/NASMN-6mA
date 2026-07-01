import torch
import torch.nn as nn
from timm.layers import DropPath, trunc_normal_
from timm.models import register_model
import itertools
import torch.nn.functional as F
import math
import numpy as np

# k mlp_ration SE
arrays = [
    [3, 5, 7],  # Kernel Size (变化最大的放最外层)
    # [1.0, 1.5, 2.0], # MLP Ratio (适中)
    [1.0, 2.0, 3.0, 4.0],
    [0, 1]  # SE / Attention (微调)
]

# 2. 生成有序列表 (Lookup Table)
layer_type = []
for k in arrays[0]:
    for r in arrays[1]:
        for se in arrays[2]:
            layer_type.append([k, r, se])
print(layer_type)








class GatedFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )
        self.out = nn.Linear(dim, dim)

    def forward(self, seq, kmer):
        # seq, kmer: [B, 64]
        z = self.gate(torch.cat([seq, kmer], dim=1))
        # 门控加权融合
        return self.out(z * seq + (1 - z) * kmer)





class ELA1d(nn.Module):
    def __init__(self, channels, kernel_size=7):
        super(ELA1d, self).__init__()
        # ELA 的核心：不降维，利用 1D 卷积捕捉局部信息

        # 1. 局部特征提取 (1D Conv)
        # padding=kernel_size//2 保证长度不变
        self.conv1d = nn.Conv1d(channels, channels, kernel_size=kernel_size,
                                groups=channels,  # Group=Channel 即 Depthwise 卷积，参数极少
                                padding=kernel_size // 2, bias=False)

        # 2. 归一化与激活
        self.gn = nn.GroupNorm(16, channels)  # GN 比 BN 在 Attention 里更稳
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [B, C, L]
        b, c, l = x.size()

        # 原始 ELA 是针对 2D 的，这里我们改编为 1D 序列版
        # 核心思想：看当前位置和周围位置的关系

        # 1. 提取局部上下文信息
        y = self.conv1d(x)

        # 2. 归一化处理 (增强对比度)
        y = self.gn(y)

        # 3. 生成权重并加权
        return x * self.sigmoid(y)


class ConvBN(torch.nn.Sequential):
    def __init__(self, in_planes, out_planes, kernel_size=1, stride=1, padding=0, dilation=1, groups=1, with_bn=True):
        super().__init__()
        self.add_module('conv', torch.nn.Conv1d(in_planes, out_planes, kernel_size, stride, padding, dilation, groups))
        if with_bn:
            self.add_module('bn', torch.nn.BatchNorm1d(out_planes))
            torch.nn.init.constant_(self.bn.weight, 1)
            torch.nn.init.constant_(self.bn.bias, 0)





class MultiScaleDWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.half_dim = dim // 2
        # 分支 1: 小感受野 (Kernel 3) 捕捉局部突变
        self.conv3 = ConvBN(self.half_dim, self.half_dim, kernel_size=3, stride=1, padding=1, groups=self.half_dim)
        # 分支 2: 大感受野 (Kernel 7) 捕捉完整 Motif
        self.conv7 = ConvBN(self.half_dim, self.half_dim, kernel_size=7, stride=1, padding=3, groups=self.half_dim)

    def forward(self, x):
        # x: [B, C, L]
        # 沿通道维度切分
        x1, x2 = torch.chunk(x, 2, dim=1)
        # 并行处理
        out1 = self.conv3(x1)
        out2 = self.conv7(x2)
        # 拼接
        return torch.cat([out1, out2], dim=1)


class Block(nn.Module):
    """StarBlock：保持核心结构，优化序列数据处理"""

    def __init__(self, dim, mlp_ratio=3, drop_path=0., block_type=0):
        super().__init__()
        # 确保 block_type 是整数索引
        if isinstance(block_type, float):
            block_type = int(block_type)

        self.kernel_size = layer_type[block_type][0]
        self.mlp_ratio = layer_type[block_type][1]
        self.SE = layer_type[block_type][2]

        # 第一个深度卷积：提取局部特征
        #self.dwconv = ConvBN(dim, dim, self.kernel_size, 1, (self.kernel_size - 1) // 2, groups=dim, with_bn=True)
        self.dwconv = MultiScaleDWConv(dim)

        self.f1 = ConvBN(dim, int(self.mlp_ratio * dim), 1, with_bn=False)
        self.f2 = ConvBN(dim, int(self.mlp_ratio * dim), 1, with_bn=False)

        self.act = nn.GELU()
        # 投影层：将扩展的特征投影回原始维度
        self.g = ConvBN(int(self.mlp_ratio * dim), dim, 1, with_bn=True)

        self.dwconv2 = ConvBN(dim, dim, self.kernel_size, 1, (self.kernel_size - 1) // 2, groups=dim, with_bn=False)
        # 注意力机制：SE 或 ECA
        self.se = ELA1d(dim) if self.SE else nn.Identity()

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        # 第一个深度卷积
        x = self.dwconv(x)
        # 门控机制：GLU-like activation
        x1, x2 = self.f1(x), self.f2(x)
        x = self.act(x1) * x2  # The core star operation
        # Projection and second convolution
        x = self.dwconv2(self.g(x))

        x = self.se(x)
        # 残差连接
        x = input + self.drop_path(x)

        # 数值稳定性处理
        return x


# --- 右塔：全局特征处理 (K-mer MLP) ---
class GlobalKmerNet(nn.Module):
    def __init__(self, input_dim=64, hidden_dim=64):  # 如果是 3-mer, input=64; 4-mer, input=256
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.5),  # 强 Dropout 防止死记硬背统计量
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.mlp(x)



class StarNet(nn.Module):
    """StarNet 网络：针对序列数据优化，输入形状为 (batch, 640, 41)"""

    def __init__(self, rnafm_dim=650, base_dim=64, depths=[4], p_dict=None, mlp_ratio=4,
                 drop_path_rate=0.25, num_classes=1, input_channels=640, seq_len=41, head_dropout=0.3, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.in_channel = base_dim
        self.seq_len = seq_len
        self.fm2channel = 256

        self.input_norm = nn.BatchNorm1d(17, affine=True)

        self.stem = nn.Sequential(
            nn.Conv1d(17, base_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(base_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.p_dict = p_dict

        # 获取 block 类型
        block_type = [i for key, value in self.p_dict.items() if key != 0 for i in value]
        # 重新计算深度，以 p_dict 为准
        actual_depth = depths[0]

        # ★★★ 就是这句：计算随机深度衰减规则 ★★★
        # 使用 torch.linspace 生成从 0 到 drop_path_rate 的线性数列
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, actual_depth)]
        # 构建四个 stage
        self.stages = nn.ModuleList()
        cur = 0
        in_channel = base_dim
        for i_layer in range(len(depths)):
            embed_dim = base_dim * (2 ** i_layer)
            stride = 1 if i_layer == 2 else 1  # 前两层不下采样，后两层下采样
            kernel_size = 3
            padding = 1
            # 下采样策略：前两层保长度，后两层 stride=2
            down_sampler = ConvBN(in_channel, embed_dim, kernel_size, stride, padding)
            in_channel = embed_dim

            # 构建该 stage 的所有 blocks
            blocks = [
                Block(in_channel, mlp_ratio, dpr[cur + i], block_type[cur + i])
                for i in range(depths[i_layer])
            ]
            cur += depths[i_layer]
            self.stages.append(nn.Sequential(down_sampler, *blocks))

        # Final normalization and pooling
        self.norm = nn.LayerNorm(in_channel)
        self.avgpool = nn.AdaptiveAvgPool1d(1)  # Global pooling: (B, C, L) -> (B, C, 1)
        self.kmer_fc = nn.Linear(64, 32)
        self.seq_proj = nn.Linear(in_channel, 512)

        # 1. 【学术加分点】可学习位置编码：增强 $S_p$ 的关键
        self.pos_embed = nn.Parameter(torch.zeros(1, base_dim, seq_len))
        # trunc_normal_(self.pos_embed, std=.02)
        with torch.no_grad():
            pos = torch.arange(seq_len, dtype=torch.float32)
            center = seq_len // 2
            dist = torch.abs(pos - center)
            init_val = dist.unsqueeze(0).unsqueeze(0) * 0.01
            self.pos_embed.data.copy_(init_val)

        # 2. 【精度增强点】注意力打分层：替代单纯的 AvgPool
        self.attn_score = nn.Sequential(
            nn.Linear(base_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        self.sigmoid = nn.Sigmoid()

        # 分支 2: 全局统计特征 (K-mer)
        self.kmer_branch = GlobalKmerNet(input_dim=64, hidden_dim=64)

        self.rnafm_cnn = nn.Sequential(
            nn.Conv1d(640, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),  # 暴力提取最显著特征 -> [B, 128, 1]
            nn.Dropout(0.35),
            nn.Flatten(),
        )


        # 融合
        self.fusion = GatedFusion(base_dim)


        self.head = nn.Sequential(
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )


        self.apply(self._init_weights)


    def _init_weights(self, m):
        """权重初始化"""
        """Initialize weights"""
        if isinstance(m, (nn.Linear, nn.Conv1d)):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, kmer,rnafm):
        #x = torch.cat([x[:, 0:13], x[:, 16:17]], dim=1)
        x = self.input_norm(x)
        # 2. 训练时加入输入噪声 (提 Sp 神器)

        if self.training:
            noise = torch.randn_like(x) * 0.02
            x = x + noise.to(x.device)

        x = self.stem(x)
        x = x + self.pos_embed


        for i, stage in enumerate(self.stages):
            x = stage(x)

        b, c, l = x.shape
        # 计算注意力权重
        weights = self.attn_score(x.transpose(1, 2))  # [B, 41, 1]
        weights = F.softmax(weights, dim=1)  # [B, 41, 1]
        # 加权汇总特征
        x = torch.sum(x * weights.transpose(1, 2), dim=-1)  # [B, 64]

        kmer = kmer[:,:64]
        xkmer = self.kmer_branch(kmer)

        x = self.fusion(x, xkmer)

        #处理rnafm
        rnafm = rnafm.permute(0, 2, 1)
        x_rnafm_seq = self.rnafm_cnn(rnafm)

        feat_cat = torch.cat([x,x_rnafm_seq], dim=1) # [B, 256]

        logits = self.head(feat_cat)

        return logits

