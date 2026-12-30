# -*- coding: utf-8 -*-
# 时间 : 2026/12/27 03:08
# 作者 : mcy
# 文件 : gcema1.py
# -*- coding: utf-8 -*-
import torch
import torch.nn as nn


class GCEMA(nn.Module):
    """
    分组卷积高效多尺度注意力（带空间门控）
    - 局部路径：3x3 / 5x5 / 9x9 分组多尺度卷积 -> 空间注意力图
    - 全局路径：通道门控
    - 输出：x * channel_gate * spatial_gate
    """
    def __init__(self, c1, c2=None, groups=4, reduction=8):
        super().__init__()
        c2 = c2 or c1
        assert c1 == c2
        hidden = max(c1 // reduction, 8)
        g = min(groups, hidden)

        # 局部多尺度分组卷积
        self.local_3 = nn.Conv2d(c1, hidden, 3, padding=1, groups=g, bias=True)
        self.local_5 = nn.Conv2d(c1, hidden, 5, padding=2, groups=g, bias=True)
        self.local_9 = nn.Conv2d(c1, hidden, 9, padding=4, groups=g, bias=True)
        self.local_fuse = nn.Conv2d(hidden * 3, c1, 1, bias=True)
        self.act = nn.SiLU(inplace=True)

        # 空间注意力：把融合特征压成 1 通道
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(c1, 1, 1, bias=True),
            nn.Sigmoid(),
        )

        # 通道门控
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c1, 1, bias=True),
            nn.Sigmoid(),
        )

        # 初始门控接近 1，保持近似恒等映射
        nn.init.constant_(self.spatial_gate[0].bias, 2.0)
        nn.init.constant_(self.channel_gate[3].bias, 2.0)

    def forward(self, x):
        local = self.act(self.local_fuse(torch.cat(
            [self.local_3(x), self.local_5(x), self.local_9(x)], dim=1
        )))
        s_gate = self.spatial_gate(local)   # (B,1,H,W)
        c_gate = self.channel_gate(local)   # (B,C,1,1)
        return x * s_gate * c_gate


class GCEMAWrapper(nn.Module):
    def __init__(self, base, c, reduction=8):
        super().__init__()
        self.base = base
        self.gcema = GCEMA(c, reduction=reduction)

        # 转发 Ultralytics _predict_once 所需属性
        self.f = getattr(base, "f", -1)
        self.i = getattr(base, "i", -1)
        self.type = getattr(base, "type", type(base).__name__)
        self.np = sum(p.numel() for p in self.parameters())

    def forward(self, x):
        return self.gcema(self.base(x))