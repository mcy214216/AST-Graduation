# -*- coding: utf-8 -*-
# 时间 : 2026/12/27 16:18
# 作者 : mcy
# 文件 : gcema2.py
# -*- coding: utf-8 -*-
import torch
import torch.nn as nn


class GCEMA(nn.Module):
    """
    GCEMA v3：残差式空间+通道门控，初始严格恒等，不破坏预训练特征。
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

        # 空间门控：输出 1 通道，tanh 范围 [-1,1]，初始为 0 -> 门=1
        self.spatial_conv = nn.Conv2d(c1, 1, 1, bias=True)
        nn.init.zeros_(self.spatial_conv.weight)
        nn.init.zeros_(self.spatial_conv.bias)

        # 通道门控：1x1 -> 1xC，tanh 初始 0 -> 门=1
        self.channel_conv = nn.Conv2d(c1, c1, 1, bias=True)
        nn.init.zeros_(self.channel_conv.weight)
        nn.init.zeros_(self.channel_conv.bias)

    def forward(self, x):
        local = self.act(self.local_fuse(torch.cat(
            [self.local_3(x), self.local_5(x), self.local_9(x)], dim=1
        )))
        s_logit = self.spatial_conv(local)          # (B,1,H,W)
        c_logit = self.channel_conv(
            torch.nn.functional.adaptive_avg_pool2d(local, 1)
        )                                            # (B,C,1,1)
        s_gate = 1.0 + 0.5 * torch.tanh(s_logit)
        c_gate = 1.0 + 0.5 * torch.tanh(c_logit)
        return x * s_gate * c_gate


class GCEMAWrapper(nn.Module):
    def __init__(self, base, c, reduction=8):
        super().__init__()
        self.base = base
        self.gcema = GCEMA(c, reduction=reduction)

        self.f = getattr(base, "f", -1)
        self.i = getattr(base, "i", -1)
        self.type = getattr(base, "type", type(base).__name__)
        self.np = sum(p.numel() for p in self.parameters())

    def forward(self, x):
        return self.gcema(self.base(x))