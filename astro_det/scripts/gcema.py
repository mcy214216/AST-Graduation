# -*- coding: utf-8 -*-
# 时间 : 2026/12/27 00:48
# 作者 : mcy
# 文件 : gcema.py
# -*- coding: utf-8 -*-
import torch
import torch.nn as nn


class GCEMA(nn.Module):
    def __init__(self, c1, c2=None, groups=4, reduction=8):
        super().__init__()
        c2 = c2 or c1
        assert c1 == c2, "GCEMA 作为注意力层时保持 c1 == c2"
        hidden = max(c1 // reduction, 8)
        g = min(groups, hidden)

        self.global_path = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c1, 1, bias=True),
        )

        self.local_3 = nn.Conv2d(c1, hidden, 3, padding=1, groups=g, bias=True)
        self.local_5 = nn.Conv2d(c1, hidden, 5, padding=2, groups=g, bias=True)
        self.local_9 = nn.Conv2d(c1, hidden, 9, padding=4, groups=g, bias=True)

        self.fuse = nn.Conv2d(hidden * 3, c1, 1, bias=True)
        self.act = nn.SiLU(inplace=True)

        self.weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c1, 1, bias=True),
            nn.Sigmoid(),
        )

        # 让 sigmoid 初始接近 1，训练初期近似恒等映射，避免破坏预训练特征
        nn.init.constant_(self.weight[3].bias, 2.0)

    def forward(self, x):
        g = self.global_path(x)
        local = self.act(self.fuse(torch.cat(
            [self.local_3(x), self.local_5(x), self.local_9(x)], dim=1
        )))
        att = g * local
        return x * self.weight(att)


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