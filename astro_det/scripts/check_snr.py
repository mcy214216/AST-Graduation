# -*- coding: utf-8 -*-
# 时间 : 2026/12/24 21:38
# 作者 : mcy
# 文件 : check_snr.py
from pathlib import Path
import math

p = Path(r"D:\code_study_program\code\pycharm\github_program\AST-Graduation\astro_det\data\raw\LAMOST\test\snr_txt_1534")
vals = []
bad = 0
nan = 0
empty = 0
for f in p.glob("*.txt"):
    for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            empty += 1
            continue
        try:
            v = float(s)
            if math.isnan(v) or math.isinf(v):
                nan += 1
            else:
                vals.append(v)
        except Exception:
            bad += 1

vals.sort()
n = len(vals)
print(f"files={len(list(p.glob('*.txt')))}, parsed={n}, bad={bad}, nan/inf={nan}, empty={empty}")
for q in [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]:
    idx = min(n - 1, int(q * (n - 1)))
    print(f"p{int(q*100):02d}: {vals[idx]:.6f}")