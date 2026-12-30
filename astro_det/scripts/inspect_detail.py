# -*- coding: utf-8 -*-
# 时间 : 2026/12/24 21:30
# 作者 : mcy
# 文件 : inspect_detail.py.py
from pathlib import Path
from collections import Counter, defaultdict
import re

RAW = Path(r"D:\code_study_program\code\pycharm\github_program\AST-Graduation\astro_det\data\raw")

# ---------- DeepSpace 原始 ----------
orig_imgs = list((RAW / "DeepSpaceYoloDataset" / "images").glob("*.*"))
orig_stems = {p.stem for p in orig_imgs}
print("DeepSpace orig images:", len(orig_imgs))

# ---------- 增强版 ----------
aug = RAW / "DeepSpace_augmented"
prefix_by_split = {}
whole_box = Counter()
for split in ["train", "valid", "test"]:
    lbl_dir = aug / split / "labels"
    prefixes = set()
    n_whole = 0
    n_total_lines = 0
    for f in lbl_dir.glob("*.txt"):
        # 文件名形如 1011_jpg.rf.xxxx.txt，取第一个下划线前的前缀
        m = re.match(r"^(\d+)_", f.name)
        if m:
            prefixes.add(m.group(1))
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) == 5:
                n_total_lines += 1
                w, h = float(parts[3]), float(parts[4])
                if w >= 0.99 and h >= 0.99:
                    n_whole += 1
    prefix_by_split[split] = prefixes
    whole_box[split] = (n_whole, n_total_lines)
    print(f"aug {split}: prefixes={len(prefixes)}, whole_box={n_whole}/{n_total_lines}")

# 前缀重叠
for i, s1 in enumerate(["train", "valid", "test"]):
    for s2 in ["train", "valid", "test"][i+1:]:
        common = prefix_by_split[s1] & prefix_by_split[s2]
        print(f"prefix overlap {s1} vs {s2}: {len(common)}")
        if common:
            print("  examples:", list(common)[:10])

# 增强版前缀与原始图 stem 的交集
for split in ["train", "valid", "test"]:
    common = prefix_by_split[split] & orig_stems
    print(f"aug {split} prefixes ∩ orig stems: {len(common)} / {len(prefix_by_split[split])}")
    print("  examples:", list(common)[:10])

# ---------- LAMOST ----------
lam = RAW / "LAMOST"

# 图像尺寸：读 test 前 3 张
try:
    from PIL import Image
    test_imgs = sorted((lam / "test" / "images").glob("*.png"))[:3]
    for p in test_imgs:
        with Image.open(p) as im:
            print("LAMOST image size:", p.name, im.size, im.mode)
except Exception as e:
    print("PIL read err:", e)

# gt_norm 行数 vs snr 行数（抽样 200 个 test）
def read_lines(p):
    return [x.strip() for x in p.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]

for split, snr_dirs in [("train", ["snr_txt"]), ("dev", ["snr_txt", "snr_txt_new"]), ("test", ["snr_txt", "snr_txt_1534", "snr_txt_mutil"])]:
    gt_files = sorted((lam / split / "gt_norm").glob("*.txt"))[:200]
    print(f"\n=== LAMOST {split} ===")
    for snr_name in snr_dirs:
        snr_dir = lam / split / snr_name
        if not snr_dir.exists():
            continue
        match = 0
        total = 0
        snr_vals = []
        for gf in gt_files:
            sf = snr_dir / gf.name
            if not sf.exists():
                continue
            gt_lines = read_lines(gf)
            snr_lines = read_lines(sf)
            total += 1
            n_gt = int(gt_lines[0]) if gt_lines else 0
            if len(snr_lines) == n_gt:
                match += 1
            if snr_lines:
                try:
                    snr_vals.append(float(snr_lines[0]))
                except Exception:
                    pass
        print(f"  {snr_name}: files_checked={total}, row_match={match}, "
              f"first_snr_range=({min(snr_vals) if snr_vals else None}, {max(snr_vals) if snr_vals else None})")

# annos 类别词
for split in ["train", "test"]:
    anno_dir = lam / split / "annos"
    if not anno_dir.exists():
        continue
    words = Counter()
    for f in sorted(anno_dir.glob("*.txt"))[:500]:
        for line in read_lines(f):
            parts = line.split()
            if parts:
                words[parts[-2] if len(parts) >= 2 else "?"] += 1
    print(f"LAMOST {split} annos class words:", words.most_common(10))

# gt_norm 第五列抽样
for split in ["train", "test"]:
    gf = sorted((lam / split / "gt_norm").glob("*.txt"))[:3]
    print(f"\nLAMOST {split} gt_norm samples:")
    for f in gf:
        lines = read_lines(f)
        print(" ", f.name, "header=", lines[0] if lines else None, "rows=", len(lines)-1)
        for l in lines[1:3]:
            print("   ", l)

# sparse 样例
for split in ["train"]:
    sp = sorted((lam / split / "sparse").glob("*.txt"))[:2]
    print(f"\nLAMOST {split} sparse samples:")
    for f in sp:
        lines = read_lines(f)
        print(" ", f.name, "lines=", len(lines), "first=", lines[:3])