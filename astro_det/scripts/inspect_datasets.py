# -*- coding: utf-8 -*-
# 时间 : 2026/12/24 21:28
# 作者 : mcy
# 文件 : inspect_datasets.py
from pathlib import Path
from collections import Counter
import hashlib

RAW = Path(r"D:\code_study_program\code\pycharm\github_program\AST-Graduation\astro_det\data\raw")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".fits", ".fit"}


def list_files(p: Path):
    return [x for x in p.rglob("*") if x.is_file()] if p.exists() else []


def show_sample_txt(p: Path, n=3):
    if not p.exists():
        print("    [missing]", p)
        return
    files = list_files(p)
    print(f"    {p.relative_to(RAW)}: {len(files)} files")
    for f in files[:n]:
        print("      sample:", f.name)
        try:
            for line in f.read_text(encoding="utf-8", errors="ignore").splitlines()[:5]:
                print("       ", line)
        except Exception as e:
            print("      read err:", e)


def md5_head(p, n=65536):
    h = hashlib.md5()
    with open(p, "rb") as f:
        h.update(f.read(n))
    return h.hexdigest()


def main():
    print("=" * 70)
    print("DeepSpaceYoloDataset")
    for sub in ["images", "labels"]:
        files = list_files(RAW / "DeepSpaceYoloDataset" / sub)
        print(f"  {sub}: {len(files)}")
    imgs = list_files(RAW / "DeepSpaceYoloDataset" / "images")
    lbls = list_files(RAW / "DeepSpaceYoloDataset" / "labels")
    print("  image exts:", Counter(p.suffix.lower() for p in imgs).most_common())
    print("  label exts:", Counter(p.suffix.lower() for p in lbls).most_common())
    show_sample_txt(RAW / "DeepSpaceYoloDataset" / "labels")

    print("=" * 70)
    print("DeepSpace_augmented")
    for split in ["train", "valid", "test"]:
        imgs = list_files(RAW / "DeepSpace_augmented" / split / "images")
        lbls = list_files(RAW / "DeepSpace_augmented" / split / "labels")
        print(f"  {split}: images={len(imgs)}, labels={len(lbls)}")
        if imgs:
            print("    img exts:", Counter(p.suffix.lower() for p in imgs).most_common(5))
        if lbls:
            show_sample_txt(RAW / "DeepSpace_augmented" / split / "labels", n=2)

    print("=" * 70)
    print("LAMOST")
    for split in ["train", "dev", "test"]:
        base = RAW / "LAMOST" / split
        print(f"  --- {split} ---")
        if not base.exists():
            print("    missing")
            continue
        for sub in sorted([p.name for p in base.iterdir() if p.is_dir()]):
            files = list_files(base / sub)
            print(f"    {sub}: {len(files)} files")
            if files:
                print("      sample:", files[0].name)
        # 标签类目录抽样
        for sub in ["gt_norm", "annos", "snr_txt", "snr_txt_new", "snr_txt_1534", "snr_txt_mutil"]:
            show_sample_txt(base / sub, n=1)

    print("=" * 70)
    print("Overlap check (DeepSpaceYoloDataset vs DeepSpace_augmented, sampled 500)")
    h1 = {md5_head(p): p for p in list_files(RAW / "DeepSpaceYoloDataset" / "images")[:500]}
    aug_imgs = list_files(RAW / "DeepSpace_augmented" / "train" / "images") + \
               list_files(RAW / "DeepSpace_augmented" / "valid" / "images") + \
               list_files(RAW / "DeepSpace_augmented" / "test" / "images")
    h2 = {md5_head(p): p for p in aug_imgs[:500]}
    common = set(h1) & set(h2)
    print(f"  common hashes in first 500: {len(common)}")


if __name__ == "__main__":
    main()