# -*- coding: utf-8 -*-
# 时间 : 2026/12/24 20:37
# 作者 : mcy
# 文件 : check_env.py
import sys, platform, subprocess, importlib.util

def run(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True).strip()
    except Exception as e:
        return f"[FAIL] {e}"

print("Python:", sys.version)
print("Platform:", platform.platform())
print("nvidia-smi:\n", run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"))

for pkg in ["torch", "ultralytics", "astropy", "opencv-python", "numpy", "pandas"]:
    spec = importlib.util.find_spec(pkg.replace("-", "_"))
    print(f"{pkg}:", "installed" if spec else "NOT installed")

try:
    import torch
    print("torch:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("cuda device:", torch.cuda.get_device_name(0))
except Exception as e:
    print("torch import failed:", e)

try:
    import ultralytics
    print("ultralytics:", ultralytics.__version__)
except Exception as e:
    print("ultralytics import failed:", e)

print("yolo CLI:", run("yolo version"))