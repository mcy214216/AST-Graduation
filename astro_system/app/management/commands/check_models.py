# -*- coding: utf-8 -*-
# 时间 : 2026/12/29 17:36
# 作者 : mcy
# 文件 : check_models.py
# -*- coding: utf-8 -*-
import time
from pathlib import Path

import numpy as np
from django.conf import settings
from django.core.management.base import BaseCommand

from app.services.model_loader import get_model


class Command(BaseCommand):
    help = "验证两个最终模型能在 Django 进程加载并推理"

    def handle(self, *args, **options):
        astro_root = Path(settings.BASE_DIR).parent / "astro_det"

        self.stdout.write(self.style.NOTICE("=== DeepSpace 模型 ==="))
        try:
            model, meta = get_model("deepspace")
            self.stdout.write(f"  weights: {meta.weights_path}")
            self.stdout.write(f"  imgsz:   {meta.imgsz}")
            deep_test = sorted((astro_root / "data" / "processed" / "deepspace" / "images" / "test").glob("*.jpg"))[:1]
            if deep_test:
                t0 = time.time()
                r = model.predict(str(deep_test[0]), imgsz=meta.imgsz, conf=0.25,
                                  verbose=False, device=0)[0]
                ms = (time.time() - t0) * 1000
                n = len(r.boxes) if r.boxes is not None else 0
                self.stdout.write(f"  image: {deep_test[0].name}")
                self.stdout.write(f"  boxes(conf>=0.25): {n}, elapsed: {ms:.1f} ms")
                if n:
                    confs = r.boxes.conf.cpu().numpy()
                    self.stdout.write(f"  top conf: {float(np.max(confs)):.4f}")
            else:
                self.stdout.write(self.style.WARNING("  no deepspace test image"))
        except Exception as e:
            self.stdout.write(self.style.ERROR(f"  deepspace failed: {e}"))

        self.stdout.write(self.style.NOTICE("=== LAMOST 模型 ==="))
        try:
            model, meta = get_model("lamost")
            self.stdout.write(f"  weights: {meta.weights_path}")
            self.stdout.write(f"  imgsz:   {meta.imgsz}")
            lam_test = sorted((astro_root / "data" / "processed" / "lamost_pre" / "test" / "images").glob("*.jpg"))[:1]
            if lam_test:
                t0 = time.time()
                r = model.predict(str(lam_test[0]), imgsz=meta.imgsz, conf=0.30, max_det=3000,
                                  verbose=False, device=0)[0]
                ms = (time.time() - t0) * 1000
                n = len(r.boxes) if r.boxes is not None else 0
                self.stdout.write(f"  image: {lam_test[0].name}")
                self.stdout.write(f"  boxes(conf>=0.30): {n}, elapsed: {ms:.1f} ms")
                if n:
                    confs = r.boxes.conf.cpu().numpy()
                    self.stdout.write(f"  top conf: {float(np.max(confs)):.4f}")
            else:
                self.stdout.write(self.style.WARNING("  no lamost preprocessed test image"))
        except Exception as e:
            self.stdout.write(self.style.ERROR(f"  lamost failed: {e}"))

        self.stdout.write(self.style.SUCCESS("check_models done"))