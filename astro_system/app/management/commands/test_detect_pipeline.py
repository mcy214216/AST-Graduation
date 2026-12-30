# -*- coding: utf-8 -*-
# 时间 : 2026/12/29 23:17
# 作者 : mcy
# 文件 : test_detect_pipeline.py
# -*- coding: utf-8 -*-
from pathlib import Path

from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand

from app.services.detector import create_detection_from_path

User = get_user_model()


class Command(BaseCommand):
    help = "端到端测试：DeepSpace 和 LAMOST 各取一张图，跑完整检测流水线"

    def handle(self, *args, **options):
        astro_root = Path(settings.BASE_DIR).parent / "astro_det"
        analyst = User.objects.filter(username="analyst").first()

        # DeepSpace 测试图
        deep_imgs = sorted((astro_root / "data" / "processed" / "deepspace" / "images" / "test").glob("*.jpg"))
        if deep_imgs:
            p = deep_imgs[0]
            self.stdout.write(self.style.NOTICE(f"=== DeepSpace: {p.name} ==="))
            rec = create_detection_from_path(p, user=analyst)
            self.print_record(rec)
        else:
            self.stdout.write(self.style.WARNING("no deepspace test image"))

        # LAMOST 原始测试图（走自动域识别 + 预处理）
        lam_raw_dir = astro_root / "data" / "raw" / "LAMOST" / "test" / "images"
        lam_imgs = sorted(lam_raw_dir.glob("*.png"))[:1]
        if lam_imgs:
            p = lam_imgs[0]
            self.stdout.write(self.style.NOTICE(f"=== LAMOST raw: {p.name} ==="))
            rec = create_detection_from_path(p, user=analyst)
            self.print_record(rec)
        else:
            self.stdout.write(self.style.WARNING("no lamost raw test image"))

        self.stdout.write(self.style.SUCCESS("test_detect_pipeline done"))

    def print_record(self, rec):
        self.stdout.write(f"  record_id: {rec.id}")
        self.stdout.write(f"  domain_auto: {rec.domain_auto}, domain: {rec.domain}, overridden: {rec.domain_overridden}")
        self.stdout.write(f"  model: {rec.model_name}, imgsz: {rec.imgsz}")
        self.stdout.write(f"  status: {rec.status}, error: {rec.error_message}")
        self.stdout.write(f"  n_objects: {rec.n_objects}, n_alerts: {rec.n_alerts}, max_level: {rec.max_level}")
        self.stdout.write(f"  elapsed_ms: {rec.elapsed_ms}")
        if rec.processed_image:
            self.stdout.write(f"  processed_image: {rec.processed_image.name}")
        if rec.result_image:
            self.stdout.write(f"  result_image: {rec.result_image.name}")