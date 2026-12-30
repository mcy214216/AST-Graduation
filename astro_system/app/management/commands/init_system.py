# -*- coding: utf-8 -*-
# 时间 : 2026/12/29 14:47
# 作者 : mcy
# 文件 : init_system.py
# -*- coding: utf-8 -*-
"""
初始化系统基础数据：
  - 管理员账号 admin / admin123456
  - 分析员账号 analyst / analyst123456
  - SystemConfig 默认阈值、域识别、预处理、邮件开关
  - ModelMeta 两个最终模型信息

用法：
  python manage.py init_system
可重复执行，已存在则跳过或更新。
"""
from pathlib import Path

from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand

from app.models import UserProfile, SystemConfig, ModelMeta

User = get_user_model()


class Command(BaseCommand):
    help = "Initialize default accounts, system config and model metadata"

    def handle(self, *args, **options):
        self.create_users()
        self.create_configs()
        self.create_model_meta()
        self.stdout.write(self.style.SUCCESS("init_system done"))

    # ---------- 账号 ----------
    def create_users(self):
        users = [
            ("admin", "admin123456", "admin@example.com", True, True, "admin"),
            ("analyst", "analyst123456", "analyst@example.com", False, False, "analyst"),
        ]
        for username, password, email, is_staff, is_superuser, role in users:
            user, created = User.objects.get_or_create(
                username=username,
                defaults={
                    "email": email,
                    "is_staff": is_staff,
                    "is_superuser": is_superuser,
                    "is_active": True,
                },
            )
            if created:
                user.set_password(password)
                user.save()
                self.stdout.write(f"created user: {username} / {password}")
            else:
                self.stdout.write(f"user exists: {username}")

            profile, _ = UserProfile.objects.get_or_create(user=user)
            if profile.role != role:
                profile.role = role
            if not profile.email:
                profile.email = email
            profile.save()

    # ---------- 系统配置 ----------
    def create_configs(self):
        configs = [
            # 告警三级阈值：LAMOST
            ("lamost_conf_watch", "0.20", "LAMOST 关注阈值"),
            ("lamost_conf_alert", "0.30", "LAMOST 告警阈值（F1 最优）"),
            ("lamost_conf_severe", "0.50", "LAMOST 严重阈值（低虚警）"),
            # 告警三级阈值：DeepSpace
            ("deepspace_conf_watch", "0.25", "DeepSpace 关注阈值"),
            ("deepspace_conf_alert", "0.30", "DeepSpace 告警阈值（F1 最优）"),
            ("deepspace_conf_severe", "0.50", "DeepSpace 严重阈值（低虚警）"),
            # 默认输入尺寸
            ("deepspace_imgsz", "640", "DeepSpace 实际推理尺寸（32 的倍数，优先于模型元信息默认值）"),
            ("lamost_imgsz", "1024", "LAMOST 实际推理尺寸（32 的倍数，优先于模型元信息默认值）"),
            # 域识别启发式阈值（初始值，管理员可调）
            ("domain_rgb_diff_thresh", "8.0", "RGB 通道差异阈值：低于此值倾向灰度/LAMOST"),
            ("domain_brightness_low", "60.0", "全图均值低于此值倾向 DeepSpace 暗背景"),
            ("domain_brightness_high", "100.0", "全图均值高于此值倾向 LAMOST 灰亮背景"),
            # LAMOST 预处理默认参数
            ("lamost_bg_sigma", "20.0", "背景估计高斯 sigma"),
            ("lamost_denoise", "true", "是否 3x3 轻度去噪"),
            ("lamost_sat_thresh", "250", "饱和/坏像素阈值"),
            ("lamost_asinh_k", "5.0", "asinh 拉伸 k"),
            # 邮件通知开关（可选功能，默认关闭）
            ("email_enabled", "false", "是否启用邮件告警通知"),
            ("email_only_severe", "true", "仅 severe 等级发送邮件"),
            # 上传限制
            ("max_upload_mb", "20", "单张上传大小上限 MB"),
        ]
        for key, value, desc in configs:
            obj, created = SystemConfig.objects.get_or_create(
                key=key,
                defaults={"value": value, "description": desc},
            )
            if not created and obj.description != desc:
                obj.description = desc
                obj.save()
            status = "created" if created else "exists"
            self.stdout.write(f"config {status}: {key}={value}")

    # ---------- 模型元信息 ----------
    def create_model_meta(self):
        astro_det_root = Path(settings.BASE_DIR).parent / "astro_det"
        deep_weights = astro_det_root / "runs" / "train" / "yolo26n_gcema_v3_p34_baseline" / "weights" / "best.pt"
        lamost_weights = astro_det_root / "runs" / "train" / "lamost_gcema_v3_fixed_50e" / "weights" / "best.pt"

        models = [
            {
                "name": "yolo26n_gcema_v3_p34",
                "domain": "deepspace",
                "weights_path": str(deep_weights),
                "imgsz": 640,
                "params_m": 2.49,
                "gflops": 5.8,
                "metrics": {
                    "dataset": "DeepSpace_test",
                    "P": 0.7236,
                    "R": 0.5943,
                    "mAP50": 0.6571,
                    "mAP50_95": 0.4640,
                    "FDR": 0.2764,
                    "best_f1_conf": 0.30,
                    "best_f1": 0.6577,
                },
                "description": "YOLO26n + GCEMA v3(P3/P4)，DeepSpace 暗背景深空目标，640 输入",
            },
            {
                "name": "lamost_gcema_v3_fixed_50e",
                "domain": "lamost",
                "weights_path": str(lamost_weights),
                "imgsz": 1024,
                "params_m": 2.49,
                "gflops": 5.8,
                "metrics": {
                    "dataset": "LAMOST_pre_test",
                    "P": 0.8884,
                    "R": 0.6519,
                    "mAP50": 0.7016,
                    "mAP50_95": 0.4842,
                    "FDR": 0.1116,
                    "best_f1_conf": 0.30,
                    "best_f1": 0.7525,
                },
                "description": "YOLO26n + GCEMA v3（fixed）微调，LAMOST 点源，1024 输入 + 预处理",
            },
        ]
        for m in models:
            # 以 domain 查找默认模型：旧库里 LAMOST 可能还叫 lamost_gcema_v3_50e /
            # lamost_gcema_v3_v1_50e 等，直接按 name get_or_create 会留下重复的启用模型。
            obj = (
                ModelMeta.objects.filter(name=m["name"]).first()
                or ModelMeta.objects.filter(domain=m["domain"], is_active=True)
                .order_by("-created_at").first()
                or ModelMeta.objects.filter(domain=m["domain"]).order_by("-created_at").first()
            )
            created = obj is None
            if created:
                obj = ModelMeta(name=m["name"])
            for k, v in m.items():
                setattr(obj, k, v)
            obj.is_active = True
            obj.save()
            # 每个域只保留一个启用模型，避免 get_active_model_meta 选错
            ModelMeta.objects.filter(domain=m["domain"]).exclude(pk=obj.pk).update(is_active=False)
            status = "created" if created else "updated"
            self.stdout.write(f"modelmeta {status}: {m['name']} -> {m['weights_path']}")
