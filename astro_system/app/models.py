from django.db import models

# Create your models here.
# -*- coding: utf-8 -*-
from django.conf import settings
from django.db import models


class UserProfile(models.Model):
    ROLE_CHOICES = [
        ("analyst", "分析员"),
        ("admin", "管理员"),
    ]
    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="profile",
    )
    role = models.CharField(max_length=16, choices=ROLE_CHOICES, default="analyst")
    email = models.EmailField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.user.username} ({self.role})"


class DetectionRecord(models.Model):
    DOMAIN_CHOICES = [
        ("deepspace", "DeepSpace 深空域"),
        ("lamost", "LAMOST 点源域"),
        ("unknown", "未知/待人工确认"),
    ]
    STATUS_CHOICES = [
        ("success", "成功"),
        ("failed", "失败"),
        ("invalid", "异常输入"),
    ]
    LEVEL_CHOICES = [
        ("", "无"),
        ("watch", "关注"),
        ("alert", "告警"),
        ("severe", "严重"),
    ]

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="detection_records",
    )
    original_image = models.FileField(upload_to="uploads/original/%Y%m%d/")
    processed_image = models.FileField(upload_to="uploads/processed/%Y%m%d/", blank=True, null=True)
    result_image = models.FileField(upload_to="uploads/result/%Y%m%d/", blank=True, null=True)

    domain = models.CharField(max_length=16, choices=DOMAIN_CHOICES, default="unknown")
    domain_auto = models.CharField(max_length=16, blank=True, default="")
    domain_overridden = models.BooleanField(default=False)

    model_name = models.CharField(max_length=128, blank=True, default="")
    model_version = models.CharField(max_length=128, blank=True, default="")
    imgsz = models.IntegerField(default=640)
    preprocess_params = models.JSONField(default=dict, blank=True)

    conf_watch = models.FloatField(default=0.25)
    conf_alert = models.FloatField(default=0.30)
    conf_severe = models.FloatField(default=0.50)

    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default="success")
    error_message = models.TextField(blank=True, default="")
    elapsed_ms = models.IntegerField(null=True, blank=True)
    n_objects = models.IntegerField(default=0)
    n_alerts = models.IntegerField(default=0)
    max_level = models.CharField(max_length=16, choices=LEVEL_CHOICES, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"Record#{self.pk} {self.domain} {self.status}"


class AlertItem(models.Model):
    LEVEL_CHOICES = [
        ("watch", "关注"),
        ("alert", "告警"),
        ("severe", "严重"),
    ]

    record = models.ForeignKey(
        DetectionRecord,
        on_delete=models.CASCADE,
        related_name="alerts",
    )
    bbox_x1 = models.FloatField()
    bbox_y1 = models.FloatField()
    bbox_x2 = models.FloatField()
    bbox_y2 = models.FloatField()
    confidence = models.FloatField()
    snr = models.FloatField(null=True, blank=True)
    size_px = models.FloatField(null=True, blank=True)
    contrast = models.FloatField(null=True, blank=True)
    is_weak = models.BooleanField(default=False)
    level = models.CharField(max_length=16, choices=LEVEL_CHOICES, default="watch")

    is_confirmed = models.BooleanField(default=False)
    confirmed_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="confirmed_alerts",
    )
    confirmed_at = models.DateTimeField(null=True, blank=True)
    remark = models.TextField(blank=True, default="")

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-confidence"]

    def __str__(self):
        return f"Alert#{self.pk} {self.level} conf={self.confidence:.3f}"


class SystemConfig(models.Model):
    key = models.CharField(max_length=128, unique=True)
    value = models.TextField(blank=True, default="")
    description = models.CharField(max_length=255, blank=True, default="")
    updated_at = models.DateTimeField(auto_now=True)
    updated_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
    )

    def __str__(self):
        return self.key


class OperationLog(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
    )
    action = models.CharField(max_length=64)
    target_type = models.CharField(max_length=64, blank=True, default="")
    target_id = models.CharField(max_length=64, blank=True, default="")
    detail = models.TextField(blank=True, default="")
    ip_address = models.GenericIPAddressField(null=True, blank=True)
    result = models.CharField(max_length=32, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"Log#{self.pk} {self.action}"


class ModelMeta(models.Model):
    name = models.CharField(max_length=128, unique=True)
    domain = models.CharField(max_length=16)
    weights_path = models.TextField()
    imgsz = models.IntegerField(default=640)
    params_m = models.FloatField(null=True, blank=True)
    gflops = models.FloatField(null=True, blank=True)
    metrics = models.JSONField(default=dict, blank=True)
    description = models.TextField(blank=True, default="")
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.name} ({self.domain})"