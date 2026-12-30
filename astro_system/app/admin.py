from django.contrib import admin

# Register your models here.
# -*- coding: utf-8 -*-
from django.contrib import admin
from .models import (
    UserProfile,
    DetectionRecord,
    AlertItem,
    SystemConfig,
    OperationLog,
    ModelMeta,
)


@admin.register(UserProfile)
class UserProfileAdmin(admin.ModelAdmin):
    list_display = ("user", "role", "email", "created_at")
    list_filter = ("role",)
    search_fields = ("user__username", "email")


@admin.register(DetectionRecord)
class DetectionRecordAdmin(admin.ModelAdmin):
    list_display = (
        "id", "user", "domain", "model_name", "imgsz",
        "status", "max_level", "n_objects", "n_alerts", "created_at",
    )
    list_filter = ("domain", "status", "max_level")
    search_fields = ("model_name", "error_message")
    readonly_fields = ("created_at",)


@admin.register(AlertItem)
class AlertItemAdmin(admin.ModelAdmin):
    list_display = (
        "id", "record", "level", "confidence", "snr", "size_px",
        "is_weak", "is_confirmed", "created_at",
    )
    list_filter = ("level", "is_weak", "is_confirmed")
    search_fields = ("record__id",)


@admin.register(SystemConfig)
class SystemConfigAdmin(admin.ModelAdmin):
    list_display = ("key", "value", "description", "updated_at")
    search_fields = ("key", "description")


@admin.register(OperationLog)
class OperationLogAdmin(admin.ModelAdmin):
    list_display = ("id", "user", "action", "target_type", "target_id", "result", "created_at")
    list_filter = ("action", "result")
    search_fields = ("detail",)


@admin.register(ModelMeta)
class ModelMetaAdmin(admin.ModelAdmin):
    list_display = ("name", "domain", "imgsz", "params_m", "gflops", "is_active")
    list_filter = ("domain", "is_active")