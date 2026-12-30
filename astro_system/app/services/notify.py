# -*- coding: utf-8 -*-
"""可选邮件通知：email_enabled=true 时向检测用户和管理员发送检测告警邮件。

本地默认使用 console EMAIL_BACKEND，邮件内容会打印在终端，不依赖外网。
"""
from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.mail import send_mail
from django.utils import timezone

from app.models import UserProfile
from app.services.config import get_bool
from app.services.oplog import write_log

User = get_user_model()


def _user_email(user):
    """优先取 UserProfile.email，回退到 User.email；只取启用用户。"""
    if user is None or not getattr(user, "is_active", False):
        return ""
    prof = UserProfile.objects.filter(user=user).first()
    if prof and (prof.email or "").strip():
        return prof.email.strip()
    return (user.email or "").strip()


def _get_recipients(record):
    """收件人 = 检测记录所属用户（分析员）+ 管理员/超级管理员，去重。"""
    recipients = set()

    # 1. 触发本次检测的用户（通常是分析员）
    user_email = _user_email(getattr(record, "user", None))
    if user_email:
        recipients.add(user_email)

    # 2. 角色为 admin 且有邮箱的启用用户
    profiles = (
        UserProfile.objects.filter(role="admin", user__is_active=True)
        .select_related("user")
    )
    for prof in profiles:
        email = (prof.email or prof.user.email or "").strip()
        if email:
            recipients.add(email)

    # 3. 兼容超级管理员尚未建立/未同步 UserProfile 的情况
    for email in (
        User.objects.filter(is_superuser=True, is_active=True)
        .exclude(email="")
        .values_list("email", flat=True)
    ):
        if email and email.strip():
            recipients.add(email.strip())

    return sorted(recipients)


def notify_detection_alerts(record, request=None):
    """
    可选邮件通知：
      - email_enabled=false 时不发送；
      - email_only_severe=true 时仅 severe 等级发送；
      - 收件人：检测记录所属用户（分析员）+ 角色为 admin 的启用用户。

    返回值：实际发送的收件人数（未发送/失败返回 0）。
    """
    if not get_bool("email_enabled", False):
        return 0
    if record.n_alerts <= 0:
        return 0
    if get_bool("email_only_severe", True) and record.max_level != "severe":
        return 0

    recipients = _get_recipients(record)
    if not recipients:
        return 0

    created_at = record.created_at
    if created_at is not None:
        created_at = timezone.localtime(created_at).strftime("%Y-%m-%d %H:%M:%S")

    subject = f"[天文暗弱目标预警] 记录#{record.id} 最高等级 {record.max_level}"
    body = (
        f"记录编号: {record.id}\n"
        f"用户: {record.user.username if record.user else '-'}\n"
        f"检测域: {record.domain}\n"
        f"模型: {record.model_name}\n"
        f"目标数: {record.n_objects}\n"
        f"告警数: {record.n_alerts}\n"
        f"最高等级: {record.max_level}\n"
        f"耗时: {record.elapsed_ms} ms\n"
        f"检测时间: {created_at or '-'}\n"
    )
    try:
        send_mail(
            subject,
            body,
            settings.DEFAULT_FROM_EMAIL,
            recipients,
            fail_silently=False,
        )
    except Exception as exc:  # SMTP 等错误不能影响检测主流程
        write_log(
            record.user,
            "email_notify",
            target_type="DetectionRecord",
            target_id=record.id,
            detail=f"邮件通知失败: {exc}",
            result="failed",
            request=request,
        )
        return 0

    write_log(
        record.user,
        "email_notify",
        target_type="DetectionRecord",
        target_id=record.id,
        detail=f"邮件通知成功: level={record.max_level}, recipients={len(recipients)}",
        result="success",
        request=request,
    )
    return len(recipients)
