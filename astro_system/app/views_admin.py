# -*- coding: utf-8 -*-
"""管理员后台（自定义页面）：用户 / 配置 / 模型 / 日志 / 记录删除。"""
from functools import wraps
from pathlib import Path

from django.contrib import messages
from django.contrib.auth import get_user_model
from django.contrib.auth.decorators import login_required
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError
from django.db import transaction
from django.db.models import Q
from django.http import HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from app.models import (
    DetectionRecord,
    ModelMeta,
    OperationLog,
    SystemConfig,
    UserProfile,
)
from app.roles import is_admin
from app.services.oplog import write_log

User = get_user_model()

BOOL_KEYS = {"lamost_denoise", "email_enabled", "email_only_severe"}
INT_KEYS = {"lamost_sat_thresh", "deepspace_imgsz", "lamost_imgsz", "max_upload_mb"}
FLOAT_KEYS = {
    "lamost_conf_watch", "lamost_conf_alert", "lamost_conf_severe",
    "deepspace_conf_watch", "deepspace_conf_alert", "deepspace_conf_severe",
    "domain_rgb_diff_thresh", "domain_brightness_low", "domain_brightness_high",
    "lamost_bg_sigma", "lamost_asinh_k",
}
NUMERIC_KEYS = INT_KEYS | FLOAT_KEYS


def admin_required(view_func):
    """仅管理员可访问；未登录跳转登录页，非管理员返回 403。"""

    @wraps(view_func)
    @login_required
    def _wrapped(request, *args, **kwargs):
        if not is_admin(request.user):
            return HttpResponse("无权限：仅管理员可访问", status=403)
        return view_func(request, *args, **kwargs)

    return _wrapped


def _password_error(password, user=None):
    password = password or ""
    if len(password) < 6:
        return "密码至少 6 位"
    try:
        validate_password(password, user=user)
    except ValidationError as exc:
        return "；".join(exc.messages)
    return ""


# ---------------- 用户管理 ----------------
@admin_required
def manage_users_view(request):
    if request.method == "POST":
        action = request.POST.get("action", "")

        if action == "create":
            username = request.POST.get("username", "").strip()
            password = request.POST.get("password", "")
            email = request.POST.get("email", "").strip()
            role = request.POST.get("role", "analyst")
            if role not in ("analyst", "admin"):
                role = "analyst"

            pwd_error = _password_error(password)
            if not username or not password:
                messages.error(request, "用户名和密码不能为空")
            elif User.objects.filter(username__iexact=username).exists():
                messages.error(request, f"用户名已存在: {username}")
            elif pwd_error:
                messages.error(request, f"密码不符合要求: {pwd_error}")
            else:
                with transaction.atomic():
                    user = User.objects.create_user(
                        username=username, password=password, email=email
                    )
                    user.is_staff = role == "admin"
                    user.is_superuser = False
                    user.is_active = True
                    user.save(update_fields=["is_staff", "is_superuser", "is_active"])
                    UserProfile.objects.update_or_create(
                        user=user, defaults={"role": role, "email": email}
                    )
                write_log(
                    request.user, "manage_user_create",
                    target_type="User", target_id=user.id,
                    detail=f"创建用户 {username} role={role}", request=request,
                )
                messages.success(request, f"已创建用户 {username}（{role}）")

        elif action == "toggle_active":
            target = get_object_or_404(User, pk=request.POST.get("user_id"))
            if target.id == request.user.id:
                messages.error(request, "不能停用当前登录账号")
            elif target.is_superuser:
                messages.error(request, "不能停用超级管理员账号")
            else:
                target.is_active = not target.is_active
                target.save(update_fields=["is_active"])
                write_log(
                    request.user, "manage_user_toggle_active",
                    target_type="User", target_id=target.id,
                    detail=f"{target.username} is_active={target.is_active}", request=request,
                )
                messages.success(
                    request, f"已{'启用' if target.is_active else '停用'} {target.username}"
                )

        elif action == "set_role":
            target = get_object_or_404(User, pk=request.POST.get("user_id"))
            role = request.POST.get("role", "analyst")
            if role not in ("analyst", "admin"):
                role = "analyst"
            if target.is_superuser and role != "admin":
                messages.error(request, "不能把超级管理员降级为分析员")
            elif target.id == request.user.id and role != "admin":
                messages.error(request, "不能把当前管理员账号降级为分析员")
            else:
                prof, _ = UserProfile.objects.get_or_create(user=target)
                prof.role = role
                if not prof.email:
                    prof.email = target.email or ""
                prof.save(update_fields=["role", "email"])
                target.is_staff = role == "admin"
                target.save(update_fields=["is_staff"])
                write_log(
                    request.user, "manage_user_role",
                    target_type="User", target_id=target.id,
                    detail=f"{target.username} role={role}", request=request,
                )
                messages.success(request, f"已设置 {target.username} 角色为 {role}")

        elif action == "reset_password":
            target = get_object_or_404(User, pk=request.POST.get("user_id"))
            new_pwd = request.POST.get("new_password", "")
            pwd_error = _password_error(new_pwd, user=target)
            if pwd_error:
                messages.error(request, f"新密码不符合要求: {pwd_error}")
            else:
                target.set_password(new_pwd)
                target.save(update_fields=["password"])
                write_log(
                    request.user, "manage_user_reset_password",
                    target_type="User", target_id=target.id,
                    detail=f"重置密码 {target.username}", request=request,
                )
                messages.success(request, f"已重置 {target.username} 的密码")

        return redirect("manage_users")

    rows = []
    for user in User.objects.all().order_by("id"):
        prof = getattr(user, "profile", None)
        rows.append({
            "user": user,
            "role": getattr(prof, "role", "analyst") if prof else "analyst",
            "profile_email": getattr(prof, "email", "") if prof else "",
        })
    return render(request, "app/manage_users.html", {"rows": rows})


# ---------------- 系统配置 ----------------
def _validate_config_values(values):
    """在写库前校验整组配置，返回错误信息列表。"""
    errors = []

    def _f(key):
        try:
            return float(values.get(key, "0"))
        except (TypeError, ValueError):
            return None

    for domain in ("deepspace", "lamost"):
        keys = (f"{domain}_conf_watch", f"{domain}_conf_alert", f"{domain}_conf_severe")
        if not all(k in values for k in keys):
            continue
        w, a, s = (_f(k) for k in keys)
        if None in (w, a, s) or not (0.0 <= w <= a <= s <= 1.0):
            errors.append(f"{domain} 三级阈值必须满足 0 ≤ watch ≤ alert ≤ severe ≤ 1")

    if "domain_brightness_low" in values and "domain_brightness_high" in values:
        low = _f("domain_brightness_low")
        high = _f("domain_brightness_high")
        if low is None or high is None or not (0 <= low < high <= 255):
            errors.append("域识别亮度阈值必须满足 0 ≤ low < high ≤ 255")
    if "domain_rgb_diff_thresh" in values:
        diff = _f("domain_rgb_diff_thresh")
        if diff is None or not (0 <= diff <= 255):
            errors.append("domain_rgb_diff_thresh 必须在 0~255 之间")

    for key in ("deepspace_imgsz", "lamost_imgsz"):
        if key in values:
            try:
                val = int(values[key])
            except (TypeError, ValueError):
                errors.append(f"{key} 必须是整数")
                continue
            if not (64 <= val <= 4096 and val % 32 == 0):
                errors.append(f"{key} 必须在 64~4096 之间且为 32 的倍数")
    if "max_upload_mb" in values:
        try:
            val = int(values["max_upload_mb"])
        except (TypeError, ValueError):
            errors.append("max_upload_mb 必须是整数")
        else:
            if not (1 <= val <= 200):
                errors.append("max_upload_mb 必须在 1~200 之间")
    if "lamost_bg_sigma" in values:
        v = _f("lamost_bg_sigma")
        if v is None or not (0.1 <= v <= 200):
            errors.append("lamost_bg_sigma 必须在 0.1~200 之间")
    if "lamost_sat_thresh" in values:
        try:
            v = int(values["lamost_sat_thresh"])
            if not (1 <= v <= 255):
                errors.append("lamost_sat_thresh 必须在 1~255 之间")
        except (TypeError, ValueError):
            errors.append("lamost_sat_thresh 必须是整数")
    if "lamost_asinh_k" in values:
        v = _f("lamost_asinh_k")
        if v is None or not (0.1 <= v <= 100):
            errors.append("lamost_asinh_k 必须在 0.1~100 之间")

    return errors


@admin_required
def manage_configs_view(request):
    configs = list(SystemConfig.objects.all().order_by("key"))
    if request.method == "POST":
        new_values = {cfg.key: cfg.value for cfg in configs}
        errors = []
        posted = 0

        for cfg in configs:
            field = f"cfg_{cfg.key}"
            if field not in request.POST:
                continue
            posted += 1
            raw = (request.POST.get(field) or "").strip()
            if cfg.key in BOOL_KEYS:
                new_values[cfg.key] = "true" if raw.lower() in ("true", "1", "yes", "on") else "false"
            elif cfg.key in INT_KEYS:
                try:
                    new_values[cfg.key] = str(int(raw))
                except ValueError:
                    errors.append(f"{cfg.key} 必须是整数")
            elif cfg.key in FLOAT_KEYS:
                try:
                    new_values[cfg.key] = str(float(raw))
                except ValueError:
                    errors.append(f"{cfg.key} 必须是数字")
            else:
                new_values[cfg.key] = raw

        if posted == 0:
            messages.error(request, "没有收到任何配置项")
        elif not errors:
            errors = _validate_config_values(new_values)

        if errors:
            for err in errors:
                messages.error(request, err)
            return redirect("manage_configs")

        changed = []
        with transaction.atomic():
            for cfg in configs:
                val = new_values.get(cfg.key, cfg.value)
                if cfg.value != val:
                    cfg.value = val
                    cfg.updated_by = request.user
                    cfg.save(update_fields=["value", "updated_by", "updated_at"])
                    changed.append(f"{cfg.key}={val}")
        if changed:
            write_log(
                request.user, "manage_config_update",
                target_type="SystemConfig", target_id="",
                detail="; ".join(changed), request=request,
            )
            messages.success(request, f"配置已保存（{len(changed)} 项）")
        else:
            messages.info(request, "配置未发生变化")
        return redirect("manage_configs")

    rows = []
    for cfg in configs:
        rows.append({
            "cfg": cfg,
            "is_bool": cfg.key in BOOL_KEYS,
            "is_num": cfg.key in NUMERIC_KEYS,
            "is_true": str(cfg.value).lower() in ("true", "1", "yes", "on"),
        })
    return render(request, "app/manage_configs.html", {"rows": rows})


# ---------------- 操作日志 ----------------
@admin_required
def manage_logs_view(request):
    qs = OperationLog.objects.select_related("user").all().order_by("-created_at")
    action = request.GET.get("action", "").strip()
    result = request.GET.get("result", "").strip()
    q = request.GET.get("q", "").strip()
    if action:
        qs = qs.filter(action=action)
    if result:
        qs = qs.filter(result=result)
    if q:
        qs = qs.filter(Q(detail__icontains=q) | Q(user__username__icontains=q))

    total = qs.count()
    logs = qs[:300]
    actions = list(
        OperationLog.objects.exclude(action="")
        .values_list("action", flat=True).distinct().order_by("action")
    )
    results = list(
        OperationLog.objects.exclude(result="")
        .values_list("result", flat=True).distinct().order_by("result")
    )
    return render(request, "app/manage_logs.html", {
        "logs": logs,
        "total": total,
        "actions": actions,
        "results": results,
        "filters": {"action": action, "result": result, "q": q},
    })


# ---------------- 模型管理 ----------------
@admin_required
def manage_models_view(request):
    if request.method == "POST":
        action = request.POST.get("action", "")
        mid = request.POST.get("model_id")
        if action == "activate" and mid:
            target = get_object_or_404(ModelMeta, pk=mid)
            if not target.weights_path or not Path(target.weights_path).exists():
                messages.error(request, f"权重文件不存在，无法启用: {target.weights_path}")
                return redirect("manage_models")
            with transaction.atomic():
                ModelMeta.objects.filter(domain=target.domain).exclude(pk=target.pk).update(is_active=False)
                target.is_active = True
                target.save(update_fields=["is_active"])
            # 模型缓存是按 domain 缓存的，切换后必须清掉旧模型，否则仍会用旧权重推理
            from app.services.model_loader import clear_model_cache
            clear_model_cache()
            write_log(
                request.user, "manage_model_activate",
                target_type="ModelMeta", target_id=target.id,
                detail=f"启用模型 {target.name} ({target.domain})", request=request,
            )
            messages.success(request, f"已启用 {target.name}，同域其他模型已停用")
        return redirect("manage_models")

    models = list(ModelMeta.objects.all().order_by("domain", "-is_active", "name"))
    rows = []
    for m in models:
        exists = Path(m.weights_path).exists() if m.weights_path else False
        rows.append({
            "m": m,
            "exists": exists,
            "metrics_text": str(m.metrics)[:200] if m.metrics else "",
        })
    return render(request, "app/manage_models.html", {"rows": rows})


# ---------------- 删除检测记录 ----------------
@admin_required
@require_POST
def record_delete_view(request, pk):
    record = get_object_or_404(DetectionRecord, pk=pk)
    rid = record.id
    files = []
    for field in ("original_image", "processed_image", "result_image"):
        f = getattr(record, field, None)
        if f and getattr(f, "name", ""):
            files.append(f)
    try:
        for f in files:
            try:
                f.delete(save=False)
            except Exception:
                pass
        record.delete()
        write_log(
            request.user, "manage_record_delete",
            target_type="DetectionRecord", target_id=rid,
            detail=f"删除记录 #{rid}", request=request,
        )
        messages.success(request, f"已删除记录 #{rid}")
    except Exception as exc:
        messages.error(request, f"删除失败: {exc}")
    return redirect("record_list")
