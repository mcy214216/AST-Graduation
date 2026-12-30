# -*- coding: utf-8 -*-
import csv
from pathlib import Path

from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.http import HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.http import require_POST

from app.forms import DetectionUploadForm
from app.models import AlertItem, DetectionRecord
from app.roles import get_role
from app.services.config import get_int
from app.services.detector import execute_detection
from app.services.oplog import write_log


def login_view(request):
    if request.user.is_authenticated:
        return redirect("home")
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "")
        user = authenticate(request, username=username, password=password)
        if user is not None and user.is_active:
            login(request, user)
            write_log(user, "login", detail=f"用户登录: {username}", request=request)
            return redirect("home")
        return render(request, "app/login.html", {"error": "用户名或密码错误，或账号已停用"})
    return render(request, "app/login.html")


def logout_view(request):
    if request.user.is_authenticated:
        write_log(request.user, "logout", detail="用户登出", request=request)
    logout(request)
    return redirect("login")


@login_required
def home_view(request):
    role = get_role(request.user)
    if role == "admin":
        return redirect("record_list")
    return redirect("upload")


@login_required
def upload_view(request):
    if request.method == "POST":
        form = DetectionUploadForm(request.POST, request.FILES)
        if not form.is_valid():
            return render(request, "app/upload.html", {"form": form})

        uploaded = request.FILES.get("image")
        if uploaded is None:
            return render(request, "app/upload.html", {"form": form, "error": "未选择文件"})

        max_mb = get_int("max_upload_mb", 20)
        if uploaded.size > max_mb * 1024 * 1024:
            write_log(request.user, "upload", detail=f"文件过大: {uploaded.name} ({uploaded.size}B)", result="invalid", request=request)
            return render(request, "app/upload.html", {"form": form, "error": f"文件超过 {max_mb}MB 限制"})

        suffix = Path(uploaded.name).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".fits", ".fit"}:
            write_log(request.user, "upload", detail=f"不支持的文件类型: {uploaded.name}", result="invalid", request=request)
            return render(request, "app/upload.html", {"form": form, "error": "不支持的文件类型"})

        cleaned = form.cleaned_data
        domain_override = cleaned.get("domain_override") or None
        preprocess_override = None
        if domain_override in (None, "", "lamost"):
            preprocess_override = {
                "bg_sigma": cleaned["bg_sigma"] if cleaned.get("bg_sigma") is not None else 20.0,
                "sat_thresh": cleaned["sat_thresh"] if cleaned.get("sat_thresh") is not None else 250,
                "asinh_k": cleaned["asinh_k"] if cleaned.get("asinh_k") is not None else 5.0,
                "denoise": bool(cleaned.get("denoise")),
            }

        record = DetectionRecord(user=request.user, status="failed", domain="unknown")
        record.original_image.save(uploaded.name, uploaded, save=False)
        record.save()

        try:
            execute_detection(
                record,
                domain_override=domain_override,
                preprocess_override=preprocess_override,
                request=request,
            )
        except Exception as exc:
            # 兜底：任何未预期异常都应落成可见的失败记录，而不是 500 页面
            record.status = "failed"
            record.error_message = f"检测流程异常: {exc}"
            record.save(update_fields=["status", "error_message"])

        write_log(
            request.user, "detect", target_type="DetectionRecord", target_id=record.id,
            detail=f"检测 {uploaded.name}: domain={record.domain}, status={record.status}, alerts={record.n_alerts}",
            result=record.status, request=request,
        )
        if record.status == "success":
            messages.success(request, "检测已完成，可在下方查看结果与告警。")
        else:
            messages.error(request, f"检测未成功: {record.error_message[:300]}")
        return redirect("record_detail", pk=record.id)

    return render(request, "app/upload.html", {"form": DetectionUploadForm()})


@login_required
def record_list_view(request):
    role = get_role(request.user)
    qs = DetectionRecord.objects.select_related("user").all()
    if role != "admin":
        qs = qs.filter(user=request.user)

    domain = request.GET.get("domain", "")
    status = request.GET.get("status", "")
    level = request.GET.get("level", "")
    if domain:
        qs = qs.filter(domain=domain)
    if status:
        qs = qs.filter(status=status)
    if level:
        qs = qs.filter(max_level=level)

    return render(request, "app/record_list.html", {
        "records": qs[:200],
        "filters": {"domain": domain, "status": status, "level": level},
    })


@login_required
def record_detail_view(request, pk):
    role = get_role(request.user)
    record = get_object_or_404(DetectionRecord.objects.select_related("user"), pk=pk)
    if role != "admin" and record.user_id != request.user.id:
        return HttpResponse("无权限查看该记录", status=403)

    alerts = record.alerts.select_related("confirmed_by").all().order_by("-confidence")
    return render(request, "app/record_detail.html", {
        "record": record,
        "alerts": alerts,
    })


@login_required
@require_POST
def alert_confirm_view(request, pk):
    alert = get_object_or_404(AlertItem, pk=pk)
    role = get_role(request.user)
    if role != "admin" and alert.record.user_id != request.user.id:
        return HttpResponse("无权限操作", status=403)

    remark = request.POST.get("remark", "").strip()
    alert.is_confirmed = True
    alert.confirmed_by = request.user
    alert.confirmed_at = timezone.now()
    if remark:
        alert.remark = remark
    alert.save()
    write_log(request.user, "confirm_alert", target_type="AlertItem", target_id=alert.id,
              detail=f"确认告警 record={alert.record_id} level={alert.level} conf={alert.confidence:.3f}",
              request=request)
    messages.success(request, "告警已确认")
    return redirect("record_detail", pk=alert.record_id)


@login_required
def record_export_view(request, pk):
    role = get_role(request.user)
    record = get_object_or_404(DetectionRecord.objects.select_related("user"), pk=pk)
    if role != "admin" and record.user_id != request.user.id:
        return HttpResponse("无权限", status=403)

    fmt = request.GET.get("format", "csv").lower()
    alerts = list(record.alerts.all().order_by("-confidence"))

    if fmt == "json":
        data = {
            "id": record.id,
            "user": record.user.username if record.user else "",
            "domain": record.domain,
            "domain_auto": record.domain_auto,
            "domain_overridden": record.domain_overridden,
            "model": record.model_name,
            "model_version": record.model_version,
            "imgsz": record.imgsz,
            "status": record.status,
            "error": record.error_message,
            "n_objects": record.n_objects,
            "n_alerts": record.n_alerts,
            "max_level": record.max_level,
            "conf_watch": record.conf_watch,
            "conf_alert": record.conf_alert,
            "conf_severe": record.conf_severe,
            "elapsed_ms": record.elapsed_ms,
            "preprocess_params": record.preprocess_params,
            "created_at": record.created_at.isoformat() if record.created_at else "",
            "alerts": [
                {
                    "id": a.id,
                    "bbox": [a.bbox_x1, a.bbox_y1, a.bbox_x2, a.bbox_y2],
                    "confidence": a.confidence,
                    "snr": a.snr,
                    "size_px": a.size_px,
                    "contrast": a.contrast,
                    "is_weak": a.is_weak,
                    "level": a.level,
                    "is_confirmed": a.is_confirmed,
                    "confirmed_by": a.confirmed_by.username if a.confirmed_by else "",
                    "confirmed_at": a.confirmed_at.isoformat() if a.confirmed_at else "",
                    "remark": a.remark,
                }
                for a in alerts
            ],
        }
        resp = JsonResponse(data, json_dumps_params={"ensure_ascii": False, "indent": 2})
        resp["Content-Disposition"] = f'attachment; filename="record_{record.id}.json"'
        return resp

    response = HttpResponse(content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = f'attachment; filename="record_{record.id}.csv"'
    response.write("\ufeff")  # 让 Excel 正确识别 UTF-8 中文
    writer = csv.writer(response)
    writer.writerow(["record_id", "domain", "model", "imgsz", "status", "max_level", "n_objects", "n_alerts", "elapsed_ms", "created_at"])
    writer.writerow([record.id, record.domain, record.model_name, record.imgsz, record.status,
                     record.max_level, record.n_objects, record.n_alerts, record.elapsed_ms, record.created_at])
    writer.writerow([])
    writer.writerow(["alert_id", "level", "confidence", "snr", "size_px", "contrast", "is_weak",
                     "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "is_confirmed",
                     "confirmed_by", "confirmed_at", "remark"])
    for a in alerts:
        writer.writerow([a.id, a.level, f"{a.confidence:.4f}", a.snr, a.size_px, a.contrast,
                         int(a.is_weak), a.bbox_x1, a.bbox_y1, a.bbox_x2, a.bbox_y2,
                         int(a.is_confirmed), a.confirmed_by.username if a.confirmed_by else "",
                         a.confirmed_at.isoformat() if a.confirmed_at else "", a.remark])
    write_log(request.user, "export", target_type="DetectionRecord", target_id=record.id,
              detail=f"导出 {fmt}", request=request)
    return response
