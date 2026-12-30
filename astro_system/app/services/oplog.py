# -*- coding: utf-8 -*-
# 时间 : 2026/12/29 23:26
# 作者 : mcy
# 文件 : oplog.py
# -*- coding: utf-8 -*-
from app.models import OperationLog


def write_log(user, action, target_type="", target_id="", detail="", result="success", request=None):
    ip = None
    if request is not None:
        xff = request.META.get("HTTP_X_FORWARDED_FOR")
        ip = xff.split(",")[0].strip() if xff else request.META.get("REMOTE_ADDR")
    try:
        OperationLog.objects.create(
            user=user if getattr(user, "is_authenticated", False) else None,
            action=action,
            target_type=target_type,
            target_id=str(target_id or ""),
            detail=detail or "",
            ip_address=ip,
            result=result,
        )
    except Exception:
        pass