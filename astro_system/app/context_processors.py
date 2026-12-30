# -*- coding: utf-8 -*-
# 时间 : 2026/12/29 23:26
# 作者 : mcy
# 文件 : context_processors.py
# -*- coding: utf-8 -*-
from app.roles import get_role


def user_role(request):
    user = getattr(request, "user", None)
    role = get_role(user)
    return {
        "user_role": role,
        "role_label": {"admin": "管理员", "analyst": "分析员"}.get(role, ""),
        "is_admin_role": role == "admin",
        "is_analyst_role": role == "analyst",
    }
