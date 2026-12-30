# -*- coding: utf-8 -*-
"""角色判断的统一入口（视图、模板上下文处理器共用）。"""


def get_role(user):
    """返回 ``admin`` / ``analyst``，未登录返回 None。"""
    if user is None or not getattr(user, "is_authenticated", False):
        return None
    if user.is_superuser or user.is_staff:
        return "admin"
    profile = getattr(user, "profile", None)
    return getattr(profile, "role", "analyst")


def is_admin(user):
    return get_role(user) == "admin"
