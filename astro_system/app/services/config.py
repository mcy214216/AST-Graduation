# -*- coding: utf-8 -*-
# 时间 : 2026/12/29 17:34
# 作者 : mcy
# 文件 : config.py
# -*- coding: utf-8 -*-
from app.models import SystemConfig

_DEFAULTS = {
    "deepspace_imgsz": 640,
    "lamost_imgsz": 1024,
    "domain_rgb_diff_thresh": 8.0,
    "domain_brightness_low": 60.0,
    "domain_brightness_high": 100.0,
    "lamost_bg_sigma": 20.0,
    "lamost_denoise": "true",
    "lamost_sat_thresh": 250,
    "lamost_asinh_k": 5.0,
}


def get_config(key, default=None, cast=str):
    obj = SystemConfig.objects.filter(key=key).first()
    if obj is None:
        if default is not None:
            return cast(default)
        if key in _DEFAULTS:
            return cast(_DEFAULTS[key])
        return None
    return cast(obj.value)


def get_float(key, default=0.0):
    return get_config(key, default, float)


def get_int(key, default=0):
    return get_config(key, default, int)


def get_bool(key, default=False):
    v = get_config(key, str(default).lower(), str)
    return str(v).lower() in ("true", "1", "yes", "on")


def get_str(key, default=""):
    return get_config(key, default, str)