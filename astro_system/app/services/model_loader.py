# -*- coding: utf-8 -*-
# 时间 : 2026/12/29 17:34
# 作者 : mcy
# 文件 : model_loader.py
# -*- coding: utf-8 -*-
# -*- coding: utf-8 -*-
import sys
import threading
from pathlib import Path

import torch
from django.conf import settings
from ultralytics import YOLO

from app.models import ModelMeta

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE = {}

_PROJECT_ROOT = Path(settings.BASE_DIR)
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import gcema  # noqa: F401
from gcema import GCEMA, GCEMAWrapper  # noqa: F401

# DeepSpace v3 权重保存时模块名是 gcema2，这里统一映射到同一个 v3 实现
sys.modules.setdefault("gcema2", gcema)


def get_active_model_meta(domain: str):
    return ModelMeta.objects.filter(domain=domain, is_active=True).order_by("-created_at").first()


def get_model(domain: str):
    """懒加载并缓存模型，返回 (YOLO, ModelMeta)。"""
    if domain in _MODEL_CACHE:
        return _MODEL_CACHE[domain]

    with _MODEL_LOCK:
        if domain in _MODEL_CACHE:
            return _MODEL_CACHE[domain]

        meta = get_active_model_meta(domain)
        if meta is None:
            raise ValueError(f"未找到可用的 {domain} 模型")
        weights = Path(meta.weights_path)
        if not weights.exists():
            raise FileNotFoundError(f"模型权重不存在: {weights}")

        model = YOLO(str(weights))
        _MODEL_CACHE[domain] = (model, meta)
        return model, meta


def clear_model_cache():
    _MODEL_CACHE.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()