# -*- coding: utf-8 -*-
# 时间 : 2026/12/29 23:28
# 作者 : mcy
# 文件 : forms.py
# -*- coding: utf-8 -*-
from django import forms


class DetectionUploadForm(forms.Form):
    image = forms.FileField(label="上传图像")
    domain_override = forms.ChoiceField(
        label="检测域",
        choices=[("", "自动识别"), ("deepspace", "DeepSpace 深空域"), ("lamost", "LAMOST 点源域")],
        required=False,
    )
    bg_sigma = forms.FloatField(label="LAMOST 背景 sigma", initial=20.0, required=False)
    sat_thresh = forms.IntegerField(label="LAMOST 饱和阈值", initial=250, required=False)
    asinh_k = forms.FloatField(label="LAMOST asinh k", initial=5.0, required=False)
    denoise = forms.BooleanField(label="LAMOST 轻度去噪", initial=True, required=False)