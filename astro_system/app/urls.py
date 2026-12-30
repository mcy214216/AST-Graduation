# -*- coding: utf-8 -*-
# 时间 : 2026/12/29 23:29
# 作者 : mcy
# 文件 : urls.py
# -*- coding: utf-8 -*-
from django.urls import path

from app import views, views_admin

urlpatterns = [
    path("login/", views.login_view, name="login"),
    path("logout/", views.logout_view, name="logout"),
    path("", views.home_view, name="home"),
    path("upload/", views.upload_view, name="upload"),
    path("records/", views.record_list_view, name="record_list"),
    path("records/<int:pk>/", views.record_detail_view, name="record_detail"),
    path("records/<int:pk>/export/", views.record_export_view, name="record_export"),
    path("records/<int:pk>/delete/", views_admin.record_delete_view, name="record_delete"),
    path("alerts/<int:pk>/confirm/", views.alert_confirm_view, name="alert_confirm"),

    path("manage/users/", views_admin.manage_users_view, name="manage_users"),
    path("manage/configs/", views_admin.manage_configs_view, name="manage_configs"),
    path("manage/logs/", views_admin.manage_logs_view, name="manage_logs"),
    path("manage/models/", views_admin.manage_models_view, name="manage_models"),
]
