# -*- coding: utf-8 -*-
"""系统关键流程的自动化测试。

运行：python manage.py test app
测试使用 Django 临时测试库与临时 MEDIA_ROOT，不会改动真实检测记录。
"""
import json
import shutil
import uuid
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from django.contrib.auth import get_user_model
from django.core import mail
from django.core.files.base import ContentFile
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse

from app.models import (
    AlertItem,
    DetectionRecord,
    ModelMeta,
    OperationLog,
    SystemConfig,
    UserProfile,
)
from app.services.detector import _level_for_conf, execute_detection
from app.services.domain import detect_domain
from app.services.notify import notify_detection_alerts
from app.services.preprocess import preprocess_lamost

User = get_user_model()
_PASSWORD = "StrongPassw0rd!2026"
_ADMIN_EMAIL = "admin_test@test.local"
# 测试临时文件放在工作区 .scratch 下（部分受限环境里系统 TEMP 不可写）。
_TEST_TMP_ROOT = Path(__file__).resolve().parents[2] / ".scratch" / "test_tmp"


def _make_temp_dir(prefix):
    """不用 tempfile.mkdtemp（它在 Windows 受限环境下创建的目录不可写）。"""
    _TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)
    path = _TEST_TMP_ROOT / f"{prefix}{uuid.uuid4().hex[:10]}"
    path.mkdir()
    return path


class SiteTestCase(TestCase):
    """所有用例共享的测试数据与临时媒体目录。"""

    @classmethod
    def setUpClass(cls):
        cls._media_dir = _make_temp_dir("media_")
        cls._media_override = override_settings(MEDIA_ROOT=str(cls._media_dir))
        cls._media_override.enable()
        super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        cls._media_override.disable()
        shutil.rmtree(cls._media_dir, ignore_errors=True)

    @classmethod
    def setUpTestData(cls):
        cls.admin = User.objects.create_user(
            username="admin_test", email=_ADMIN_EMAIL, password=_PASSWORD
        )
        cls.admin.is_staff = True
        cls.admin.is_superuser = True
        cls.admin.save()
        UserProfile.objects.create(user=cls.admin, role="admin", email=_ADMIN_EMAIL)

        cls.analyst = User.objects.create_user(
            username="analyst_test", email="analyst_test@test.local", password=_PASSWORD
        )
        UserProfile.objects.create(
            user=cls.analyst, role="analyst", email="analyst_test@test.local"
        )

        cls.other = User.objects.create_user(
            username="other_test", email="other_test@test.local", password=_PASSWORD
        )
        UserProfile.objects.create(
            user=cls.other, role="analyst", email="other_test@test.local"
        )

    def login_admin(self):
        self.client.force_login(self.admin)

    def login_analyst(self):
        self.client.force_login(self.analyst)


class AdminAccessTests(SiteTestCase):
    def test_admin_pages_open_for_admin(self):
        self.login_admin()
        for name in ("manage_users", "manage_configs", "manage_models", "manage_logs"):
            resp = self.client.get(reverse(name))
            self.assertEqual(resp.status_code, 200, name)

    def test_admin_pages_forbidden_for_analyst(self):
        self.login_analyst()
        for name in ("manage_users", "manage_configs", "manage_models", "manage_logs"):
            resp = self.client.get(reverse(name))
            self.assertEqual(resp.status_code, 403, name)

    def test_admin_pages_redirect_anonymous_to_login(self):
        resp = self.client.get(reverse("manage_users"))
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/login/", resp["Location"])


class AdminUserManagementTests(SiteTestCase):
    def test_create_user(self):
        self.login_admin()
        resp = self.client.post(reverse("manage_users"), {
            "action": "create",
            "username": "new_user",
            "password": "NewUserPassw0rd!2026",
            "email": "new_user@test.local",
            "role": "analyst",
        })
        self.assertEqual(resp.status_code, 302)
        user = User.objects.get(username="new_user")
        self.assertFalse(user.is_staff)
        self.assertTrue(user.check_password("NewUserPassw0rd!2026"))
        self.assertEqual(user.profile.role, "analyst")
        self.assertTrue(
            OperationLog.objects.filter(
                action="manage_user_create", target_id=str(user.id)
            ).exists()
        )

    def test_create_admin_sets_staff_flag(self):
        self.login_admin()
        self.client.post(reverse("manage_users"), {
            "action": "create",
            "username": "new_admin",
            "password": "NewAdminPassw0rd!2026",
            "email": "new_admin@test.local",
            "role": "admin",
        })
        user = User.objects.get(username="new_admin")
        self.assertTrue(user.is_staff)
        self.assertFalse(user.is_superuser)
        self.assertEqual(user.profile.role, "admin")

    def test_duplicate_username_rejected(self):
        self.login_admin()
        resp = self.client.post(reverse("manage_users"), {
            "action": "create",
            "username": self.analyst.username,
            "password": "AnotherPassw0rd!2026",
            "role": "analyst",
        }, follow=True)
        self.assertContains(resp, "用户名已存在")
        self.assertEqual(User.objects.filter(username=self.analyst.username).count(), 1)

    def test_weak_password_rejected(self):
        self.login_admin()
        resp = self.client.post(reverse("manage_users"), {
            "action": "create",
            "username": "weak_user",
            "password": "123",
            "role": "analyst",
        }, follow=True)
        self.assertContains(resp, "密码至少 6 位")
        self.assertFalse(User.objects.filter(username="weak_user").exists())

    def test_toggle_active_and_reset_password(self):
        self.login_admin()
        self.client.post(reverse("manage_users"), {
            "action": "toggle_active", "user_id": self.other.id,
        })
        self.other.refresh_from_db()
        self.assertFalse(self.other.is_active)

        self.client.post(reverse("manage_users"), {
            "action": "reset_password",
            "user_id": self.other.id,
            "new_password": "ResetPassword!2026",
        })
        self.other.refresh_from_db()
        self.assertTrue(self.other.check_password("ResetPassword!2026"))
        self.assertTrue(
            OperationLog.objects.filter(action="manage_user_reset_password").exists()
        )

    def test_set_role_and_self_demotion_protection(self):
        self.login_admin()
        self.client.post(reverse("manage_users"), {
            "action": "set_role", "user_id": self.other.id, "role": "admin",
        })
        self.other.refresh_from_db()
        self.assertEqual(self.other.profile.role, "admin")
        self.assertTrue(self.other.is_staff)

        resp = self.client.post(reverse("manage_users"), {
            "action": "set_role", "user_id": self.admin.id, "role": "analyst",
        }, follow=True)
        self.assertContains(resp, "不能把")
        self.assertContains(resp, "降级为分析员")
        self.assertEqual(self.admin.profile.role, "admin")

    def test_analyst_cannot_create_user(self):
        self.login_analyst()
        resp = self.client.post(reverse("manage_users"), {
            "action": "create", "username": "hacker", "password": "HackerPassw0rd!2026",
        })
        self.assertEqual(resp.status_code, 403)
        self.assertFalse(User.objects.filter(username="hacker").exists())


class AdminConfigTests(SiteTestCase):
    @classmethod
    def setUpTestData(cls):
        super().setUpTestData()
        for key, value in (
            ("lamost_conf_watch", "0.20"),
            ("lamost_conf_alert", "0.30"),
            ("lamost_conf_severe", "0.50"),
            ("lamost_imgsz", "1024"),
        ):
            SystemConfig.objects.create(key=key, value=value)

    def _cfg(self, key):
        return SystemConfig.objects.get(key=key).value

    def test_invalid_threshold_order_is_rejected(self):
        self.login_admin()
        resp = self.client.post(reverse("manage_configs"), {
            "cfg_lamost_conf_watch": "0.60",
            "cfg_lamost_conf_alert": "0.30",
            "cfg_lamost_conf_severe": "0.50",
            "cfg_lamost_imgsz": "1024",
        }, follow=True)
        self.assertContains(resp, "三级阈值必须满足")
        self.assertEqual(self._cfg("lamost_conf_watch"), "0.20")

    def test_valid_thresholds_saved_and_logged(self):
        self.login_admin()
        resp = self.client.post(reverse("manage_configs"), {
            "cfg_lamost_conf_watch": "0.22",
            "cfg_lamost_conf_alert": "0.31",
            "cfg_lamost_conf_severe": "0.49",
            "cfg_lamost_imgsz": "1024",
        })
        self.assertEqual(resp.status_code, 302)
        self.assertEqual(self._cfg("lamost_conf_watch"), "0.22")
        self.assertEqual(self._cfg("lamost_conf_alert"), "0.31")
        self.assertEqual(self._cfg("lamost_conf_severe"), "0.49")
        self.assertTrue(OperationLog.objects.filter(action="manage_config_update").exists())

    def test_invalid_imgsz_is_rejected(self):
        self.login_admin()
        resp = self.client.post(reverse("manage_configs"), {
            "cfg_lamost_conf_watch": "0.20",
            "cfg_lamost_conf_alert": "0.30",
            "cfg_lamost_conf_severe": "0.50",
            "cfg_lamost_imgsz": "1000",
        }, follow=True)
        self.assertContains(resp, "32 的倍数")
        self.assertEqual(self._cfg("lamost_imgsz"), "1024")

    def test_non_numeric_value_is_rejected(self):
        self.login_admin()
        resp = self.client.post(reverse("manage_configs"), {
            "cfg_lamost_conf_watch": "abc",
            "cfg_lamost_conf_alert": "0.30",
            "cfg_lamost_conf_severe": "0.50",
            "cfg_lamost_imgsz": "1024",
        }, follow=True)
        self.assertContains(resp, "必须是数字")
        self.assertEqual(self._cfg("lamost_conf_watch"), "0.20")


class AdminModelTests(SiteTestCase):
    def test_activate_model_switches_domain_and_clears_cache(self):
        tmp = _make_temp_dir("weights_")
        try:
            w1 = Path(tmp) / "a.pt"
            w2 = Path(tmp) / "b.pt"
            w1.write_bytes(b"a")
            w2.write_bytes(b"b")
            m1 = ModelMeta.objects.create(
                name="m1", domain="deepspace", weights_path=str(w1), is_active=True
            )
            m2 = ModelMeta.objects.create(
                name="m2", domain="deepspace", weights_path=str(w2), is_active=False
            )
            self.login_admin()
            with patch("app.services.model_loader.clear_model_cache") as clear:
                resp = self.client.post(
                    reverse("manage_models"),
                    {"action": "activate", "model_id": m2.id},
                )
            self.assertEqual(resp.status_code, 302)
            m1.refresh_from_db()
            m2.refresh_from_db()
            self.assertFalse(m1.is_active)
            self.assertTrue(m2.is_active)
            clear.assert_called_once()
            self.assertTrue(
                OperationLog.objects.filter(action="manage_model_activate").exists()
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_activate_model_without_weights_is_rejected(self):
        m = ModelMeta.objects.create(
            name="m_missing", domain="deepspace",
            weights_path=r"D:\definitely\missing\weights.pt", is_active=False,
        )
        self.login_admin()
        resp = self.client.post(
            reverse("manage_models"), {"action": "activate", "model_id": m.id},
            follow=True,
        )
        self.assertContains(resp, "权重文件不存在")
        m.refresh_from_db()
        self.assertFalse(m.is_active)


class RecordFlowTests(SiteTestCase):
    def _make_record(self, user=None):
        record = DetectionRecord.objects.create(
            user=user or self.analyst,
            domain="deepspace", status="success", model_name="m_test",
            imgsz=640, n_objects=1, n_alerts=1, max_level="severe", elapsed_ms=120,
        )
        record.original_image.save(
            "test_original.jpg", ContentFile(b"original-bytes"), save=True
        )
        return record

    def _make_alert(self, record, **extra):
        data = dict(
            record=record, bbox_x1=1, bbox_y1=2, bbox_x2=8, bbox_y2=9,
            confidence=0.8, snr=4.2, size_px=7, contrast=0.3,
            is_weak=True, level="severe",
        )
        data.update(extra)
        return AlertItem.objects.create(**data)

    def test_record_detail_ownership(self):
        record = self._make_record()
        self.client.force_login(self.other)
        self.assertEqual(
            self.client.get(reverse("record_detail", args=[record.id])).status_code, 403
        )
        self.login_analyst()
        self.assertEqual(
            self.client.get(reverse("record_detail", args=[record.id])).status_code, 200
        )
        self.client.force_login(self.admin)
        self.assertEqual(
            self.client.get(reverse("record_detail", args=[record.id])).status_code, 200
        )

    def test_alert_confirm_flow(self):
        record = self._make_record()
        alert = self._make_alert(record)
        self.login_analyst()
        resp = self.client.post(
            reverse("alert_confirm", args=[alert.id]), {"remark": "人工确认"},
            follow=True,
        )
        self.assertEqual(resp.status_code, 200)
        alert.refresh_from_db()
        self.assertTrue(alert.is_confirmed)
        self.assertEqual(alert.confirmed_by_id, self.analyst.id)
        self.assertEqual(alert.remark, "人工确认")
        self.assertContains(resp, "告警已确认")
        self.assertTrue(OperationLog.objects.filter(action="confirm_alert").exists())

    def test_other_analyst_cannot_confirm_alert(self):
        record = self._make_record()
        alert = self._make_alert(record)
        self.client.force_login(self.other)
        resp = self.client.post(reverse("alert_confirm", args=[alert.id]))
        self.assertEqual(resp.status_code, 403)
        alert.refresh_from_db()
        self.assertFalse(alert.is_confirmed)

    def test_record_export_json_and_csv(self):
        record = self._make_record()
        alert = self._make_alert(record)
        self.login_analyst()

        resp = self.client.get(
            reverse("record_export", args=[record.id]) + "?format=json"
        )
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.content.decode("utf-8"))
        self.assertEqual(data["id"], record.id)
        self.assertEqual(len(data["alerts"]), 1)
        self.assertEqual(data["alerts"][0]["id"], alert.id)
        self.assertEqual(data["alerts"][0]["level"], "severe")
        self.assertIn("confirmed_at", data["alerts"][0])

        resp = self.client.get(
            reverse("record_export", args=[record.id]) + "?format=csv"
        )
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.content.startswith(b"\xef\xbb\xbf"))  # UTF-8 BOM
        text = resp.content.decode("utf-8-sig")
        self.assertIn("alert_id", text)
        self.assertIn(str(alert.id), text)

        self.client.force_login(self.other)
        self.assertEqual(
            self.client.get(reverse("record_export", args=[record.id])).status_code, 403
        )

    def test_admin_delete_record_and_files(self):
        record = self._make_record()
        record.processed_image.save("test_processed.jpg", ContentFile(b"p"), save=True)
        alert = self._make_alert(record)
        raw_path = Path(record.original_image.path)
        processed_path = Path(record.processed_image.path)
        rid = record.id

        self.login_analyst()
        resp = self.client.post(reverse("record_delete", args=[record.id]))
        self.assertEqual(resp.status_code, 403)
        self.assertTrue(DetectionRecord.objects.filter(pk=record.id).exists())

        self.login_admin()
        self.assertEqual(
            self.client.get(reverse("record_delete", args=[record.id])).status_code, 405
        )
        resp = self.client.post(
            reverse("record_delete", args=[record.id]), follow=True
        )
        self.assertEqual(resp.status_code, 200)
        self.assertFalse(DetectionRecord.objects.filter(pk=record.id).exists())
        self.assertFalse(AlertItem.objects.filter(pk=alert.id).exists())
        self.assertFalse(raw_path.exists())
        self.assertFalse(processed_path.exists())
        self.assertTrue(
            OperationLog.objects.filter(
                action="manage_record_delete", target_id=str(rid)
            ).exists()
        )


@override_settings(EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend")
class NotifyTests(SiteTestCase):
    @classmethod
    def setUpTestData(cls):
        super().setUpTestData()
        SystemConfig.objects.create(key="email_enabled", value="true")
        SystemConfig.objects.create(key="email_only_severe", value="true")

    def _record(self, max_level="severe", n_alerts=1):
        return DetectionRecord.objects.create(
            user=self.analyst, domain="deepspace", status="success",
            model_name="m_test", n_objects=1, n_alerts=n_alerts,
            max_level=max_level, elapsed_ms=100,
        )

    def test_severe_alert_sends_email_and_logs(self):
        record = self._record()
        sent = notify_detection_alerts(record)
        self.assertEqual(sent, 1)
        self.assertEqual(len(mail.outbox), 1)
        self.assertIn(_ADMIN_EMAIL, mail.outbox[0].to)
        self.assertIn("记录#", mail.outbox[0].subject)
        self.assertTrue(
            OperationLog.objects.filter(
                action="email_notify", result="success",
                target_id=str(record.id),
            ).exists()
        )

    def test_non_severe_not_sent_when_only_severe_enabled(self):
        record = self._record(max_level="alert")
        sent = notify_detection_alerts(record)
        self.assertEqual(sent, 0)
        self.assertEqual(len(mail.outbox), 0)

    def test_disabled_email_switch(self):
        SystemConfig.objects.filter(key="email_enabled").update(value="false")
        record = self._record()
        self.assertEqual(notify_detection_alerts(record), 0)
        self.assertEqual(len(mail.outbox), 0)

    def test_smtp_failure_is_logged_not_raised(self):
        record = self._record()
        with patch("app.services.notify.send_mail", side_effect=RuntimeError("smtp down")):
            sent = notify_detection_alerts(record)
        self.assertEqual(sent, 0)
        log = OperationLog.objects.filter(
            action="email_notify", target_id=str(record.id)
        ).first()
        self.assertIsNotNone(log)
        self.assertEqual(log.result, "failed")
        self.assertIn("smtp down", log.detail)


class UploadViewTests(SiteTestCase):
    def test_upload_creates_record_and_calls_detection_with_request(self):
        self.login_analyst()
        image = SimpleUploadedFile(
            "sample.jpg", b"not-a-real-jpeg-but-form-accepts", content_type="image/jpeg"
        )
        with patch("app.views.execute_detection") as execute:
            resp = self.client.post(reverse("upload"), {
                "image": image,
                "domain_override": "lamost",
                "bg_sigma": "25.0",
                "sat_thresh": "250",
                "asinh_k": "5.0",
                "denoise": "on",
            })
        self.assertEqual(resp.status_code, 302)
        record = DetectionRecord.objects.order_by("-id").first()
        self.assertIsNotNone(record)
        self.assertEqual(record.user_id, self.analyst.id)
        self.assertTrue(record.original_image.name.endswith(".jpg"))
        execute.assert_called_once()
        _, kwargs = execute.call_args
        self.assertEqual(kwargs["domain_override"], "lamost")
        self.assertEqual(kwargs["preprocess_override"]["bg_sigma"], 25.0)
        self.assertIsNotNone(kwargs["request"])

    def test_unsupported_suffix_rejected(self):
        self.login_analyst()
        image = SimpleUploadedFile("bad.exe", b"MZ", content_type="application/octet-stream")
        resp = self.client.post(reverse("upload"), {"image": image})
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "不支持的文件类型")
        self.assertEqual(DetectionRecord.objects.count(), 0)

    def test_oversized_file_rejected(self):
        SystemConfig.objects.create(key="max_upload_mb", value="1")
        self.login_analyst()
        image = SimpleUploadedFile(
            "big.jpg", b"x" * (1024 * 1024 + 10), content_type="image/jpeg"
        )
        resp = self.client.post(reverse("upload"), {"image": image})
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "文件超过 1MB 限制")
        self.assertEqual(DetectionRecord.objects.count(), 0)
        self.assertTrue(
            OperationLog.objects.filter(action="upload", result="invalid").exists()
        )


class ServiceSmokeTests(TestCase):
    def test_alert_levels(self):
        self.assertEqual(_level_for_conf(0.19, 0.20, 0.30, 0.50), "")
        self.assertEqual(_level_for_conf(0.20, 0.20, 0.30, 0.50), "watch")
        self.assertEqual(_level_for_conf(0.30, 0.20, 0.30, 0.50), "alert")
        self.assertEqual(_level_for_conf(0.50, 0.20, 0.30, 0.50), "severe")

    def test_detect_domain_brightness_heuristic(self):
        tmp = _make_temp_dir("domain_")
        try:
            dark = Path(tmp) / "dark.png"
            bright = Path(tmp) / "bright.png"
            mid = Path(tmp) / "mid.png"
            cv2.imwrite(str(dark), np.zeros((32, 32, 3), dtype=np.uint8))
            cv2.imwrite(str(bright), np.full((32, 32, 3), 128, dtype=np.uint8))
            # 中间值且三通道相同 => unknown
            cv2.imwrite(str(mid), np.full((32, 32, 3), 80, dtype=np.uint8))
            self.assertEqual(detect_domain(dark)[0], "deepspace")
            self.assertEqual(detect_domain(bright)[0], "lamost")
            self.assertEqual(detect_domain(mid)[0], "unknown")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_preprocess_lamost_output_shape_and_dtype(self):
        rng = np.random.default_rng(42)
        gray = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
        out = preprocess_lamost(gray, bg_sigma=5.0, denoise=True, sat_thresh=250, asinh_k=5.0)
        self.assertEqual(out.shape, gray.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreaterEqual(int(out.min()), 0)
        self.assertLessEqual(int(out.max()), 255)


class _FakeTensor:
    def __init__(self, arr):
        self._arr = arr

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class _FakeBoxes:
    def __init__(self):
        self.xyxy = _FakeTensor(np.array([[10.0, 10.0, 30.0, 30.0]]))
        self.conf = _FakeTensor(np.array([0.6]))

    def __len__(self):
        return 1


class _FakeResult:
    boxes = _FakeBoxes()


class _FakeModel:
    def __init__(self):
        self.last_kwargs = None

    def predict(self, **kwargs):
        self.last_kwargs = kwargs
        return [_FakeResult()]


class DetectorFlowTests(SiteTestCase):
    def test_execute_detection_uses_config_imgsz_and_calls_notify(self):
        SystemConfig.objects.create(key="deepspace_imgsz", value="320")
        image_path = self._media_dir / "dark.png"
        cv2.imwrite(str(image_path), np.zeros((64, 64, 3), dtype=np.uint8))
        record = DetectionRecord(user=self.analyst, status="failed", domain="unknown")
        record.original_image.save("dark.png", ContentFile(image_path.read_bytes()), save=False)
        record.save()

        fake_model = _FakeModel()
        meta = type("Meta", (), {"name": "m_fake", "imgsz": 640})()
        with patch("app.services.detector.get_model", return_value=(fake_model, meta)), \
                patch("app.services.notify.notify_detection_alerts") as notify:
            execute_detection(record)

        record.refresh_from_db()
        self.assertEqual(record.status, "success")
        self.assertEqual(record.domain, "deepspace")
        self.assertEqual(record.imgsz, 320)
        self.assertEqual(fake_model.last_kwargs["imgsz"], 320)
        self.assertEqual(record.n_objects, 1)
        self.assertEqual(record.n_alerts, 1)
        self.assertEqual(record.max_level, "severe")
        self.assertTrue(record.alerts.exists())
        notify.assert_called_once()
        self.assertEqual(notify.call_args.args[0].pk, record.pk)

    def test_notify_exception_does_not_break_detection(self):
        SystemConfig.objects.create(key="deepspace_imgsz", value="320")
        image_path = self._media_dir / "dark2.png"
        cv2.imwrite(str(image_path), np.zeros((64, 64, 3), dtype=np.uint8))
        record = DetectionRecord(user=self.analyst, status="failed", domain="unknown")
        record.original_image.save("dark2.png", ContentFile(image_path.read_bytes()), save=False)
        record.save()
        meta = type("Meta", (), {"name": "m_fake", "imgsz": 640})()
        with patch("app.services.detector.get_model", return_value=(_FakeModel(), meta)), \
                patch("app.services.notify.notify_detection_alerts", side_effect=RuntimeError("boom")):
            execute_detection(record)
        record.refresh_from_db()
        self.assertEqual(record.status, "success")
