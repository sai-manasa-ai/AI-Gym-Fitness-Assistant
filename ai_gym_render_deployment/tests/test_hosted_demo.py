"""Hosted demonstration integration checks using a new temporary database."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from backend.app import create_app
from backend.database import get_db

class HostedDemoTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        # Test-only credentials, not deployed or accepted in a hosted instance.
        self.demo = {"email": "test-evaluator@example.test", "password": "temporary-evaluator-test-123"}
        self.admin = {"email": "test-admin@example.test", "password": "temporary-admin-test-456"}
        env = {"GYM_DEMO_EMAIL": self.demo["email"], "GYM_DEMO_PASSWORD": self.demo["password"],
               "GYM_ADMIN_EMAIL": self.admin["email"], "GYM_ADMIN_PASSWORD": self.admin["password"]}
        with patch.dict(os.environ, env):
            self.app = create_app({
                "DATABASE_PATH": Path(temp.name)/"demo.db",
                "HOSTED_DEMO": True, "TESTING": False, "ALLOW_REGISTRATION": False,
                "CAMERA_ENABLED": False, "PUBLIC_ORIGIN": "https://example.test",
                "SESSION_COOKIE_SECURE": True, "SECRET_KEY": "test-only-secret",
            })
        self.client = self.app.test_client()
        self.base = "https://example.test"

    def login(self, credentials):
        return self.client.post("/api/auth/login", json=credentials, base_url=self.base,
                                headers={"Origin": self.base})

    def test_seeded_accounts_and_protected_admin(self):
        self.assertEqual(self.login(self.demo).status_code, 200)
        self.assertEqual(self.client.get("/api/admin/analytics", base_url=self.base).status_code, 403)
        self.assertEqual(self.login(self.admin).status_code, 200)
        data = self.client.get("/api/admin/analytics", base_url=self.base).json["data"]
        self.assertEqual(data["registered_users"], 2)
        self.assertEqual(data["modules_integrated"], 7)

    def test_registration_disabled(self):
        r = self.client.post("/api/auth/register", json={"name": "Test", "email": "test@example.test", "password": "temporary-test"}, base_url=self.base)
        self.assertEqual(r.status_code, 403)

    def test_secure_cookie_and_cross_origin(self):
        r = self.login(self.demo)
        self.assertIn("Secure", r.headers["Set-Cookie"])
        self.assertIn("HttpOnly", r.headers["Set-Cookie"])
        r = self.client.post("/api/auth/logout", json={}, base_url=self.base, headers={"Origin": "https://unrelated.test"})
        self.assertEqual(r.status_code, 403)

    def test_camera_off_and_synthetic_access(self):
        self.login(self.demo)
        r = self.client.post("/api/gym-trainer/frame", json={}, base_url=self.base)
        self.assertEqual(r.status_code, 403)
        r = self.client.post("/api/performance/analyze", json={"exercise": "bicep_curl", "is_simulated": True, "repetitions": 4}, base_url=self.base)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json["data"]["total_repetitions"], 4)

    def test_fresh_db_and_hosted_notice(self):
        with self.app.app_context():
            count = get_db().execute("SELECT COUNT(*) FROM workout_sessions").fetchone()[0]
            self.assertEqual(count, 0)
        r = self.client.get("/", base_url=self.base)
        self.assertIn(b"Hosted demonstration", r.data)
        self.assertIn(b'data-camera-enabled="false"', r.data)
        self.assertEqual(r.headers["Cache-Control"], "no-store")
