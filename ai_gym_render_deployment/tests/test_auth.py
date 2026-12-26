import unittest
import tempfile

from pathlib import Path

from backend.app import create_app
from backend.database import get_db


class AuthenticationTests(unittest.TestCase):

    def setUp(self):

        self.directory = tempfile.TemporaryDirectory()

        self.addCleanup(self.directory.cleanup)

        self.app = create_app({
            "TESTING": True,
            "SECRET_KEY": "temporary-test-secret",
            "DATABASE_PATH": (
                Path(self.directory.name) / "test.db"
            )
        })

        self.client = self.app.test_client()

        self.credentials = {
            "name": "Test User",
            "email": "test@example.com",
            "password": "TestPassword123"
        }

    def register(self):

        return self.client.post(
            "/api/auth/register",
            json=self.credentials
        )

    def login(self):

        return self.client.post(
            "/api/auth/login",
            json=self.credentials
        )

    def register_and_login(self):

        self.assertEqual(
            self.register().status_code, 201
        )

        self.assertEqual(
            self.login().status_code, 200
        )

    def test_registration(self):

        response = self.register()

        self.assertEqual(response.status_code, 201)

        self.assertEqual(
            response.json["user"]["role"], "user"
        )

    def test_duplicate_registration(self):

        self.register()

        response = self.register()

        self.assertEqual(response.status_code, 400)

    def test_invalid_email(self):

        response = self.client.post(
            "/api/auth/register",
            json={
                **self.credentials,
                "email": "invalid-email"
            }
        )

        self.assertEqual(response.status_code, 400)

    def test_short_password(self):

        response = self.client.post(
            "/api/auth/register",
            json={
                **self.credentials,
                "password": "123"
            }
        )

        self.assertEqual(response.status_code, 400)

    def test_password_hashing(self):

        self.register()

        with self.app.app_context():

            user = get_db().execute(
                "SELECT password_hash FROM users "
                "WHERE email = ?",
                (self.credentials["email"],)
            ).fetchone()

            self.assertIsNotNone(user)

            self.assertNotEqual(
                user["password_hash"],
                self.credentials["password"]
            )

    def test_login(self):

        self.register()

        response = self.login()

        self.assertEqual(response.status_code, 200)

    def test_invalid_password(self):

        self.register()

        response = self.client.post(
            "/api/auth/login",
            json={
                **self.credentials,
                "password": "WrongPassword"
            }
        )

        self.assertEqual(response.status_code, 401)

    def test_protected_endpoint(self):

        response = self.client.get("/api/auth/me")

        self.assertEqual(response.status_code, 401)

    def test_current_user(self):

        self.register_and_login()

        response = self.client.get("/api/auth/me")

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json["user"]["email"],
            self.credentials["email"]
        )

        self.assertNotIn(
            "password_hash",
            response.json["user"]
        )

    def test_default_profile(self):

        self.register_and_login()

        response = self.client.get(
            "/api/auth/profile"
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json["profile"]["fitness_level"],
            "beginner"
        )

    def test_profile_update(self):

        self.register_and_login()

        response = self.client.put(
            "/api/auth/profile",
            json={
                "age": 25,
                "weight_kg": 65,
                "height_cm": 165
            }
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json["profile"]["weight_kg"],
            65
        )

        saved = self.client.get("/api/auth/profile")

        self.assertEqual(
            saved.json["profile"]["weight_kg"], 65
        )

    def test_invalid_profile(self):

        self.register_and_login()

        response = self.client.put(
            "/api/auth/profile",
            json={"weight_kg": -20}
        )

        self.assertEqual(response.status_code, 400)

    def test_unauthorized_profile_update(self):

        response = self.client.put(
            "/api/auth/profile",
            json={"weight_kg": 65}
        )

        self.assertEqual(response.status_code, 401)

    def test_privilege_escalation(self):

        self.register_and_login()

        response = self.client.put(
            "/api/auth/profile",
            json={"role": "admin"}
        )

        self.assertEqual(response.status_code, 400)

        current_user = self.client.get("/api/auth/me")

        self.assertEqual(
            current_user.json["user"]["role"],
            "user"
        )

    def test_logout(self):

        self.register_and_login()

        response = self.client.post(
            "/api/auth/logout",
            json={}
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            self.client.get("/api/auth/me").status_code,
            401
        )

    def test_user_isolation(self):

        self.register_and_login()

        self.client.put(
            "/api/auth/profile",
            json={"weight_kg": 65}
        )

        other_client = self.app.test_client()

        credentials = {
            "name": "Second User",
            "email": "second@example.com",
            "password": "SecondPassword123"
        }

        self.assertEqual(
            other_client.post(
                "/api/auth/register",
                json=credentials
            ).status_code,
            201
        )

        self.assertEqual(
            other_client.post(
                "/api/auth/login",
                json=credentials
            ).status_code,
            200
        )

        response = other_client.get(
            "/api/auth/profile"
        )

        self.assertEqual(response.status_code, 200)

        self.assertIsNone(
            response.json["profile"]["weight_kg"]
        )

        original = self.client.get("/api/auth/profile")

        self.assertEqual(
            original.json["profile"]["weight_kg"], 65
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
