"""Frontend delivery checks using Flask's local test client."""
import tempfile
import unittest
from pathlib import Path
from backend.app import create_app


class FrontendDeliveryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.app = create_app({
            "TESTING": True,
            "SECRET_KEY": "temporary-frontend-test-key",
            "DATABASE_PATH": Path(directory.name) / "frontend-test.db",
        })
        self.client = self.app.test_client()

    def test_frontend_template(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"AI Gym", response.data)
        self.assertIn(b'id="auth-form"', response.data)
        self.assertIn(b'id="navigation"', response.data)

    def test_stylesheet(self):
        with self.client.get("/static/css/gym_portal.css") as response:
            self.assertEqual(response.status_code, 200)
            self.assertIn(b".module-grid", response.data)

    def test_javascript(self):
        with self.client.get("/static/js/gym_portal.js") as response:
            self.assertEqual(response.status_code, 200)
            for route in (b"gym-trainer/frame", b"dietician/chat", b"smart-gym/simulate",
                          b"habit-tracker/predict", b"gym-buddy/chat", b"performance/analyze",
                          b"recommender/recommend", b"admin/analytics"):
                self.assertIn(route, response.data)

    def test_admin_still_protected(self):
        self.assertEqual(self.client.get("/api/admin/analytics").status_code, 401)


if __name__ == "__main__":
    unittest.main(verbosity=2)
