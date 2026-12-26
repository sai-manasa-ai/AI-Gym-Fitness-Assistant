import unittest

from backend.app import create_app


class FlaskApplicationTests(unittest.TestCase):

    def setUp(self):

        self.app = create_app()

        self.app.config["TESTING"] = True

        self.client = self.app.test_client()

    def test_homepage(self):

        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)

        self.assertIn(
            b"AI Gym",
            response.data
        )

    def test_health_endpoint(self):

        response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json["status"],
            "running"
        )

    def test_database_availability(self):

        response = self.client.get("/api/health")

        self.assertTrue(
            response.json["database_available"]
        )

    def test_database_connection(self):

        response = self.client.get(
            "/api/database/status"
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json["status"],
            "connected"
        )

    def test_database_tables(self):

        response = self.client.get(
            "/api/database/status"
        )

        expected_tables = {
            "workout_sessions",
            "nutrition_logs",
            "smart_gym_logs",
            "habit_attendance",
            "habit_recommendations",
            "gym_buddy_emotion_logs",
            "performance_sessions",
            "recommendation_sessions"
        }

        self.assertTrue(
            expected_tables.issubset(
                response.json["tables"]
            )
        )

    def test_module_count(self):

        response = self.client.get("/api/modules")

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json["total_modules"],
            7
        )

    def test_invalid_endpoint(self):

        response = self.client.get(
            "/api/invalid-endpoint"
        )

        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":

    unittest.main(verbosity=2)
