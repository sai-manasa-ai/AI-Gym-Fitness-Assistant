"""Integration checks use a fresh temporary SQLite database, not real records."""
import tempfile
import unittest
from pathlib import Path

from backend.app import create_app
from backend.database import get_db


class ModuleAPITests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.app = create_app({"TESTING": True, "SECRET_KEY": "temporary-testing-key",
                               "DATABASE_PATH": Path(directory.name) / "api-test.db"})
        self.client = self.app.test_client()
        self.credentials = {"name": "API Test", "email": "api-test@example.com", "password": "TestPassword123"}

    def login(self, client=None, credentials=None):
        client = client or self.client
        credentials = credentials or self.credentials
        self.assertEqual(client.post("/api/auth/register", json=credentials).status_code, 201)
        response = client.post("/api/auth/login", json=credentials)
        self.assertEqual(response.status_code, 200)
        return response.json["user"]["user_id"]

    def post(self, path, payload, status=200):
        response = self.client.post("/api/" + path, json=payload)
        self.assertEqual(response.status_code, status, response.get_data(as_text=True))
        return response.json["data"]

    def get(self, path):
        response = self.client.get("/api/" + path)
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        return response.json["data"]

    def test_01_api_catalog(self):
        response = self.client.get("/api/modules")
        self.assertEqual(response.json["total_modules"], 7)
        self.assertTrue(all(m["api_integrated"] for m in response.json["modules"]))

    def test_02_new_database(self):
        with self.app.app_context():
            tables = {x[0] for x in get_db().execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertTrue({"users", "user_profiles", "workout_sessions", "nutrition_logs", "smart_gym_logs",
                         "habit_attendance", "habit_recommendations", "gym_buddy_emotion_logs", "performance_sessions",
                         "recommendation_sessions"}.issubset(tables))

    def test_03_protected_routes(self):
        paths = ["gym-trainer/sessions", "dietician/foods", "smart-gym/history", "habit-tracker/history",
                 "gym-buddy/history", "performance/history", "recommender/history", "admin/analytics"]
        for path in paths:
            with self.subTest(path=path):
                self.assertEqual(self.client.get("/api/" + path).status_code, 401)

    def test_04_invalid_json(self):
        self.login()
        r = self.client.post("/api/gym-trainer/plan", data="wrong")
        self.assertEqual(r.status_code, 415)
        r = self.client.post("/api/gym-trainer/plan", json=[])
        self.assertEqual(r.status_code, 400)

    def test_05_spoofed_identity(self):
        self.login()
        r = self.client.post("/api/gym-trainer/sessions", json={"user_id": "victim"})
        self.assertEqual(r.status_code, 400)

    def test_06_cross_origin(self):
        self.login()
        r = self.client.post("/api/gym-trainer/plan", json={}, headers={"Origin": "https://example.invalid"})
        self.assertEqual(r.status_code, 403)

    def test_07_trainer_plan(self):
        self.login()
        result = self.post("gym-trainer/plan", {"available_minutes": 30})
        self.assertTrue(result["workout_plan"])

    def test_08_trainer_angle_analysis(self):
        self.login()
        points = {"shoulder": [0, 0], "elbow": [0, 1], "wrist": [1, 1], "hip": [0, 2]}
        result = self.post("gym-trainer/analyze", {"exercise": "bicep_curl", "points": points})
        self.assertEqual(result["angle1"], 90)

    def test_09_trainer_storage_isolation(self):
        uid = self.login()
        result = self.post("gym-trainer/sessions", {"exercise": "squat", "repetitions": 8, "duration_seconds": 60}, 201)
        self.assertGreater(result["session_id"], 0)
        self.assertEqual(self.get("gym-trainer/sessions")[0]["user_id"], uid)
        other = self.app.test_client()
        self.login(other, {**self.credentials, "email": "other@example.com"})
        self.assertEqual(other.get("/api/gym-trainer/sessions").json["data"], [])

    def test_10_dietician_food_and_history(self):
        self.login()
        foods = self.get("dietician/foods")
        food = foods[0]["food"]
        result = self.post("dietician/food-nutrition", {"food": food, "quantity_g": 100})
        self.assertGreaterEqual(result["calories"], 0)
        self.post("dietician/logs", {"food": food, "quantity_g": 100, "meal": "Breakfast"}, 201)
        self.assertEqual(self.get("dietician/logs")["summary"]["food_entries"], 1)

    def test_11_dietician_plan(self):
        self.login()
        result = self.post("dietician/meal-plan", {"diet_preference": "vegan"})
        self.assertEqual(result["diet_preference"], "vegan")
        self.assertTrue(result["grocery_list"])
        self.assertNotIn("target_calories", result)

    def test_12_dietician_intent(self):
        self.login()
        self.assertTrue(self.post("dietician/chat", {"message": "Hello"})["response"])

    def test_13_smart_gym(self):
        self.login()
        result = self.post("smart-gym/simulate", {"equipment_type": "exercise_bike"})
        self.assertTrue(result["is_simulated"])
        self.assertEqual(result["message_count"], 2)
        self.assertEqual(len(self.get("smart-gym/history")), 1)

    def test_14_habit_prediction(self):
        self.login()
        behavior = {"day_of_week": 0, "planned_duration": 30, "available_minutes": 60,
                    "motivation_level": 9, "workouts_last_7_days": 5, "days_since_last_workout": 1,
                    "schedule_conflict": 0, "previous_workout_skipped": 0}
        result = self.post("habit-tracker/predict", {"behavior": behavior, "save_history": True})
        self.assertIn(result["prediction"]["risk_level"], ("low", "moderate", "high"))
        self.assertEqual(len(self.get("habit-tracker/history")["recommendations"]), 1)

    def test_15_habit_attendance(self):
        self.login()
        self.post("habit-tracker/attendance", {"status": "completed", "duration_minutes": 20}, 201)
        self.assertEqual(self.get("habit-tracker/history")["consistency"]["completed_workouts"], 1)

    def test_16_buddy_consent(self):
        self.login()
        payload = {"message": "I feel amazing after my workout"}
        result = self.post("gym-buddy/chat", payload)
        self.assertIsNone(result["emotion_log_id"])
        result = self.post("gym-buddy/chat", {**payload, "save_history": True})
        self.assertIsNotNone(result["emotion_log_id"])
        self.assertEqual(self.get("gym-buddy/history")["analytics"]["total_records"], 1)

    def test_17_buddy_safety(self):
        self.login()
        result = self.post("gym-buddy/chat", {"message": "I have chest pain during exercise", "save_history": True})
        self.assertEqual(result["topic"], "safety")
        self.assertIsNone(result["emotion_log_id"])

    def test_18_performance_demo(self):
        self.login()
        result = self.post("performance/analyze", {"exercise": "squat", "is_simulated": True, "save_history": True})
        self.assertEqual(result["total_repetitions"], 4)
        history = self.get("performance/history")
        self.assertEqual(history["history"], [])
        self.assertEqual(len(history["demo_history"]), 1)

    def test_19_recommender_demo(self):
        self.login()
        result = self.post("recommender/recommend", {"city": "Vijayawada", "latitude": 16.5062,
                       "longitude": 80.6480, "monthly_budget": 2000, "maximum_distance_km": 5,
                       "preferred_facilities": ["cardio", "strength_training"], "save_history": True})
        self.assertTrue(result["uses_synthetic_gym_data"])
        self.assertTrue(result["gym_recommendations"])
        self.assertEqual(len(result["weekly_schedule"]), 7)
        self.assertEqual(len(self.get("recommender/history")), 1)

    def test_20_admin_access(self):
        uid = self.login()
        self.assertEqual(self.client.get("/api/admin/analytics").status_code, 403)
        with self.app.app_context(), get_db() as db:
            db.execute("UPDATE users SET role='admin' WHERE user_id=?", (uid,))
        self.assertEqual(self.get("admin/analytics")["registered_users"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
