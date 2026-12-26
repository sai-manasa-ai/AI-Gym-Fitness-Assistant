"""Regression tests for direct workout requests and safety fallback."""
import unittest
from unittest.mock import patch
from backend.services import gym_buddy_service as buddy


class GymBuddyPolishTests(unittest.TestCase):
    def setUp(self):
        self.profile = {
            "user_id": "unit-test-user", "name": "Demo",
            "fitness_goal": "general_fitness", "fitness_level": "beginner",
            "preferred_workout_minutes": 30,
        }

    def test_direct_workout_request_when_emotion_uncertain(self):
        with patch.object(buddy, "virtual_gym_buddy", return_value={
            "topic": "fitness", "emotion": "uncertain", "response": "Generic reply"
        }):
            result = buddy.personalized_gym_buddy("Can you suggest a beginner workout?", self.profile)
        self.assertIn("wall push-ups", result["complete_response"])
        self.assertEqual(result["fitness_guidance"]["recommended_action"], "sample_workout")
        self.assertIsNone(result["fitness_guidance"]["suggested_duration_minutes"])

    def test_recovery_guidance_not_overridden(self):
        with patch.object(buddy, "virtual_gym_buddy", return_value={
            "topic": "fitness", "emotion": "tired", "response": "Rest if needed."
        }):
            result = buddy.personalized_gym_buddy("Suggest a beginner workout, I am tired", self.profile)
        self.assertEqual(result["fitness_guidance"]["recommended_action"], "recovery")
        self.assertNotIn("wall push-ups", result["complete_response"])

    def test_safety_response_not_overridden(self):
        with patch.object(buddy, "virtual_gym_buddy", return_value={
            "topic": "safety", "emotion": "uncertain", "response": "Safety response."
        }):
            result = buddy.personalized_gym_buddy("Suggest a workout despite chest pain", self.profile)
        self.assertEqual(result["complete_response"], "Safety response.")
        self.assertIsNone(result["fitness_guidance"])
