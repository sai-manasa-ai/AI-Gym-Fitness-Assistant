from datetime import datetime
from functools import lru_cache
from pathlib import Path
from numbers import Real
import json
import math

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "smart_gym_fatigue_model.joblib"

@lru_cache(maxsize=1)
def load_fatigue_model():
    """Load the project's own trusted, previously trained model."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Fatigue model not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)



equipment_database = {'treadmill': {'name': 'Smart Treadmill', 'equipment_id': 'TM001', 'category': 'Cardio', 'min_speed': 1, 'max_speed': 12, 'min_resistance': 0, 'max_resistance': 10}, 'exercise_bike': {'name': 'Smart Exercise Bike', 'equipment_id': 'BK001', 'category': 'Cardio', 'min_speed': 5, 'max_speed': 35, 'min_resistance': 1, 'max_resistance': 20}, 'strength_machine': {'name': 'Smart Strength Machine', 'equipment_id': 'SM001', 'category': 'Strength', 'min_speed': 0, 'max_speed': 0, 'min_resistance': 5, 'max_resistance': 50}}


numeric_features = ['heart_rate', 'speed_kmh', 'resistance', 'workout_minutes', 'repetitions', 'perceived_exertion']


categorical_features = ['equipment_type']


fatigue_features = numeric_features + categorical_features


def _number(value, name, minimum, maximum=None):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"Invalid {name}")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} outside simulation limits")
    return float(value)


def validate_sensor_reading(reading):
    """Reject incomplete, non-finite or non-simulated telemetry."""
    if not isinstance(reading, dict) or reading.get("is_simulated") is not True:
        raise ValueError("Only simulated readings supported")
    kind = reading.get("equipment_type")
    if not isinstance(kind, str) or kind not in equipment_database:
        raise ValueError("Unsupported equipment")
    equipment = equipment_database[kind]
    if reading.get("equipment_id", equipment["equipment_id"]) != equipment["equipment_id"]:
        raise ValueError("Equipment ID mismatch")
    limits = {
        "heart_rate": (1, 300),
        "speed_kmh": (0, equipment["max_speed"]),
        "resistance": (equipment["min_resistance"], equipment["max_resistance"]),
        "workout_minutes": (0, None),
        "repetitions": (0, None),
        "perceived_exertion": (1, 10),
    }
    for name, (minimum, maximum) in limits.items():
        _number(reading.get(name), name, minimum, maximum)
    return reading


rng = np.random.default_rng()



def simulate_sensor_data(equipment_type, workout_minutes=10):
    if equipment_type not in equipment_database:
        raise ValueError('Unsupported equipment')
    workout_minutes = _number(workout_minutes, 'workout_minutes', 0)
    equipment = equipment_database[equipment_type]
    heart_rate = int(rng.integers(80, 171))
    speed = round(rng.uniform(equipment['min_speed'], equipment['max_speed']), 2)
    resistance = int(rng.integers(equipment['min_resistance'], equipment['max_resistance'] + 1))
    exertion = int(rng.integers(1, 11))
    repetitions = 0
    if equipment_type == 'strength_machine':
        repetitions = int(rng.integers(1, 16))
    return {'equipment_id': equipment['equipment_id'], 'equipment_type': equipment_type, 'heart_rate': heart_rate, 'speed_kmh': speed, 'resistance': resistance, 'workout_minutes': workout_minutes, 'repetitions': repetitions, 'perceived_exertion': exertion, 'timestamp': datetime.now().isoformat(timespec='seconds'), 'is_simulated': True}


def calculate_fatigue_score(reading):
    validate_sensor_reading(reading)
    equipment = equipment_database[reading['equipment_type']]
    heart_rate_score = np.clip((reading['heart_rate'] - 80) / 90, 0, 1)
    exertion_score = np.clip((reading['perceived_exertion'] - 1) / 9, 0, 1)
    duration_score = np.clip(reading['workout_minutes'] / 60, 0, 1)
    resistance_range = equipment['max_resistance'] - equipment['min_resistance']
    resistance_score = np.clip((reading['resistance'] - equipment['min_resistance']) / max(resistance_range, 1), 0, 1)
    fatigue_score = 100 * (0.35 * heart_rate_score + 0.35 * exertion_score + 0.15 * duration_score + 0.15 * resistance_score)
    return round(float(fatigue_score), 2)


def classify_fatigue_score(score):
    if score < 40:
        return 'low'
    elif score < 65:
        return 'moderate'
    else:
        return 'high'


def predict_fatigue(sensor_reading):
    validate_sensor_reading(sensor_reading)
    fatigue_model = load_fatigue_model()
    input_data = pd.DataFrame([{feature: sensor_reading[feature] for feature in fatigue_features}])
    prediction = fatigue_model.predict(input_data)[0]
    probabilities = fatigue_model.predict_proba(input_data)[0]
    confidence = float(np.max(probabilities))
    return {'equipment_type': sensor_reading['equipment_type'], 'fatigue_level': str(prediction), 'confidence': round(confidence, 4), 'is_simulated': True}


fatigue_recommendation_config = {'low': {'resistance_change': 0.05, 'rest_seconds': 60, 'intensity': 'Maintain or gradually increase', 'message': 'Simulated fatigue level is low.'}, 'moderate': {'resistance_change': -0.1, 'rest_seconds': 120, 'intensity': 'Reduce intensity', 'message': 'Consider a recovery break.'}, 'high': {'resistance_change': -0.25, 'rest_seconds': 180, 'intensity': 'Pause workout', 'message': 'Pause the simulated workout for recovery.'}}


fatigue_severity = {'low': 0, 'moderate': 1, 'high': 2}


def analyze_equipment_fatigue(sensor_reading):
    prediction = predict_fatigue(sensor_reading)
    score = calculate_fatigue_score(sensor_reading)
    rule_based_level = classify_fatigue_score(score)
    model_level = prediction['fatigue_level']
    final_level = max([model_level, rule_based_level], key=lambda level: fatigue_severity[level])
    return {'model_prediction': model_level, 'model_confidence': prediction['confidence'], 'fatigue_score': score, 'rule_based_level': rule_based_level, 'final_fatigue_level': final_level, 'is_simulated': True}


def recommend_resistance(sensor_reading):
    validate_sensor_reading(sensor_reading)
    equipment_type = sensor_reading['equipment_type']
    equipment = equipment_database[equipment_type]
    current_resistance = sensor_reading['resistance']
    if not np.isfinite(current_resistance):
        raise ValueError('Invalid resistance')
    if not equipment['min_resistance'] <= current_resistance <= equipment['max_resistance']:
        raise ValueError('Resistance outside equipment limits')
    analysis = analyze_equipment_fatigue(sensor_reading)
    fatigue_level = analysis['final_fatigue_level']
    config = fatigue_recommendation_config[fatigue_level]
    change = config['resistance_change']
    recommended_resistance = current_resistance * (1 + change)
    recommended_resistance = float(np.clip(recommended_resistance, equipment['min_resistance'], equipment['max_resistance']))
    recommended_resistance = round(recommended_resistance, 2)
    return {'equipment_type': equipment_type, 'current_resistance': current_resistance, 'recommended_resistance': recommended_resistance, 'resistance_difference': round(recommended_resistance - current_resistance, 2), 'fatigue_level': fatigue_level, 'fatigue_score': analysis['fatigue_score'], 'model_confidence': analysis['model_confidence'], 'is_simulated': True}


def generate_smart_gym_recommendation(sensor_reading):
    resistance_result = recommend_resistance(sensor_reading)
    fatigue_level = resistance_result['fatigue_level']
    config = fatigue_recommendation_config[fatigue_level]
    equipment = equipment_database[sensor_reading['equipment_type']]
    workout_status = 'active'
    if fatigue_level == 'high':
        workout_status = 'paused'
    elif fatigue_level == 'moderate':
        workout_status = 'recovery_break'
    return {'equipment_id': equipment['equipment_id'], 'equipment_name': equipment['name'], 'heart_rate': sensor_reading['heart_rate'], 'workout_minutes': sensor_reading['workout_minutes'], 'fatigue_score': resistance_result['fatigue_score'], 'fatigue_level': fatigue_level, 'model_confidence': resistance_result['model_confidence'], 'current_resistance': resistance_result['current_resistance'], 'recommended_resistance': resistance_result['recommended_resistance'], 'recommended_rest_seconds': config['rest_seconds'], 'recommended_intensity': config['intensity'], 'workout_status': workout_status, 'feedback': config['message'], 'timestamp': datetime.now().isoformat(timespec='seconds'), 'is_simulated': True}


def apply_simulated_equipment_control(sensor_reading, recommendation):
    validate_sensor_reading(sensor_reading)
    if sensor_reading.get('is_simulated') is not True:
        raise ValueError('Physical equipment control is not supported')
    if recommendation.get('is_simulated') is not True:
        raise ValueError('Invalid simulation recommendation')
    equipment = equipment_database[sensor_reading['equipment_type']]
    if recommendation['equipment_id'] != equipment['equipment_id']:
        raise ValueError('Equipment ID mismatch')
    updated_reading = sensor_reading.copy()
    status = recommendation['workout_status']
    if status not in ['active', 'recovery_break', 'paused']:
        raise ValueError('Invalid workout status')
    new_setting = recommendation['recommended_resistance']
    if not np.isfinite(new_setting):
        raise ValueError('Invalid equipment setting')
    if not equipment['min_resistance'] <= new_setting <= equipment['max_resistance']:
        raise ValueError('Setting outside equipment limits')
    updated_reading['workout_status'] = status
    if status in ['paused', 'recovery_break']:
        updated_reading['speed_kmh'] = 0
        updated_reading['pending_resistance'] = new_setting
    else:
        updated_reading['resistance'] = new_setting
    updated_reading['timestamp'] = datetime.now().isoformat(timespec='seconds')
    return updated_reading


def _database_connection():
    # Use the application's Flask-managed connection, not a separate database.
    from backend.database import get_db
    return get_db()


def _validate_user_id(user_id):
    if isinstance(user_id, bool) or not isinstance(user_id, (str, int)) or not str(user_id).strip():
        raise ValueError("A valid user ID is required")



def save_smart_gym_log(reading, recommendation, user_id, is_test=False):
    _validate_user_id(user_id)
    validate_sensor_reading(reading)
    apply_simulated_equipment_control(reading, recommendation)
    if reading.get('is_simulated') is not True:
        raise ValueError('Only simulated readings supported')
    if recommendation.get('is_simulated') is not True:
        raise ValueError('Invalid recommendation')
    with _database_connection() as connection:
        cursor = connection.execute('\n\n            INSERT INTO smart_gym_logs (\n\n                user_id,\n                equipment_type,\n                equipment_id,\n                heart_rate,\n                speed_kmh,\n                resistance,\n                workout_minutes,\n                perceived_exertion,\n                fatigue_score,\n                fatigue_level,\n                recommended_resistance,\n                rest_seconds,\n                workout_status,\n                timestamp,\n                is_simulated,\n                is_test\n\n            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)\n\n        ', (user_id, reading['equipment_type'], recommendation['equipment_id'], reading['heart_rate'], reading['speed_kmh'], reading['resistance'], reading['workout_minutes'], reading['perceived_exertion'], recommendation['fatigue_score'], recommendation['fatigue_level'], recommendation['recommended_resistance'], recommendation['recommended_rest_seconds'], recommendation['workout_status'], recommendation['timestamp'], 1, int(is_test)))
        return cursor.lastrowid


def get_smart_gym_history(user_id, include_test=False):
    _validate_user_id(user_id)
    query = '\n        SELECT * FROM smart_gym_logs\n        WHERE user_id = ?\n    '
    if not include_test:
        query += ' AND is_test = 0'
    query += ' ORDER BY id DESC'
    history = pd.read_sql_query(query, _database_connection(), params=(user_id,))
    return history


class LocalIoTBroker:

    def __init__(self):
        self.subscribers = {}
        self.message_history = []

    def subscribe(self, topic, callback):
        self.subscribers.setdefault(topic, []).append(callback)

    def publish(self, topic, payload):
        message = json.dumps(payload, allow_nan=False)
        self.message_history.append({'topic': topic, 'payload': message, 'timestamp': datetime.now().isoformat(timespec='seconds')})
        for callback in self.subscribers.get(topic, []):
            callback(topic, json.loads(message))


def process_iot_telemetry(reading, user_id, is_test=False):
    """Process one local publish/subscribe cycle for one authenticated user.

    The future API must take user_id from the authenticated session, not
    from values supplied by the browser. No network or hardware is used.
    """
    _validate_user_id(user_id)
    validate_sensor_reading(reading)
    broker = LocalIoTBroker()
    results = []

    def on_telemetry(topic, payload):
        sensor_reading = payload["reading"]
        recommendation = generate_smart_gym_recommendation(sensor_reading)
        updated = apply_simulated_equipment_control(sensor_reading, recommendation)
        log_id = save_smart_gym_log(sensor_reading, recommendation, user_id=user_id, is_test=is_test)
        broker.publish("gym/equipment/recommendations", {
            "log_id": log_id,
            "recommendation": recommendation,
            "updated_equipment": updated,
        })

    broker.subscribe("gym/equipment/telemetry", on_telemetry)
    broker.subscribe("gym/equipment/recommendations", lambda topic, payload: results.append(payload))
    broker.publish("gym/equipment/telemetry", {"reading": reading})
    return {**results[0], "message_count": len(broker.message_history), "is_simulated": True}

