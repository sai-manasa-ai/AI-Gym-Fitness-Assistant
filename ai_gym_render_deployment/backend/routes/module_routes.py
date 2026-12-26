"""Authenticated application endpoints. No notebook execution or webcam opening."""
import base64
import binascii
import io
import math
import sqlite3
from datetime import date, datetime
from functools import lru_cache, wraps
from threading import Lock

from flask import Blueprint, current_app, jsonify, request, session
import numpy as np
import pandas as pd

from backend.database import get_db
from backend.routes.auth_routes import login_required
from backend.services.auth_service import get_user
from backend.services.profile_service import get_profile

module_bp = Blueprint("fitness_modules", __name__, url_prefix="/api")
EXERCISES = {"bicep_curl", "squat", "pushup"}
JOINTS = {"shoulder", "elbow", "wrist", "hip", "knee", "ankle"}
REQUIRED = {
    "bicep_curl": {"shoulder", "elbow", "wrist", "hip"},
    "squat": {"shoulder", "hip", "knee", "ankle"},
    "pushup": {"shoulder", "elbow", "wrist", "hip", "ankle"},
}


def _uid():
    return session["user_id"]


def _profile():
    profile = get_profile(_uid())
    if not profile:
        raise ValueError("Complete your user profile first")
    return {**profile, "name": get_user(_uid())["name"], "user_id": _uid()}


def _json_value(value):
    if isinstance(value, pd.DataFrame):
        return [_json_value(row) for row in value.to_dict("records")]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def _response(data, status=200):
    return jsonify({"status": "success", "data": _json_value(data)}), status


def _body():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("A JSON object is required")
    if any(key in data for key in ("user_id", "role", "is_test")):
        raise ValueError("User identity, role and test status are server controlled")
    return data


def _number(value, field, minimum, maximum, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    if not minimum <= value <= maximum:
        raise ValueError(f"{field} must be between {minimum} and {maximum}")
    if integer and value != int(value):
        raise ValueError(f"{field} must be an integer")
    return int(value) if integer else float(value)


def _choice(value, field, allowed):
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"Invalid {field}")
    return value


def _text(value, field, max_length=4000):
    if not isinstance(value, str) or not value.strip() or len(value) > max_length:
        raise ValueError(f"Invalid {field}")
    return value.strip()


def _boolean(value, field):
    if type(value) is not bool:
        raise ValueError(f"{field} must be true or false")
    return value


def _date(value=None):
    if value is None:
        return date.today().isoformat()
    if not isinstance(value, str):
        raise ValueError("Date must use YYYY-MM-DD")
    return date.fromisoformat(value).isoformat()


def endpoint(fn):
    @wraps(fn)
    @login_required
    def wrapped(*args, **kwargs):
        if request.method in {"POST", "PUT", "PATCH"} and not request.is_json:
            return jsonify({"status": "error", "message": "JSON request required"}), 415
        try:
            return fn(*args, **kwargs)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            # KeyError generally means a required field was omitted.
            message = f"Missing required field: {exc.args[0]}" if isinstance(exc, KeyError) else str(exc)
            return jsonify({"status": "error", "message": message[:200]}), 400
        except (FileNotFoundError, ImportError):
            current_app.logger.exception("Module dependency missing")
            return jsonify({"status": "error", "message": "Module dependency or data file missing"}), 503
        except sqlite3.Error:
            current_app.logger.exception("Module database operation failed")
            return jsonify({"status": "error", "message": "Database operation failed"}), 500
    return wrapped


@module_bp.before_request
def check_origin():
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        origin = request.headers.get("Origin")
        if origin and origin.rstrip("/") != (current_app.config.get("PUBLIC_ORIGIN") or request.host_url.rstrip("/")):
            return jsonify({"status": "error", "message": "Cross-origin writes not allowed"}), 403


def _history(table, demo=False):
    # Table names are internal, never supplied by clients.
    query = f"SELECT * FROM {table} WHERE user_id = ?"
    query += " AND is_test = 1 AND is_simulated = 1" if demo else " AND is_test = 0"
    query += " ORDER BY id DESC LIMIT 200"
    return [dict(row) for row in get_db().execute(query, (_uid(),))]


# AI Gym Trainer
def _points(data, required):
    if not isinstance(data, dict) or not required.issubset(data):
        raise ValueError("Required joint coordinates are missing")
    points = {}
    for joint in JOINTS:
        xy = data.get(joint, [0, 0])
        if not isinstance(xy, list) or len(xy) != 2:
            raise ValueError("Each joint must have two coordinates")
        points[joint] = [_number(v, joint, -100000, 100000) for v in xy]
    return points


def _trainer_analysis(body, points, exercise):
    from backend.services import trainer_service as trainer
    stage = body.get("stage")
    if stage not in (None, "up", "down"):
        raise ValueError("Invalid repetition stage")
    count = _number(body.get("counter", 0), "counter", 0, 100000, True)
    if exercise == "auto":
        exercise = trainer.identify_exercise(points)
        if exercise == "unknown":
            return {"exercise": "unknown", "stage": stage, "counter": count, "feedback": "Choose an exercise or adjust camera position."}
    # Reject degenerate geometry before calling the older trainer implementation.
    from backend.services.performance_service import analyze_exercise_angles
    analyze_exercise_angles(exercise, points)
    return trainer.process_exercise(exercise, points, stage, count)


@module_bp.post("/gym-trainer/analyze")
@endpoint
def trainer_analyze():
    body = _body()
    exercise = _choice(body.get("exercise"), "exercise", EXERCISES | {"auto"})
    return _response(_trainer_analysis(body, _points(body.get("points"), JOINTS if exercise == "auto" else REQUIRED[exercise]), exercise))


_pose_lock = Lock()


@lru_cache(maxsize=1)
def _pose_model():
    import mediapipe as mp
    return mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1, min_detection_confidence=0.5)


@module_bp.post("/gym-trainer/frame")
@endpoint
def trainer_frame():
    """Decode an explicitly supplied JPEG frame; never access the host camera."""
    from PIL import Image
    import mediapipe as mp
    from backend.services.performance_service import analyze_exercise_angles
    body = _body()
    exercise = _choice(body.get("exercise"), "exercise", EXERCISES | {"auto"})
    side = _choice(body.get("side", "right"), "side", {"left", "right"})
    encoded = _text(body.get("image"), "JPEG frame", 1000000)
    if encoded.startswith("data:image/jpeg;base64,"):
        encoded = encoded.split(",", 1)[1]
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > 700000:
            raise ValueError("Frame is too large")
        with Image.open(io.BytesIO(raw)) as im:
            if im.format != "JPEG" or im.width * im.height > 2000000:
                raise ValueError("Use a JPEG frame no larger than 2 megapixels")
            im.thumbnail((640, 480))
            frame = np.array(im.convert("RGB"))
    except (binascii.Error, OSError, Image.DecompressionBombError):
        raise ValueError("Invalid JPEG image") from None
    with _pose_lock:
        results = _pose_model().process(frame)
    if not results.pose_landmarks:
        return _response({"detected": False, "feedback": "No pose detected"})
    h, w = frame.shape[:2]
    points = {}
    visible = {}
    for joint in JOINTS:
        index = getattr(mp.solutions.pose.PoseLandmark, f"{side.upper()}_{joint.upper()}").value
        landmark = results.pose_landmarks.landmark[index]
        points[joint] = [float(landmark.x*w), float(landmark.y*h)]
        visible[joint] = float(landmark.visibility)
    required = JOINTS if exercise == "auto" else REQUIRED[exercise]
    if any(not math.isfinite(visible[j]) or visible[j] < .5 for j in required):
        return _response({"detected": False, "feedback": "Position required joints in view"})
    result = _trainer_analysis(body, points, exercise)
    chosen = result["exercise"]
    motion = None
    if chosen in EXERCISES:
        angles = analyze_exercise_angles(chosen, points)
        motion = {"primary_angle": angles["primary_angle"], "secondary_angle": angles["secondary_angle"],
                  "visibility": sum(visible[j] for j in REQUIRED[chosen])/len(REQUIRED[chosen])}
    return _response({"detected": True, "analysis": result, "motion": motion,
                      "landmarks": {j: {"x": points[j][0]/w, "y": points[j][1]/h, "visibility": visible[j]} for j in JOINTS}})


@module_bp.post("/gym-trainer/plan")
@endpoint
def trainer_plan():
    from backend.services import trainer_service as trainer
    body, profile = _body(), _profile()
    goal = body.get("goal", profile["fitness_goal"])
    if goal in {"maintenance", "weight_gain", "flexibility", "endurance"}:
        goal = "general_fitness"
    level = _choice(body.get("fitness_level", profile["fitness_level"]), "fitness level", set(trainer.fitness_levels))
    goal = _choice(goal, "fitness goal", set(trainer.fitness_goals))
    minutes = _number(body.get("available_minutes", profile["preferred_workout_minutes"]), "available minutes", 5, 120)
    preferred = body.get("preferred_exercises")
    if preferred is not None and (not isinstance(preferred, list) or any(x not in EXERCISES for x in preferred)):
        raise ValueError("Invalid preferred exercises")
    plan = trainer.generate_workout_plan(level, goal, minutes, preferred)
    return _response({**plan, "requires_user_confirmation": True})


@module_bp.post("/gym-trainer/sessions")
@endpoint
def trainer_save():
    body = _body()
    exercise = _choice(body.get("exercise"), "exercise", EXERCISES)
    count = _number(body.get("repetitions"), "repetitions", 0, 100000, True)
    duration = _number(body.get("duration_seconds"), "duration", 0, 86400)
    mode = _choice(body.get("workout_mode", "manual"), "workout mode", {"manual", "automatic"})
    if _boolean(body.get("is_simulated", False), "is_simulated"):
        raise ValueError("Simulated trainer sessions cannot be recorded as real workouts")
    with get_db() as db:
        cursor = db.execute("INSERT INTO workout_sessions (user_id,exercise,repetitions,duration_seconds,workout_mode,session_date,is_test) VALUES (?,?,?,?,?,?,0)",
                            (_uid(), exercise, count, duration, mode, datetime.now().isoformat(timespec="seconds")))
    return _response({"session_id": cursor.lastrowid}, 201)


@module_bp.get("/gym-trainer/sessions")
@endpoint
def trainer_history():
    return _response(_history("workout_sessions"))


# Dietician: factual nutrition and flexible meal options, not calorie prescriptions.
def _diet_options(preference):
    from backend.services import dietician_service as diet
    pref = _choice(preference, "diet preference", set(diet.diet_preferences))
    available = diet.food_database[diet.food_database["diet_type"].isin(diet.diet_preferences[pref])]
    options = [{"meal": meal, "foods": available[available["food"].isin(foods)]["food"].tolist()} for meal, foods in diet.meal_templates.items()]
    return {"diet_preference": pref, "meal_options": options,
            "grocery_list": sorted({food for meal in options for food in meal["foods"]}),
            "note": "Example food combinations, not prescribed portions or calorie targets. Check allergies and choose enough food for your needs."}


@module_bp.get("/dietician/foods")
@endpoint
def diet_foods():
    from backend.services import dietician_service as diet
    return _response(diet.food_database)


@module_bp.post("/dietician/food-nutrition")
@endpoint
def diet_food():
    from backend.services import dietician_service as diet
    body = _body()
    return _response(diet.calculate_food_nutrition(_text(body.get("food"), "food", 100), _number(body.get("quantity_g"), "quantity", .1, 10000)))


@module_bp.post("/dietician/meal-plan")
@endpoint
def diet_plan():
    return _response(_diet_options(_body().get("diet_preference", _profile()["diet_preference"])))


@module_bp.post("/dietician/bmi")
@endpoint
def diet_bmi():
    from backend.services import dietician_service as diet
    body, profile = _body(), _profile()
    _number(body.get("age", profile["age"]), "adult age", 18, 100, True)
    bmi = diet.calculate_bmi(_number(body.get("weight_kg", profile["weight_kg"]), "weight", 20, 350),
                             _number(body.get("height_cm", profile["height_cm"]), "height", 80, 250))
    return _response({"bmi": bmi["bmi"], "note": "Adult screening estimate only; not a diagnosis or diet target."})


@module_bp.post("/dietician/chat")
@endpoint
def diet_chat():
    from backend.services import dietician_service as diet
    body = _body()
    message = _text(body.get("message"), "message")
    from backend.services.gym_buddy_service import detect_safety_concern
    safety = detect_safety_concern(message)
    if safety is not None:
        return _response({"intent": "safety", "response": safety["response"]})
    intent = str(diet.detect_hybrid_intent(message))
    if intent in {"meal_plan", "grocery_list"}:
        return _response({"intent": intent, "response": "Here are flexible food ideas, not a calorie-restricted plan.",
                          **_diet_options(_profile()["diet_preference"])})
    if intent == "food_nutrition":
        food = diet.extract_food_name(message)
        if food:
            return _response({"intent": intent, "response": "Estimated nutrition per 100 g.", "nutrition": diet.calculate_food_nutrition(food, 100)})
    if intent == "nutrition_summary":
        return _response({"intent": intent, "response": "Recorded nutrition totals, not a target.", "summary": diet.get_daily_nutrition_summary(_uid())})
    replies = {"greeting": "Hello! I can help with food nutrition, meal ideas and grocery lists.",
               "goodbye": "Take care!",
               "bmi": "BMI is an adult screening measure, not a diagnosis. Use the optional BMI tool.",
               "calories": "Energy needs vary. A qualified professional can help with individualized calorie and weight goals."}
    return _response({"intent": intent, "response": replies.get(intent, "I can help with nutrition facts, balanced food ideas and grocery lists. For personalized or restrictive diets, consult a qualified dietitian.")})


@module_bp.post("/dietician/logs")
@endpoint
def diet_log():
    from backend.services import dietician_service as diet
    body = _body()
    log_id = diet.log_food(_text(body.get("food"), "food", 100), _number(body.get("quantity_g"), "quantity", .1, 10000),
                           _choice(body.get("meal"), "meal", set(diet.meal_distribution)), user_id=_uid(), log_date=_date(body.get("date")))
    return _response({"log_id": log_id}, 201)


@module_bp.get("/dietician/logs")
@endpoint
def diet_history():
    from backend.services import dietician_service as diet
    day = _date(request.args.get("date"))
    return _response({"records": diet.get_nutrition_history(_uid(), log_date=day).head(200),
                      "summary": diet.get_daily_nutrition_summary(_uid(), log_date=day)})


# Smart Gym: all equipment actions are simulated.
@module_bp.post("/smart-gym/simulate")
@endpoint
def smart_simulate():
    from backend.services import smart_gym_service as smart
    body = _body()
    kind = _choice(body.get("equipment_type"), "equipment", set(smart.equipment_database))
    duration = _number(body.get("workout_minutes", 10), "workout minutes", 0, 180)
    reading = smart.simulate_sensor_data(kind, duration)
    result = smart.process_iot_telemetry(reading, _uid())
    return _response({"reading": reading, **result})


@module_bp.get("/smart-gym/history")
@endpoint
def smart_history():
    from backend.services import smart_gym_service as smart
    return _response(smart.get_smart_gym_history(_uid()).head(200))


# Fitness Habit Tracker
@module_bp.post("/habit-tracker/predict")
@endpoint
def habit_predict():
    from backend.services import habit_tracker_service as habit
    body, profile = _body(), _profile()
    behavior = body.get("behavior")
    if not isinstance(behavior, dict):
        raise ValueError("Behavior object required")
    result = habit.generate_habit_recommendation(behavior,
        {"user_id": _uid(), "preferred_workout_time": _text(body.get("preferred_time", "18:00"), "preferred time", 5)},
        scheduled_date=_date(body.get("date")))
    if _boolean(body.get("save_history", False), "save_history"):
        result["recommendation_id"] = habit.save_habit_recommendation(result)
    return _response(result)


@module_bp.post("/habit-tracker/attendance")
@endpoint
def habit_save():
    from backend.services import habit_tracker_service as habit
    body = _body()
    day = _date(body.get("date"))
    status = _choice(body.get("status"), "status", {"completed", "skipped", "rest"})
    duration = _number(body.get("duration_minutes", 0), "duration", 0, 1440)
    habit.save_habit_attendance(day, status, duration, user_id=_uid())
    return _response({"date": day, "status": status}, 201)


@module_bp.get("/habit-tracker/history")
@endpoint
def habit_history():
    from backend.services import habit_tracker_service as habit
    history = habit.get_habit_history(_uid())
    return _response({"attendance": history.tail(200), "consistency": habit.calculate_habit_consistency(history),
                      "streaks": habit.calculate_workout_streaks(history),
                      "weekly_progress": habit.calculate_weekly_goal_progress(history, int(_profile()["weekly_workout_goal"])),
                      "recommendations": habit.get_habit_recommendations(_uid()).head(200),
                      "trainer_behavior": habit.get_recent_trainer_behavior(_uid())})


# Virtual Gym Buddy
@module_bp.post("/gym-buddy/chat")
@endpoint
def buddy_chat():
    from backend.services import gym_buddy_service as buddy
    body, profile = _body(), _profile()
    if profile["fitness_goal"] not in buddy.fitness_goal_guidance:
        profile["fitness_goal"] = "general_fitness"
    return _response(buddy.context_aware_gym_buddy(_text(body.get("message"), "message"), profile,
                     save_history=_boolean(body.get("save_history", False), "save_history")))


@module_bp.get("/gym-buddy/history")
@endpoint
def buddy_history():
    from backend.services import gym_buddy_service as buddy
    history = buddy.get_gym_buddy_history(_uid())
    return _response({"history": history.tail(200), "analytics": buddy.calculate_emotional_analytics(history)})


# Performance Analyzer (derived motion data only)
@module_bp.post("/performance/analyze")
@endpoint
def performance_analyze():
    from backend.services import performance_service as perf
    body = _body()
    exercise = _choice(body.get("exercise"), "exercise", EXERCISES)
    side = _choice(body.get("tracking_side", "right"), "side", {"left", "right"})
    simulated = _boolean(body.get("is_simulated", False), "is_simulated")
    if simulated:
        samples = perf.generate_synthetic_performance_data(exercise, _number(body.get("repetitions", 4), "repetitions", 3, 30, True))
    else:
        records = body.get("samples")
        if not isinstance(records, list) or not 1 <= len(records) <= 10000:
            raise ValueError("Supply 1 to 10000 motion samples")
        samples = pd.DataFrame([{key: _number(row[key], key, 0, maximum) for key, maximum in
                                 (("elapsed_seconds", 3600), ("primary_angle", 180), ("secondary_angle", 180), ("visibility", 1))}
                                 for row in records])
    result = perf.analyze_workout_performance(samples, exercise, tracking_side=side, is_simulated=simulated)
    if _boolean(body.get("save_history", False), "save_history") and result["status"] == "completed":
        result["session_id"] = perf.save_performance_session(result, _uid(), is_test=simulated)
    return _response(result)


@module_bp.get("/performance/history")
@endpoint
def performance_history():
    from backend.services import performance_service as perf
    history = perf.get_performance_history(_uid())
    return _response({"history": history.tail(200), "weekly_report": perf.generate_weekly_performance_report(history),
                      "demo_history": _history("performance_sessions", demo=True)})


# Gym Recommender: demo dataset, saved sessions explicitly marked simulated/test.
@module_bp.post("/recommender/recommend")
@endpoint
def recommend():
    from backend.services import recommender_service as rec
    body, stored_profile = _body(), _profile()
    keys = ("user_id", "fitness_goal", "fitness_level", "preferred_workout_minutes", "weekly_workout_goal", "city", "monthly_budget", "maximum_distance_km")
    profile = {key: stored_profile[key] for key in keys}
    for key in ("city", "latitude", "longitude", "monthly_budget", "maximum_distance_km", "preferred_facilities"):
        if key in body:
            profile[key] = body[key]
    profile.setdefault("preferred_facilities", ["cardio", "strength_training"])
    if profile["fitness_goal"] == "maintenance":
        profile["fitness_goal"] = "general_fitness"
    if profile["fitness_goal"] == "weight_gain":
        profile["fitness_goal"] = "muscle_gain"
    result = rec.generate_complete_recommendations(profile)
    if _boolean(body.get("save_history", False), "save_history"):
        result["session_id"] = rec.save_recommendation_session(result, is_test=True)
    return _response(result)


@module_bp.get("/recommender/history")
@endpoint
def recommender_history():
    return _response(_history("recommendation_sessions", demo=True))


@module_bp.post("/recommender/challenge-progress")
@endpoint
def challenge_progress():
    from backend.services import recommender_service as rec
    body = _body()
    db = rec.load_challenge_database()
    record = db[db["challenge_id"] == _text(body.get("challenge_id"), "challenge ID", 100)]
    if record.empty:
        raise ValueError("Challenge not found")
    return _response(rec.calculate_challenge_progress(record.iloc[0],
                      _number(body.get("completed_workouts"), "completed workouts", 0, 365, True),
                      _number(body.get("elapsed_days"), "elapsed days", 0, 365, True)))


@module_bp.get("/admin/analytics")
@endpoint
def admin_analytics():
    if get_user(_uid())["role"] != "admin":
        return jsonify({"status": "error", "message": "Administrator access required"}), 403
    db = get_db()
    tables = ("workout_sessions", "nutrition_logs", "smart_gym_logs", "habit_attendance",
              "habit_recommendations", "gym_buddy_emotion_logs", "performance_sessions", "recommendation_sessions")
    counts = {table: db.execute(f"SELECT count(*) FROM {table} WHERE is_test = 0").fetchone()[0] for table in tables}
    demo_counts = {table: db.execute(f"SELECT count(*) FROM {table} WHERE is_test = 1").fetchone()[0] for table in ("performance_sessions", "recommendation_sessions")}
    return _response({"registered_users": db.execute("SELECT count(*) FROM users").fetchone()[0],
                      "record_counts": counts, "demo_and_test_counts": demo_counts,
                      "modules_integrated": 7, "smart_gym_is_simulated": True})
