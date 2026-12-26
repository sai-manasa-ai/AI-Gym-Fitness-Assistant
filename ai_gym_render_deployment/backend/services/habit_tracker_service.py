from datetime import datetime, timedelta
from functools import lru_cache
from numbers import Real
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
import joblib

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "fitness_habit_model.joblib"


@lru_cache(maxsize=1)
def load_habit_model():
    """Load only the project's own trusted model artifact."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Fitness habit model not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def _database_connection():
    from backend.database import get_db
    return get_db()


def _validate_user_id(user_id):
    if isinstance(user_id, bool) or not isinstance(user_id, (str, int)) or not str(user_id).strip():
        raise ValueError("A valid user ID is required")


def _valid_date(value):
    try:
        if value is None or isinstance(value, (bool, Real)):
            raise ValueError("Expected a date")
        parsed = pd.Timestamp(value)
        if pd.isna(parsed):
            raise ValueError("Expected a valid date")
        return parsed.date()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid date") from exc



habit_features = [

    "day_of_week",

    "planned_duration",

    "available_minutes",

    "motivation_level",

    "workouts_last_7_days",

    "days_since_last_workout",

    "schedule_conflict",

    "previous_workout_skipped"
]


day_names = {

    0: "Monday",

    1: "Tuesday",

    2: "Wednesday",

    3: "Thursday",

    4: "Friday",

    5: "Saturday",

    6: "Sunday"
}


habit_feature_ranges = {

    "day_of_week": (0, 6),

    "planned_duration": (15, 90),

    "available_minutes": (0, 120),

    "motivation_level": (1, 10),

    "workouts_last_7_days": (0, 7),

    "days_since_last_workout": (0, 14),

    "schedule_conflict": (0, 1),

    "previous_workout_skipped": (0, 1)
}


def predict_workout_skip(behavior):

    if not isinstance(behavior, dict):
        raise ValueError("Behavior must be a dictionary")

    for feature, limits in habit_feature_ranges.items():

        if feature not in behavior:
            raise ValueError(f"Missing feature: {feature}")

        value = behavior[feature]

        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"Invalid value: {feature}")

        if not limits[0] <= value <= limits[1]:
            raise ValueError(f"Value outside range: {feature}")

        if value != int(value):
            raise ValueError(f"Expected integer: {feature}")


    input_data = pd.DataFrame([

        {
            feature: behavior[feature]

            for feature in habit_features
        }
    ])

    habit_model = load_habit_model()
    positive_index = list(habit_model.classes_).index(1)
    skip_probability = float(

        habit_model.predict_proba(input_data)[0, positive_index]
    )

    if skip_probability < 0.35:

        risk_level = "low"

    elif skip_probability < 0.65:

        risk_level = "moderate"

    else:

        risk_level = "high"


    return {

        "skip_probability": round(skip_probability, 4),

        "skip_percentage": round(
            skip_probability * 100, 2
        ),

        "risk_level": risk_level,

        "predicted_status": (
            "skipped"
            if skip_probability >= 0.5
            else "completed"
        ),

        "trained_on_synthetic_data": True
    }


def calculate_habit_consistency(history):

    valid_statuses = {
        "completed", "skipped", "rest"
    }

    if not set(history["status"]).issubset(valid_statuses):

        raise ValueError("Invalid workout status")

    completed = int(
        (history["status"] == "completed").sum()
    )

    skipped = int(
        (history["status"] == "skipped").sum()
    )

    rest_days = int(
        (history["status"] == "rest").sum()
    )

    planned = completed + skipped

    consistency = (

        completed / planned * 100

        if planned > 0

        else None
    )

    return {

        "total_days": len(history),

        "planned_workouts": planned,

        "completed_workouts": completed,

        "skipped_workouts": skipped,

        "rest_days": rest_days,

        "consistency_percentage": (
            round(consistency, 2)
            if consistency is not None
            else None
        )
    }


def calculate_workout_streaks(history):

    ordered_history = history.copy()

    ordered_history["date"] = pd.to_datetime(
        ordered_history["date"]
    ).dt.normalize()

    if ordered_history["date"].duplicated().any():

        raise ValueError("Duplicate attendance dates")

    ordered_history = ordered_history.sort_values(
        "date"
    )

    current_streak = 0

    longest_streak = 0

    for status in ordered_history["status"]:

        if status == "completed":

            current_streak += 1

            longest_streak = max(
                longest_streak,
                current_streak
            )

        elif status == "skipped":

            current_streak = 0

        elif status == "rest":

            continue

        else:

            raise ValueError("Invalid workout status")


    return {

        "current_streak": current_streak,

        "longest_streak": longest_streak
    }


def calculate_weekly_goal_progress(
    history,
    weekly_goal=4,
    reference_date=None
):

    if isinstance(weekly_goal, bool) or not isinstance(weekly_goal, int) or weekly_goal <= 0:

        raise ValueError("Invalid weekly workout goal")

    if reference_date is None:

        reference_date = datetime.now().date()

    end_date = pd.Timestamp(
        reference_date
    ).normalize()

    start_date = end_date - pd.Timedelta(days=6)

    dates = pd.to_datetime(
        history["date"]
    ).dt.normalize()

    recent_history = history[

        (dates >= start_date)

        & (dates <= end_date)
    ]

    completed = int(

        (recent_history["status"] == "completed").sum()
    )

    return {

        "weekly_goal": weekly_goal,

        "completed_workouts": completed,

        "remaining_workouts": max(
            0,
            weekly_goal - completed
        ),

        "goal_progress_percentage": round(

            completed / weekly_goal * 100,

            2
        ),

        "goal_achieved": completed >= weekly_goal
    }


def generate_motivational_nudge(behavior):

    prediction = predict_workout_skip(behavior)

    risk = prediction["risk_level"]

    if behavior["available_minutes"] == 0:

        message = (
            "Your schedule looks full today. "
            "Choose another convenient workout time."
        )

        reason = "No available time"

    elif behavior["schedule_conflict"] == 1:

        message = (
            "A schedule conflict does not have to "
            "interrupt your fitness journey. "
            "Consider rescheduling your workout."
        )

        reason = "Schedule conflict"

    elif behavior["available_minutes"] < behavior["planned_duration"]:

        message = (
            "A shorter workout can still be worthwhile. "
            "Consider an activity that fits your available time."
        )

        reason = "Limited available time"

    elif behavior["motivation_level"] <= 4:

        message = (
            "Start with something enjoyable and manageable. "
            "Small steps can help build consistency."
        )

        reason = "Low motivation"

    elif behavior["previous_workout_skipped"] == 1:

        message = (
            "One missed workout does not erase your progress. "
            "Focus on your next manageable session."
        )

        reason = "Previous workout skipped"

    elif risk == "high":

        message = (
            "Consider reviewing your workout plan "
            "and choosing a more manageable session."
        )

        reason = "Elevated predicted skip risk"

    elif risk == "moderate":

        message = (
            "Set aside a convenient time for your workout "
            "and prepare what you need in advance."
        )

        reason = "Moderate predicted skip risk"

    else:

        message = (
            "Keep building your fitness routine. "
            "Stay consistent and remember your rest days."
        )

        reason = "Routine encouragement"

    return {

        "risk_level": risk,

        "skip_percentage": prediction["skip_percentage"],

        "nudge_reason": reason,

        "message": message,

        "priority": risk,

        "trained_on_synthetic_data": True
    }


def recommend_workout_schedule(
    behavior,
    scheduled_date=None,
    preferred_time="18:00"
):

    prediction = predict_workout_skip(behavior)

    if scheduled_date is None:

        scheduled_date = datetime.now().date()

    scheduled_date = _valid_date(scheduled_date)

    preferred_time = datetime.strptime(
        preferred_time, "%H:%M"
    ).strftime("%H:%M")

    planned = behavior["planned_duration"]

    available = behavior["available_minutes"]

    risk = prediction["risk_level"]

    recommended_duration = planned

    recommended_date = scheduled_date

    recommended_time = preferred_time

    action = "maintain"

    intensity = "Original planned intensity"

    reason = "Original workout fits the schedule"

    if available == 0 or behavior["schedule_conflict"] == 1:

        action = "reschedule"

        recommended_date = (
            scheduled_date + timedelta(days=1)
        )

        intensity = "Review before next session"

        reason = "No available time or schedule conflict"

    elif available < planned:

        action = "shorten"

        recommended_duration = available

        intensity = "Manageable activity"

        reason = "Workout duration exceeds available time"

    elif risk == "high" or behavior["motivation_level"] <= 4:

        action = "simplify"

        recommended_duration = min(
            planned, available, 20
        )

        intensity = "Light or enjoyable activity"

        reason = "A more manageable session may help engagement"

    return {

        "original_date": scheduled_date.isoformat(),

        "recommended_date": recommended_date.isoformat(),

        "original_time": preferred_time,

        "recommended_time": recommended_time,

        "original_duration": planned,

        "recommended_duration": recommended_duration,

        "schedule_action": action,

        "recommended_intensity": intensity,

        "risk_level": risk,

        "skip_percentage": prediction["skip_percentage"],

        "reason": reason,

        "requires_confirmation": True,

        "trained_on_synthetic_data": True
    }


def generate_habit_recommendation(
    behavior,
    profile,
    scheduled_date=None
):

    _validate_user_id(profile["user_id"])
    prediction = predict_workout_skip(
        behavior
    )

    nudge = generate_motivational_nudge(
        behavior
    )

    schedule = recommend_workout_schedule(

        behavior,

        scheduled_date=scheduled_date,

        preferred_time=profile[
            "preferred_workout_time"
        ]
    )

    return {

        "user_id": profile["user_id"],

        "prediction": prediction,

        "motivational_nudge": nudge,

        "schedule": schedule,

        "timestamp": datetime.now().isoformat(
            timespec="seconds"
        ),

        "trained_on_synthetic_data": True
    }


def save_habit_attendance(
    date,
    status,
    duration_minutes=0,
    *,
    user_id,
    is_test=False
):

    _validate_user_id(user_id)
    valid_statuses = {
        "completed", "skipped", "rest"
    }

    if status not in valid_statuses:
        raise ValueError("Invalid attendance status")

    if isinstance(duration_minutes, bool) or not isinstance(duration_minutes, Real) or not math.isfinite(duration_minutes):
        raise ValueError("Invalid duration")

    if duration_minutes < 0:
        raise ValueError("Duration cannot be negative")

    if status == "completed" and duration_minutes <= 0:
        raise ValueError("Completed workout requires duration")

    if status != "completed" and duration_minutes != 0:
        raise ValueError("Non-workout days require zero duration")

    date = _valid_date(date).isoformat()

    with _database_connection() as connection:

        connection.execute("""

            INSERT INTO habit_attendance (

                user_id,
                date,
                status,
                duration_minutes,
                is_test

            ) VALUES (?, ?, ?, ?, ?)

            ON CONFLICT(user_id, date, is_test)

            DO UPDATE SET

                status = excluded.status,

                duration_minutes = excluded.duration_minutes

        """, (

            user_id,

            date,

            status,

            float(duration_minutes),

            int(is_test)
        ))


def get_habit_history(
    user_id,
    include_test=False
):

    _validate_user_id(user_id)
    query = """
        SELECT * FROM habit_attendance
        WHERE user_id = ?
    """

    if not include_test:

        query += " AND is_test = 0"

    query += " ORDER BY date ASC"

    with _database_connection() as connection:

        history = pd.read_sql_query(

            query,

            connection,

            params=(user_id,)
        )

    return history


def save_habit_recommendation(
    result,
    is_test=False
):

    _validate_user_id(result["user_id"])
    prediction = result["prediction"]

    nudge = result["motivational_nudge"]

    schedule = result["schedule"]

    with _database_connection() as connection:

        cursor = connection.execute("""

            INSERT INTO habit_recommendations (

                user_id,
                skip_probability,
                risk_level,
                motivational_message,
                schedule_action,
                original_date,
                recommended_date,
                recommended_time,
                recommended_duration,
                recommendation_json,
                timestamp,
                is_test

            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

        """, (

            result["user_id"],

            prediction["skip_probability"],

            prediction["risk_level"],

            nudge["message"],

            schedule["schedule_action"],

            schedule["original_date"],

            schedule["recommended_date"],

            schedule["recommended_time"],

            schedule["recommended_duration"],

            json.dumps(result, allow_nan=False),

            result["timestamp"],

            int(is_test)
        ))

        return cursor.lastrowid


def get_habit_recommendations(
    user_id,
    include_test=False
):

    _validate_user_id(user_id)
    query = """
        SELECT * FROM habit_recommendations
        WHERE user_id = ?
    """

    if not include_test:

        query += " AND is_test = 0"

    query += " ORDER BY id DESC"

    with _database_connection() as connection:

        history = pd.read_sql_query(

            query,

            connection,

            params=(user_id,)
        )

    return history


def get_trainer_activity(
    user_id
):

    _validate_user_id(user_id)
    with _database_connection() as connection:

        table_exists = connection.execute("""

            SELECT name FROM sqlite_master

            WHERE type = 'table'

            AND name = 'workout_sessions'

        """).fetchone()

        if table_exists is None:

            return pd.DataFrame(columns=[

                "date",

                "exercise_records",

                "total_repetitions",

                "duration_minutes"
            ])

        activity = pd.read_sql_query("""

            SELECT

                DATE(session_date) AS date,

                COUNT(*) AS exercise_records,

                SUM(repetitions) AS total_repetitions,

                ROUND(
                    SUM(duration_seconds) / 60.0, 2
                ) AS duration_minutes

            FROM workout_sessions

            WHERE user_id = ?

            AND is_test = 0

            GROUP BY DATE(session_date)

            ORDER BY date ASC

        """, connection, params=(user_id,))

    return activity


def get_recent_trainer_behavior(
    user_id,
    reference_date=None
):

    if reference_date is None:

        reference_date = datetime.now().date()

    end_date = pd.Timestamp(reference_date).normalize()

    start_date = end_date - pd.Timedelta(days=6)

    activity = get_trainer_activity(user_id)

    dates = pd.to_datetime(
        activity["date"]
    ).dt.normalize()

    past_dates = dates[dates <= end_date]

    recent_dates = past_dates[
        past_dates >= start_date
    ]

    if past_dates.empty:

        days_since = None

    else:

        days_since = int(
            (end_date - past_dates.max()).days
        )

    return {

        "workouts_last_7_days": int(
            recent_dates.nunique()
        ),

        "days_since_last_workout": days_since,

        "has_recorded_history": not past_dates.empty
    }
