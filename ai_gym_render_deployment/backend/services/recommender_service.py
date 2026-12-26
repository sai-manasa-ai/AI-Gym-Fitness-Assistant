from datetime import datetime
from functools import lru_cache
from numbers import Real, Integral
from pathlib import Path
import json
import math

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_DIRECTORY = Path(__file__).resolve().parents[2]
DATA_DIRECTORY = PROJECT_DIRECTORY / "data"
MODEL_PATH = PROJECT_DIRECTORY / "models" / "gym_recommender_model.joblib"


@lru_cache(maxsize=1)
def load_recommender_model():
    """Load the trusted, previously fitted project model and metadata."""
    model = joblib.load(MODEL_PATH)
    if model.get("uses_synthetic_gym_data") is not True:
        raise ValueError("Expected the project's simulated gym model")
    ids = model["gym_ids"]
    if len(set(ids)) != len(ids) or model["feature_matrix"].shape[0] != len(ids):
        raise ValueError("Model gym identifiers do not match its feature matrix")
    return model


def _read_demo_csv(filename, id_column, flag_column):
    data = pd.read_csv(DATA_DIRECTORY / filename)
    if data.empty or not data[id_column].is_unique:
        raise ValueError(f"Invalid demo dataset: {filename}")
    if flag_column not in data or not data[flag_column].map(lambda x: str(x).lower() == "true").all():
        raise ValueError(f"Expected demonstration records: {filename}")
    data[flag_column] = True
    return data


def load_gym_database():
    return _read_demo_csv("gym_recommendation_dataset.csv", "gym_id", "is_simulated")


def load_fitness_program_database():
    return _read_demo_csv("fitness_program_database.csv", "program_id", "is_demo_program")


def load_challenge_database():
    return _read_demo_csv("fitness_challenge_database.csv", "challenge_id", "is_demo_challenge")


def _database_connection():
    from backend.database import get_db
    return get_db()


def _validate_user_id(user_id):
    if isinstance(user_id, bool) or not isinstance(user_id, (str, int)) or not str(user_id).strip():
        raise ValueError("A valid user ID is required")


def _number(value, name, minimum, maximum=None, integer=False):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"Invalid {name}")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} outside allowed range")
    if integer and value != int(value):
        raise ValueError(f"Expected integer {name}")


def _validate_top_n(top_n):
    if isinstance(top_n, bool) or not isinstance(top_n, Integral) or top_n < 1:
        raise ValueError("top_n must be a positive integer")


def _validate_workout_preferences(profile):
    if profile.get("fitness_level") not in {"beginner", "intermediate", "advanced"}:
        raise ValueError("Unsupported fitness level")
    if profile.get("fitness_goal") not in {"general_fitness", "weight_loss", "muscle_gain", "strength", "flexibility", "endurance"}:
        raise ValueError("Unsupported fitness goal")
    _number(profile.get("preferred_workout_minutes"), "workout duration", 1, 180)
    _number(profile.get("weekly_workout_goal"), "weekly goal", 1, 7, integer=True)


def _validate_gym_preferences(profile):
    _number(profile.get("latitude"), "latitude", -90, 90)
    _number(profile.get("longitude"), "longitude", -180, 180)
    _number(profile.get("monthly_budget"), "monthly budget", 0)
    _number(profile.get("maximum_distance_km"), "maximum distance", 0)
    if not isinstance(profile.get("city"), str) or not profile["city"].strip():
        raise ValueError("City is required")
    if not isinstance(profile.get("preferred_facilities"), (list, tuple)) or not all(isinstance(x, str) and x.strip() for x in profile["preferred_facilities"]):
        raise ValueError("Preferred facilities must be a list of strings")



recommendation_weights = {
    "goal_match": 0.25,
    "facility_match": 0.25,
    "level_match": 0.15,
    "distance_score": 0.15,
    "affordability_score": 0.10,
    "rating_score": 0.10
}


def calculate_gym_distance(
    user_latitude,
    user_longitude,
    gym_latitude,
    gym_longitude
):

    coordinates = np.array([

        user_latitude,

        user_longitude,

        gym_latitude,

        gym_longitude

    ], dtype=float)

    if not np.isfinite(coordinates).all():

        raise ValueError("Invalid coordinates")

    if not (

        -90 <= user_latitude <= 90

        and -90 <= gym_latitude <= 90

        and -180 <= user_longitude <= 180

        and -180 <= gym_longitude <= 180
    ):

        raise ValueError("Coordinates out of range")

    earth_radius = 6371.0

    lat1, lon1, lat2, lon2 = np.radians(
        coordinates
    )

    delta_latitude = lat2 - lat1

    delta_longitude = lon2 - lon1

    a = (

        np.sin(delta_latitude / 2) ** 2

        + np.cos(lat1)

        * np.cos(lat2)

        * np.sin(delta_longitude / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    c = 2 * np.arctan2(

        np.sqrt(a),

        np.sqrt(1 - a)
    )

    return float(earth_radius * c)


def add_gym_distances(
    gyms,
    profile
):

    result = gyms.copy()

    result["distance_km"] = result.apply(

        lambda row: calculate_gym_distance(

            profile["latitude"],

            profile["longitude"],

            row["latitude"],

            row["longitude"]
        ),

        axis=1
    )

    return result.sort_values(

        "distance_km"

    ).reset_index(drop=True)


def filter_eligible_gyms(
    gyms,
    profile
):

    _validate_gym_preferences(profile)
    budget = float(
        profile["monthly_budget"]
    )

    maximum_distance = float(
        profile["maximum_distance_km"]
    )

    if (

        not np.isfinite(budget)

        or not np.isfinite(maximum_distance)

        or budget < 0

        or maximum_distance < 0
    ):

        raise ValueError("Invalid budget or distance")

    data = add_gym_distances(

        gyms,

        profile
    )

    eligible = data[

        (data["monthly_fee"] <= budget)

        & (data["distance_km"] <= maximum_distance)

        & (

            data["city"].str.lower()

            == profile["city"].lower()
        )
    ]

    return eligible.reset_index(drop=True)


def calculate_gym_match_scores(gym, profile):

    supported_goals = set(
        gym["supported_goals"].split()
    )

    supported_levels = set(
        gym["supported_levels"].split()
    )

    available_facilities = set(
        gym["facilities"].split()
    )

    preferred_facilities = set(
        profile["preferred_facilities"]
    )

    goal_match = float(
        profile["fitness_goal"] in supported_goals
    )

    level_match = float(
        profile["fitness_level"] in supported_levels
    )

    facility_match = (

        len(
            preferred_facilities
            & available_facilities
        ) / len(preferred_facilities)

        if preferred_facilities else 1.0
    )

    maximum_distance = profile[
        "maximum_distance_km"
    ]

    budget = profile["monthly_budget"]

    distance_score = (

        1 - gym["distance_km"] / maximum_distance

        if maximum_distance > 0

        else float(gym["distance_km"] == 0)
    )

    affordability_score = (

        1 - gym["monthly_fee"] / budget

        if budget > 0 else 0
    )

    rating_score = gym["rating"] / 5

    scores = {

        "goal_match": goal_match,

        "facility_match": facility_match,

        "level_match": level_match,

        "distance_score": distance_score,

        "affordability_score": affordability_score,

        "rating_score": rating_score
    }

    scores = {

        name: float(np.clip(value, 0, 1))

        for name, value in scores.items()
    }

    personalized_score = sum(

        scores[name] * recommendation_weights[name]

        for name in recommendation_weights
    ) * 100

    return {

        **scores,

        "personalized_score": round(
            personalized_score, 2
        )
    }


def rank_personalized_gyms(
    gyms,
    profile,
    top_n=5
):

    _validate_top_n(top_n)

    eligible = filter_eligible_gyms(
        gyms,
        profile
    )

    if eligible.empty:
        return eligible

    # Exclude gyms that do not support
    # the user's fitness level.

    eligible = eligible[

        eligible["supported_levels"].apply(

            lambda levels:
            profile["fitness_level"] in levels.split()
        )
    ].reset_index(drop=True)

    if eligible.empty:
        return eligible

    scores = [

        calculate_gym_match_scores(
            gym, profile
        )

        for _, gym in eligible.iterrows()
    ]

    score_df = pd.DataFrame(scores)

    ranked = pd.concat(
        [eligible, score_df],
        axis=1
    )

    ranked = ranked.sort_values(

        ["personalized_score", "distance_km"],

        ascending=[False, True]
    ).reset_index(drop=True)

    ranked["rank"] = np.arange(
        1, len(ranked) + 1
    )

    return ranked.head(top_n).copy()


def create_gym_description(gym):

    return " ".join([

        gym["facilities"],

        gym["supported_goals"],

        gym["supported_levels"]
    ])


def create_user_description(profile):

    return " ".join([

        profile["fitness_goal"],

        profile["fitness_level"],

        *profile["preferred_facilities"]
    ])


def calculate_content_similarity(profile):

    model = load_recommender_model()
    gym_vectorizer = model["vectorizer"]
    gym_feature_matrix = model["feature_matrix"]
    user_description = create_user_description(
        profile
    )

    user_vector = gym_vectorizer.transform(
        [user_description]
    )

    similarity_scores = cosine_similarity(

        user_vector,

        gym_feature_matrix

    ).flatten()

    return pd.DataFrame({

        "gym_id": model["gym_ids"],

        "content_similarity": similarity_scores,

        "content_score": np.round(
            similarity_scores * 100, 2
        )
    })


def recommend_gyms(
    profile,
    top_n=5
):

    _validate_top_n(top_n)

    _validate_workout_preferences(profile)
    gym_database = load_gym_database()
    model = load_recommender_model()
    if set(gym_database["gym_id"]) != set(model["gym_ids"]):
        raise ValueError("Gym dataset and trained model do not match")
    ranked = rank_personalized_gyms(

        gym_database,

        profile,

        top_n=len(gym_database)
    )

    if ranked.empty:
        return ranked

    content_scores = calculate_content_similarity(
        profile
    )

    recommendations = ranked.merge(

        content_scores,

        on="gym_id",

        how="left"
    )

    recommendations["hybrid_score"] = (

        recommendations["personalized_score"] * model["personalized_weight"]

        + recommendations["content_score"] * model["content_weight"]

    ).round(2)

    recommendations = recommendations.sort_values(

        ["hybrid_score", "distance_km"],

        ascending=[False, True]

    ).reset_index(drop=True)

    recommendations["rank"] = np.arange(

        1, len(recommendations) + 1
    )

    return recommendations.head(top_n).copy()


def generate_gym_recommendation_reason(
    gym,
    profile
):

    reasons = ["Demonstration gym (not a verified business)"]

    if gym["goal_match"] == 1:

        reasons.append(
            "Supports your fitness goal"
        )

    if gym["level_match"] == 1:

        reasons.append(
            "Suitable for your fitness level"
        )

    if gym["facility_match"] == 1:

        reasons.append(
            "Includes all preferred facilities"
        )

    elif gym["facility_match"] > 0:

        reasons.append(
            "Includes some preferred facilities"
        )

    reasons.append(

        f"Within budget at Rs. {gym['monthly_fee']:.0f}/month"
    )

    reasons.append(

        f"Approximately {gym['distance_km']:.2f} km straight-line distance"
    )

    if gym["rating"] >= 4.5:

        reasons.append(
            "High demonstration rating"
        )

    return "; ".join(reasons)


def recommend_fitness_programs(
    profile,
    top_n=3
):

    _validate_top_n(top_n)

    _validate_workout_preferences(profile)
    available_minutes = profile[
        "preferred_workout_minutes"
    ]

    weekly_goal = profile[
        "weekly_workout_goal"
    ]

    if available_minutes <= 0:

        raise ValueError("Invalid workout duration")

    if not 1 <= weekly_goal <= 7:

        raise ValueError("Invalid weekly workout goal")

    programs = load_fitness_program_database()

    programs = programs[

        (programs["fitness_level"] == profile["fitness_level"])

        & (programs["fitness_goal"] == profile["fitness_goal"])

        & (programs["session_minutes"] <= available_minutes)

        & (programs["sessions_per_week"] <= weekly_goal)
    ].copy()

    if programs.empty:
        return programs

    programs["duration_match"] = (

        programs["session_minutes"]

        / available_minutes
    )

    programs["frequency_match"] = (

        programs["sessions_per_week"]

        / weekly_goal
    )

    programs["program_score"] = (

        40

        + programs["duration_match"] * 30

        + programs["frequency_match"] * 30

    ).round(2)

    return programs.sort_values(

        "program_score",

        ascending=False

    ).head(top_n).reset_index(drop=True)


def generate_weekly_program_schedule(program):

    sessions = int(
        program["sessions_per_week"]
    )

    duration = int(
        program["session_minutes"]
    )

    if not 1 <= sessions <= 7 or duration <= 0:

        raise ValueError("Invalid program configuration")

    days = [

        "Monday",

        "Tuesday",

        "Wednesday",

        "Thursday",

        "Friday",

        "Saturday",

        "Sunday"
    ]

    workout_indices = [

        int(index * 7 / sessions)

        for index in range(sessions)
    ]

    schedule = []

    for index, day in enumerate(days):

        if index in workout_indices:

            activity = program["program_name"]

            minutes = duration

            status = "Workout"

        else:

            activity = "Rest or comfortable mobility"

            minutes = 0

            status = "Recovery"

        schedule.append({

            "day": day,

            "activity": activity,

            "duration_minutes": minutes,

            "status": status
        })

    return pd.DataFrame(schedule)


def recommend_workout_challenges(profile, top_n=3):

    _validate_top_n(top_n)

    _validate_workout_preferences(profile)
    available_minutes = profile["preferred_workout_minutes"]

    weekly_goal = profile["weekly_workout_goal"]

    if available_minutes <= 0 or not 1 <= weekly_goal <= 7:
        raise ValueError("Invalid workout preferences")

    challenges = load_challenge_database()

    challenges["required_weekly_workouts"] = (
        challenges["target_workouts"]
        / challenges["duration_days"] * 7
    )

    challenges = challenges[
        (challenges["fitness_goal"] == profile["fitness_goal"])
        & (challenges["fitness_level"] == profile["fitness_level"])
        & (challenges["session_minutes"] <= available_minutes)
        & (challenges["required_weekly_workouts"] <= weekly_goal)
    ].copy()

    if challenges.empty:
        return challenges

    challenges["challenge_score"] = (
        50
        + challenges["session_minutes"]
        / available_minutes * 25
        + challenges["required_weekly_workouts"]
        / weekly_goal * 25
    ).round(2)

    return challenges.sort_values(
        "challenge_score",
        ascending=False
    ).head(top_n).reset_index(drop=True)


def calculate_challenge_progress(
    challenge,
    completed_workouts,
    elapsed_days
):

    _number(completed_workouts, "completed workouts", 0, integer=True)
    _number(elapsed_days, "elapsed days", 0, integer=True)
    if completed_workouts < 0 or elapsed_days < 0:
        raise ValueError("Invalid progress values")

    if completed_workouts > elapsed_days:
        raise ValueError("Only one workout per day is counted")

    target = int(challenge["target_workouts"])

    duration = int(challenge["duration_days"])

    if target <= 0 or duration <= 0:
        raise ValueError("Invalid challenge configuration")

    progress = min(
        completed_workouts / target * 100,
        100
    )

    remaining_workouts = max(
        target - completed_workouts,
        0
    )

    remaining_days = max(
        duration - elapsed_days,
        0
    )

    if completed_workouts >= target:
        status = "completed"

    elif elapsed_days >= duration:
        status = "expired"

    elif completed_workouts == 0 and elapsed_days == 0:
        status = "not_started"

    else:
        status = "in_progress"

    return {
        "challenge_id": challenge["challenge_id"],
        "challenge_name": challenge["challenge_name"],
        "target_workouts": target,
        "completed_workouts": completed_workouts,
        "remaining_workouts": remaining_workouts,
        "progress_percentage": round(progress, 2),
        "elapsed_days": elapsed_days,
        "remaining_days": remaining_days,
        "status": status
    }


def get_recommender_fitness_history(
    user_id,
    reference_date=None
):

    _validate_user_id(user_id)
    reference = pd.Timestamp(
        reference_date or datetime.now().date()
    ).normalize()

    start = (reference - pd.Timedelta(days=6)).strftime(
        "%Y-%m-%d"
    )

    end = reference.strftime("%Y-%m-%d")

    workout_history = pd.DataFrame()
    habit_history = pd.DataFrame()
    performance_history = pd.DataFrame()

    with _database_connection() as connection:

        tables = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }

        if "workout_sessions" in tables:

            workout_history = pd.read_sql_query(
                """
                SELECT * FROM workout_sessions
                WHERE user_id = ?
                AND is_test = 0
                AND date(session_date) BETWEEN ? AND ?
                """,
                connection,
                params=(user_id, start, end)
            )

        if "habit_attendance" in tables:

            habit_history = pd.read_sql_query(
                """
                SELECT * FROM habit_attendance
                WHERE user_id = ?
                AND is_test = 0
                AND date BETWEEN ? AND ?
                """,
                connection,
                params=(user_id, start, end)
            )

        if "performance_sessions" in tables:

            performance_history = pd.read_sql_query(
                """
                SELECT * FROM performance_sessions
                WHERE user_id = ?
                AND is_test = 0
                AND is_simulated = 0
                AND date(timestamp) BETWEEN ? AND ?
                """,
                connection,
                params=(user_id, start, end)
            )

    return {
        "workout_history": workout_history,
        "habit_history": habit_history,
        "performance_history": performance_history,
        "period_start": start,
        "period_end": end
    }


def summarize_recommender_history(history):

    workouts = history["workout_history"]

    habits = history["habit_history"]

    performance = history["performance_history"]

    workout_dates = set()

    if not workouts.empty:

        workout_dates.update(
            pd.to_datetime(
                workouts["session_date"]
            ).dt.strftime("%Y-%m-%d")
        )

    completed = 0
    skipped = 0

    if not habits.empty:

        completed = int(
            habits["status"].eq("completed").sum()
        )

        skipped = int(
            habits["status"].eq("skipped").sum()
        )

        workout_dates.update(
            pd.to_datetime(
                habits.loc[
                    habits["status"] == "completed",
                    "date"
                ]
            ).dt.strftime("%Y-%m-%d")
        )

    planned = completed + skipped

    consistency = (
        round(completed / planned * 100, 2)
        if planned > 0 else None
    )

    average_performance = (
        round(float(
            performance["performance_score"].mean()
        ), 2)
        if not performance.empty else None
    )

    return {
        "recorded_workout_days": len(workout_dates),
        "trainer_records": len(workouts),
        "total_repetitions": (
            int(workouts["repetitions"].sum())
            if not workouts.empty else 0
        ),
        "completed_planned_workouts": completed,
        "skipped_workouts": skipped,
        "consistency_percentage": consistency,
        "average_performance_score": average_performance,
        "performance_sessions": len(performance),
        "has_recorded_history": bool(
            not workouts.empty
            or not habits.empty
            or not performance.empty
        )
    }


def adapt_recommendation_profile(profile, history_summary):

    adapted_profile = {
        **profile,
        "preferred_facilities": list(
            profile["preferred_facilities"]
        )
    }

    reasons = []

    if not history_summary["has_recorded_history"]:

        reasons.append(
            "No recorded history. Using selected preferences."
        )

    else:

        consistency = history_summary[
            "consistency_percentage"
        ]

        if consistency is not None and consistency < 60:

            adapted_profile["preferred_workout_minutes"] = min(
                profile["preferred_workout_minutes"],
                20
            )

            reasons.append(
                "Shorter sessions suggested to support consistency."
            )

        performance = history_summary[
            "average_performance_score"
        ]

        if performance is not None and performance < 70:

            if "personal_trainer" not in adapted_profile[
                "preferred_facilities"
            ]:

                adapted_profile[
                    "preferred_facilities"
                ].append("personal_trainer")

            reasons.append(
                "Prioritize access to technique guidance."
            )

        if not reasons:

            reasons.append(
                "Maintain the current selected preferences."
            )

    return {
        "adapted_profile": adapted_profile,
        "adaptation_reasons": reasons,
        "requires_user_confirmation": True
    }


def generate_complete_recommendations(
    profile,
    history_summary=None
):

    _validate_user_id(profile["user_id"])
    _validate_workout_preferences(profile)
    _validate_gym_preferences(profile)
    if history_summary is None:

        history_summary = summarize_recommender_history(
            get_recommender_fitness_history(
                profile["user_id"]
            )
        )

    adaptation = adapt_recommendation_profile(
        profile,
        history_summary
    )

    adapted_profile = adaptation["adapted_profile"]

    gyms = recommend_gyms(
        adapted_profile,
        top_n=5
    )

    if not gyms.empty:

        gyms["recommendation_reason"] = gyms.apply(
            lambda gym: generate_gym_recommendation_reason(
                gym,
                adapted_profile
            ),
            axis=1
        )

    programs = recommend_fitness_programs(
        adapted_profile,
        top_n=3
    )

    challenges = recommend_workout_challenges(
        adapted_profile,
        top_n=3
    )

    schedule = (
        generate_weekly_program_schedule(programs.iloc[0])
        if not programs.empty
        else pd.DataFrame()
    )

    return {
        "user_id": profile["user_id"],
        "original_profile": profile,
        "adapted_profile": adapted_profile,
        "history_summary": history_summary,
        "adaptation_reasons": adaptation["adaptation_reasons"],
        "gym_recommendations": gyms.to_dict("records"),
        "program_recommendations": programs.to_dict("records"),
        "challenge_recommendations": challenges.to_dict("records"),
        "weekly_schedule": schedule.to_dict("records"),
        "requires_user_confirmation": True,
        "uses_synthetic_gym_data": True,
        "timestamp": datetime.now().isoformat(
            timespec="seconds"
        )
    }


def save_recommendation_session(result, is_test=False):

    _validate_user_id(result["user_id"])
    if not is_test:
        raise ValueError("This prototype stores recommendations only as test records")
    if result["uses_synthetic_gym_data"] and not is_test:

        raise ValueError(
            "Synthetic recommendations must be marked as test records"
        )

    gyms = result["gym_recommendations"]
    programs = result["program_recommendations"]
    challenges = result["challenge_recommendations"]

    with _database_connection() as connection:

        cursor = connection.execute("""
            INSERT INTO recommendation_sessions (
                user_id,
                fitness_goal,
                fitness_level,
                gym_count,
                program_count,
                challenge_count,
                top_gym,
                top_gym_score,
                top_program,
                top_challenge,
                recommendation_json,
                timestamp,
                is_simulated,
                is_test
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            result["user_id"],
            result["adapted_profile"]["fitness_goal"],
            result["adapted_profile"]["fitness_level"],
            len(gyms),
            len(programs),
            len(challenges),
            gyms[0]["gym_name"] if gyms else None,
            float(gyms[0]["hybrid_score"]) if gyms else None,
            programs[0]["program_name"] if programs else None,
            challenges[0]["challenge_name"] if challenges else None,
            json.dumps(result, allow_nan=False),
            result["timestamp"],
            int(result["uses_synthetic_gym_data"]),
            int(is_test)
        ))

        session_id = cursor.lastrowid

    return session_id


def get_recommendation_history(
    user_id,
    include_test=False
):

    _validate_user_id(user_id)
    query = """
        SELECT * FROM recommendation_sessions
        WHERE user_id = ?
    """

    if not include_test:

        query += """
            AND is_test = 0
            AND is_simulated = 0
        """

    query += " ORDER BY id DESC"

    with _database_connection() as connection:

        return pd.read_sql_query(
            query,
            connection,
            params=(user_id,)
        )
