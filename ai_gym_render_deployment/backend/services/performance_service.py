from datetime import datetime
from numbers import Real
import json
import math
import sys
import time

import numpy as np
import pandas as pd


def _database_connection():
    from backend.database import get_db
    return get_db()


def _validate_user_id(user_id):
    if isinstance(user_id, bool) or not isinstance(user_id, (str, int)) or not str(user_id).strip():
        raise ValueError("A valid user ID is required")



performance_exercises = {

    "bicep_curl": {

        "name": "Bicep Curls",

        "primary_joint": "elbow",

        "secondary_joint": "shoulder",

        "extended_angle": 150,

        "flexed_angle": 60,

        "reference_rom": 90,

        "secondary_reference": 30,

        "required_landmarks": [
            "shoulder",
            "elbow",
            "wrist",
            "hip"
        ]
    },

    "squat": {

        "name": "Squats",

        "primary_joint": "knee",

        "secondary_joint": "hip",

        "extended_angle": 160,

        "flexed_angle": 100,

        "reference_rom": 60,

        "secondary_reference": 45,

        "required_landmarks": [
            "shoulder",
            "hip",
            "knee",
            "ankle"
        ]
    },

    "pushup": {

        "name": "Push-ups",

        "primary_joint": "elbow",

        "secondary_joint": "body_alignment",

        "extended_angle": 150,

        "flexed_angle": 90,

        "reference_rom": 60,

        "secondary_reference": 160,

        "required_landmarks": [
            "shoulder",
            "elbow",
            "wrist",
            "hip",
            "ankle"
        ]
    }
}


performance_weights = {

    "range_of_motion": 0.35,

    "movement_consistency": 0.25,

    "movement_smoothness": 0.20,

    "body_alignment": 0.20
}


def calculate_joint_angle(a, b, c):

    a = np.asarray(a, dtype=float)

    b = np.asarray(b, dtype=float)

    c = np.asarray(c, dtype=float)


    if not all(
        point.shape == (2,)
        and np.isfinite(point).all()
        for point in [a, b, c]
    ):

        raise ValueError("Invalid landmark coordinates")


    vector_ba = a - b

    vector_bc = c - b


    denominator = (

        np.linalg.norm(vector_ba)

        * np.linalg.norm(vector_bc)
    )


    if denominator < 1e-8:

        raise ValueError("Overlapping joint coordinates")


    cosine_angle = np.dot(

        vector_ba,

        vector_bc

    ) / denominator


    cosine_angle = np.clip(
        cosine_angle, -1.0, 1.0
    )


    angle = np.degrees(
        np.arccos(cosine_angle)
    )


    return round(float(angle), 2)


def extract_performance_landmarks(
    results,
    image,
    exercise,
    side="left",
    visibility_threshold=0.5
):

    from mediapipe import solutions
    mp_pose = solutions.pose
    if exercise not in performance_exercises:

        raise ValueError("Unsupported exercise")


    if side not in {"left", "right"}:

        raise ValueError("Invalid body side")


    if not 0 <= visibility_threshold <= 1:

        raise ValueError("Invalid visibility threshold")


    if results.pose_landmarks is None:

        return None


    height, width = image.shape[:2]

    landmarks = results.pose_landmarks.landmark

    points = {}

    visibility_scores = {}


    required_landmarks = performance_exercises[
        exercise
    ]["required_landmarks"]


    for joint in required_landmarks:

        landmark_name = (
            side.upper() + "_" + joint.upper()
        )

        landmark_index = getattr(

            mp_pose.PoseLandmark,

            landmark_name
        ).value


        landmark = landmarks[landmark_index]


        if not np.isfinite(landmark.visibility) or not visibility_threshold <= landmark.visibility <= 1:

            return None


        coordinates = np.array([

            landmark.x * width,

            landmark.y * height

        ])


        if not np.isfinite(coordinates).all():

            return None


        points[joint] = coordinates

        visibility_scores[joint] = float(
            landmark.visibility
        )


    return {

        "points": points,

        "visibility_scores": visibility_scores,

        "average_visibility": round(

            float(np.mean(
                list(visibility_scores.values())
            )),

            4
        ),

        "side": side
    }


def analyze_exercise_angles(exercise, points):

    if exercise == "bicep_curl":

        primary_angle = calculate_joint_angle(

            points["shoulder"],

            points["elbow"],

            points["wrist"]
        )

        secondary_angle = calculate_joint_angle(

            points["elbow"],

            points["shoulder"],

            points["hip"]
        )


    elif exercise == "squat":

        primary_angle = calculate_joint_angle(

            points["hip"],

            points["knee"],

            points["ankle"]
        )

        secondary_angle = calculate_joint_angle(

            points["shoulder"],

            points["hip"],

            points["knee"]
        )


    elif exercise == "pushup":

        primary_angle = calculate_joint_angle(

            points["shoulder"],

            points["elbow"],

            points["wrist"]
        )

        secondary_angle = calculate_joint_angle(

            points["shoulder"],

            points["hip"],

            points["ankle"]
        )


    else:

        raise ValueError("Unsupported exercise")


    config = performance_exercises[exercise]


    if primary_angle >= config["extended_angle"]:

        movement_phase = "extended"


    elif primary_angle <= config["flexed_angle"]:

        movement_phase = "flexed"


    else:

        movement_phase = "transition"


    return {

        "exercise": exercise,

        "primary_joint": config["primary_joint"],

        "primary_angle": primary_angle,

        "secondary_joint": config["secondary_joint"],

        "secondary_angle": secondary_angle,

        "movement_phase": movement_phase
    }


def validate_motion_data(data):

    if data is None or data.empty:

        return {
            "status": "insufficient_data",
            "ready_for_analysis": False
        }

    required_columns = [
        "elapsed_seconds",
        "primary_angle",
        "secondary_angle",
        "visibility"
    ]

    if not set(required_columns).issubset(data.columns):
        raise ValueError("Missing motion data columns")

    if not np.isfinite(
        data[required_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite motion measurements")

    if not data["visibility"].between(0, 1).all() or (data["elapsed_seconds"] < 0).any():
        raise ValueError("Visibility and elapsed time outside valid ranges")

    timestamps = data["elapsed_seconds"].to_numpy(dtype=float)

    angles = data["primary_angle"].to_numpy(dtype=float)

    time_differences = np.diff(timestamps)

    angle_differences = np.abs(np.diff(angles))

    if np.any(time_differences <= 0):
        raise ValueError("Invalid motion timestamps")

    angular_velocity = (
        angle_differences / time_differences
    )

    large_gaps = int(
        np.sum(time_differences > 0.5)
    )

    abrupt_changes = int(
        np.sum(angular_velocity > 500)
    )

    abrupt_percentage = (
        abrupt_changes / len(angular_velocity) * 100
        if len(angular_velocity) > 0 else 0
    )

    observed_duration = float(
        timestamps[-1] - timestamps[0]
    )

    ready = (
        len(data) >= 50
        and observed_duration >= 10
        and large_gaps == 0
        and abrupt_percentage <= 5
        and data["visibility"].mean() >= 0.7
        and data["primary_angle"].between(0, 180).all()
        and data["secondary_angle"].between(0, 180).all()
    )

    return {
        "total_samples": len(data),

        "observed_duration": round(
            observed_duration, 2
        ),

        "average_visibility": round(
            float(data["visibility"].mean()), 4
        ),

        "minimum_angle": round(
            float(angles.min()), 2
        ),

        "maximum_angle": round(
            float(angles.max()), 2
        ),

        "observed_rom": round(
            float(angles.max() - angles.min()), 2
        ),

        "large_tracking_gaps": large_gaps,

        "abrupt_angle_changes": abrupt_changes,

        "abrupt_change_percentage": round(
            abrupt_percentage, 2
        ),

        "ready_for_analysis": bool(ready),

        "status": (
            "acceptable" if ready
            else "needs_improvement"
        )
    }


def segment_repetitions(data, exercise):

    if exercise not in performance_exercises:
        raise ValueError("Unsupported exercise")

    config = performance_exercises[exercise]

    extended = config["extended_angle"]

    flexed = config["flexed_angle"]

    data = data.reset_index(drop=True)

    angle_column = (
        "smoothed_angle"
        if "smoothed_angle" in data.columns
        else "primary_angle"
    )

    repetitions = []

    start_index = None

    flexion_reached = False

    for index, row in data.iterrows():

        angle = row[angle_column]

        if index > 0:

            gap = (
                row["elapsed_seconds"]
                - data.iloc[index - 1]["elapsed_seconds"]
            )

            if gap > 0.5 or gap <= 0:

                start_index = None

                flexion_reached = False

        if start_index is None:

            if angle >= extended:

                start_index = index

        elif not flexion_reached:

            if angle >= extended:

                start_index = index

            elif angle <= flexed:

                flexion_reached = True

        elif angle >= extended:

            rep_data = data.iloc[
                start_index:index + 1
            ].copy()

            duration = (
                rep_data["elapsed_seconds"].iloc[-1]
                - rep_data["elapsed_seconds"].iloc[0]
            )

            if duration >= 0.8 and len(rep_data) >= 5:

                repetitions.append(rep_data)

            start_index = index

            flexion_reached = False

    return repetitions


def calculate_repetition_metrics(
    repetition,
    exercise,
    repetition_number
):

    config = performance_exercises[exercise]

    angle_column = (
        "smoothed_angle"
        if "smoothed_angle" in repetition.columns
        else "primary_angle"
    )

    minimum_angle = float(
        repetition[angle_column].min()
    )

    maximum_angle = float(
        repetition[angle_column].max()
    )

    rom = maximum_angle - minimum_angle

    duration = float(
        repetition["elapsed_seconds"].iloc[-1]
        - repetition["elapsed_seconds"].iloc[0]
    )

    reference_rom = config["reference_rom"]

    rom_score = np.clip(
        rom / reference_rom * 100,
        0,
        100
    )

    return {

        "exercise": exercise,

        "repetition_number": repetition_number,

        "minimum_angle": round(minimum_angle, 2),

        "maximum_angle": round(maximum_angle, 2),

        "range_of_motion": round(rom, 2),

        "reference_rom": reference_rom,

        "rom_score": round(float(rom_score), 2),

        "duration_seconds": round(duration, 2),

        "average_secondary_angle": round(
            float(
                repetition["secondary_angle"].mean()
            ),
            2
        ),

        "average_visibility": round(
            float(repetition["visibility"].mean()),
            4
        ),

        "total_samples": len(repetition)
    }


def summarize_range_of_motion(metrics_df):

    if metrics_df.empty:

        return {
            "total_repetitions": 0,
            "status": "insufficient_repetitions"
        }

    return {

        "total_repetitions": len(metrics_df),

        "average_rom": round(
            float(
                metrics_df["range_of_motion"].mean()
            ),
            2
        ),

        "minimum_rom": round(
            float(
                metrics_df["range_of_motion"].min()
            ),
            2
        ),

        "maximum_rom": round(
            float(
                metrics_df["range_of_motion"].max()
            ),
            2
        ),

        "average_rom_score": round(
            float(
                metrics_df["rom_score"].mean()
            ),
            2
        ),

        "average_rep_duration": round(
            float(
                metrics_df["duration_seconds"].mean()
            ),
            2
        ),

        "status": "completed"
    }


def calculate_movement_consistency(metrics_df):

    if len(metrics_df) < 2:

        return {
            "consistency_score": None,
            "status": "insufficient_repetitions"
        }

    rom_values = metrics_df[
        "range_of_motion"
    ].to_numpy(dtype=float)

    duration_values = metrics_df[
        "duration_seconds"
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(rom_values).all()
        or not np.isfinite(duration_values).all()
        or np.any(rom_values <= 0)
        or np.any(duration_values <= 0)
    ):
        raise ValueError("Invalid repetition measurements")

    rom_cv = (
        np.std(rom_values)
        / np.mean(rom_values)
        * 100
    )

    duration_cv = (
        np.std(duration_values)
        / np.mean(duration_values)
        * 100
    )

    rom_consistency = np.clip(
        100 - rom_cv, 0, 100
    )

    timing_consistency = np.clip(
        100 - duration_cv, 0, 100
    )

    consistency_score = (
        rom_consistency * 0.5
        + timing_consistency * 0.5
    )

    return {

        "total_repetitions": len(metrics_df),

        "rom_variation_percentage": round(
            float(rom_cv), 2
        ),

        "duration_variation_percentage": round(
            float(duration_cv), 2
        ),

        "rom_consistency_score": round(
            float(rom_consistency), 2
        ),

        "timing_consistency_score": round(
            float(timing_consistency), 2
        ),

        "consistency_score": round(
            float(consistency_score), 2
        ),

        "status": "completed"
    }


def calculate_movement_smoothness(repetition):

    if len(repetition) < 10:

        return {
            "smoothness_score": None,
            "status": "insufficient_samples"
        }

    timestamps = repetition[
        "elapsed_seconds"
    ].to_numpy(dtype=float)

    angle_column = (
        "smoothed_angle"
        if "smoothed_angle" in repetition.columns
        else "primary_angle"
    )

    angles = repetition[
        angle_column
    ].to_numpy(dtype=float)

    time_gaps = np.diff(timestamps)

    if (
        not np.isfinite(timestamps).all()
        or not np.isfinite(angles).all()
        or np.any(time_gaps <= 0)
        or np.any(time_gaps > 0.5)
    ):

        return {
            "smoothness_score": None,
            "status": "invalid_tracking"
        }

    duration = timestamps[-1] - timestamps[0]

    rom = angles.max() - angles.min()

    if duration <= 0 or rom <= 0:

        return {
            "smoothness_score": None,
            "status": "insufficient_movement"
        }

    normalized_time = (
        timestamps - timestamps[0]
    ) / duration

    normalized_angles = (
        angles - angles.min()
    ) / rom

    uniform_time = np.linspace(
        0, 1, 50
    )

    resampled_angles = np.interp(
        uniform_time,
        normalized_time,
        normalized_angles
    )

    filtered_angles = (
        pd.Series(resampled_angles)
        .rolling(
            window=5,
            center=True,
            min_periods=1
        )
        .mean()
        .to_numpy()
    )

    total_movement = np.sum(
        np.abs(np.diff(filtered_angles))
    )

    turning_point = np.argmin(
        filtered_angles
    )

    expected_movement = (

        abs(
            filtered_angles[0]
            - filtered_angles[turning_point]
        )

        + abs(
            filtered_angles[-1]
            - filtered_angles[turning_point]
        )
    )

    if total_movement <= 1e-8:

        return {
            "smoothness_score": None,
            "status": "insufficient_movement"
        }

    smoothness_score = np.clip(

        expected_movement
        / total_movement
        * 100,

        0,
        100
    )

    return {

        "smoothness_score": round(
            float(smoothness_score), 2
        ),

        "total_normalized_movement": round(
            float(total_movement), 4
        ),

        "expected_normalized_movement": round(
            float(expected_movement), 4
        ),

        "status": "completed"
    }


def calculate_body_alignment(
    repetition,
    exercise
):

    if exercise not in performance_exercises:

        raise ValueError("Unsupported exercise")

    angles = repetition[
        "secondary_angle"
    ].to_numpy(dtype=float)

    if (
        len(angles) == 0
        or not np.isfinite(angles).all()
        or np.any(angles < 0)
        or np.any(angles > 180)
    ):

        return {
            "alignment_score": None,
            "status": "invalid_measurements"
        }

    reference = performance_exercises[
        exercise
    ]["secondary_reference"]

    if exercise == "bicep_curl":

        acceptable_frames = angles <= reference

    else:

        acceptable_frames = angles >= reference

    alignment_score = (
        np.mean(acceptable_frames) * 100
    )

    return {

        "average_secondary_angle": round(
            float(np.mean(angles)), 2
        ),

        "reference_angle": reference,

        "acceptable_frames": int(
            acceptable_frames.sum()
        ),

        "total_frames": len(angles),

        "alignment_score": round(
            float(alignment_score), 2
        ),

        "status": "completed"
    }


def calculate_composite_performance(
    rom_score,
    consistency_score,
    smoothness_score,
    alignment_score
):

    component_scores = {

        "range_of_motion": rom_score,

        "movement_consistency": consistency_score,

        "movement_smoothness": smoothness_score,

        "body_alignment": alignment_score
    }

    for name, value in component_scores.items():

        if value is None or not np.isfinite(value):

            return {

                "performance_score": None,

                "status": "insufficient_data",

                "missing_component": name
            }

        if not 0 <= value <= 100:

            raise ValueError(
                f"Invalid component score: {name}"
            )

    weighted_scores = {

        name: round(
            float(value * performance_weights[name]),
            4
        )

        for name, value in component_scores.items()
    }

    performance_score = round(
        sum(weighted_scores.values()),
        2
    )

    if performance_score >= 90:

        category = "Excellent"

    elif performance_score >= 75:

        category = "Good"

    elif performance_score >= 60:

        category = "Fair"

    else:

        category = "Needs improvement"

    return {

        "component_scores": component_scores,

        "weighted_scores": weighted_scores,

        "performance_score": performance_score,

        "performance_category": category,

        "status": "completed",

        "is_clinically_validated": False
    }


def generate_performance_feedback(result):

    if result["status"] != "completed":

        return [
            "More valid movement data is required."
        ]

    scores = result["component_scores"]

    feedback = []

    if scores["range_of_motion"] < 80:

        feedback.append(
            "Review your comfortable range of motion."
        )

    if scores["movement_consistency"] < 80:

        feedback.append(
            "Try maintaining a consistent repetition pace."
        )

    if scores["movement_smoothness"] < 80:

        feedback.append(
            "Focus on controlled movement without unnecessary direction changes."
        )

    if scores["body_alignment"] < 80:

        feedback.append(
            "Review your exercise positioning and camera angle."
        )

    if not feedback:

        feedback.append(
            "All measured components achieved the prototype performance targets."
        )

    weakest_component = min(
        scores,
        key=scores.get
    )

    feedback.append(

        "Lowest-scoring measured component: "

        + weakest_component.replace(
            "_", " "
        )
    )

    return feedback


def analyze_workout_performance(
    data,
    exercise,
    tracking_side="right",
    is_simulated=False
):

    if exercise not in performance_exercises:
        raise ValueError("Unsupported exercise")

    if tracking_side not in {"left", "right"}:
        raise ValueError("Invalid tracking side")
    if not isinstance(is_simulated, bool):
        raise ValueError("is_simulated must be boolean")
    if data is not None and not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    if data is not None and "is_simulated" in data.columns:
        if not data["is_simulated"].isin([True, False]).all() or data["is_simulated"].nunique() > 1:
            raise ValueError("Mixed or invalid simulation markers")
        if not data.empty and bool(data["is_simulated"].iloc[0]) != is_simulated:
            raise ValueError("Simulation marker mismatch")
    quality = validate_motion_data(data)

    if not quality["ready_for_analysis"]:

        return {
            "exercise": exercise,
            "status": "insufficient_motion_quality",
            "motion_quality": quality,
            "performance_score": None
        }

    prepared_data = data.copy().reset_index(drop=True)

    prepared_data["smoothed_angle"] = (
        prepared_data["primary_angle"]
        .rolling(window=3, center=True, min_periods=1)
        .median()
    )

    repetitions = segment_repetitions(
        prepared_data,
        exercise
    )

    if len(repetitions) < 2:

        return {
            "exercise": exercise,
            "status": "insufficient_repetitions",
            "total_repetitions": len(repetitions),
            "performance_score": None
        }

    metrics = []

    smoothness_scores = []

    alignment_scores = []

    for number, repetition in enumerate(
        repetitions, start=1
    ):

        metrics.append(
            calculate_repetition_metrics(
                repetition,
                exercise,
                number
            )
        )

        smoothness_scores.append(
            calculate_movement_smoothness(
                repetition
            )["smoothness_score"]
        )

        alignment_scores.append(
            calculate_body_alignment(
                repetition,
                exercise
            )["alignment_score"]
        )

    metrics_df = pd.DataFrame(metrics)

    rom_result = summarize_range_of_motion(
        metrics_df
    )

    consistency_result = calculate_movement_consistency(
        metrics_df
    )

    smoothness = (
        float(np.mean(smoothness_scores))
        if all(
            value is not None
            for value in smoothness_scores
        )
        else None
    )

    alignment = (
        float(np.mean(alignment_scores))
        if all(
            value is not None
            for value in alignment_scores
        )
        else None
    )

    result = calculate_composite_performance(

        rom_result.get("average_rom_score"),

        consistency_result.get("consistency_score"),

        smoothness,

        alignment
    )

    result.update({

        "exercise": exercise,

        "exercise_name": performance_exercises[
            exercise
        ]["name"],

        "tracking_side": tracking_side,

        "total_repetitions": len(repetitions),

        "average_rom": rom_result["average_rom"],

        "average_rep_duration": rom_result[
            "average_rep_duration"
        ],

        "duration_seconds": quality[
            "observed_duration"
        ],

        "motion_quality": quality,

        "repetition_metrics": metrics,

        "is_simulated": bool(is_simulated),

        "is_clinically_validated": False,

        "timestamp": datetime.now().isoformat(
            timespec="seconds"
        )
    })

    result["feedback"] = generate_performance_feedback(
        result
    )

    return result


def generate_synthetic_performance_data(
    exercise,
    repetitions=4
):

    if exercise not in performance_exercises:
        raise ValueError("Unsupported exercise")

    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or not 1 <= repetitions <= 100:
        raise ValueError("Repetitions must be an integer from 1 to 100")
    config = performance_exercises[exercise]

    maximum_angle = min(
        config["extended_angle"] + 10,
        180
    )

    minimum_angle = max(
        config["flexed_angle"] - 10,
        0
    )

    midpoint = (
        maximum_angle + minimum_angle
    ) / 2

    amplitude = (
        maximum_angle - minimum_angle
    ) / 2

    duration = repetitions * 4

    timestamps = np.linspace(
        0,
        duration,
        duration * 20 + 1
    )

    angles = midpoint + amplitude * np.cos(
        2 * np.pi * timestamps / 4
    )

    secondary_angles = {

        "bicep_curl": 15,

        "squat": 90,

        "pushup": 175
    }

    return pd.DataFrame({

        "elapsed_seconds": timestamps,

        "primary_angle": angles,

        "secondary_angle": secondary_angles[exercise],

        "visibility": 0.99,

        "is_simulated": True
    })


def save_performance_session(
    result,
    user_id,
    is_test=False
):

    _validate_user_id(user_id)
    if result["status"] != "completed":

        raise ValueError(
            "Only completed performance results can be saved"
        )

    if result["is_simulated"] and not is_test:

        raise ValueError(
            "Simulated results must be marked as test records"
        )

    scores = result["component_scores"]

    with _database_connection() as connection:

        cursor = connection.execute("""

            INSERT INTO performance_sessions (

                user_id,

                exercise,

                repetitions,

                duration_seconds,

                average_rom,

                rom_score,

                consistency_score,

                smoothness_score,

                alignment_score,

                performance_score,

                performance_category,

                tracking_side,

                timestamp,

                result_json,

                is_simulated,

                is_test

            )

            VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?
            )

        """, (

            user_id,

            result["exercise"],

            result["total_repetitions"],

            result["duration_seconds"],

            result["average_rom"],

            float(scores["range_of_motion"]),

            float(scores["movement_consistency"]),

            float(scores["movement_smoothness"]),

            float(scores["body_alignment"]),

            result["performance_score"],

            result["performance_category"],

            result["tracking_side"],

            result["timestamp"],

            json.dumps(result, allow_nan=False),

            int(result["is_simulated"]),

            int(is_test)
        ))

        session_id = cursor.lastrowid

    return session_id


def get_performance_history(
    user_id,
    include_test=False
):

    _validate_user_id(user_id)
    query = """

        SELECT *

        FROM performance_sessions

        WHERE user_id = ?

    """

    if not include_test:

        query += """
            AND is_test = 0
            AND is_simulated = 0
        """

    query += " ORDER BY timestamp ASC, id ASC"

    with _database_connection() as connection:

        history = pd.read_sql_query(

            query,

            connection,

            params=(user_id,)
        )

    return history


def generate_weekly_performance_report(
    history,
    reference_date=None
):

    if reference_date is None:

        reference_date = datetime.now().date()

    reference_date = pd.Timestamp(
        reference_date
    ).normalize()

    start_date = reference_date - pd.Timedelta(
        days=6
    )

    end_date = reference_date + pd.Timedelta(
        days=1
    )

    if history.empty:

        return {
            "total_sessions": 0,
            "status": "no_records"
        }

    data = history.copy()

    data["timestamp"] = pd.to_datetime(
        data["timestamp"]
    )

    weekly_data = data[

        (data["timestamp"] >= start_date)

        & (data["timestamp"] < end_date)
    ]

    if weekly_data.empty:

        return {
            "total_sessions": 0,
            "status": "no_records"
        }

    exercise_summary = (

        weekly_data.groupby("exercise")

        .agg(

            sessions=("id", "count"),

            total_repetitions=("repetitions", "sum"),

            average_rom=("average_rom", "mean"),

            average_performance=(
                "performance_score", "mean"
            ),

            best_performance=(
                "performance_score", "max"
            )
        )

        .round(2)

        .reset_index()
    )

    return {

        "week_start": start_date.strftime(
            "%Y-%m-%d"
        ),

        "week_end": reference_date.strftime(
            "%Y-%m-%d"
        ),

        "total_sessions": len(weekly_data),

        "total_repetitions": int(
            weekly_data["repetitions"].sum()
        ),

        "average_performance_score": round(
            float(
                weekly_data["performance_score"].mean()
            ),
            2
        ),

        "best_performance_score": round(
            float(
                weekly_data["performance_score"].max()
            ),
            2
        ),

        "average_rom_score": round(
            float(weekly_data["rom_score"].mean()),
            2
        ),

        "average_consistency_score": round(
            float(
                weekly_data["consistency_score"].mean()
            ),
            2
        ),

        "average_smoothness_score": round(
            float(
                weekly_data["smoothness_score"].mean()
            ),
            2
        ),

        "average_alignment_score": round(
            float(
                weekly_data["alignment_score"].mean()
            ),
            2
        ),

        "exercise_summary": exercise_summary.to_dict(orient="records"),

        "contains_test_data": bool(
            weekly_data["is_test"].any()
        ),

        "contains_simulated_data": bool(
            weekly_data["is_simulated"].any()
        ),

        "status": "completed"
    }


def collect_local_motion_data(exercise="bicep_curl", side="right", duration=20, camera_index=0):
    """Explicit local camera recording; only derived angle samples are returned.

    No files or camera frames are retained. Do not call automatically from a
    web request. The caller must arrange user consent and exclusive access.
    """
    if exercise not in performance_exercises or side not in {"left", "right"}:
        raise ValueError("Unsupported exercise or tracking side")
    if isinstance(duration, bool) or not isinstance(duration, Real) or not math.isfinite(duration) or not 1 <= duration <= 120:
        raise ValueError("Duration must be between 1 and 120 seconds")
    import cv2
    from mediapipe import solutions
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    camera = cv2.VideoCapture(camera_index, backend)
    records = []
    try:
        if not camera.isOpened():
            raise RuntimeError("Unable to open webcam")
        with solutions.pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
            # Let the camera initialize before recording timestamps.
            time.sleep(2)
            start = time.monotonic()
            while time.monotonic() - start < duration:
                success, frame = camera.read()
                if not success:
                    time.sleep(0.05)
                    continue
                captured_at = time.monotonic() - start
                results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                extracted = extract_performance_landmarks(results, frame, exercise, side)
                if extracted is None:
                    continue
                try:
                    angles = analyze_exercise_angles(exercise, extracted["points"])
                except ValueError:
                    continue
                records.append({"elapsed_seconds": captured_at, **angles,
                                "visibility": extracted["average_visibility"], "is_simulated": False})
    finally:
        camera.release()
    return pd.DataFrame(records)


def run_live_performance_analyzer(exercise="bicep_curl", side="right", duration=20):
    data = collect_local_motion_data(exercise, side, duration)
    return analyze_workout_performance(data, exercise, tracking_side=side, is_simulated=False)

