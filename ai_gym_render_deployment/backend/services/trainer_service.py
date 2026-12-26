import numpy as np

from collections import Counter


def calculate_angle(a, b, c):

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = (
        np.arctan2(c[1] - b[1], c[0] - b[0])
        - np.arctan2(a[1] - b[1], a[0] - b[0])
    )

    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle

    return angle

def get_curl_feedback(elbow_angle, shoulder_angle):

    if shoulder_angle > 30:
        return "Keep your upper arm steady!"

    elif elbow_angle > 150:
        return "Curl your arm slowly!"

    elif elbow_angle < 60:
        return "Good curl! Lower slowly."

    else:
        return "Keep moving slowly!"

def update_squat_counter(knee_angle, stage, counter):

    if knee_angle > 160:

        if stage == "down":
            counter += 1

        stage = "up"

    elif knee_angle < 100 and stage == "up":

        stage = "down"

    return stage, counter

def get_squat_feedback(knee_angle, hip_angle):

    if knee_angle > 160:
        return "Ready! Begin your squat."

    elif hip_angle < 45:
        return "Check your torso position."

    elif knee_angle < 100:
        return "Squat depth reached. Rise slowly."

    else:
        return "Move slowly and stay balanced."

def update_pushup_counter(elbow_angle, stage, counter):

    if elbow_angle > 150:

        if stage == "down":
            counter += 1

        stage = "up"

    elif elbow_angle < 90 and stage == "up":

        stage = "down"

    return stage, counter

def get_pushup_feedback(elbow_angle, body_angle):

    if body_angle < 160:
        return "Keep your body aligned!"

    elif elbow_angle > 150:
        return "Ready! Lower your body slowly."

    elif elbow_angle < 90:
        return "Depth reached. Push up slowly."

    else:
        return "Maintain a controlled movement."

def process_exercise(exercise, points, stage, counter):

    shoulder = points["shoulder"]
    elbow = points["elbow"]
    wrist = points["wrist"]
    hip = points["hip"]
    knee = points["knee"]
    ankle = points["ankle"]

    if exercise == "bicep_curl":

        angle1 = calculate_angle(
            shoulder, elbow, wrist
        )

        angle2 = calculate_angle(
            elbow, shoulder, hip
        )

        if angle1 > 150:
            stage = "down"

        elif angle1 < 60 and stage == "down":
            stage = "up"
            counter += 1

        feedback = get_curl_feedback(angle1, angle2)

        label1 = "Elbow"
        label2 = "Shoulder"

    elif exercise == "squat":

        angle1 = calculate_angle(hip, knee, ankle)

        angle2 = calculate_angle(shoulder, hip, knee)

        stage, counter = update_squat_counter(
            angle1, stage, counter
        )

        feedback = get_squat_feedback(angle1, angle2)

        label1 = "Knee"
        label2 = "Hip"

    elif exercise == "pushup":

        angle1 = calculate_angle(
            shoulder, elbow, wrist
        )

        angle2 = calculate_angle(
            shoulder, hip, ankle
        )

        stage, counter = update_pushup_counter(
            angle1, stage, counter
        )

        feedback = get_pushup_feedback(angle1, angle2)

        label1 = "Elbow"
        label2 = "Body"

    else:
        raise ValueError("Unsupported exercise")

    return {
        "exercise": exercise,
        "stage": stage,
        "counter": counter,
        "angle1": angle1,
        "angle2": angle2,
        "label1": label1,
        "label2": label2,
        "feedback": feedback
    }

def extract_body_points(results, image, exercise):
    from mediapipe import solutions
    mp_pose = solutions.pose

    if not results.pose_landmarks:
        return None

    landmarks = results.pose_landmarks.landmark

    height, width = image.shape[:2]

    landmark_map = {
        "shoulder": mp_pose.PoseLandmark.LEFT_SHOULDER,
        "elbow": mp_pose.PoseLandmark.LEFT_ELBOW,
        "wrist": mp_pose.PoseLandmark.LEFT_WRIST,
        "hip": mp_pose.PoseLandmark.LEFT_HIP,
        "knee": mp_pose.PoseLandmark.LEFT_KNEE,
        "ankle": mp_pose.PoseLandmark.LEFT_ANKLE
    }

    required_points = {
        "bicep_curl": ["shoulder", "elbow", "wrist", "hip"],
        "squat": ["shoulder", "hip", "knee", "ankle"],
        "pushup": ["shoulder", "elbow", "wrist", "hip", "ankle"]
    }

    points = {}

    for name, landmark_id in landmark_map.items():

        point = landmarks[landmark_id.value]

        if point.visibility < 0.5:

            if name in required_points[exercise]:
                return None

        points[name] = [
            point.x * width,
            point.y * height
        ]

    return points

def calculate_body_orientation(shoulder, hip):

    dx = hip[0] - shoulder[0]
    dy = hip[1] - shoulder[1]

    orientation = np.degrees(
        np.arctan2(abs(dy), abs(dx))
    )

    return orientation

def identify_exercise(points):

    shoulder = points["shoulder"]
    elbow = points["elbow"]
    wrist = points["wrist"]
    hip = points["hip"]
    knee = points["knee"]
    ankle = points["ankle"]

    elbow_angle = calculate_angle(
        shoulder, elbow, wrist
    )

    knee_angle = calculate_angle(
        hip, knee, ankle
    )

    body_angle = calculate_angle(
        shoulder, hip, ankle
    )

    orientation = calculate_body_orientation(
        shoulder, hip
    )

    # Push-up detection
    if orientation < 35 and body_angle > 150:
        return "pushup"

    # Squat detection
    elif orientation > 35 and knee_angle < 130:
        return "squat"

    # Bicep curl detection
    elif (
        orientation > 60
        and knee_angle > 150
        and elbow_angle < 130
    ):
        return "bicep_curl"

    else:
        return "unknown"

def extract_auto_points(results, image):
    from mediapipe import solutions
    mp_pose = solutions.pose

    if not results.pose_landmarks:
        return None

    landmarks = results.pose_landmarks.landmark
    height, width = image.shape[:2]

    landmark_map = {
        "shoulder": mp_pose.PoseLandmark.LEFT_SHOULDER,
        "elbow": mp_pose.PoseLandmark.LEFT_ELBOW,
        "wrist": mp_pose.PoseLandmark.LEFT_WRIST,
        "hip": mp_pose.PoseLandmark.LEFT_HIP,
        "knee": mp_pose.PoseLandmark.LEFT_KNEE,
        "ankle": mp_pose.PoseLandmark.LEFT_ANKLE
    }

    points = {}

    for name, landmark_id in landmark_map.items():

        point = landmarks[landmark_id.value]

        if point.visibility < 0.3:
            return None

        points[name] = [
            point.x * width,
            point.y * height
        ]

    return points

def stabilize_prediction(history, current_exercise):

    valid_predictions = [
        prediction for prediction in history
        if prediction != "unknown"
    ]

    if not valid_predictions:
        return current_exercise

    prediction, frequency = Counter(
        valid_predictions
    ).most_common(1)[0]

    if frequency >= 3:
        return prediction

    return current_exercise

exercise_database = {

    "bicep_curl": {
        "name": "Bicep Curls",
        "muscle_group": "Arms",
        "category": "Strength",
        "seconds_per_rep": 4
    },

    "squat": {
        "name": "Squats",
        "muscle_group": "Lower Body",
        "category": "Strength",
        "seconds_per_rep": 4
    },

    "pushup": {
        "name": "Push-ups",
        "muscle_group": "Chest and Arms",
        "category": "Strength",
        "seconds_per_rep": 4
    }
}

fitness_levels = {

    "beginner": {
        "sets": 2,
        "reps": 6,
        "rest": 60
    },

    "intermediate": {
        "sets": 3,
        "reps": 10,
        "rest": 60
    },

    "advanced": {
        "sets": 4,
        "reps": 12,
        "rest": 60
    }
}

fitness_goals = {

    "weight_loss": [
        "squat", "pushup", "bicep_curl"
    ],

    "muscle_gain": [
        "pushup", "bicep_curl", "squat"
    ],

    "general_fitness": [
        "squat", "bicep_curl", "pushup"
    ],

    "strength": [
        "squat", "pushup", "bicep_curl"
    ]
}

def generate_workout_plan(
    fitness_level,
    goal,
    available_minutes,
    preferred_exercises=None
):

    if fitness_level not in fitness_levels:
        raise ValueError("Invalid fitness level")

    if goal not in fitness_goals:
        raise ValueError("Invalid fitness goal")

    if available_minutes <= 0:
        raise ValueError("Workout time must be positive")

    config = fitness_levels[fitness_level]

    selected_exercises = fitness_goals[goal]

    if preferred_exercises is not None:

        selected_exercises = [
            exercise
            for exercise in selected_exercises
            if exercise in preferred_exercises
        ]

    workout_plan = []

    remaining_seconds = available_minutes * 60

    for exercise in selected_exercises:

        details = exercise_database[exercise]

        sets = config["sets"]
        reps = config["reps"]
        rest = config["rest"]

        seconds_per_set = (
            reps * details["seconds_per_rep"]
            + rest
        )

        while (
            sets > 0
            and sets * seconds_per_set > remaining_seconds
        ):
            sets -= 1

        if sets == 0:
            continue

        exercise_duration = sets * seconds_per_set

        workout_plan.append({
            "exercise": details["name"],
            "exercise_id": exercise,
            "muscle_group": details["muscle_group"],
            "sets": sets,
            "reps": reps,
            "rest_seconds": rest,
            "duration_minutes": round(
                exercise_duration / 60, 2
            )
        })

        remaining_seconds -= exercise_duration

    return {
        "fitness_level": fitness_level,
        "goal": goal,
        "available_minutes": available_minutes,
        "estimated_duration": round(
            available_minutes - remaining_seconds / 60,
            2
        ),
        "workout_plan": workout_plan
    }
