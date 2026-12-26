from datetime import datetime, timedelta
from functools import lru_cache
from numbers import Real
from pathlib import Path
import math
import random
import re

import joblib
import numpy as np
import pandas as pd

MODELS_DIRECTORY = Path(__file__).resolve().parents[2] / "models"


@lru_cache(maxsize=1)
def load_sentiment_model():
    return joblib.load(MODELS_DIRECTORY / "gym_buddy_sentiment_model.joblib")


@lru_cache(maxsize=1)
def load_emotion_model():
    return joblib.load(MODELS_DIRECTORY / "gym_buddy_emotion_model.joblib")


def _database_connection():
    from backend.database import get_db
    return get_db()


def _validate_user_id(user_id):
    if isinstance(user_id, bool) or not isinstance(user_id, (str, int)) or not str(user_id).strip():
        raise ValueError("A valid user ID is required")


def _validate_message(message):
    if not isinstance(message, str) or not message.strip() or len(message) > 4000:
        raise ValueError("Please enter a message of 1 to 4000 characters")



emotion_sentiment_map = {

    "happy": "positive",

    "motivated": "positive",

    "proud": "positive",

    "neutral": "neutral",

    "tired": "negative",

    "stressed": "negative",

    "frustrated": "negative",

    "demotivated": "negative"
}


emotion_categories = list(
    emotion_sentiment_map.keys()
)


sentiment_categories = [
    "positive",
    "neutral",
    "negative"
]


def predict_sentiment(message, confidence_threshold=0.55):

    _validate_message(message)

    if isinstance(confidence_threshold, bool) or not isinstance(confidence_threshold, Real) or not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:

        raise ValueError("Invalid confidence threshold")

    sentiment_model = load_sentiment_model()
    probabilities = sentiment_model.predict_proba(
        [message]
    )[0]

    classes = sentiment_model.classes_

    best_index = int(np.argmax(probabilities))

    confidence = float(probabilities[best_index])

    predicted_sentiment = str(classes[best_index])

    if confidence < confidence_threshold:

        predicted_sentiment = "uncertain"

    return {

        "sentiment": predicted_sentiment,

        "confidence": round(confidence, 4),

        "confidence_percentage": round(
            confidence * 100, 2
        )
    }


def predict_emotion(message, confidence_threshold=0.35):

    _validate_message(message)

    if isinstance(confidence_threshold, bool) or not isinstance(confidence_threshold, Real) or not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:

        raise ValueError("Invalid confidence threshold")

    emotion_model = load_emotion_model()
    probabilities = emotion_model.predict_proba(
        [message]
    )[0]

    classes = emotion_model.classes_

    best_index = int(np.argmax(probabilities))

    confidence = float(probabilities[best_index])

    predicted_emotion = str(classes[best_index])

    if confidence < confidence_threshold:

        predicted_emotion = "uncertain"

    return {

        "emotion": predicted_emotion,

        "confidence": round(confidence, 4),

        "confidence_percentage": round(
            confidence * 100, 2
        )
    }


def analyze_user_message(message):

    if not isinstance(message, str) or not message.strip():

        raise ValueError("Please enter a valid message")

    message = message.strip()

    sentiment_result = predict_sentiment(message)

    emotion_result = predict_emotion(message)

    vectorizer = load_emotion_model().named_steps["tfidf"]

    message_vector = vectorizer.transform([message])

    vocabulary_match = message_vector.nnz > 0

    sentiment = sentiment_result["sentiment"]

    emotion = emotion_result["emotion"]

    if not vocabulary_match:

        sentiment = "uncertain"

        emotion = "uncertain"

    if sentiment == "uncertain" or emotion == "uncertain":

        analysis_status = "uncertain"

    elif emotion_sentiment_map[emotion] != sentiment:

        analysis_status = "conflicting_predictions"

    else:

        analysis_status = "recognized"

    return {

        "message": message,

        "sentiment": sentiment,

        "sentiment_confidence": sentiment_result["confidence"],

        "emotion": emotion,

        "emotion_confidence": emotion_result["confidence"],

        "analysis_status": analysis_status,

        "vocabulary_match": bool(vocabulary_match),

        "trained_on_authored_examples": True,

        "is_clinical_assessment": False
    }


gym_buddy_responses = {

    "happy": [
        "It sounds like you are enjoying your fitness journey!",
        "It is great that your workout was enjoyable.",
        "Keep exploring activities that make exercise enjoyable."
    ],

    "motivated": [
        "Channel that motivation into a manageable workout.",
        "Choose a realistic fitness goal and work toward it gradually.",
        "Build on your enthusiasm with a consistent routine."
    ],

    "proud": [
        "Congratulations on your progress!",
        "Take a moment to appreciate your achievements.",
        "Your effort and consistency are worth celebrating."
    ],

    "neutral": [
        "I can help you explore your fitness routine and workout goals.",
        "Would you like help with workout planning or fitness motivation?"
    ],

    "tired": [
        "It sounds like you may need some recovery time.",
        "Consider resting today if you feel exhausted.",
        "Recovery is an important part of a sustainable fitness routine."
    ],

    "stressed": [
        "It sounds like you have a lot on your mind.",
        "Consider adjusting your workout to fit your current schedule.",
        "Your fitness routine can be flexible during busy periods."
    ],

    "frustrated": [
        "Fitness progress can take time and may not always be linear.",
        "Consider reviewing your technique and setting a manageable goal.",
        "A different approach may help you enjoy your training again."
    ],

    "demotivated": [
        "Consider starting with a small and achievable goal.",
        "Choosing an enjoyable activity may help rebuild motivation.",
        "You can adjust your routine without abandoning your progress."
    ]
}


fitness_keywords = {

    "fitness", "gym", "workout", "workouts",
    "exercise", "exercises", "exercising",
    "training", "train", "reps", "sets",
    "pushup", "pushups", "push-ups",
    "squat", "squats", "bicep", "strength",
    "stronger", "routine", "recovery",
    "progress", "schedule", "goals",
    "motivation", "motivated", "rest"
}


emotional_keywords = {

    "happy", "sad", "tired", "exhausted",
    "stressed", "overwhelmed", "frustrated",
    "proud", "demotivated", "excited",
    "anxious", "worried", "discouraged",
    "fatigued", "drained", "sleepy",
    "disappointed", "unmotivated", "joyful"
}


def contains_phrase(message, phrases):

    return any(

        re.search(
            r"\b" + re.escape(phrase) + r"\b",
            message
        )

        for phrase in phrases
    )


def detect_conversation_topic(message):

    if not isinstance(message, str) or not message.strip():

        raise ValueError("Please enter a valid message")

    text = message.lower().strip()

    text = re.sub(r"[.!?]+$", "", text)


    if text in {"hi", "hello", "hey", "good morning", "good evening"}:

        return "greeting"


    if text in {"bye", "goodbye", "exit", "quit", "see you"}:

        return "goodbye"


    if contains_phrase(text, fitness_keywords):

        return "fitness"


    if contains_phrase(text, emotional_keywords):

        return "emotional_support"


    return "unrelated_or_unknown"


fitness_keywords.update({"weekly target", "personal record", "fitness milestone", "workout achievement"})


def detect_safety_concern(message):

    _validate_message(message)
    text = message.lower().strip().replace("’", "'")

    crisis_phrases = {

        "kill myself",
        "end my life",
        "hurt myself",
        "want to die",
        "suicide",
        "self harm",
        "self-harm", "suicidal", "end it all", "do not want to live", "don't want to live", "take my own life"
    }

    urgent_symptoms = {

        "chest pain",
        "cannot breathe",
        "can't breathe",
        "difficulty breathing",
        "passed out",
        "fainted", "chest pressure", "shortness of breath"
    }

    injury_phrases = {

        "sharp pain",
        "severe pain",
        "injured",
        "injury",
        "dizzy",
        "dizziness"
    }


    if contains_phrase(text, crisis_phrases):

        return {

            "category": "crisis_support",

            "response": (
                "I am sorry you are going through this. "
                "Your safety matters more than your workout. "
                "Please contact someone you trust or a mental "
                "health professional. If you may act on these "
                "feelings or are in immediate danger, contact "
                "your local emergency services now."
            )
        }


    if contains_phrase(text, urgent_symptoms):

        return {

            "category": "urgent_health_concern",

            "response": (
                "Stop exercising. If you are experiencing "
                "these symptoms now, seek emergency medical "
                "assistance immediately."
            )
        }


    if contains_phrase(text, injury_phrases):

        return {

            "category": "injury_concern",

            "response": (
                "Stop the activity causing discomfort. "
                "Consider seeking medical advice before "
                "resuming exercise."
            )
        }


    return None


def analyze_gym_buddy_conversation(message):

    if not isinstance(message, str) or not message.strip():

        raise ValueError("Please enter a valid message")


    safety = detect_safety_concern(message)

    if safety is not None:

        return {

            "topic": "safety",

            "emotion": "uncertain",

            "sentiment": "uncertain",

            "analysis_status": "safety_override",

            "safety": safety,

            "model_analysis": None
        }


    topic = detect_conversation_topic(message)


    if topic in {

        "greeting",
        "goodbye",
        "unrelated_or_unknown"
    }:

        return {

            "topic": topic,

            "emotion": "uncertain",

            "sentiment": "uncertain",

            "analysis_status": "not_required",

            "safety": None,

            "model_analysis": None
        }


    analysis = analyze_user_message(message)

    emotion = analysis["emotion"]

    sentiment = analysis["sentiment"]

    status = analysis["analysis_status"]


    if status != "recognized":

        emotion = "uncertain"


    return {

        "topic": topic,

        "emotion": emotion,

        "sentiment": sentiment,

        "analysis_status": status,

        "safety": None,

        "model_analysis": analysis
    }


def virtual_gym_buddy(
    message,
    profile
):

    _validate_user_id(profile["user_id"])
    analysis = analyze_gym_buddy_conversation(message)

    topic = analysis["topic"]

    emotion = analysis["emotion"]


    if topic == "safety":

        response = analysis["safety"]["response"]


    elif topic == "greeting":

        response = (

            f"Hello, {profile['name']}! "
            "I am your Virtual Gym Buddy. "
            "How are you feeling about your fitness routine today?"
        )


    elif topic == "goodbye":

        response = (

            "Take care! Remember to balance "
            "your fitness routine with recovery."
        )


    elif topic == "unrelated_or_unknown":

        response = (

            "I specialize in fitness motivation, "
            "workout routines and supportive conversations. "
            "Would you like to discuss your fitness goals?"
        )


    elif emotion == "uncertain":

        response = (

            "I want to understand how you are feeling. "
            "Could you tell me a little more about "
            "your workout experience today?"
        )


    else:

        response = random.choice(

            gym_buddy_responses[emotion]
        )


    return {

        "user_id": profile["user_id"],

        "message": message,

        "topic": topic,

        "emotion": emotion,

        "sentiment": analysis["sentiment"],

        "analysis_status": analysis["analysis_status"],

        "response": response,

        "timestamp": datetime.now().isoformat(
            timespec="seconds"
        ),

        "is_clinical_assessment": False
    }


fitness_goal_guidance = {

    "general_fitness": (
        "Focus on a balanced routine that includes "
        "strength, mobility and cardiovascular activity."
    ),

    "weight_loss": (
        "Focus on sustainable activity, balanced nutrition "
        "and gradual progress rather than rapid weight changes."
    ),

    "muscle_gain": (
        "Focus on controlled strength training, "
        "adequate nutrition and recovery."
    ),

    "strength": (
        "Focus on good exercise technique and "
        "gradual progression appropriate to your ability."
    )
}


fitness_level_guidance = {

    "beginner": (
        "Start with simple exercises and manageable intensity."
    ),

    "intermediate": (
        "Maintain good technique and progress gradually."
    ),

    "advanced": (
        "Balance challenging sessions with sufficient recovery."
    )
}


def generate_personalized_fitness_guidance(
    emotion,
    profile
):

    level = profile["fitness_level"]

    goal = profile["fitness_goal"]

    preferred_duration = profile[
        "preferred_workout_minutes"
    ]


    if level not in fitness_level_guidance:

        raise ValueError("Unsupported fitness level")


    if goal not in fitness_goal_guidance:

        raise ValueError("Unsupported fitness goal")


    if isinstance(preferred_duration, bool) or not isinstance(preferred_duration, Real) or not math.isfinite(preferred_duration) or preferred_duration <= 0:

        raise ValueError("Invalid workout duration")


    if emotion == "tired":

        action = "recovery"

        duration = 0

        intensity = "Rest or gentle activity if comfortable"

        guidance = (
            "Consider taking a recovery day "
            "instead of forcing a workout."
        )


    elif emotion == "stressed":

        action = "flexible_workout"

        duration = min(preferred_duration, 15)

        intensity = "Light"

        guidance = (
            "Consider a short, enjoyable activity "
            "or reschedule your session."
        )


    elif emotion == "demotivated":

        action = "small_goal"

        duration = min(preferred_duration, 10)

        intensity = "Light"

        guidance = (
            "Choose one small activity that feels achievable."
        )


    elif emotion == "frustrated":

        action = "technique_review"

        duration = min(preferred_duration, 20)

        intensity = "Comfortable"

        guidance = (
            "Focus on technique rather than increasing "
            "workout difficulty."
        )


    elif emotion in {"happy", "motivated", "proud"}:

        action = "continue_routine"

        duration = preferred_duration

        intensity = "Appropriate to fitness level"

        guidance = (
            "Continue your manageable fitness routine "
            "and allow time for recovery."
        )


    else:

        action = "clarify_preferences"

        duration = None

        intensity = "Not specified"

        guidance = (
            "Tell me more about your current energy "
            "and workout preferences."
        )


    return {

        "fitness_level": level,

        "fitness_goal": goal,

        "emotion": emotion,

        "recommended_action": action,

        "suggested_duration_minutes": duration,

        "suggested_intensity": intensity,

        "guidance": guidance,

        "goal_guidance": fitness_goal_guidance[goal],

        "level_guidance": fitness_level_guidance[level],

        "requires_user_confirmation": True
    }


def personalized_gym_buddy(
    message,
    profile
):

    conversation = virtual_gym_buddy(

        message,

        profile
    )


    if conversation["topic"] in {

        "fitness",
        "emotional_support"
    }:

        guidance = generate_personalized_fitness_guidance(

            conversation["emotion"],

            profile
        )

        conversation["fitness_guidance"] = guidance


        conversation["complete_response"] = (

            conversation["response"]

            + "\n\n"

            + guidance["guidance"]
        )


        if guidance["recommended_action"] not in {

            "recovery",
            "clarify_preferences"
        }:

            conversation["complete_response"] += (

                "\nSuggested duration: "

                + str(guidance["suggested_duration_minutes"])

                + " minutes."

                + "\n"

                + guidance["level_guidance"]

                + "\n"

                + guidance["goal_guidance"]
            )

        # Explicit workout requests do not require a confident emotion label.
        # Preserve safety overrides and recognized recovery/support needs.
        text = message.lower()
        wants_example = (
            conversation["topic"] == "fitness"
            and conversation["emotion"] in {"uncertain", "neutral", "happy", "motivated", "proud"}
            and re.search(r"\b(workout|exercise|routine)\b", text)
            and re.search(r"\b(suggest|recommend|plan|beginner|example)\b", text)
        )
        if wants_example:
            conversation["complete_response"] = (
                "Here is a sample beginner-friendly workout to consider: "
                "start with gentle walking or mobility, then try comfortable "
                "chair sit-to-stands, wall push-ups and light arm movements. "
                "Rest as needed, and finish with easy movement. "
                "Choose activities that suit your ability; stop if uncomfortable. "
                "You can open Gym Trainer for a customizable workout plan."
            )
            guidance["recommended_action"] = "sample_workout"
            guidance["suggested_duration_minutes"] = None
            guidance["guidance"] = conversation["complete_response"]


    else:

        conversation["fitness_guidance"] = None

        conversation["complete_response"] = (
            conversation["response"]
        )


    return conversation


def save_gym_buddy_emotion(
    result,
    consent=False,
    is_test=False
):

    if consent is not True:

        return None


    if result["topic"] not in {

        "fitness",
        "emotional_support"
    }:

        return None


    if result["analysis_status"] != "recognized":

        return None


    _validate_user_id(result["user_id"])
    if result["emotion"] not in emotion_categories or result["sentiment"] not in sentiment_categories:
        raise ValueError("Invalid emotion or sentiment category")
    guidance = result.get("fitness_guidance") or {}


    with _database_connection() as connection:

        cursor = connection.execute("""

            INSERT INTO gym_buddy_emotion_logs (

                user_id,
                emotion,
                sentiment,
                analysis_status,
                recommended_action,
                suggested_duration,
                timestamp,
                is_test

            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)

        """, (

            result["user_id"],

            result["emotion"],

            result["sentiment"],

            result["analysis_status"],

            guidance.get("recommended_action"),

            guidance.get("suggested_duration_minutes"),

            result["timestamp"],

            int(is_test)
        ))


        return cursor.lastrowid


def get_gym_buddy_history(
    user_id,
    include_test=False
):

    _validate_user_id(user_id)
    query = """

        SELECT * FROM gym_buddy_emotion_logs

        WHERE user_id = ?

    """


    if not include_test:

        query += " AND is_test = 0"


    query += " ORDER BY timestamp ASC, id ASC"


    with _database_connection() as connection:

        history = pd.read_sql_query(

            query,

            connection,

            params=(user_id,)
        )


    return history


def get_buddy_fitness_context(
    user_id
):

    _validate_user_id(user_id)
    today = datetime.now().date()

    start_date = today - timedelta(days=6)


    context = {

        "trainer_data_available": False,

        "attendance_data_available": False,

        "trainer_workout_days": 0,

        "total_repetitions": 0,

        "completed_workouts": 0,

        "skipped_workouts": 0,

        "rest_days": 0,

        "consistency_percentage": None
    }


    with _database_connection() as connection:

        tables = {

            row[0]

            for row in connection.execute(

                "SELECT name FROM sqlite_master WHERE type='table'"

            ).fetchall()
        }


        if "workout_sessions" in tables:

            trainer_history = pd.read_sql_query("""

                SELECT session_date, repetitions

                FROM workout_sessions

                WHERE user_id = ?

                AND is_test = 0

                AND DATE(session_date) BETWEEN ? AND ?

            """, connection, params=(

                user_id,

                start_date.isoformat(),

                today.isoformat()
            ))


            context["trainer_data_available"] = (
                not trainer_history.empty
            )


            context["trainer_workout_days"] = int(

                pd.to_datetime(
                    trainer_history["session_date"]
                ).dt.date.nunique()
            )


            context["total_repetitions"] = int(

                trainer_history["repetitions"].sum()
            )


        if "habit_attendance" in tables:

            attendance = pd.read_sql_query("""

                SELECT date, status

                FROM habit_attendance

                WHERE user_id = ?

                AND is_test = 0

                AND date BETWEEN ? AND ?

            """, connection, params=(

                user_id,

                start_date.isoformat(),

                today.isoformat()
            ))


            context["attendance_data_available"] = (
                not attendance.empty
            )


            completed = int(
                attendance["status"].eq("completed").sum()
            )

            skipped = int(
                attendance["status"].eq("skipped").sum()
            )

            rest = int(
                attendance["status"].eq("rest").sum()
            )


            context["completed_workouts"] = completed

            context["skipped_workouts"] = skipped

            context["rest_days"] = rest


            if completed + skipped > 0:

                context["consistency_percentage"] = round(

                    completed / (completed + skipped) * 100,

                    2
                )


    return context


def context_aware_gym_buddy(
    message,
    profile,
    save_history=False,
    is_test=False
):

    result = personalized_gym_buddy(

        message,

        profile
    )


    result["fitness_context"] = None


    if result["topic"] in {

        "fitness",
        "emotional_support"
    }:

        context = get_buddy_fitness_context(
            profile["user_id"]
        )

        result["fitness_context"] = context


        if result["emotion"] in {

            "happy",
            "motivated",
            "proud"
        }:

            if context["attendance_data_available"]:

                completed = context["completed_workouts"]

                if completed > 0:

                    result["complete_response"] += (

                        f"\n\nYou have recorded {completed} "

                        f"completed workout {'day' if completed == 1 else 'days'} in the last "

                        "seven days. Keep your routine manageable."
                    )


            elif context["trainer_data_available"]:

                days = context["trainer_workout_days"]

                result["complete_response"] += (

                    f"\n\nYour trainer history contains "

                    f"{days} workout days in the last week."
                )


    result["emotion_log_id"] = save_gym_buddy_emotion(

        result,

        consent=save_history,

        is_test=is_test
    )


    return result


def calculate_emotional_analytics(history):

    emotion_counts = {

        emotion: int(
            history["emotion"].eq(emotion).sum()
        )

        for emotion in emotion_categories
    }


    sentiment_counts = {

        sentiment: int(
            history["sentiment"].eq(sentiment).sum()
        )

        for sentiment in sentiment_categories
    }


    total = len(history)


    sentiment_percentages = {

        sentiment: round(count / total * 100, 2)

        if total > 0 else 0

        for sentiment, count in sentiment_counts.items()
    }


    if total > 0:

        highest_count = max(emotion_counts.values())

        most_frequent_emotions = [

            emotion

            for emotion, count in emotion_counts.items()

            if count == highest_count
        ]

    else:

        most_frequent_emotions = []


    return {

        "total_records": total,

        "emotion_counts": emotion_counts,

        "sentiment_counts": sentiment_counts,

        "sentiment_percentages": sentiment_percentages,

        "most_frequent_emotions": most_frequent_emotions,

        "is_clinical_assessment": False
    }
