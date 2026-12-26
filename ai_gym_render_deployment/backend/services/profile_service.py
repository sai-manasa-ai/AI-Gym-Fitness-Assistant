import math

from backend.database import get_db


CHOICES = {
    "fitness_goal": {
        "general_fitness",
        "weight_loss",
        "weight_gain",
        "muscle_gain",
        "maintenance",
        "strength",
        "flexibility",
        "endurance"
    },
    "fitness_level": {
        "beginner",
        "intermediate",
        "advanced"
    },
    "activity_level": {
        "sedentary",
        "lightly_active",
        "moderately_active",
        "very_active",
        "extra_active"
    },
    "diet_preference": {
        "vegan",
        "vegetarian",
        "eggetarian",
        "non_vegetarian"
    },
    "sex": {
        "male",
        "female"
    }
}


NUMERIC_RANGES = {
    "age": (18, 100),
    "weight_kg": (20, 350),
    "height_cm": (80, 250),
    "preferred_workout_minutes": (5, 120),
    "weekly_workout_goal": (1, 7),
    "monthly_budget": (0, 1000000),
    "maximum_distance_km": (0, 100)
}


INTEGER_FIELDS = {
    "age",
    "preferred_workout_minutes",
    "weekly_workout_goal"
}


def get_profile(user_id):

    profile = get_db().execute("""
        SELECT * FROM user_profiles
        WHERE user_id = ?
    """, (user_id,)).fetchone()

    return dict(profile) if profile else None


def update_profile(user_id, updates):

    if not isinstance(updates, dict) or not updates:
        raise ValueError("No profile updates supplied")

    validated = {}

    for field, value in updates.items():

        if field in CHOICES:

            if (
                not isinstance(value, str)
                or value not in CHOICES[field]
            ):
                raise ValueError(
                    f"Invalid value for {field}"
                )

            validated[field] = value

        elif field in NUMERIC_RANGES:

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
            ):
                raise ValueError(
                    f"{field} must be numeric"
                )

            try:
                number = float(value)
            except OverflowError:
                raise ValueError(
                    f"Invalid number for {field}"
                )

            minimum, maximum = NUMERIC_RANGES[field]

            if (
                not math.isfinite(number)
                or not minimum <= number <= maximum
            ):
                raise ValueError(
                    f"{field} must be between "
                    f"{minimum} and {maximum}"
                )

            if field in INTEGER_FIELDS:

                if not number.is_integer():
                    raise ValueError(
                        f"{field} must be an integer"
                    )

                number = int(number)

            validated[field] = number

        elif field == "city":

            if (
                not isinstance(value, str)
                or not 1 <= len(value.strip()) <= 100
            ):
                raise ValueError("Invalid city")

            validated[field] = value.strip()

        else:

            raise ValueError(
                f"Unsupported profile field: {field}"
            )

    assignments = ", ".join(
        f"{field} = ?" for field in validated
    )

    database = get_db()

    with database:

        database.execute(
            f"""
            UPDATE user_profiles
            SET {assignments},
                updated_at = CURRENT_TIMESTAMP
            WHERE user_id = ?
            """,
            (*validated.values(), user_id)
        )

    return get_profile(user_id)
