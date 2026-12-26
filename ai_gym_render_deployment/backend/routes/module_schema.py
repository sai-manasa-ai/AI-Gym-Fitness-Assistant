"""Non-destructive initializers for the existing notebook tables."""
from backend.database import get_db


def initialize_module_tables():
    get_db().executescript("""
CREATE TABLE IF NOT EXISTS gym_buddy_emotion_logs (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                user_id TEXT NOT NULL,

                emotion TEXT NOT NULL,

                sentiment TEXT NOT NULL,

                analysis_status TEXT NOT NULL,

                recommended_action TEXT,

                suggested_duration REAL,

                timestamp TEXT NOT NULL,

                is_test INTEGER NOT NULL DEFAULT 0

            );
CREATE TABLE IF NOT EXISTS habit_attendance (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                user_id TEXT NOT NULL,

                date TEXT NOT NULL,

                status TEXT NOT NULL,

                duration_minutes REAL NOT NULL,

                is_test INTEGER NOT NULL DEFAULT 0,

                UNIQUE(user_id, date, is_test)
            );
CREATE TABLE IF NOT EXISTS habit_recommendations (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                user_id TEXT NOT NULL,

                skip_probability REAL NOT NULL,

                risk_level TEXT NOT NULL,

                motivational_message TEXT NOT NULL,

                schedule_action TEXT NOT NULL,

                original_date TEXT NOT NULL,

                recommended_date TEXT NOT NULL,

                recommended_time TEXT NOT NULL,

                recommended_duration INTEGER NOT NULL,

                recommendation_json TEXT NOT NULL,

                timestamp TEXT NOT NULL,

                is_test INTEGER NOT NULL DEFAULT 0
            );
CREATE TABLE IF NOT EXISTS nutrition_logs (
 id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, food TEXT NOT NULL,
 meal TEXT NOT NULL, quantity_g REAL NOT NULL, calories REAL NOT NULL,
 protein_g REAL NOT NULL, carbs_g REAL NOT NULL, fat_g REAL NOT NULL,
 log_date TEXT NOT NULL, is_test INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS performance_sessions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                user_id TEXT NOT NULL,

                exercise TEXT NOT NULL,

                repetitions INTEGER NOT NULL,

                duration_seconds REAL NOT NULL,

                average_rom REAL NOT NULL,

                rom_score REAL NOT NULL,

                consistency_score REAL NOT NULL,

                smoothness_score REAL NOT NULL,

                alignment_score REAL NOT NULL,

                performance_score REAL NOT NULL,

                performance_category TEXT NOT NULL,

                tracking_side TEXT NOT NULL,

                timestamp TEXT NOT NULL,

                result_json TEXT NOT NULL,

                is_simulated INTEGER NOT NULL DEFAULT 0,

                is_test INTEGER NOT NULL DEFAULT 0

            );
CREATE TABLE IF NOT EXISTS recommendation_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                fitness_goal TEXT NOT NULL,
                fitness_level TEXT NOT NULL,
                gym_count INTEGER NOT NULL,
                program_count INTEGER NOT NULL,
                challenge_count INTEGER NOT NULL,
                top_gym TEXT,
                top_gym_score REAL,
                top_program TEXT,
                top_challenge TEXT,
                recommendation_json TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                is_simulated INTEGER NOT NULL DEFAULT 1,
                is_test INTEGER NOT NULL DEFAULT 0
            );
CREATE TABLE IF NOT EXISTS smart_gym_logs (

                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                equipment_type TEXT NOT NULL,
                equipment_id TEXT NOT NULL,
                heart_rate INTEGER NOT NULL,
                speed_kmh REAL NOT NULL,
                resistance REAL NOT NULL,
                workout_minutes REAL NOT NULL,
                perceived_exertion INTEGER NOT NULL,
                fatigue_score REAL NOT NULL,
                fatigue_level TEXT NOT NULL,
                recommended_resistance REAL NOT NULL,
                rest_seconds INTEGER NOT NULL,
                workout_status TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                is_simulated INTEGER NOT NULL DEFAULT 1,
                is_test INTEGER NOT NULL DEFAULT 0
            );
CREATE TABLE IF NOT EXISTS workout_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                exercise TEXT NOT NULL,
                repetitions INTEGER NOT NULL,
                duration_seconds REAL NOT NULL,
                workout_mode TEXT NOT NULL,
                session_date TEXT NOT NULL,
                is_test INTEGER NOT NULL DEFAULT 0
            );
    """)
    get_db().commit()
