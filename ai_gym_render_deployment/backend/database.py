import sqlite3

from flask import current_app, g


def get_db():

    if "db" not in g:

        g.db = sqlite3.connect(
            current_app.config["DATABASE_PATH"],
            timeout=10
        )

        g.db.row_factory = sqlite3.Row

        g.db.execute("PRAGMA foreign_keys = ON")

    return g.db


def close_db(error=None):

    database = g.pop("db", None)

    if database is not None:
        database.close()


def initialize_database():

    database = get_db()

    database.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user'
                CHECK(role IN ('user', 'admin')),
            created_at TEXT NOT NULL
                DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS user_profiles (
            user_id TEXT PRIMARY KEY,
            age INTEGER,
            sex TEXT,
            weight_kg REAL,
            height_cm REAL,
            fitness_goal TEXT NOT NULL
                DEFAULT 'general_fitness',
            fitness_level TEXT NOT NULL
                DEFAULT 'beginner',
            activity_level TEXT NOT NULL
                DEFAULT 'sedentary',
            diet_preference TEXT NOT NULL
                DEFAULT 'vegetarian',
            preferred_workout_minutes INTEGER NOT NULL
                DEFAULT 30,
            weekly_workout_goal INTEGER NOT NULL
                DEFAULT 3,
            city TEXT,
            monthly_budget REAL NOT NULL DEFAULT 2000,
            maximum_distance_km REAL NOT NULL DEFAULT 5,
            updated_at TEXT NOT NULL
                DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id)
                REFERENCES users(user_id)
                ON DELETE CASCADE
        );
    """)

    database.commit()


def init_app(app):

    app.teardown_appcontext(close_db)

    with app.app_context():
        initialize_database()
