import re

from uuid import uuid4

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from backend.database import get_db


def register_user(name, email, password):

    if not all(
        isinstance(value, str)
        for value in (name, email, password)
    ):
        raise ValueError("Invalid registration details")

    name = name.strip()
    email = email.strip().lower()

    if not 2 <= len(name) <= 100:
        raise ValueError(
            "Name must contain 2 to 100 characters"
        )

    if len(email) > 254 or not re.fullmatch(
        r"[^@\s]+@[^@\s]+\.[^@\s]+", email
    ):
        raise ValueError("Invalid email address")

    if not 8 <= len(password) <= 128:
        raise ValueError(
            "Password must contain 8 to 128 characters"
        )

    database = get_db()

    existing_user = database.execute(
        "SELECT user_id FROM users WHERE email = ?",
        (email,)
    ).fetchone()

    if existing_user:
        raise ValueError("Email already registered")

    user_id = uuid4().hex

    password_hash = generate_password_hash(password)

    with database:

        database.execute("""
            INSERT INTO users (
                user_id, name, email, password_hash
            )
            VALUES (?, ?, ?, ?)
        """, (
            user_id,
            name,
            email,
            password_hash
        ))

        database.execute("""
            INSERT INTO user_profiles (user_id)
            VALUES (?)
        """, (user_id,))

    return {
        "user_id": user_id,
        "name": name,
        "email": email,
        "role": "user"
    }


def authenticate_user(email, password):

    if not isinstance(email, str):
        return None

    if not isinstance(password, str):
        return None

    if len(email) > 254 or len(password) > 128:
        return None

    database = get_db()

    user = database.execute("""
        SELECT * FROM users WHERE email = ?
    """, (
        email.strip().lower(),
    )).fetchone()

    if user is None:
        return None

    if not check_password_hash(
        user["password_hash"], password
    ):
        return None

    return {
        "user_id": user["user_id"],
        "name": user["name"],
        "email": user["email"],
        "role": user["role"]
    }


def get_user(user_id):

    user = get_db().execute("""
        SELECT user_id, name, email, role, created_at
        FROM users
        WHERE user_id = ?
    """, (user_id,)).fetchone()

    return dict(user) if user else None
