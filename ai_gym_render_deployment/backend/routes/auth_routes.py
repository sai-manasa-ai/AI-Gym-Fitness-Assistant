import sqlite3

from functools import wraps

from flask import (
    Blueprint,
    request,
    jsonify,
    session
)

from backend.services.auth_service import (
    register_user,
    authenticate_user,
    get_user
)

from backend.services.profile_service import (
    get_profile,
    update_profile
)


auth_bp = Blueprint(
    "auth",
    __name__,
    url_prefix="/api/auth"
)


def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        user_id = session.get("user_id")

        if not user_id or get_user(user_id) is None:

            session.clear()

            return jsonify({
                "status": "error",
                "message": "Login required"
            }), 401

        return function(*args, **kwargs)

    return wrapper


@auth_bp.before_request
def require_json_for_writes():

    if request.method in {"POST", "PUT", "PATCH"}:

        if not request.is_json:

            return jsonify({
                "status": "error",
                "message": "JSON request required"
            }), 415


@auth_bp.post("/register")
def register():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):

        return jsonify({
            "status": "error",
            "message": "Invalid JSON"
        }), 400

    try:

        user = register_user(
            data.get("name", ""),
            data.get("email", ""),
            data.get("password", "")
        )

        return jsonify({
            "status": "success",
            "message": "Registration successful",
            "user": user
        }), 201

    except ValueError as error:

        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except sqlite3.IntegrityError:

        return jsonify({
            "status": "error",
            "message": "Account could not be created"
        }), 409


@auth_bp.post("/login")
def login():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):

        return jsonify({
            "status": "error",
            "message": "Invalid JSON"
        }), 400

    user = authenticate_user(
        data.get("email", ""),
        data.get("password", "")
    )

    if user is None:

        return jsonify({
            "status": "error",
            "message": "Invalid email or password"
        }), 401

    session.clear()

    session["user_id"] = user["user_id"]

    return jsonify({
        "status": "success",
        "message": "Login successful",
        "user": user
    })


@auth_bp.post("/logout")
def logout():

    session.clear()

    return jsonify({
        "status": "success",
        "message": "Logout successful"
    })


@auth_bp.get("/me")
@login_required
def current_user():

    return jsonify({
        "user": get_user(session["user_id"])
    })


@auth_bp.get("/profile")
@login_required
def retrieve_profile():

    return jsonify({
        "profile": get_profile(session["user_id"])
    })


@auth_bp.put("/profile")
@login_required
def modify_profile():

    data = request.get_json(silent=True)

    try:

        profile = update_profile(
            session["user_id"],
            data
        )

        return jsonify({
            "status": "success",
            "profile": profile
        })

    except ValueError as error:

        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400
