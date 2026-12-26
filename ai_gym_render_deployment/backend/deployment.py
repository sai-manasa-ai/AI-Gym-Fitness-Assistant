"""Hosted demonstration configuration, isolated from the user's local records."""
import os
from collections import deque
from threading import Lock
from time import monotonic

from flask import jsonify, request
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.security import check_password_hash

from backend.database import get_db
from backend.services.auth_service import register_user


def seed_demo_accounts(app):
    if not app.config["HOSTED_DEMO"] or app.config.get("TESTING"):
        return
    specs = [
        ("Project Evaluator", os.environ.get("GYM_DEMO_EMAIL"), os.environ.get("GYM_DEMO_PASSWORD"), "user"),
        ("Project Administrator", os.environ.get("GYM_ADMIN_EMAIL"), os.environ.get("GYM_ADMIN_PASSWORD"), "admin"),
    ]
    if any(not email or not password or len(password) < 16 for _, email, password, _ in specs):
        raise RuntimeError("Set GYM_DEMO_EMAIL, GYM_DEMO_PASSWORD, GYM_ADMIN_EMAIL and GYM_ADMIN_PASSWORD; passwords must be at least 16 characters.")
    if specs[0][1].strip().lower() == specs[1][1].strip().lower() or specs[0][2] == specs[1][2]:
        raise RuntimeError("The evaluator and admin accounts must have distinct emails and passwords.")
    with app.app_context():
        db = get_db()
        for name, email, password, role in specs:
            email = email.strip().lower()
            existing = db.execute("SELECT user_id, role, password_hash FROM users WHERE email = ?", (email,)).fetchone()
            if existing:
                if existing["role"] != role or not check_password_hash(existing["password_hash"], password):
                    raise RuntimeError("A seeded account already exists with different credentials or role. Review the demo database before retrying.")
                continue
            account = register_user(name, email, password)
            if role == "admin":
                with db:
                    db.execute("UPDATE users SET role = 'admin' WHERE user_id = ?", (account["user_id"],))


def configure_deployment(app):
    if app.config["HOSTED_DEMO"]:
        # The deployment uses one trusted managed HTTPS reverse proxy.
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)
    app.config["DATABASE_PATH"].parent.mkdir(parents=True, exist_ok=True)
    attempts = deque()
    lock = Lock()

    @app.before_request
    def hosted_protection():
        if not app.config["HOSTED_DEMO"]:
            return
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            allowed = app.config.get("PUBLIC_ORIGIN") or request.host_url.rstrip("/")
            origin = request.headers.get("Origin")
            if origin and origin.rstrip("/") != allowed:
                return jsonify(status="error", message="Cross-origin writes not allowed"), 403
        if request.endpoint == "auth.register" and not app.config["ALLOW_REGISTRATION"]:
            return jsonify(status="error", message="Public registration is disabled for this demonstration. Ask the project owner for evaluator access."), 403
        if request.endpoint in {"auth.login", "auth.register"}:
            # Bounded, single-process rate limit for the shared demonstration.
            now = monotonic()
            ip = request.remote_addr or "unknown"
            with lock:
                while attempts and attempts[0][0] <= now - 60:
                    attempts.popleft()
                if sum(a[1] == ip for a in attempts) >= 10 or len(attempts) >= 100:
                    return jsonify(status="error", message="Too many account requests. Try again in a minute."), 429
                attempts.append((now, ip))
        if request.endpoint == "fitness_modules.trainer_frame" and not app.config["CAMERA_ENABLED"]:
            return jsonify(status="error", message="Live camera analysis is disabled in this hosted demonstration. Use the local version or the synthetic analyzer."), 403

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=()"
        if request.path.startswith("/api/") or request.path == "/":
            response.headers["Cache-Control"] = "no-store"
        if app.config["HOSTED_DEMO"]:
            response.headers["X-Frame-Options"] = "DENY"
            if request.is_secure:
                response.headers["Strict-Transport-Security"] = "max-age=31536000"
        return response
