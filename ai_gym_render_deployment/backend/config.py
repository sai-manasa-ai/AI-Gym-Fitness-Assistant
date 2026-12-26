from pathlib import Path
import os
import secrets
from urllib.parse import urlsplit

PROJECT = Path(__file__).resolve().parent.parent
HOSTED = os.environ.get("GYM_HOSTED", "0") == "1"

def secret_key():
    value = os.environ.get("GYM_SECRET_KEY")
    if HOSTED:
        if not value or len(value) < 32:
            raise RuntimeError("Set a strong GYM_SECRET_KEY (at least 32 characters) in the host's secret settings.")
        return value
    if value:
        return value
    key_file = PROJECT / "backend" / ".secret_key"
    if key_file.exists():
        return key_file.read_text().strip()
    # No secret is bundled. This fallback is for local testing only.
    return secrets.token_hex(32)

def origin():
    value = os.environ.get("GYM_PUBLIC_ORIGIN", "").rstrip("/")
    if value:
        parsed = urlsplit(value)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
            raise RuntimeError("GYM_PUBLIC_ORIGIN must be the HTTPS website origin, without a path.")
    return value

class Config:
    PROJECT_DIRECTORY = PROJECT
    DATA_DIRECTORY = PROJECT / "data"
    MODELS_DIRECTORY = PROJECT / "models"
    REPORTS_DIRECTORY = PROJECT / "reports"
    FRONTEND_DIRECTORY = PROJECT / "frontend"
    TEMPLATE_DIRECTORY = FRONTEND_DIRECTORY / "templates"
    STATIC_DIRECTORY = FRONTEND_DIRECTORY / "static"
    DATABASE_PATH = Path(os.environ.get("GYM_DATABASE_PATH", str(DATA_DIRECTORY / "fitness.db"))).resolve()
    APP_NAME = "AI Gym & Fitness Assistant"
    APP_VERSION = "1.0.0"
    DEBUG = False
    TESTING = False
    HOSTED_DEMO = HOSTED
    PUBLIC_ORIGIN = origin()
    CAMERA_ENABLED = not HOSTED or os.environ.get("GYM_ENABLE_CAMERA", "0") == "1"
    ALLOW_REGISTRATION = not HOSTED or os.environ.get("GYM_ALLOW_REGISTRATION", "0") == "1"
    SECRET_KEY = secret_key()
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = HOSTED
    MAX_CONTENT_LENGTH = 1024 * 1024
