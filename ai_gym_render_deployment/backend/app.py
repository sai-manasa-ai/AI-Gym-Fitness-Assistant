from flask import Flask, jsonify, render_template

from backend.config import Config
from backend.database import init_app
from backend.deployment import configure_deployment, seed_demo_accounts
from backend.routes.auth_routes import auth_bp
from backend.routes.module_routes import module_bp
from backend.routes.module_schema import initialize_module_tables

import sqlite3


def create_app(test_config=None):

    app = Flask(
        __name__,
        template_folder=str(Config.TEMPLATE_DIRECTORY),
        static_folder=str(Config.STATIC_DIRECTORY)
    )

    app.config.from_object(Config)

    if test_config is not None:
        app.config.update(test_config)

    app.config.setdefault("MAX_CONTENT_LENGTH", 2 * 1024 * 1024)
    if app.config["MAX_CONTENT_LENGTH"] is None:
        app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
    configure_deployment(app)
    init_app(app)
    with app.app_context():
        initialize_module_tables()
    app.register_blueprint(auth_bp)
    app.register_blueprint(module_bp)
    seed_demo_accounts(app)

    @app.route("/")
    def home():

        return render_template(
            "index.html",
            app_name=Config.APP_NAME,
            hosted_demo=app.config["HOSTED_DEMO"],
            camera_enabled=app.config["CAMERA_ENABLED"],
            allow_registration=app.config["ALLOW_REGISTRATION"]
        )

    @app.route("/api/health", methods=["GET"])
    def health_check():

        database_available = app.config["DATABASE_PATH"].exists()

        return jsonify({
            "application": Config.APP_NAME,
            "version": Config.APP_VERSION,
            "status": (
                "running"
                if database_available
                else "degraded"
            ),
            "database_available": database_available
        }), 200 if database_available else 503

    @app.route("/api/database/status", methods=["GET"])
    def database_status():

        if not app.config["DATABASE_PATH"].exists():

            return jsonify({
                "status": "error",
                "message": "Database not found"
            }), 503

        try:

            with sqlite3.connect(
                app.config["DATABASE_PATH"]
            ) as connection:

                tables = connection.execute("""
                    SELECT name
                    FROM sqlite_master
                    WHERE type = 'table'
                    AND name NOT LIKE 'sqlite_%'
                    ORDER BY name
                """).fetchall()

            table_names = [
                table[0] for table in tables
            ]

            return jsonify({
                "status": "connected",
                "total_tables": len(table_names),
                "tables": table_names
            })

        except sqlite3.Error:

            app.logger.exception(
                "Database connection failed"
            )

            return jsonify({
                "status": "error",
                "message": "Database connection failed"
            }), 500

    @app.route("/api/modules", methods=["GET"])
    def get_modules():

        modules = [
            {
                "id": 1,
                "name": "AI Gym Trainer",
                "slug": "gym-trainer"
            },
            {
                "id": 2,
                "name": "AI Dietician & Calorie Coach",
                "slug": "dietician"
            },
            {
                "id": 3,
                "name": "Smart Gym Assistant",
                "slug": "smart-gym"
            },
            {
                "id": 4,
                "name": "AI Fitness Habit Tracker",
                "slug": "habit-tracker"
            },
            {
                "id": 5,
                "name": "Virtual Gym Buddy",
                "slug": "gym-buddy"
            },
            {
                "id": 6,
                "name": "Pose-to-Performance Analyzer",
                "slug": "performance"
            },
            {
                "id": 7,
                "name": "Gym Recommender & Planner",
                "slug": "recommender"
            }
        ]

        for module in modules:
            module["status"] = "api_ready"
            module["api_integrated"] = True

        return jsonify({
            "total_modules": len(modules),
            "modules": modules
        })

    @app.errorhandler(404)
    def not_found(error):

        return jsonify({
            "status": "error",
            "message": "Requested resource not found"
        }), 404

    @app.errorhandler(413)
    def too_large(error):
        return jsonify({"status": "error", "message": "Request body too large"}), 413

    @app.errorhandler(500)
    def internal_error(error):

        return jsonify({
            "status": "error",
            "message": "Internal server error"
        }), 500

    return app


app = create_app()


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5001,
        debug=False
    )
