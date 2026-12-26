
# AI Gym & Fitness Assistant

A full-stack AI-powered fitness assistant that integrates computer vision, machine learning, natural language processing, behavioral prediction, and personalized fitness recommendations into a unified web application.

## Project Overview

This project was developed as an individual AI and Machine Learning project. It demonstrates how artificial intelligence can support personalized fitness planning, exercise tracking, nutritional guidance, behavioral prediction, motivation, and performance analysis through an integrated web application.

## Core AI Modules

| Module | Functionality |
|---|---|
| AI Gym Trainer | Pose detection, repetition counting, exercise feedback and workout planning |
| AI Dietician | NLP chatbot, nutrition tracking, meal ideas and grocery suggestions |
| Smart Gym Assistant | Simulated IoT telemetry, fatigue prediction and adaptive resistance recommendations |
| Fitness Habit Tracker | Workout skip prediction, attendance tracking and adaptive scheduling |
| Virtual Gym Buddy | Sentiment analysis, emotion recognition and personalized workout suggestions |
| Pose-to-Performance Analyzer | Range of motion, movement metrics and performance scoring |
| Gym Recommender & Planner | Demo gym ranking, fitness programs, challenges and weekly planning |

## Technology Stack

- **Languages:** Python, JavaScript, HTML, CSS
- **Backend:** Flask, REST APIs
- **Machine Learning:** Scikit-learn, NumPy, Pandas, Joblib
- **Computer Vision:** OpenCV, MediaPipe
- **Database:** SQLite
- **Development:** Jupyter Notebook
- **Deployment:** Docker, Gunicorn, Render (deployment in progress)
- **Version Control:** GitHub

## Key Features

- Seven integrated AI modules
- User registration and authentication
- Personalized user profiles
- Role-based administrator access
- Workout history and progress analytics
- AI model integration through backend APIs
- Consent-based emotional history
- Separation of demonstration and personal records

## System Architecture

```mermaid
flowchart TD
    A[Web Dashboard] --> B[Flask REST APIs]
    B --> C[Authentication and Profiles]
    B --> D[Seven AI Modules]
    D --> E[Trained ML Models]
    D --> F[OpenCV and MediaPipe]
    C --> G[(SQLite Database)]
    D --> G
    G --> H[Admin Analytics]
```

## Installation

Navigate into the deployment directory:

```bash
cd ai_gym_render_deployment

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements-deploy.txt

python -m backend.app
```

Open the local application at:

http://127.0.0.1:5001

## Testing

Run the automated test suite:

```bash
python -m unittest discover -s tests -v
```

**Latest verification: 55 automated tests passed.**

Testing covers authentication, API integration, database functionality, AI services and hosted demonstration security.

## Deployment

The deployment package includes Docker and Gunicorn configuration for Render hosting.

For detailed instructions, see:

[Deployment Guide](ai_gym_render_deployment/README_DEPLOYMENT.md)

[Testing Report](ai_gym_render_deployment/DEPLOYMENT_TESTS.txt)

## Project Limitations

- IoT equipment and gym listings use demonstration data.
- Behavioral and emotional predictions are prototype estimates.
- Live performance scoring depends on reliable landmark tracking.
- The free hosted demonstration uses temporary database storage.
- This application is not a medical or clinical assessment tool.

## Future Enhancements

- Improved real-time pose tracking
- Real-world gym listing integration
- Physical IoT equipment integration
- Persistent cloud database
- Mobile application support

## Developer

**Lalitha Sai Manasa Panchagnula**


