# AI Gym & Fitness Assistant

A full-stack AI-powered fitness assistant that integrates computer vision, machine learning, natural language processing, behavioral prediction, and personalized fitness recommendations into a unified web application.

## Live Demonstration

[Launch AI Gym & Fitness Assistant](https://ai-gym-fitness-assistant-13.onrender.com/)

**Deployment Status:** Live

Note: The application is hosted on Render's free tier. Initial loading may take a minute due to server inactivity.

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
- **Natural Language Processing:** TF-IDF, Logistic Regression
- **Database:** SQLite
- **Development:** Jupyter Notebook
- **Deployment:** Docker, Gunicorn, Render
- **Version Control:** GitHub

## Key Features

- Seven integrated AI modules
- User registration and authentication
- Personalized user profiles
- Camera-based exercise tracking in the local application
- Personalized workout planning
- Nutritional information and food logging
- Behavioral prediction and habit tracking
- AI-powered fitness companion
- Exercise performance analysis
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

## Repository Structure

```text
AI-Gym-Fitness-Assistant/
│
├── ai_gym_render_deployment/
│   ├── backend/
│   │   ├── routes/
│   │   ├── services/
│   │   ├── utils/
│   │   ├── app.py
│   │   ├── config.py
│   │   ├── database.py
│   │   └── deployment.py
│   │
│   ├── frontend/
│   │   ├── static/
│   │   └── templates/
│   │
│   ├── data/
│   ├── models/
│   ├── tests/
│   ├── Dockerfile
│   ├── requirements-deploy.txt
│   ├── DEPLOYMENT_TESTS.txt
│   └── README_DEPLOYMENT.md
│
├── notebooks/
│   ├── 02_ai_gym_trainer.ipynb
│   ├── 03_ai_dietician.ipynb
│   ├── 04_smart_gym_assistant.ipynb
│   ├── 05_ai_fitness_habit_tracker.ipynb
│   ├── 06_virtual_gym_buddy.ipynb
│   ├── 07_pose_performance_analyzer.ipynb
│   └── 08_gym_recommender_planner.ipynb
│
├── AI_Gym_Fitness_Assistant_Final_Report.pdf
└── README.md
```

## AI Model Development

The Jupyter notebooks document the development and evaluation of the individual AI modules, including data preprocessing, feature engineering, machine learning, natural language processing, computer vision and recommendation logic.

[View AI Module Development Notebooks](notebooks/)

## Model Evaluation

| Model | Recorded Test Accuracy |
|---|---:|
| Smart Gym Fatigue Prediction | 93.50% |
| Fitness Habit Prediction | 71.17% |
| Gym Buddy Sentiment Classification | 68.75% |
| Gym Buddy Emotion Classification | 50.00% |

These results were obtained from the respective notebook evaluation datasets. Synthetic datasets and limited evaluation samples restrict generalization to real-world users.

## Installation

Clone the repository:

```bash
git clone https://github.com/sai-manasa-ai/AI-Gym-Fitness-Assistant.git
```

Navigate to the deployment directory:

```bash
cd AI-Gym-Fitness-Assistant/ai_gym_render_deployment
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements-deploy.txt
```

Start the application:

```bash
python -m backend.app
```

Open the local application at:

http://127.0.0.1:5001

For environment configuration and platform-specific setup, refer to the deployment guide.

## Testing

Run the automated test suite from the deployment directory:

```bash
python -m unittest discover -s tests -v
```

**Verified testing results:**

- Local application: 50 automated tests passed.
- Hosted deployment configuration: 55 automated tests passed.

Testing covers:

- User authentication and authorization
- API integration
- Database functionality
- User data isolation
- AI service functionality
- Frontend integration
- Administrator access
- Hosted demonstration security

[View Automated Testing Report](ai_gym_render_deployment/DEPLOYMENT_TESTS.txt)

## Deployment

The application is deployed on Render using Docker and Gunicorn.

**Live URL:** https://ai-gym-fitness-assistant-13.onrender.com/

The deployment includes:

- Flask backend
- Integrated web dashboard
- Trained machine learning models
- User authentication
- Role-based access control
- Administrator analytics
- Environment-based secret configuration

[View Deployment Guide](ai_gym_render_deployment/README_DEPLOYMENT.md)

## Project Documentation

- [Final Project Report](AI_Gym_Fitness_Assistant_Final_Report.pdf)
- [AI Module Development Notebooks](notebooks/)
- [Deployment Guide](ai_gym_render_deployment/README_DEPLOYMENT.md)
- [Automated Testing Report](ai_gym_render_deployment/DEPLOYMENT_TESTS.txt)

## Privacy and Security

- Passwords are stored using password hashing.
- Personal records are associated with individual user accounts.
- Administrator endpoints are role-protected.
- Camera access requires user initiation.
- Emotional categories are stored only with user consent.
- Sensitive deployment credentials are configured through environment variables.
- Synthetic demonstration records are distinguished from personal activity records.

## Project Limitations

- IoT equipment and gym listings use demonstration data.
- Behavioral and emotional predictions are prototype estimates.
- Live performance scoring depends on reliable landmark tracking.
- Camera-based tracking is supported locally; the hosted demonstration uses synthetic motion samples for performance analysis.
- The free hosted demonstration uses temporary database storage.
- Model results require further validation using representative real-world datasets.
- This application is not a medical or clinical assessment tool.

## Future Enhancements

- Improved real-time pose tracking
- Expanded exercise recognition
- Real-world gym listing integration
- Physical IoT equipment integration
- Improved NLP and conversational intelligence
- Persistent cloud database
- Mobile application support
- Advanced fitness progress visualization

## Developer

**Lalitha Sai Manasa Panchagnula**

[GitHub Profile](https://github.com/sai-manasa-ai)

---

Developed as an individual Artificial Intelligence and Machine Learning project.
