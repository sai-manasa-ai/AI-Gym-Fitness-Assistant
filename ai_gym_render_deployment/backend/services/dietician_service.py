import numpy as np
import pandas as pd
import re
import joblib
from pathlib import Path
from datetime import datetime
from functools import lru_cache
from backend.database import get_db

PROJECT_DIRECTORY = Path(__file__).resolve().parents[2]
food_database = pd.read_csv(PROJECT_DIRECTORY / "data" / "food_nutrition.csv")

@lru_cache(maxsize=1)
def load_chatbot_model():
    return joblib.load(PROJECT_DIRECTORY / "models" / "dietician_chatbot_v2.joblib")

def calculate_bmi(weight_kg, height_cm):
    if not np.isfinite(weight_kg) or not np.isfinite(height_cm):
        raise ValueError('Values must be finite numbers')
    if weight_kg <= 0 or height_cm <= 0:
        raise ValueError('Weight and height must be positive')
    height_m = height_cm / 100
    bmi = weight_kg / height_m ** 2
    if bmi < 18.5:
        category = 'Underweight'
    elif bmi < 25:
        category = 'Normal weight'
    elif bmi < 30:
        category = 'Overweight'
    else:
        category = 'Obesity'
    return {'weight_kg': weight_kg, 'height_cm': height_cm, 'bmi': round(bmi, 2), 'category': category}

def calculate_bmr(weight_kg, height_cm, age, sex):
    values = [weight_kg, height_cm, age]
    if not all((np.isfinite(v) for v in values)):
        raise ValueError('Values must be finite')
    if weight_kg <= 0 or height_cm <= 0:
        raise ValueError('Invalid weight or height')
    if age < 18 or age > 100:
        raise ValueError('Supported age range: 18-100')
    sex = sex.lower().strip()
    base = 10 * weight_kg + 6.25 * height_cm - 5 * age
    if sex == 'male':
        bmr = base + 5
    elif sex == 'female':
        bmr = base - 161
    else:
        raise ValueError('Invalid equation parameter')
    if bmr <= 0:
        raise ValueError('Invalid BMR estimate')
    return round(bmr, 2)

activity_levels = {'sedentary': 1.2, 'lightly_active': 1.375, 'moderately_active': 1.55, 'very_active': 1.725, 'extra_active': 1.9}

def calculate_daily_calories(weight_kg, height_cm, age, sex, activity_level):
    if activity_level not in activity_levels:
        raise ValueError('Invalid activity level')
    bmi_result = calculate_bmi(weight_kg, height_cm)
    bmr = calculate_bmr(weight_kg, height_cm, age, sex)
    multiplier = activity_levels[activity_level]
    tdee = bmr * multiplier
    return {'weight_kg': weight_kg, 'height_cm': height_cm, 'age': age, 'sex': sex, 'bmi': bmi_result['bmi'], 'bmi_category': bmi_result['category'], 'bmr': bmr, 'activity_level': activity_level, 'activity_multiplier': multiplier, 'maintenance_calories': round(tdee, 2)}

weight_goals = {'weight_loss': -250, 'maintenance': 0, 'weight_gain': 250, 'muscle_gain': 250}

def recommend_calorie_target(nutrition_profile, goal):
    if goal not in weight_goals:
        raise ValueError('Invalid weight goal')
    maintenance = nutrition_profile['maintenance_calories']
    bmr = nutrition_profile['bmr']
    bmi = nutrition_profile['bmi']
    adjustment = weight_goals[goal]
    target = maintenance + adjustment
    if goal == 'weight_loss' and bmi < 18.5:
        return {'goal': goal, 'target_calories': None, 'status': 'review_required', 'message': 'Professional guidance recommended.'}
    if target < max(1500, bmr):
        return {'goal': goal, 'target_calories': None, 'status': 'review_required', 'message': 'Calorie target requires professional review.'}
    return {'goal': goal, 'maintenance_calories': maintenance, 'calorie_adjustment': adjustment, 'target_calories': round(target, 2), 'status': 'estimated', 'message': 'Illustrative daily calorie estimate.'}

diet_preferences = {'vegan': ['vegan'], 'vegetarian': ['vegan', 'vegetarian'], 'eggetarian': ['vegan', 'vegetarian', 'egg'], 'non_vegetarian': ['vegan', 'vegetarian', 'egg', 'non_vegetarian']}

meal_distribution = {'Breakfast': 0.25, 'Lunch': 0.35, 'Evening Snack': 0.15, 'Dinner': 0.25}

meal_templates = {'Breakfast': ['Oats', 'Banana', 'Milk', 'Boiled Egg', 'Peanut Butter'], 'Lunch': ['Cooked Rice', 'Cooked Dal', 'Broccoli', 'Paneer', 'Chicken Breast'], 'Evening Snack': ['Apple', 'Almonds', 'Curd'], 'Dinner': ['Chapati', 'Tofu', 'Carrot', 'Cooked Chickpeas', 'Cooked Fish']}

def generate_meal_plan(nutrition_profile, goal, diet_preference):
    if diet_preference not in diet_preferences:
        raise ValueError('Invalid dietary preference')
    recommendation = recommend_calorie_target(nutrition_profile, goal)
    if recommendation['status'] != 'estimated':
        raise ValueError(recommendation['message'])
    target = recommendation['target_calories']
    allowed_types = diet_preferences[diet_preference]
    available_foods = food_database[food_database['diet_type'].isin(allowed_types)]
    meal_plan = []
    for meal, percentage in meal_distribution.items():
        meal_target = target * percentage
        selected_foods = available_foods[available_foods['food'].isin(meal_templates[meal])].copy()
        if selected_foods.empty:
            raise ValueError('No suitable foods found')
        base_calories = selected_foods['calories'].sum()
        scale = meal_target / base_calories
        for _, food in selected_foods.iterrows():
            meal_plan.append({'meal': meal, 'food': food['food'], 'quantity_g': round(food['serving_g'] * scale, 2), 'calories': round(food['calories'] * scale, 2), 'protein_g': round(food['protein_g'] * scale, 2), 'carbs_g': round(food['carbs_g'] * scale, 2), 'fat_g': round(food['fat_g'] * scale, 2), 'diet_type': food['diet_type']})
    return pd.DataFrame(meal_plan)

def generate_grocery_list(meal_plan, days=7):
    if not isinstance(days, int) or days <= 0:
        raise ValueError('Days must be a positive integer')
    grocery_list = meal_plan.groupby('food', as_index=False)['quantity_g'].sum()
    grocery_list['required_grams'] = (grocery_list['quantity_g'] * days).round(2)
    grocery_list['required_kg'] = (grocery_list['required_grams'] / 1000).round(3)
    grocery_list = grocery_list.drop(columns=['quantity_g'])
    grocery_list = grocery_list.sort_values('food').reset_index(drop=True)
    return grocery_list

def calculate_food_nutrition(food_name, quantity_g):
    if not np.isfinite(quantity_g) or quantity_g <= 0:
        raise ValueError('Quantity must be positive and finite')
    food = food_database[food_database['food'].str.lower() == food_name.strip().lower()]
    if food.empty:
        raise ValueError('Food not found in database')
    food = food.iloc[0]
    scale = quantity_g / food['serving_g']
    return {'food': food['food'], 'quantity_g': quantity_g, 'calories': round(food['calories'] * scale, 2), 'protein_g': round(food['protein_g'] * scale, 2), 'carbs_g': round(food['carbs_g'] * scale, 2), 'fat_g': round(food['fat_g'] * scale, 2)}

def log_food(food_name, quantity_g, meal, user_id='demo_user', log_date=None, is_test=False):
    if meal not in meal_distribution:
        raise ValueError('Invalid meal category')
    nutrition = calculate_food_nutrition(food_name, quantity_g)
    if log_date is None:
        log_date = datetime.now().date().isoformat()
    log_date = datetime.strptime(log_date, '%Y-%m-%d').date().isoformat()
    with get_db() as connection:
        cursor = connection.execute('\n            INSERT INTO nutrition_logs (\n                user_id,\n                food,\n                meal,\n                quantity_g,\n                calories,\n                protein_g,\n                carbs_g,\n                fat_g,\n                log_date,\n                is_test\n            )\n            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)\n        ', (user_id, nutrition['food'], meal, nutrition['quantity_g'], nutrition['calories'], nutrition['protein_g'], nutrition['carbs_g'], nutrition['fat_g'], log_date, int(is_test)))
        log_id = cursor.lastrowid
    return log_id

def get_nutrition_history(user_id='demo_user', log_date=None, include_test=False):
    query = '\n        SELECT *\n        FROM nutrition_logs\n        WHERE user_id = ?\n    '
    params = [user_id]
    if log_date is not None:
        query += ' AND log_date = ?'
        params.append(log_date)
    if not include_test:
        query += ' AND is_test = 0'
    query += ' ORDER BY id DESC'
    with get_db() as connection:
        history = pd.read_sql_query(query, connection, params=params)
    return history

def get_daily_nutrition_summary(user_id='demo_user', log_date=None, calorie_target=None, include_test=False):
    if log_date is None:
        log_date = datetime.now().date().isoformat()
    history = get_nutrition_history(user_id=user_id, log_date=log_date, include_test=include_test)
    summary = {'date': log_date, 'food_entries': len(history), 'total_calories': round(history['calories'].sum(), 2), 'total_protein_g': round(history['protein_g'].sum(), 2), 'total_carbs_g': round(history['carbs_g'].sum(), 2), 'total_fat_g': round(history['fat_g'].sum(), 2)}
    if calorie_target is not None:
        if not np.isfinite(calorie_target) or calorie_target <= 0:
            raise ValueError('Invalid calorie target')
        summary['calorie_target'] = calorie_target
        summary['remaining_calories'] = round(calorie_target - summary['total_calories'], 2)
        summary['target_percentage'] = round(summary['total_calories'] / calorie_target * 100, 2)
    return summary

def predict_intent(message, confidence_threshold=0.45):
    if not isinstance(message, str) or not message.strip():
        return {'intent': 'unknown', 'confidence': 0.0}
    probabilities = load_chatbot_model().predict_proba([message])[0]
    best_index = np.argmax(probabilities)
    confidence = float(probabilities[best_index])
    predicted_intent = load_chatbot_model().classes_[best_index]
    if confidence < confidence_threshold:
        predicted_intent = 'unknown'
    return {'intent': predicted_intent, 'confidence': round(confidence, 4)}

nutrition_keywords = {'bmi', 'body mass index', 'calorie', 'calories', 'nutrition', 'nutritional', 'food', 'foods', 'meal', 'meals', 'diet', 'dietician', 'protein', 'carbs', 'carbohydrates', 'fat', 'groceries', 'grocery', 'shopping list', 'ingredients', 'energy', 'bmr', 'tdee', 'vegetarian', 'vegan', 'weight', 'nutrients'}

def detect_hybrid_intent(message):
    if not isinstance(message, str) or not message.strip():
        return 'unknown'
    text = message.lower().strip()
    prediction = predict_intent(message)
    intent = prediction['intent']
    if intent in ['greeting', 'goodbye']:
        return intent
    domain_match = any((re.search('\\b' + re.escape(keyword) + '\\b', text) for keyword in nutrition_keywords))
    if not domain_match:
        return 'unknown'
    if any((word in text for word in ['grocery', 'groceries', 'shopping list', 'ingredients'])):
        return 'grocery_list'
    if 'bmi' in text or 'body mass index' in text:
        return 'bmi'
    if intent == 'food_nutrition':
        food_found = any((re.search('\\b' + re.escape(food.lower()) + '\\b', text) for food in food_database['food']))
        if not food_found:
            return 'unknown'
    return intent

def extract_food_name(message):
    text = message.lower()
    food_names = sorted(food_database['food'].tolist(), key=len, reverse=True)
    for food in food_names:
        if re.search('\\b' + re.escape(food.lower()) + '\\b', text):
            return food
    return None

def dietician_chatbot(message, profile):
    intent = detect_hybrid_intent(message)
    if intent == 'unknown':
        return 'I specialize in fitness nutrition. Please ask about BMI, calories, meal plans, groceries, food nutrition or nutrition tracking.'
    if intent == 'greeting':
        return f"Hello {profile['name']}! I am your AI Dietician and Calorie Coach. How can I help you today?"
    if intent == 'goodbye':
        return 'Goodbye! Take care and enjoy your fitness journey.'
    if intent == 'food_nutrition':
        food_name = extract_food_name(message)
        if food_name is None:
            return 'Please specify a food from our database.'
        food = calculate_food_nutrition(food_name, 100)
        return f"Estimated nutrition for 100 g of {food_name}:\nCalories: {food['calories']} kcal\nProtein: {food['protein_g']} g\nCarbohydrates: {food['carbs_g']} g\nFat: {food['fat_g']} g"
    nutrition = calculate_daily_calories(profile['weight_kg'], profile['height_cm'], profile['age'], profile['sex'], profile['activity_level'])
    if intent == 'bmi':
        return f"Your estimated BMI is {nutrition['bmi']}.\nAdult BMI category: {nutrition['bmi_category']}.\nBMI is a screening measure, not a diagnosis."
    recommendation = recommend_calorie_target(nutrition, profile['goal'])
    if recommendation['status'] != 'estimated':
        return recommendation['message']
    target = recommendation['target_calories']
    if intent == 'calories':
        return f"Estimated BMR: {nutrition['bmr']} kcal/day\nMaintenance energy: {nutrition['maintenance_calories']} kcal/day\nGoal: {profile['goal']}\nIllustrative calorie target: {target} kcal/day"
    if intent in ['meal_plan', 'grocery_list']:
        preference = profile['diet_preference']
        text = message.lower()
        for option in ['non_vegetarian', 'eggetarian', 'vegetarian', 'vegan']:
            phrase = option.replace('_', ' ')
            if re.search('\\b' + re.escape(phrase) + '\\b', text):
                preference = option
                break
        plan = generate_meal_plan(nutrition, profile['goal'], preference)
        if intent == 'meal_plan':
            response = f'Illustrative {preference} meal plan:\nDaily calorie target: {target} kcal\n\n'
            for meal, foods in plan.groupby('meal', sort=False):
                response += meal + ':\n'
                for _, food in foods.iterrows():
                    response += f"- {food['food']}: {food['quantity_g']} g\n"
                response += '\n'
            return response
        groceries = generate_grocery_list(plan, days=7)
        response = 'Your 7-day food quantity list:\n'
        for _, food in groceries.iterrows():
            response += f"- {food['food']}: {food['required_grams']} g\n"
        response += '\nCooked quantities may differ from raw purchase weights.'
        return response
    if intent == 'nutrition_summary':
        summary = get_daily_nutrition_summary(user_id=profile['user_id'], calorie_target=target)
        if summary['food_entries'] == 0:
            return 'No food consumption records logged today.'
        return f"Today's nutrition summary:\nCalories: {summary['total_calories']} kcal\nProtein: {summary['total_protein_g']} g\nCarbohydrates: {summary['total_carbs_g']} g\nFat: {summary['total_fat_g']} g"
    return 'Please rephrase your nutrition question.'
