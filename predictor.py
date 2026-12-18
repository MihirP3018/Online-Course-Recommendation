
import joblib
import numpy as np
import pandas as pd

from pathlib import Path


# Load saved model
def load_model():

    model_path = Path(__file__).resolve().parent / 'final_model.pkl'

    return joblib.load(model_path)


# Popularity-Based Recommendation
def popularity_recommend(loaded_model, user_id, n=5):

    history = loaded_model['user_history']

    popular = loaded_model['popular_courses']

    seen = history.get(user_id, set())

    recommendations = popular[
        ~popular['course_name'].isin(seen)
    ]['course_name'].head(n).tolist()

    return recommendations


# Prepare features for ANN and SVM
def prepare_features(data, loaded_model):

    user_stats = loaded_model['user_stats']

    course_stats = loaded_model['course_stats']

    course_features = loaded_model['course_features']

    global_mean = loaded_model['global_mean']

    data = data.merge(
        user_stats,
        on='user_id',
        how='left'
    )

    data = data.merge(
        course_stats,
        on='course_name',
        how='left'
    )

    data = data.merge(
        course_features,
        on='course_name',
        how='left'
    )

    data['user_average'] = data[
        'user_average'
    ].fillna(global_mean)

    data['course_average'] = data[
        'course_average'
    ].fillna(global_mean)

    columns = [
        'user_count',
        'course_count',
        'user_rating_std',
        'course_rating_std'
    ]

    data[columns] = data[columns].fillna(0)

    numerical_features = [
        'average_price',
        'average_duration',
        'average_feedback',
        'certification_rate',
        'study_material_rate',
        'average_price_per_hour'
    ]

    for col in numerical_features:

        data[col] = data[col].fillna(
            course_features[col].median()
        )

    # Additional engineered features

    data['rating_difference'] = (
        data['user_average'] -
        data['course_average']
    ).abs()

    data['rating_interaction'] = (
        data['user_average'] *
        data['course_average']
    )

    data['experience_score'] = np.log1p(
        data['user_count']
    )

    data['popularity_score'] = np.log1p(
        data['course_count']
    )

    data['rating_consistency'] = (
        1 / (1 + data['user_rating_std'])
    )

    return data


# ANN / SVM Recommendation
def prediction_recommend(loaded_model, user_id, n=5):

    model = loaded_model['model']

    scaler = loaded_model['scaler']

    feature_columns = loaded_model['feature_columns']

    history = loaded_model['user_history']

    # Handle users without historical features
    if user_id not in loaded_model['user_stats'].index:

        return popularity_recommend(
            loaded_model, user_id, n
        )

    # Create candidate courses
    candidates = loaded_model['model_courses'][
        ['course_name']
    ].copy()

    candidates['user_id'] = user_id

    seen = history.get(user_id, set())

    # Exclude previously rated courses
    candidates = candidates[
        ~candidates['course_name'].isin(seen)
    ]

    if candidates.empty:
        return []

    # Prepare model features
    candidates = prepare_features(
        candidates, loaded_model
    )

    x_candidates = candidates[feature_columns]

    # Apply saved scaler
    x_candidates_scaled = scaler.transform(
        x_candidates
    )

    # Predict ratings
    candidates['predicted_rating'] = np.clip(
        model.predict(x_candidates_scaled),
        1,
        5
    )

    # Rank courses
    recommendations = candidates.sort_values(
        'predicted_rating',
        ascending=False
    ).head(n)['course_name'].tolist()

    return recommendations


# Final Recommendation Function
def recommend_courses(loaded_model, user_id, n=5):

    if not isinstance(n, (int, np.integer)) or n <= 0:

        raise ValueError(
            'n must be a positive integer'
        )

    model_name = loaded_model['model_name']

    courses = loaded_model['model_courses']

    if model_name == 'Popularity-Based':

        recommended = popularity_recommend(
            loaded_model, user_id, n
        )

    elif model_name in ['ANN', 'SVM']:

        recommended = prediction_recommend(
            loaded_model, user_id, n
        )

    else:

        raise ValueError(
            f'Unsupported Model: {model_name}'
        )

    # Remove duplicates and invalid courses
    seen = loaded_model['user_history'].get(
        user_id, set()
    )

    available = set(courses['course_name'])

    recommended = [
        course
        for course in dict.fromkeys(recommended)
        if course in available and course not in seen
    ][:n]

    # Create recommendation dataframe
    result = courses.set_index(
        'course_name'
    ).loc[recommended].reset_index()

    result = result.drop(
        columns=['combined_features'],
        errors='ignore'
    )

    result.insert(
        0,
        'Rank',
        range(1, len(result) + 1)
    )

    return result.round(2)
