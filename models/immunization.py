"""
Immunization Coverage Analysis and Prediction
"""
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
from sklearn.cluster import KMeans
import xgboost as xgb
from config import MODELS_DIR, RANDOM_SEED, TRAIN_TEST_SPLIT


def prepare_immunization_features(df):
    """Prepare features for immunization prediction"""
    # Create age in days
    df['age_in_days'] = df['ageYears'] * 365 + df['ageMonths'] * 30 + df['ageDays']
    
    # Filter to children who should be immunized (6 weeks+)
    df = df[df['age_in_days'] >= 42].copy()
    
    # Encode sex
    df['sex_encoded'] = df['sex'].map({'M': 0, 'F': 1})
    
    # Household indicators
    household_features = [
        'hasAccessToSafeWater',
        'usesTreatedWater',
        'hasHandWashingFacilities',
        'usesFunctionalLatrine',
        'hasRefuseDisposalFacility'
    ]
    
    # Location features (encoded)
    if 'county' in df.columns:
        df = pd.get_dummies(df, columns=['county'], prefix='county', drop_first=True)
        county_cols = [col for col in df.columns if col.startswith('county_')]
    else:
        county_cols = []
    
    if 'subCounty' in df.columns:
        df = pd.get_dummies(df, columns=['subCounty'], prefix='subcounty', drop_first=True)
        subcounty_cols = [col for col in df.columns if col.startswith('subcounty_')]
    else:
        subcounty_cols = []
    
    # Convert boolean columns to int
    for col in household_features:
        if col in df.columns:
            df[col] = df[col].astype(int)
    
    # Select features
    feature_cols = [
        'age_in_days',
        'sex_encoded'
    ] + [col for col in household_features if col in df.columns] + \
        county_cols + subcounty_cols
    
    # Filter to available columns
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    X = df[feature_cols].fillna(0)
    return X, feature_cols, df


def train_immunization_model(households, members):
    """Train immunization coverage prediction model"""
    # Merge data
    df = members.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    
    # Prepare features
    X, feature_cols, df_filtered = prepare_immunization_features(df)
    
    if len(df_filtered) == 0:
        raise ValueError("No data available for immunization prediction")
    
    # Target: fully immunized
    y = df_filtered['fullyImmunized'].astype(int)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TRAIN_TEST_SPLIT, random_state=RANDOM_SEED, stratify=y
    )
    
    # Calculate class weights for imbalanced data
    from sklearn.utils.class_weight import compute_sample_weight
    train_sample_weights = compute_sample_weight('balanced', y_train)
    
    # Train XGBoost model with improved hyperparameters
    model = xgb.XGBClassifier(
        n_estimators=300,  # Increased from 100
        max_depth=7,  # Increased from 5
        learning_rate=0.05,  # Reduced from 0.1 for better convergence
        min_child_weight=3,  # Added to prevent overfitting
        subsample=0.8,  # Added for regularization
        colsample_bytree=0.8,  # Added for regularization
        gamma=0.1,  # Added for regularization
        scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1]) if len(y_train[y_train==1]) > 0 else 1,  # Handle class imbalance
        random_state=RANDOM_SEED,
        eval_metric='logloss',
        use_label_encoder=False
    )
    
    try:
        model.fit(
            X_train, 
            y_train,
            sample_weight=train_sample_weights,
            eval_set=[(X_test, y_test)],
            early_stopping_rounds=20,
            verbose=False
        )
    except Exception:
        # Fallback if early stopping causes issues
        model.fit(
            X_train, 
            y_train,
            sample_weight=train_sample_weights
        )
    
    # Evaluate
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"Immunization Prediction Model Accuracy: {accuracy:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save model
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, 'immunization_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Save feature columns
    feature_path = os.path.join(MODELS_DIR, 'immunization_features.pkl')
    with open(feature_path, 'wb') as f:
        pickle.dump(feature_cols, f)
    
    # Save metrics
    metrics = {
        'accuracy': accuracy,
        'roc_auc': roc_auc,
        'classification_report': classification_report(y_test, y_pred, output_dict=True)
    }
    
    metrics_path = os.path.join(MODELS_DIR, 'immunization_metrics.pkl')
    with open(metrics_path, 'wb') as f:
        pickle.dump(metrics, f)
    
    # Get feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return model, feature_cols, feature_importance, metrics


def cluster_immunization_patterns(households, members):
    """Cluster households by immunization patterns"""
    # Merge data
    df = members.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    
    # Aggregate immunization data by household
    household_immunization = df.groupby('householdId').agg({
        'penta1Given': 'mean',
        'penta3Given': 'mean',
        'measlesGiven': 'mean',
        'fullyImmunized': 'mean',
        'vitaminAGiven': 'mean',
        'county': 'first',
        'subCounty': 'first'
    }).reset_index()
    
    # Prepare features for clustering
    cluster_features = [
        'penta1Given',
        'penta3Given',
        'measlesGiven',
        'fullyImmunized',
        'vitaminAGiven'
    ]
    
    X = household_immunization[cluster_features].fillna(0)
    
    # Perform K-means clustering
    n_clusters = 3
    kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_SEED, n_init=10)
    household_immunization['cluster'] = kmeans.fit_predict(X)
    
    # Add cluster labels
    household_immunization['cluster_label'] = household_immunization['cluster'].map({
        0: 'Low Coverage',
        1: 'Medium Coverage',
        2: 'High Coverage'
    })
    
    # Save clustering model
    os.makedirs(MODELS_DIR, exist_ok=True)
    cluster_path = os.path.join(MODELS_DIR, 'immunization_clusters.pkl')
    with open(cluster_path, 'wb') as f:
        pickle.dump(kmeans, f)
    
    # Merge back with original data
    result = household_immunization[['householdId', 'cluster', 'cluster_label', 'county', 'subCounty']]
    
    return result, kmeans


def identify_at_risk_areas(households, members):
    """Identify areas with low immunization coverage"""
    # Merge data
    df = members.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    
    # Filter to children who should be immunized
    df['age_in_days'] = df['ageYears'] * 365 + df['ageMonths'] * 30 + df['ageDays']
    df = df[df['age_in_days'] >= 42].copy()
    
    # Calculate coverage by location
    coverage_by_location = df.groupby(['county', 'subCounty']).agg({
        'penta1Given': lambda x: (x.sum() / len(x)) * 100,
        'penta3Given': lambda x: (x.sum() / len(x)) * 100,
        'measlesGiven': lambda x: (x.sum() / len(x)) * 100,
        'fullyImmunized': lambda x: (x.sum() / len(x)) * 100,
        'id': 'count'
    }).reset_index()
    
    coverage_by_location.columns = [
        'county', 'subCounty', 'penta1_coverage', 'penta3_coverage',
        'measles_coverage', 'full_coverage', 'member_count'
    ]
    
    # Identify at-risk areas (coverage < 80%)
    at_risk = coverage_by_location[
        (coverage_by_location['full_coverage'] < 80) |
        (coverage_by_location['penta1_coverage'] < 80)
    ].copy()
    
    at_risk['risk_level'] = at_risk['full_coverage'].apply(
        lambda x: 'High' if x < 60 else 'Medium' if x < 80 else 'Low'
    )
    
    return coverage_by_location, at_risk


def load_immunization_model():
    """Load trained immunization model"""
    model_path = os.path.join(MODELS_DIR, 'immunization_model.pkl')
    feature_path = os.path.join(MODELS_DIR, 'immunization_features.pkl')
    metrics_path = os.path.join(MODELS_DIR, 'immunization_metrics.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(feature_path):
        return None, None, None
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(feature_path, 'rb') as f:
        feature_cols = pickle.load(f)
    
    metrics = None
    if os.path.exists(metrics_path):
        with open(metrics_path, 'rb') as f:
            metrics = pickle.load(f)
    
    return model, feature_cols, metrics


def predict_immunization(member_data, household_data, model=None, feature_cols=None):
    """Predict immunization likelihood for a member"""
    if model is None or feature_cols is None:
        model, feature_cols, _ = load_immunization_model()
    
    if model is None:
        return None, None
    
    # Merge member and household data
    df = pd.DataFrame([{**member_data, **household_data}])
    
    # Prepare features
    X, _, df_filtered = prepare_immunization_features(df)
    
    if len(df_filtered) == 0:
        return None, None  # Not in age range
    
    # Ensure all feature columns are present
    for col in feature_cols:
        if col not in X.columns:
            X[col] = 0
    
    X = X[feature_cols]
    
    # Predict
    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0][1]
    
    return prediction, probability

