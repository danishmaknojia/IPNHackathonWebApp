"""
Malnutrition Prediction Model
"""
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    roc_curve, auc, precision_recall_curve, roc_auc_score
)
import xgboost as xgb
from config import MODELS_DIR, RANDOM_SEED, TRAIN_TEST_SPLIT


def prepare_malnutrition_features(df):
    """Prepare features for malnutrition prediction with enhanced feature engineering"""
    # Create age in days - handle missing columns
    if all(col in df.columns for col in ['ageYears', 'ageMonths', 'ageDays']):
        df['age_in_days'] = df['ageYears'] * 365 + df['ageMonths'] * 30 + df['ageDays']
    elif 'ageYears' in df.columns:
        df['age_in_days'] = df['ageYears'] * 365
    else:
        df['age_in_days'] = 365  # Default to 1 year if no age data
    
    # Filter to children 6-59 months (only if we have valid age data)
    if 'age_in_days' in df.columns:
        df = df[(df['age_in_days'] >= 180) & (df['age_in_days'] <= 1800)].copy()
    
    # Encode sex - handle missing column
    if 'sex' in df.columns:
        df['sex_encoded'] = df['sex'].map({'M': 0, 'F': 1})
    else:
        df['sex_encoded'] = 0  # Default to male
    
    # Age group features (important for malnutrition)
    if 'age_in_days' in df.columns:
        df['age_group_6_12'] = ((df['age_in_days'] >= 180) & (df['age_in_days'] < 365)).astype(int)
        df['age_group_12_24'] = ((df['age_in_days'] >= 365) & (df['age_in_days'] < 730)).astype(int)
        df['age_group_24_36'] = ((df['age_in_days'] >= 730) & (df['age_in_days'] < 1095)).astype(int)
        df['age_group_36_59'] = ((df['age_in_days'] >= 1095) & (df['age_in_days'] <= 1800)).astype(int)
    else:
        df['age_group_6_12'] = 0
        df['age_group_12_24'] = 0
        df['age_group_24_36'] = 0
        df['age_group_36_59'] = 0
    
    # Household indicators
    household_features = [
        'hasAccessToSafeWater',
        'usesTreatedWater',
        'hasHandWashingFacilities',
        'usesFunctionalLatrine',
        'hasRefuseDisposalFacility'
    ]
    
    # Create household compliance score - handle missing columns
    available_household_features = [col for col in household_features if col in df.columns]
    if available_household_features:
        df['household_compliance_score'] = df[available_household_features].sum(axis=1)
    else:
        df['household_compliance_score'] = 0
    
    # Nutrition and health features
    nutrition_features = [
        'exclusivelyBreastfeeding',
        'children6to23Months3PlusFoodGroups',
        'penta1Given',
        'penta3Given',
        'measlesGiven',
        'fullyImmunized',
        'vitaminAGiven',
        'llinUse',
        'cough2WeeksPlus'
    ]
    
    # Additional health features
    additional_features = [
        'isOrphan',
        'hasBirthCertificate',
        'knowsHIVStatus'
    ]
    
    # Process chronic illness (count) - handle missing column
    if 'knownChronicIllness' in df.columns:
        df['chronic_illness_count'] = df['knownChronicIllness'].apply(
            lambda x: len(str(x).split(',')) if pd.notna(x) and str(x) != 'nan' and str(x) != '' else 0
        )
    else:
        df['chronic_illness_count'] = 0
    
    # Process disability (count) - handle missing column
    if 'disability' in df.columns:
        df['disability_count'] = df['disability'].apply(
            lambda x: len(str(x).split(',')) if pd.notna(x) and str(x) != 'nan' and str(x) != '' else 0
        )
    else:
        df['disability_count'] = 0
    
    # Create immunization score - handle missing columns
    available_immunization_cols = [col for col in ['penta1Given', 'penta3Given', 'measlesGiven', 'fullyImmunized', 'vitaminAGiven'] if col in df.columns]
    if available_immunization_cols:
        df['immunization_score'] = df[available_immunization_cols].sum(axis=1)
    else:
        df['immunization_score'] = 0
    
    # Convert boolean columns to int
    for col in household_features + nutrition_features + additional_features:
        if col in df.columns:
            df[col] = df[col].astype(int)
    
    # Select features
    feature_cols = [
        'age_in_days',
        'sex_encoded',
        'age_group_6_12',
        'age_group_12_24',
        'age_group_24_36',
        'age_group_36_59',
        'household_compliance_score',
        'chronic_illness_count',
        'disability_count',
        'immunization_score'
    ] + [col for col in household_features if col in df.columns] + \
        [col for col in nutrition_features if col in df.columns] + \
        [col for col in additional_features if col in df.columns]
    
    # Filter to available columns
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    X = df[feature_cols].fillna(0)
    return X, feature_cols, df


def train_malnutrition_model(households, members):
    """Train malnutrition prediction model"""
    # Merge data
    df = members.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    
    # Prepare features
    X, feature_cols, df_filtered = prepare_malnutrition_features(df)
    
    if len(df_filtered) == 0:
        raise ValueError("No data available for malnutrition prediction (need children 6-59 months)")
    
    # Create target: severe or moderate malnutrition
    y = (df_filtered['severelyMalnourishedMUACRed'].astype(int) | 
         df_filtered['moderatelyMalnourishedMUACYellow'].astype(int))
    
    # Check class distribution
    class_counts = y.value_counts()
    if len(class_counts) < 2:
        raise ValueError("Insufficient class distribution for training")
    
    # Calculate class weights for imbalanced data
    from sklearn.utils.class_weight import compute_sample_weight
    sample_weights = compute_sample_weight('balanced', y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TRAIN_TEST_SPLIT, random_state=RANDOM_SEED, stratify=y
    )
    
    # Calculate sample weights for training set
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
    
    # Calculate ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_curve_data = {'fpr': fpr, 'tpr': tpr, 'auc': roc_auc}
    
    # Calculate Precision-Recall curve
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    pr_curve_data = {'precision': precision, 'recall': recall}
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"Malnutrition Prediction Model Accuracy: {accuracy:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save model
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, 'malnutrition_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Save feature columns
    feature_path = os.path.join(MODELS_DIR, 'malnutrition_features.pkl')
    with open(feature_path, 'wb') as f:
        pickle.dump(feature_cols, f)
    
    # Save metrics
    metrics = {
        'accuracy': accuracy,
        'roc_auc': roc_auc,
        'confusion_matrix': cm.tolist(),
        'classification_report': classification_report(y_test, y_pred, output_dict=True)
    }
    
    metrics_path = os.path.join(MODELS_DIR, 'malnutrition_metrics.pkl')
    with open(metrics_path, 'wb') as f:
        pickle.dump(metrics, f)
    
    # Get feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return model, feature_cols, feature_importance, metrics, roc_curve_data, pr_curve_data


def load_malnutrition_model():
    """Load trained malnutrition model"""
    model_path = os.path.join(MODELS_DIR, 'malnutrition_model.pkl')
    feature_path = os.path.join(MODELS_DIR, 'malnutrition_features.pkl')
    metrics_path = os.path.join(MODELS_DIR, 'malnutrition_metrics.pkl')
    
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


def predict_malnutrition(member_data, household_data, model=None, feature_cols=None):
    """Predict malnutrition risk for a member"""
    if model is None or feature_cols is None:
        model, feature_cols, _ = load_malnutrition_model()
    
    if model is None:
        return None, None
    
    # Merge member and household data
    df = pd.DataFrame([{**member_data, **household_data}])
    
    # Prepare features
    X, _, df_filtered = prepare_malnutrition_features(df)
    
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


def get_malnutrition_metrics():
    """Get model performance metrics"""
    _, _, metrics = load_malnutrition_model()
    return metrics

