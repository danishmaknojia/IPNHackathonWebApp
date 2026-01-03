"""
Risk Prediction Model for Health Assessments
"""
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import xgboost as xgb
from config import MODELS_DIR, RANDOM_SEED, TRAIN_TEST_SPLIT


def prepare_features(df):
    """Prepare features for risk prediction"""
    # Create age in days - handle missing columns
    if all(col in df.columns for col in ['ageYears', 'ageMonths', 'ageDays']):
        df['age_in_days'] = df['ageYears'] * 365 + df['ageMonths'] * 30 + df['ageDays']
    elif 'ageYears' in df.columns:
        df['age_in_days'] = df['ageYears'] * 365
    else:
        df['age_in_days'] = 365  # Default to 1 year if no age data
    
    # Encode sex - handle missing column
    if 'sex' in df.columns:
        df['sex_encoded'] = df['sex'].map({'M': 0, 'F': 1})
    else:
        df['sex_encoded'] = 0  # Default to male
    
    # Household indicators (binary)
    household_features = [
        'hasAccessToSafeWater',
        'usesTreatedWater',
        'hasHandWashingFacilities',
        'usesFunctionalLatrine',
        'hasRefuseDisposalFacility'
    ]
    
    # Member health indicators
    health_features = [
        'isOrphan',
        'hasBirthCertificate',
        'inSchool',
        'isPregnant',
        'hasMCHBooklet',
        'exclusivelyBreastfeeding',
        'usingFPMethods',
        'children6to23Months3PlusFoodGroups',
        'severelyMalnourishedMUACRed',
        'moderatelyMalnourishedMUACYellow',
        'penta1Given',
        'penta3Given',
        'measlesGiven',
        'fullyImmunized',
        'vitaminAGiven',
        'llinUse',
        'cough2WeeksPlus',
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
    
    # Convert boolean columns to int
    for col in household_features + health_features:
        if col in df.columns:
            df[col] = df[col].astype(int)
    
    # Select features
    feature_cols = [
        'age_in_days',
        'sex_encoded',
        'chronic_illness_count',
        'disability_count'
    ] + [col for col in household_features if col in df.columns] + \
        [col for col in health_features if col in df.columns]
    
    # Filter to available columns
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    X = df[feature_cols].fillna(0)
    return X, feature_cols


def train_risk_model(households, members, assessments):
    """Train risk prediction model"""
    # Merge data - use suffixes to avoid column name conflicts
    # Members has 'id' column, households has 'id' column
    # After merge with suffixes ('_member', '_hh'), members 'id' stays as 'id' (no conflict if not overlapping)
    # But to be safe, let's rename members 'id' before merge
    members_renamed = members.rename(columns={'id': 'member_id'})
    df = members_renamed.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    
    # Now merge with assessments using the renamed column
    df = df.merge(
        assessments[['memberId', 'riskLevel']],
        left_on='member_id',
        right_on='memberId',
        how='left'
    )
    
    # Filter to members with assessments (children under 5)
    df = df[df['riskLevel'].notna()].copy()
    
    if len(df) == 0:
        raise ValueError("No assessment data available for training")
    
    # Prepare features
    X, feature_cols = prepare_features(df)
    y = df['riskLevel'].astype(int)
    
    # Map risk levels from [1, 2, 3] to [0, 1, 2] for XGBoost
    y_mapped = y - 1
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_mapped, test_size=TRAIN_TEST_SPLIT, random_state=RANDOM_SEED, stratify=y_mapped
    )
    
    # Train XGBoost model with improved hyperparameters
    model = xgb.XGBClassifier(
        n_estimators=300,  # Increased from 100
        max_depth=7,  # Increased from 6
        learning_rate=0.05,  # Reduced from 0.1 for better convergence
        min_child_weight=3,  # Added to prevent overfitting
        subsample=0.8,  # Added for regularization
        colsample_bytree=0.8,  # Added for regularization
        gamma=0.1,  # Added for regularization
        random_state=RANDOM_SEED,
        eval_metric='mlogloss',
        use_label_encoder=False
    )
    
    try:
        model.fit(
            X_train, 
            y_train,
            eval_set=[(X_test, y_test)],
            early_stopping_rounds=20,
            verbose=False
        )
    except Exception:
        # Fallback if early stopping causes issues
        model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Risk Prediction Model Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save model
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, 'risk_prediction_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Save feature columns
    feature_path = os.path.join(MODELS_DIR, 'risk_prediction_features.pkl')
    with open(feature_path, 'wb') as f:
        pickle.dump(feature_cols, f)
    
    # Save label mapping info
    label_mapping_path = os.path.join(MODELS_DIR, 'risk_prediction_label_mapping.pkl')
    with open(label_mapping_path, 'wb') as f:
        pickle.dump({'original_to_model': {1: 0, 2: 1, 3: 2}, 'model_to_original': {0: 1, 1: 2, 2: 3}}, f)
    
    # Get feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return model, feature_cols, feature_importance, accuracy


def load_risk_model():
    """Load trained risk prediction model"""
    model_path = os.path.join(MODELS_DIR, 'risk_prediction_model.pkl')
    feature_path = os.path.join(MODELS_DIR, 'risk_prediction_features.pkl')
    label_mapping_path = os.path.join(MODELS_DIR, 'risk_prediction_label_mapping.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(feature_path):
        return None, None, None
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(feature_path, 'rb') as f:
        feature_cols = pickle.load(f)
    
    label_mapping = None
    if os.path.exists(label_mapping_path):
        with open(label_mapping_path, 'rb') as f:
            label_mapping = pickle.load(f)
    else:
        # Default mapping if file doesn't exist (for backward compatibility)
        label_mapping = {'model_to_original': {0: 1, 1: 2, 2: 3}}
    
    return model, feature_cols, label_mapping


def predict_risk(member_data, household_data, model=None, feature_cols=None, label_mapping=None):
    """Predict risk level for a member"""
    if model is None or feature_cols is None:
        model, feature_cols, label_mapping = load_risk_model()
    
    if model is None:
        return None, None
    
    # Merge member and household data
    df = pd.DataFrame([{**member_data, **household_data}])
    
    # Prepare features
    X, _ = prepare_features(df)
    
    # Ensure all feature columns are present
    for col in feature_cols:
        if col not in X.columns:
            X[col] = 0
    
    X = X[feature_cols]
    
    # Predict (model returns 0, 1, 2)
    risk_level_model = model.predict(X)[0]
    risk_proba = model.predict_proba(X)[0]
    
    # Map back to original labels (1, 2, 3)
    if label_mapping and 'model_to_original' in label_mapping:
        risk_level = label_mapping['model_to_original'].get(risk_level_model, risk_level_model + 1)
    else:
        # Fallback: add 1 to map 0,1,2 -> 1,2,3
        risk_level = risk_level_model + 1
    
    return risk_level, risk_proba


def get_feature_importance():
    """Get feature importance from trained model"""
    model, feature_cols, _ = load_risk_model()
    
    if model is None:
        return None
    
    importance_df = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return importance_df

