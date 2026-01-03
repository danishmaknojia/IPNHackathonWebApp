"""
Anomaly Detection for Health Data
"""
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from config import MODELS_DIR, RANDOM_SEED


def prepare_anomaly_features(households, members, assessments):
    """Prepare features for anomaly detection"""
    # Merge data
    df = members.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    df = df.merge(assessments, left_on='id', right_on='memberId', how='left')
    
    # Aggregate by location and time
    df['dateOfDataCollection'] = pd.to_datetime(df['dateOfDataCollection'])
    df['year_month'] = df['dateOfDataCollection'].dt.to_period('M')
    
    # Aggregate by location and month
    location_monthly = df.groupby(['county', 'subCounty', 'year_month']).agg({
        'severelyMalnourishedMUACRed': lambda x: (x.sum() / len(x)) * 100,
        'moderatelyMalnourishedMUACYellow': lambda x: (x.sum() / len(x)) * 100,
        'fullyImmunized': lambda x: (x.sum() / len(x)) * 100,
        'penta1Given': lambda x: (x.sum() / len(x)) * 100,
        'penta3Given': lambda x: (x.sum() / len(x)) * 100,
        'measlesGiven': lambda x: (x.sum() / len(x)) * 100,
        'hasAccessToSafeWater': 'mean',
        'usesFunctionalLatrine': 'mean',
    }).reset_index()
    # Add member count separately to avoid 'id' column issues
    location_monthly['member_count'] = df.groupby(['county', 'subCounty', 'year_month']).size().values
    
    # Columns are already correct since we added member_count separately
    if 'member_count' not in location_monthly.columns:
        location_monthly.columns = [
            'county',
            'subCounty',
            'year_month',
            'severe_malnutrition_rate',
            'moderate_malnutrition_rate',
            'immunization_rate',
            'penta1_rate',
            'penta3_rate',
            'measles_rate',
            'safe_water_rate',
            'latrine_rate',
            'member_count'
        ]
    
    # Select features for anomaly detection
    feature_cols = [
        'severe_malnutrition_rate',
        'moderate_malnutrition_rate',
        'immunization_rate',
        'penta1_rate',
        'penta3_rate',
        'measles_rate',
        'safe_water_rate',
        'latrine_rate',
        'member_count'
    ]
    
    X = location_monthly[feature_cols].fillna(0)
    
    return X, location_monthly, feature_cols


def detect_anomalies(households, members, assessments, contamination=0.1):
    """Detect anomalies in health data patterns"""
    X, location_monthly, feature_cols = prepare_anomaly_features(households, members, assessments)
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Fit Isolation Forest
    model = IsolationForest(
        contamination=contamination,
        random_state=RANDOM_SEED,
        n_estimators=100
    )
    
    anomalies = model.fit_predict(X_scaled)
    anomaly_scores = model.score_samples(X_scaled)
    
    location_monthly['is_anomaly'] = (anomalies == -1).astype(int)
    location_monthly['anomaly_score'] = -anomaly_scores  # Negative because lower scores = more anomalous
    
    # Identify specific anomaly types
    anomalies_df = location_monthly[location_monthly['is_anomaly'] == 1].copy()
    
    # Classify anomaly types
    anomaly_types = []
    for idx, row in anomalies_df.iterrows():
        anomaly_type = []
        
        if row['severe_malnutrition_rate'] > 20:  # Unusually high
            anomaly_type.append('High Malnutrition Spike')
        if row['immunization_rate'] < 50:  # Unusually low
            anomaly_type.append('Low Immunization')
        if row['penta1_rate'] < 60:  # Unusually low
            anomaly_type.append('Low Penta1 Coverage')
        if row['member_count'] > location_monthly['member_count'].quantile(0.95):
            anomaly_type.append('Unusual Data Volume')
        if row['safe_water_rate'] < 30 and row['severe_malnutrition_rate'] > 15:
            anomaly_type.append('Water-Sanitation-Health Correlation')
        
        anomalies_df.loc[idx, 'anomaly_type'] = '; '.join(anomaly_type) if anomaly_type else 'General Anomaly'
    
    # Save model
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, 'anomaly_detection.pkl')
    
    anomaly_data = {
        'model': model,
        'scaler': scaler,
        'feature_cols': feature_cols,
        'anomalies': anomalies_df,
        'all_data': location_monthly
    }
    
    with open(model_path, 'wb') as f:
        pickle.dump(anomaly_data, f)
    
    return anomaly_data


def detect_data_quality_issues(households, members, assessments):
    """Detect data quality issues"""
    issues = []
    
    # Check for missing critical data
    if len(members[members['ageYears'].isna() & members['ageMonths'].isna() & members['ageDays'].isna()]) > 0:
        issues.append({
            'type': 'Missing Age Data',
            'count': len(members[members['ageYears'].isna() & members['ageMonths'].isna() & members['ageDays'].isna()]),
            'severity': 'High'
        })
    
    # Check for inconsistent age data
    members['age_in_days'] = members['ageYears'] * 365 + members['ageMonths'] * 30 + members['ageDays']
    inconsistent_age = members[
        (members['age_in_days'] < 0) |
        (members['age_in_days'] > 36500)  # > 100 years
    ]
    if len(inconsistent_age) > 0:
        issues.append({
            'type': 'Inconsistent Age Data',
            'count': len(inconsistent_age),
            'severity': 'Medium'
        })
    
    # Check for missing household indicators
    missing_indicators = households[
        households[['hasAccessToSafeWater', 'usesFunctionalLatrine']].isna().any(axis=1)
    ]
    if len(missing_indicators) > 0:
        issues.append({
            'type': 'Missing Household Indicators',
            'count': len(missing_indicators),
            'severity': 'Medium'
        })
    
    # Check for duplicate individual codes
    duplicate_codes = members[members['individualCode'].duplicated(keep=False)]
    if len(duplicate_codes) > 0:
        issues.append({
            'type': 'Duplicate Individual Codes',
            'count': len(duplicate_codes),
            'severity': 'High'
        })
    
    # Check for assessments without members
    orphan_assessments = assessments[~assessments['memberId'].isin(members['id'])]
    if len(orphan_assessments) > 0:
        issues.append({
            'type': 'Orphan Assessments (No Member)',
            'count': len(orphan_assessments),
            'severity': 'High'
        })
    
    # Check for unusual patterns
    # Very high malnutrition rates in specific areas
    df = members.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    location_malnutrition = df.groupby(['county', 'subCounty']).agg({
        'severelyMalnourishedMUACRed': lambda x: (x.sum() / len(x)) * 100
    }).reset_index()
    
    high_malnutrition = location_malnutrition[location_malnutrition['severelyMalnourishedMUACRed'] > 30]
    if len(high_malnutrition) > 0:
        issues.append({
            'type': 'Unusually High Malnutrition Rate',
            'count': len(high_malnutrition),
            'severity': 'Medium',
            'details': high_malnutrition[['county', 'subCounty', 'severelyMalnourishedMUACRed']].to_dict('records')
        })
    
    # Very low immunization rates
    location_immunization = df.groupby(['county', 'subCounty']).agg({
        'fullyImmunized': lambda x: (x.sum() / len(x)) * 100
    }).reset_index()
    
    low_immunization = location_immunization[location_immunization['fullyImmunized'] < 40]
    if len(low_immunization) > 0:
        issues.append({
            'type': 'Unusually Low Immunization Rate',
            'count': len(low_immunization),
            'severity': 'High',
            'details': low_immunization[['county', 'subCounty', 'fullyImmunized']].to_dict('records')
        })
    
    return pd.DataFrame(issues)


def detect_sudden_changes(households, members, assessments):
    """Detect sudden changes in health indicators"""
    # Merge data
    df = members.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    df = df.merge(assessments, left_on='id', right_on='memberId', how='left')
    
    df['dateOfDataCollection'] = pd.to_datetime(df['dateOfDataCollection'])
    df['year_month'] = df['dateOfDataCollection'].dt.to_period('M')
    
    # Calculate monthly rates by location
    monthly_rates = df.groupby(['county', 'subCounty', 'year_month']).agg({
        'severelyMalnourishedMUACRed': lambda x: (x.sum() / len(x)) * 100,
        'fullyImmunized': lambda x: (x.sum() / len(x)) * 100
    }).reset_index()
    
    monthly_rates.columns = ['county', 'subCounty', 'year_month', 'malnutrition_rate', 'immunization_rate']
    monthly_rates = monthly_rates.sort_values(['county', 'subCounty', 'year_month'])
    
    # Calculate month-over-month changes
    monthly_rates['malnutrition_change'] = monthly_rates.groupby(['county', 'subCounty'])['malnutrition_rate'].pct_change() * 100
    monthly_rates['immunization_change'] = monthly_rates.groupby(['county', 'subCounty'])['immunization_rate'].pct_change() * 100
    
    # Flag sudden changes (>50% increase in malnutrition or >30% decrease in immunization)
    sudden_changes = monthly_rates[
        (monthly_rates['malnutrition_change'] > 50) |
        (monthly_rates['immunization_change'] < -30)
    ].copy()
    
    sudden_changes['change_type'] = sudden_changes.apply(
        lambda row: 'Malnutrition Spike' if row['malnutrition_change'] > 50 else 'Immunization Drop',
        axis=1
    )
    
    return sudden_changes


def load_anomalies():
    """Load saved anomaly detection results"""
    anomaly_path = os.path.join(MODELS_DIR, 'anomaly_detection.pkl')
    
    if not os.path.exists(anomaly_path):
        return None
    
    with open(anomaly_path, 'rb') as f:
        anomaly_data = pickle.load(f)
    
    return anomaly_data

