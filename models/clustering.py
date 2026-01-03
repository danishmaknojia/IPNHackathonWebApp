"""
Household Clustering Analysis
"""
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from config import MODELS_DIR, RANDOM_SEED


def prepare_clustering_features(households, members):
    """Prepare features for household clustering"""
    # Merge data
    df = members.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    
    # Aggregate by household
    household_features = df.groupby('householdId').agg({
        # Household indicators
        'hasAccessToSafeWater': 'first',
        'usesTreatedWater': 'first',
        'hasHandWashingFacilities': 'first',
        'usesFunctionalLatrine': 'first',
        'hasRefuseDisposalFacility': 'first',
        
        # Health indicators (aggregated)
        'severelyMalnourishedMUACRed': 'sum',
        'moderatelyMalnourishedMUACYellow': 'sum',
        'fullyImmunized': 'mean',
        'penta1Given': 'mean',
        'penta3Given': 'mean',
        'measlesGiven': 'mean',
        'vitaminAGiven': 'mean',
        'llinUse': 'mean',
        'cough2WeeksPlus': 'sum',
        'knowsHIVStatus': 'mean',
        
        # Demographics
        'ageYears': ['mean', 'min', 'max'],
        'sex': lambda x: (x == 'F').sum() / len(x),  # Female proportion
        
        # Location
        'county': 'first',
        'subCounty': 'first',
    }).reset_index()
    
    # Add household size separately (count of members per household)
    household_features['household_size'] = df.groupby('householdId').size().values
    
    # Flatten column names
    household_features.columns = [
        'householdId',
        'hasAccessToSafeWater',
        'usesTreatedWater',
        'hasHandWashingFacilities',
        'usesFunctionalLatrine',
        'hasRefuseDisposalFacility',
        'severe_malnutrition_count',
        'moderate_malnutrition_count',
        'avg_fully_immunized',
        'avg_penta1',
        'avg_penta3',
        'avg_measles',
        'avg_vitamin_a',
        'avg_llin_use',
        'cough_count',
        'avg_hiv_status_known',
        'avg_age',
        'min_age',
        'max_age',
        'female_proportion',
        'county',
        'subCounty',
        'household_size'
    ]
    
    # Convert boolean to int
    bool_cols = [
        'hasAccessToSafeWater',
        'usesTreatedWater',
        'hasHandWashingFacilities',
        'usesFunctionalLatrine',
        'hasRefuseDisposalFacility'
    ]
    for col in bool_cols:
        household_features[col] = household_features[col].astype(int)
    
    # Select numeric features for clustering
    cluster_features = [
        'hasAccessToSafeWater',
        'usesTreatedWater',
        'hasHandWashingFacilities',
        'usesFunctionalLatrine',
        'hasRefuseDisposalFacility',
        'severe_malnutrition_count',
        'moderate_malnutrition_count',
        'avg_fully_immunized',
        'avg_penta1',
        'avg_penta3',
        'avg_measles',
        'avg_vitamin_a',
        'avg_llin_use',
        'cough_count',
        'avg_hiv_status_known',
        'avg_age',
        'household_size',
        'female_proportion'
    ]
    
    X = household_features[cluster_features].fillna(0)
    
    return X, household_features, cluster_features


def cluster_households(households, members, n_clusters=3, method='kmeans'):
    """Cluster households by health/socioeconomic indicators"""
    X, household_features, cluster_features = prepare_clustering_features(households, members)
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    if method == 'kmeans':
        # K-means clustering
        model = KMeans(n_clusters=n_clusters, random_state=RANDOM_SEED, n_init=10)
        labels = model.fit_predict(X_scaled)
    else:  # DBSCAN
        model = DBSCAN(eps=0.5, min_samples=5)
        labels = model.fit_predict(X_scaled)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    
    household_features['cluster'] = labels
    
    # Analyze clusters
    cluster_analysis = household_features.groupby('cluster').agg({
        'hasAccessToSafeWater': 'mean',
        'usesFunctionalLatrine': 'mean',
        'severe_malnutrition_count': 'mean',
        'moderate_malnutrition_count': 'mean',
        'avg_fully_immunized': 'mean',
        'household_size': 'mean',
        'householdId': 'count'
    }).reset_index()
    
    cluster_analysis.columns = [
        'cluster',
        'avg_safe_water',
        'avg_latrine',
        'avg_severe_malnutrition',
        'avg_moderate_malnutrition',
        'avg_immunization',
        'avg_household_size',
        'household_count'
    ]
    
    # Label clusters based on characteristics
    cluster_labels = {}
    for cluster_id in range(n_clusters):
        cluster_data = cluster_analysis[cluster_analysis['cluster'] == cluster_id].iloc[0]
        
        if cluster_data['avg_safe_water'] < 0.5 and cluster_data['avg_severe_malnutrition'] > 0.5:
            cluster_labels[cluster_id] = 'High Risk'
        elif cluster_data['avg_immunization'] < 0.7:
            cluster_labels[cluster_id] = 'Medium Risk'
        else:
            cluster_labels[cluster_id] = 'Low Risk'
    
    household_features['cluster_label'] = household_features['cluster'].map(cluster_labels)
    
    # Save model
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, 'household_clusters.pkl')
    
    cluster_data = {
        'model': model,
        'scaler': scaler,
        'cluster_features': cluster_features,
        'cluster_labels': cluster_labels,
        'household_clusters': household_features[['householdId', 'cluster', 'cluster_label', 'county', 'subCounty']],
        'cluster_analysis': cluster_analysis
    }
    
    with open(model_path, 'wb') as f:
        pickle.dump(cluster_data, f)
    
    return cluster_data


def geographic_clustering(households, members):
    """Geographic clustering of health outcomes"""
    # Merge data
    df = members.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    
    # Aggregate health outcomes by location
    location_health = df.groupby(['county', 'subCounty']).agg({
        'severelyMalnourishedMUACRed': lambda x: (x.sum() / len(x)) * 100,
        'moderatelyMalnourishedMUACYellow': lambda x: (x.sum() / len(x)) * 100,
        'fullyImmunized': lambda x: (x.sum() / len(x)) * 100,
        'hasAccessToSafeWater': 'mean',
        'usesFunctionalLatrine': 'mean',
        'id': 'count'
    }).reset_index()
    
    location_health.columns = [
        'county',
        'subCounty',
        'severe_malnutrition_rate',
        'moderate_malnutrition_rate',
        'immunization_rate',
        'safe_water_rate',
        'latrine_rate',
        'member_count'
    ]
    
    # Prepare features for clustering
    cluster_features = [
        'severe_malnutrition_rate',
        'moderate_malnutrition_rate',
        'immunization_rate',
        'safe_water_rate',
        'latrine_rate'
    ]
    
    X = location_health[cluster_features].fillna(0)
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # K-means clustering
    n_clusters = 3
    model = KMeans(n_clusters=n_clusters, random_state=RANDOM_SEED, n_init=10)
    labels = model.fit_predict(X_scaled)
    
    location_health['cluster'] = labels
    
    # Label clusters
    cluster_labels = {
        0: 'High Health Outcomes',
        1: 'Medium Health Outcomes',
        2: 'Low Health Outcomes'
    }
    
    location_health['cluster_label'] = location_health['cluster'].map(cluster_labels)
    
    return location_health


def identify_high_risk_clusters(household_clusters):
    """Identify high-risk household clusters"""
    high_risk = household_clusters[
        household_clusters['cluster_label'] == 'High Risk'
    ].copy()
    
    # Analyze by location
    high_risk_by_location = high_risk.groupby(['county', 'subCounty']).agg({
        'householdId': 'count'
    }).reset_index()
    high_risk_by_location.columns = ['county', 'subCounty', 'high_risk_household_count']
    
    return high_risk, high_risk_by_location


def load_clusters():
    """Load saved clustering results"""
    cluster_path = os.path.join(MODELS_DIR, 'household_clusters.pkl')
    
    if not os.path.exists(cluster_path):
        return None
    
    with open(cluster_path, 'rb') as f:
        cluster_data = pickle.load(f)
    
    return cluster_data

