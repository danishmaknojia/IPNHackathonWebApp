"""
ML Models Page
"""
import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.database import load_all_data
from models.risk_prediction import load_risk_model, get_feature_importance, predict_risk
from models.malnutrition import load_malnutrition_model, get_malnutrition_metrics, predict_malnutrition
from models.immunization import load_immunization_model, predict_immunization
from models.time_series import load_forecasts
from models.clustering import load_clusters
from models.anomaly_detection import load_anomalies, detect_data_quality_issues
from utils.visualizations import plot_feature_importance, plot_bar_chart

st.set_page_config(page_title="ML Models", page_icon="🤖", layout="wide")

st.title("🤖 Machine Learning Models")

# Load data
@st.cache_data
def load_data():
    from data.database import load_all_data
    return load_all_data()

households, members, assessments, deaths = load_data()

# Model Performance Overview
st.header("Model Performance Overview")

model_tab1, model_tab2, model_tab3, model_tab4 = st.tabs([
    "Risk Prediction", "Malnutrition Prediction", "Immunization Prediction", "Other Models"
])

# Risk Prediction Model
with model_tab1:
    st.subheader("Risk Prediction Model")
    
    model, feature_cols, _ = load_risk_model()
    
    if model is not None:
        st.success("✅ Model loaded successfully")
        
        # Feature importance
        importance_df = get_feature_importance()
        if importance_df is not None:
            st.subheader("Feature Importance")
            fig = plot_feature_importance(importance_df, 'Risk Prediction Feature Importance', top_n=15)
            st.plotly_chart(fig, use_container_width=True)
        
        # Interactive prediction
        st.subheader("Interactive Prediction")
        
        col1, col2 = st.columns(2)
        
        with col1:
            age_years = st.number_input("Age (Years)", min_value=0, max_value=100, value=2, key='risk_age_years')
            age_months = st.number_input("Age (Months)", min_value=0, max_value=11, value=0, key='risk_age_months')
            age_days = st.number_input("Age (Days)", min_value=0, max_value=30, value=0, key='risk_age_days')
            sex = st.selectbox("Sex", ['M', 'F'], key='risk_sex')
        
        with col2:
            has_safe_water = st.checkbox("Has Safe Water", value=True, key='risk_water')
            uses_latrine = st.checkbox("Uses Latrine", value=True, key='risk_latrine')
            fully_immunized = st.checkbox("Fully Immunized", value=True, key='risk_immunized')
            severely_malnourished = st.checkbox("Severely Malnourished", value=False, key='risk_severe')
        
        if st.button("Predict Risk", key='risk_predict'):
            member_data = {
                'ageYears': age_years,
                'ageMonths': age_months,
                'ageDays': age_days,
                'sex': sex,
                'fullyImmunized': fully_immunized,
                'severelyMalnourishedMUACRed': severely_malnourished
            }
            
            household_data = {
                'hasAccessToSafeWater': has_safe_water,
                'usesFunctionalLatrine': uses_latrine
            }
            
            risk_level, risk_proba = predict_risk(member_data, household_data, model, feature_cols)
            
            if risk_level is not None:
                risk_labels = {1: 'Low', 2: 'Medium', 3: 'High'}
                st.success(f"**Predicted Risk Level: {risk_labels[risk_level]}**")
                
                prob_df = pd.DataFrame({
                    'Risk Level': ['Low', 'Medium', 'High'],
                    'Probability': risk_proba
                })
                fig = plot_bar_chart(prob_df, 'Risk Level', 'Probability', 'Risk Probabilities')
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("⚠️ Model not available. Please train the model first.")

# Malnutrition Prediction Model
with model_tab2:
    st.subheader("Malnutrition Prediction Model")
    
    model, feature_cols, metrics = load_malnutrition_model()
    
    if model is not None:
        st.success("✅ Model loaded successfully")
        
        if metrics is not None:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
            with col2:
                st.metric("ROC AUC", f"{metrics['roc_auc']:.4f}")
            with col3:
                if 'classification_report' in metrics and '1' in metrics['classification_report']:
                    st.metric("Precision", f"{metrics['classification_report']['1']['precision']:.4f}")
        
        # Interactive prediction
        st.subheader("Interactive Prediction")
        
        col1, col2 = st.columns(2)
        
        with col1:
            age_years = st.number_input("Age (Years)", min_value=0, max_value=5, value=1, key='mal_age_years')
            age_months = st.number_input("Age (Months)", min_value=0, max_value=11, value=0, key='mal_age_months')
            age_days = st.number_input("Age (Days)", min_value=0, max_value=30, value=0, key='mal_age_days')
            sex = st.selectbox("Sex", ['M', 'F'], key='mal_sex')
        
        with col2:
            has_safe_water = st.checkbox("Has Safe Water", value=True, key='mal_water')
            uses_latrine = st.checkbox("Uses Latrine", value=True, key='mal_latrine')
            exclusively_breastfeeding = st.checkbox("Exclusively Breastfeeding", value=False, key='mal_breastfeeding')
            food_diversity = st.checkbox("3+ Food Groups", value=False, key='mal_food')
        
        if st.button("Predict Malnutrition", key='mal_predict'):
            member_data = {
                'ageYears': age_years,
                'ageMonths': age_months,
                'ageDays': age_days,
                'sex': sex,
                'exclusivelyBreastfeeding': exclusively_breastfeeding,
                'children6to23Months3PlusFoodGroups': food_diversity
            }
            
            household_data = {
                'hasAccessToSafeWater': has_safe_water,
                'usesFunctionalLatrine': uses_latrine
            }
            
            prediction, probability = predict_malnutrition(member_data, household_data, model, feature_cols)
            
            if prediction is not None:
                result = "At Risk" if prediction == 1 else "Not At Risk"
                st.success(f"**Prediction: {result}**")
                st.metric("Malnutrition Risk Probability", f"{probability:.2%}")
    else:
        st.warning("⚠️ Model not available. Please train the model first.")

# Immunization Prediction Model
with model_tab3:
    st.subheader("Immunization Prediction Model")
    
    model, feature_cols, metrics = load_immunization_model()
    
    if model is not None:
        st.success("✅ Model loaded successfully")
        
        if metrics is not None:
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
            with col2:
                st.metric("ROC AUC", f"{metrics['roc_auc']:.4f}")
        
        # Interactive prediction
        st.subheader("Interactive Prediction")
        
        col1, col2 = st.columns(2)
        
        with col1:
            age_years = st.number_input("Age (Years)", min_value=0, max_value=5, value=1, key='imm_age_years')
            age_months = st.number_input("Age (Months)", min_value=0, max_value=11, value=0, key='imm_age_months')
            age_days = st.number_input("Age (Days)", min_value=0, max_value=30, value=0, key='imm_age_days')
            sex = st.selectbox("Sex", ['M', 'F'], key='imm_sex')
        
        with col2:
            county = st.selectbox("County", ['Nairobi', 'Mombasa', 'Kisumu', 'Nakuru', 'Uasin Gishu'], key='imm_county')
            has_safe_water = st.checkbox("Has Safe Water", value=True, key='imm_water')
            uses_latrine = st.checkbox("Uses Latrine", value=True, key='imm_latrine')
        
        if st.button("Predict Immunization", key='imm_predict'):
            member_data = {
                'ageYears': age_years,
                'ageMonths': age_months,
                'ageDays': age_days,
                'sex': sex
            }
            
            household_data = {
                'county': county,
                'hasAccessToSafeWater': has_safe_water,
                'usesFunctionalLatrine': uses_latrine
            }
            
            prediction, probability = predict_immunization(member_data, household_data, model, feature_cols)
            
            if prediction is not None:
                result = "Likely Fully Immunized" if prediction == 1 else "Unlikely Fully Immunized"
                st.success(f"**Prediction: {result}**")
                st.metric("Full Immunization Probability", f"{probability:.2%}")
    else:
        st.warning("⚠️ Model not available. Please train the model first.")

# Other Models
with model_tab4:
    st.subheader("Time Series Forecasting")
    
    malnutrition_forecasts, risk_forecasts = load_forecasts()
    
    if malnutrition_forecasts is not None:
        st.success("✅ Malnutrition forecasts available")
        st.json(list(malnutrition_forecasts.keys()))
    else:
        st.info("No forecasts available. Generate forecasts first.")
    
    st.subheader("Clustering Analysis")
    
    clusters = load_clusters()
    if clusters is not None:
        st.success("✅ Clustering results available")
        if 'household_clusters' in clusters:
            st.dataframe(clusters['household_clusters'].head(10))
    else:
        st.info("No clustering results available. Generate clusters first.")
    
    st.subheader("Anomaly Detection")
    
    anomalies = load_anomalies()
    if anomalies is not None:
        st.success("✅ Anomaly detection results available")
        if 'anomalies' in anomalies:
            st.dataframe(anomalies['anomalies'].head(10))
    else:
        st.info("No anomaly detection results available. Run anomaly detection first.")
    
    st.subheader("Data Quality Issues")
    
    if st.button("Check Data Quality"):
        issues = detect_data_quality_issues(households, members, assessments)
        if len(issues) > 0:
            st.dataframe(issues)
        else:
            st.success("No data quality issues detected!")

# Model Comparison
st.header("Model Comparison")

model_comparison = []

# Risk model
risk_model, _, _ = load_risk_model()
if risk_model is not None:
    model_comparison.append({
        'Model': 'Risk Prediction',
        'Status': 'Available',
        'Type': 'Classification (3 classes)'
    })

# Malnutrition model
mal_model, _, _ = load_malnutrition_model()
if mal_model is not None:
    metrics = get_malnutrition_metrics()
    model_comparison.append({
        'Model': 'Malnutrition Prediction',
        'Status': 'Available',
        'Type': 'Binary Classification',
        'Accuracy': f"{metrics['accuracy']:.4f}" if metrics else 'N/A',
        'ROC AUC': f"{metrics['roc_auc']:.4f}" if metrics else 'N/A'
    })

# Immunization model
imm_model, _, _ = load_immunization_model()
if imm_model is not None:
    model_comparison.append({
        'Model': 'Immunization Prediction',
        'Status': 'Available',
        'Type': 'Binary Classification'
    })

if model_comparison:
    comparison_df = pd.DataFrame(model_comparison)
    st.dataframe(comparison_df, use_container_width=True)
else:
    st.info("No models available for comparison")

