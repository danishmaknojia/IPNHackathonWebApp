"""
Health Assessment Analysis Page
"""
import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.database import load_all_data
from models.risk_prediction import load_risk_model, get_feature_importance, predict_risk
from utils.visualizations import (
    plot_pie_chart, plot_bar_chart, plot_time_series,
    plot_feature_importance, plot_correlation_heatmap
)
from utils.helpers import add_age_groups, filter_by_date_range, filter_by_location

st.set_page_config(page_title="Health Assessments", page_icon="📊", layout="wide")

st.title("📊 Health Assessment Analysis")

# Load data
@st.cache_data
def load_data():
    from data.database import load_all_data
    return load_all_data()

households, members, assessments, deaths = load_data()

# Risk Level Distribution
st.header("Risk Level Distribution")

if len(assessments) > 0:
    risk_distribution = assessments['riskLevel'].value_counts().reset_index()
    risk_distribution.columns = ['Risk Level', 'Count']
    risk_distribution['Risk Level'] = risk_distribution['Risk Level'].map({1: 'Low', 2: 'Medium', 3: 'High'})
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = plot_pie_chart(risk_distribution, 'Risk Level', 'Count', 'Risk Level Distribution')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = plot_bar_chart(risk_distribution, 'Risk Level', 'Count', 'Risk Level Count')
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No assessment data available")

# Risk Level Trends
st.header("Risk Level Trends Over Time")

if len(assessments) > 0 and 'entryDateTime' in assessments.columns:
    assessments['entryDateTime'] = pd.to_datetime(assessments['entryDateTime'])
    assessments['year_month'] = assessments['entryDateTime'].dt.to_period('M')
    
    risk_trends = assessments.groupby(['year_month', 'riskLevel']).size().reset_index()
    risk_trends.columns = ['Period', 'Risk Level', 'Count']
    risk_trends['Period'] = risk_trends['Period'].astype(str)
    risk_trends['Risk Level'] = risk_trends['Risk Level'].map({1: 'Low', 2: 'Medium', 3: 'High'})
    
    fig = plot_time_series(risk_trends, 'Period', 'Count', 'Risk Level Trends', group_by='Risk Level')
    st.plotly_chart(fig, use_container_width=True)

# Interactive Risk Prediction
st.header("Interactive Risk Prediction")

st.subheader("Input Member Information")

col1, col2, col3 = st.columns(3)

with col1:
    age_years = st.number_input("Age (Years)", min_value=0, max_value=100, value=2)
    age_months = st.number_input("Age (Months)", min_value=0, max_value=11, value=0)
    age_days = st.number_input("Age (Days)", min_value=0, max_value=30, value=0)
    sex = st.selectbox("Sex", ['M', 'F'])

with col2:
    has_safe_water = st.checkbox("Has Access to Safe Water", value=True)
    uses_latrine = st.checkbox("Uses Functional Latrine", value=True)
    has_hand_washing = st.checkbox("Has Hand Washing Facilities", value=True)
    uses_treated_water = st.checkbox("Uses Treated Water", value=True)
    has_refuse_disposal = st.checkbox("Has Refuse Disposal Facility", value=True)

with col3:
    penta1_given = st.checkbox("Penta1 Given", value=True)
    penta3_given = st.checkbox("Penta3 Given", value=True)
    measles_given = st.checkbox("Measles Given", value=True)
    fully_immunized = st.checkbox("Fully Immunized", value=True)
    vitamin_a_given = st.checkbox("Vitamin A Given", value=False)

col1, col2 = st.columns(2)

with col1:
    exclusively_breastfeeding = st.checkbox("Exclusively Breastfeeding", value=False)
    children_6to23_months_3plus_food = st.checkbox("Children 6-23 Months: 3+ Food Groups", value=False)
    severely_malnourished = st.checkbox("Severely Malnourished (MUAC Red)", value=False)
    moderately_malnourished = st.checkbox("Moderately Malnourished (MUAC Yellow)", value=False)

with col2:
    chronic_illness_count = st.number_input("Chronic Illness Count", min_value=0, max_value=5, value=0)
    disability_count = st.number_input("Disability Count", min_value=0, max_value=6, value=0)
    cough_2_weeks_plus = st.checkbox("Cough 2+ Weeks", value=False)
    knows_hiv_status = st.checkbox("Knows HIV Status", value=False)

if st.button("Predict Risk Level"):
    model, feature_cols, _ = load_risk_model()
    
    if model is None:
        st.error("Risk prediction model not available. Please train the model first.")
    else:
        # Prepare member data
        member_data = {
            'ageYears': age_years,
            'ageMonths': age_months,
            'ageDays': age_days,
            'sex': sex,
            'penta1Given': penta1_given,
            'penta3Given': penta3_given,
            'measlesGiven': measles_given,
            'fullyImmunized': fully_immunized,
            'vitaminAGiven': vitamin_a_given,
            'exclusivelyBreastfeeding': exclusively_breastfeeding,
            'children6to23Months3PlusFoodGroups': children_6to23_months_3plus_food,
            'severelyMalnourishedMUACRed': severely_malnourished,
            'moderatelyMalnourishedMUACYellow': moderately_malnourished,
            'cough2WeeksPlus': cough_2_weeks_plus,
            'knowsHIVStatus': knows_hiv_status,
            'knownChronicIllness': ','.join(['1'] * chronic_illness_count) if chronic_illness_count > 0 else None,
            'disability': ','.join(['1'] * disability_count) if disability_count > 0 else None
        }
        
        # Prepare household data
        household_data = {
            'hasAccessToSafeWater': has_safe_water,
            'usesTreatedWater': uses_treated_water,
            'hasHandWashingFacilities': has_hand_washing,
            'usesFunctionalLatrine': uses_latrine,
            'hasRefuseDisposalFacility': has_refuse_disposal
        }
        
        # Predict
        risk_level, risk_proba = predict_risk(member_data, household_data, model, feature_cols)
        
        if risk_level is not None:
            risk_labels = {1: 'Low', 2: 'Medium', 3: 'High'}
            st.success(f"**Predicted Risk Level: {risk_labels[risk_level]}**")
            
            # Show probabilities
            st.subheader("Risk Probabilities")
            prob_df = pd.DataFrame({
                'Risk Level': ['Low', 'Medium', 'High'],
                'Probability': risk_proba
            })
            fig = plot_bar_chart(prob_df, 'Risk Level', 'Probability', 'Risk Level Probabilities')
            st.plotly_chart(fig, use_container_width=True)

# Feature Importance
st.header("Feature Importance")

model, feature_cols, _ = load_risk_model()
if model is not None:
    importance_df = get_feature_importance()
    if importance_df is not None:
        fig = plot_feature_importance(importance_df, 'Risk Prediction Feature Importance', top_n=15)
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Model not available. Please train the model first.")

# Risk Factor Correlations
st.header("Risk Factor Correlations")

if len(assessments) > 0:
    # Merge with members and households
    df = members.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    df = df.merge(assessments[['memberId', 'riskLevel']], left_on='id', right_on='memberId', how='inner')
    
    # Select correlation features
    corr_features = [
        'hasAccessToSafeWater', 'usesFunctionalLatrine', 'hasHandWashingFacilities',
        'penta1Given', 'penta3Given', 'measlesGiven', 'fullyImmunized',
        'severelyMalnourishedMUACRed', 'moderatelyMalnourishedMUACYellow',
        'riskLevel'
    ]
    
    corr_df = df[corr_features].astype(float)
    fig = plot_correlation_heatmap(corr_df, 'Risk Factor Correlations')
    st.plotly_chart(fig, use_container_width=True)

