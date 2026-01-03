"""
Nutrition Analysis Page
"""
import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.database import load_all_data
from models.malnutrition import load_malnutrition_model, get_malnutrition_metrics
from utils.visualizations import (
    plot_bar_chart, plot_pie_chart, plot_box_plot,
    plot_roc_curve, plot_precision_recall_curve, plot_confusion_matrix
)
from utils.helpers import add_age_groups, filter_by_location, calculate_percentage

st.set_page_config(page_title="Nutrition Analysis", page_icon="🍎", layout="wide")

st.title("🍎 Nutrition Analysis")

# Load data
@st.cache_data
def load_data():
    from data.database import load_all_data
    return load_all_data()

households, members, assessments, deaths = load_data()

# Filter to children 6-59 months
members['age_in_days'] = members['ageYears'] * 365 + members['ageMonths'] * 30 + members['ageDays']
members_6_59 = members[(members['age_in_days'] >= 180) & (members['age_in_days'] <= 1800)].copy()

# Malnutrition Rates Overview
st.header("Malnutrition Rates Overview")

if len(members_6_59) > 0:
    severe_count = members_6_59['severelyMalnourishedMUACRed'].sum()
    moderate_count = members_6_59['moderatelyMalnourishedMUACYellow'].sum()
    normal_count = len(members_6_59) - severe_count - moderate_count
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        severe_pct = calculate_percentage(severe_count, len(members_6_59))
        st.metric("Severe Malnutrition", f"{severe_count:,}", f"{severe_pct:.1f}%")
    
    with col2:
        moderate_pct = calculate_percentage(moderate_count, len(members_6_59))
        st.metric("Moderate Malnutrition", f"{moderate_count:,}", f"{moderate_pct:.1f}%")
    
    with col3:
        normal_pct = calculate_percentage(normal_count, len(members_6_59))
        st.metric("Normal Nutrition", f"{normal_count:,}", f"{normal_pct:.1f}%")
    
    # Distribution chart
    malnutrition_dist = pd.DataFrame({
        'Status': ['Severe', 'Moderate', 'Normal'],
        'Count': [severe_count, moderate_count, normal_count]
    })
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = plot_pie_chart(malnutrition_dist, 'Status', 'Count', 'Malnutrition Distribution')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = plot_bar_chart(malnutrition_dist, 'Status', 'Count', 'Malnutrition Count by Status')
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No data available for children 6-59 months")

# Malnutrition by Age Group
st.header("Malnutrition by Age Group")

if len(members_6_59) > 0:
    members_6_59 = add_age_groups(members_6_59)
    
    age_malnutrition = members_6_59.groupby('ageGroup').agg({
        'severelyMalnourishedMUACRed': lambda x: (x.sum() / len(x)) * 100,
        'moderatelyMalnourishedMUACYellow': lambda x: (x.sum() / len(x)) * 100
    }).reset_index()
    age_malnutrition.columns = ['Age Group', 'Severe Rate', 'Moderate Rate']
    
    fig = plot_bar_chart(
        age_malnutrition,
        'Age Group',
        ['Severe Rate', 'Moderate Rate'],
        'Malnutrition Rates by Age Group'
    )
    st.plotly_chart(fig, use_container_width=True)

# Malnutrition by Location
st.header("Malnutrition by Location")

col1, col2 = st.columns(2)

with col1:
    county_malnutrition = members_6_59.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    county_malnutrition = county_malnutrition.groupby('county').agg({
        'severelyMalnourishedMUACRed': lambda x: (x.sum() / len(x)) * 100,
        'moderatelyMalnourishedMUACYellow': lambda x: (x.sum() / len(x)) * 100
    }).reset_index()
    county_malnutrition.columns = ['County', 'Severe Rate', 'Moderate Rate']
    county_malnutrition = county_malnutrition.sort_values('Severe Rate', ascending=False)
    
    fig = plot_bar_chart(
        county_malnutrition,
        'County',
        ['Severe Rate', 'Moderate Rate'],
        'Malnutrition Rates by County'
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    county_malnutrition_gender = members_6_59.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    county_malnutrition_gender = county_malnutrition_gender.groupby(['county', 'sex']).agg({
        'severelyMalnourishedMUACRed': lambda x: (x.sum() / len(x)) * 100
    }).reset_index()
    county_malnutrition_gender.columns = ['County', 'Sex', 'Severe Rate']
    
    fig = plot_bar_chart(
        county_malnutrition_gender,
        'County',
        'Severe Rate',
        'Severe Malnutrition by County and Gender',
        color='Sex'
    )
    st.plotly_chart(fig, use_container_width=True)

# Malnutrition Prediction Model Performance
st.header("Malnutrition Prediction Model Performance")

model, feature_cols, metrics = load_malnutrition_model()

if metrics is not None:
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
        st.metric("ROC AUC", f"{metrics['roc_auc']:.4f}")
    
    with col2:
        if 'classification_report' in metrics:
            report = metrics['classification_report']
            if '1' in report:
                st.metric("Precision", f"{report['1']['precision']:.4f}")
                st.metric("Recall", f"{report['1']['recall']:.4f}")
    
    # Confusion Matrix
    if 'confusion_matrix' in metrics:
        cm = metrics['confusion_matrix']
        # Note: We need actual predictions for proper confusion matrix visualization
        st.subheader("Model Metrics")
        st.json(metrics['classification_report'])
else:
    st.info("Malnutrition prediction model not available. Please train the model first.")

# Nutrition Indicator Correlations
st.header("Nutrition Indicator Correlations")

if len(members_6_59) > 0:
    members_with_hh = members_6_59.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    
    corr_features = [
        'hasAccessToSafeWater', 'usesTreatedWater', 'usesFunctionalLatrine',
        'exclusivelyBreastfeeding', 'children6to23Months3PlusFoodGroups',
        'penta1Given', 'penta3Given', 'measlesGiven',
        'severelyMalnourishedMUACRed', 'moderatelyMalnourishedMUACYellow'
    ]
    
    corr_df = members_with_hh[corr_features].astype(float)
    
    from utils.visualizations import plot_correlation_heatmap
    fig = plot_correlation_heatmap(corr_df, 'Nutrition Indicator Correlations')
    st.plotly_chart(fig, use_container_width=True)

# Food Diversity Analysis
st.header("Food Diversity Analysis (Children 6-23 Months)")

members_6_23 = members_6_59[(members_6_59['age_in_days'] >= 180) & (members_6_59['age_in_days'] <= 690)].copy()

if len(members_6_23) > 0:
    # Merge with households to get county information
    members_6_23_with_hh = members_6_23.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    
    food_diversity = members_6_23_with_hh.groupby('county').agg({
        'children6to23Months3PlusFoodGroups': lambda x: (x.sum() / len(x)) * 100
    }).reset_index()
    food_diversity.columns = ['County', 'Food Diversity Rate']
    food_diversity = food_diversity.sort_values('Food Diversity Rate', ascending=False)
    
    fig = plot_bar_chart(food_diversity, 'County', 'Food Diversity Rate', 'Food Diversity by County')
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No data available for children 6-23 months")

