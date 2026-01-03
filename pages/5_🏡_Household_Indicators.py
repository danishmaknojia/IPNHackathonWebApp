"""
Household Indicators Page
"""
import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.database import load_all_data
from utils.visualizations import plot_bar_chart, plot_correlation_heatmap
from utils.maps import create_household_indicators_map
from utils.helpers import calculate_percentage

st.set_page_config(page_title="Household Indicators", page_icon="🏡", layout="wide")

st.title("🏡 Household Indicators Analysis")

# Load data
@st.cache_data
def load_data():
    from data.database import load_all_data
    return load_all_data()

households, members, assessments, deaths = load_data()

# Compliance Rates
st.header("Household Indicator Compliance Rates")

indicators = {
    'hasAccessToSafeWater': 'Access to Safe Water',
    'usesTreatedWater': 'Uses Treated Water',
    'hasHandWashingFacilities': 'Hand Washing Facilities',
    'usesFunctionalLatrine': 'Functional Latrine',
    'hasRefuseDisposalFacility': 'Refuse Disposal Facility'
}

compliance_data = []
for col, label in indicators.items():
    if col in households.columns:
        compliance_rate = calculate_percentage(households[col].sum(), len(households))
        compliance_data.append({
            'Indicator': label,
            'Compliance Rate': compliance_rate,
            'Compliant': households[col].sum(),
            'Total': len(households)
        })

if compliance_data:
    compliance_df = pd.DataFrame(compliance_data)
    compliance_df = compliance_df.sort_values('Compliance Rate', ascending=False)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = plot_bar_chart(
            compliance_df,
            'Indicator',
            'Compliance Rate',
            'Household Indicator Compliance Rates',
            orientation='h'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.dataframe(compliance_df, use_container_width=True)

# Compliance by Location
st.header("Compliance by Location")

selected_indicator = st.selectbox(
    "Select Indicator",
    list(indicators.keys()),
    format_func=lambda x: indicators[x]
)

if selected_indicator in households.columns:
    location_compliance = households.groupby('county').agg({
        selected_indicator: lambda x: (x.sum() / len(x)) * 100
    }).reset_index()
    location_compliance.columns = ['County', 'Compliance Rate']
    location_compliance = location_compliance.sort_values('Compliance Rate', ascending=False)
    
    fig = plot_bar_chart(
        location_compliance,
        'County',
        'Compliance Rate',
        f'{indicators[selected_indicator]} Compliance by County'
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Map
    try:
        indicator_map = create_household_indicators_map(
            households,
            selected_indicator,
            f'{indicators[selected_indicator]} Compliance Map'
        )
        st.plotly_chart(indicator_map, use_container_width=True)
    except Exception as e:
        st.error(f"Error creating map: {e}")

# Correlation with Health Outcomes
st.header("Correlation with Health Outcomes")

# Merge with members to analyze health outcomes
df = members.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))

# Filter to children under 5
df['age_in_days'] = df['ageYears'] * 365 + df['ageMonths'] * 30 + df['ageDays']
df_children = df[df['age_in_days'] < 1825].copy()

if len(df_children) > 0:
    # Calculate health outcome rates by household indicators
    correlation_features = list(indicators.keys()) + [
        'severelyMalnourishedMUACRed',
        'moderatelyMalnourishedMUACYellow',
        'fullyImmunized',
        'penta1Given',
        'penta3Given',
        'measlesGiven'
    ]
    
    # Filter to available columns
    correlation_features = [col for col in correlation_features if col in df_children.columns]
    
    corr_df = df_children[correlation_features].astype(float)
    
    fig = plot_correlation_heatmap(corr_df, 'Household Indicators vs Health Outcomes Correlation')
    st.plotly_chart(fig, use_container_width=True)

# Impact on Child Health
st.header("Impact on Child Health")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Malnutrition by Water Access")
    if len(df_children) > 0:
        water_malnutrition = df_children.groupby('hasAccessToSafeWater').agg({
            'severelyMalnourishedMUACRed': lambda x: (x.sum() / len(x)) * 100,
            'moderatelyMalnourishedMUACYellow': lambda x: (x.sum() / len(x)) * 100
        }).reset_index()
        water_malnutrition.columns = ['Has Safe Water', 'Severe Rate', 'Moderate Rate']
        water_malnutrition['Has Safe Water'] = water_malnutrition['Has Safe Water'].map({True: 'Yes', False: 'No'})
        
        fig = plot_bar_chart(
            water_malnutrition,
            'Has Safe Water',
            ['Severe Rate', 'Moderate Rate'],
            'Malnutrition Rates by Water Access'
        )
        st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Immunization by Latrine Use")
    if len(df_children) > 0:
        latrine_immunization = df_children.groupby('usesFunctionalLatrine').agg({
            'fullyImmunized': lambda x: (x.sum() / len(x)) * 100,
            'penta1Given': lambda x: (x.sum() / len(x)) * 100
        }).reset_index()
        latrine_immunization.columns = ['Uses Latrine', 'Full Immunization', 'Penta1']
        latrine_immunization['Uses Latrine'] = latrine_immunization['Uses Latrine'].map({True: 'Yes', False: 'No'})
        
        fig = plot_bar_chart(
            latrine_immunization,
            'Uses Latrine',
            ['Full Immunization', 'Penta1'],
            'Immunization Rates by Latrine Use'
        )
        st.plotly_chart(fig, use_container_width=True)

# Combined Indicator Analysis
st.header("Combined Indicator Analysis")

# Calculate combined compliance score
households['compliance_score'] = (
    households['hasAccessToSafeWater'].astype(int) +
    households['usesTreatedWater'].astype(int) +
    households['hasHandWashingFacilities'].astype(int) +
    households['usesFunctionalLatrine'].astype(int) +
    households['hasRefuseDisposalFacility'].astype(int)
) / 5 * 100

# Analyze health outcomes by compliance score
df_with_score = df_children.merge(
    households[['id', 'compliance_score']],
    left_on='householdId',
    right_on='id',
    suffixes=('', '_hh')
)

if len(df_with_score) > 0:
    # Categorize compliance
    df_with_score['compliance_category'] = pd.cut(
        df_with_score['compliance_score'],
        bins=[0, 40, 80, 100],
        labels=['Low (0-40%)', 'Medium (40-80%)', 'High (80-100%)']
    )
    
    compliance_health = df_with_score.groupby('compliance_category').agg({
        'severelyMalnourishedMUACRed': lambda x: (x.sum() / len(x)) * 100,
        'fullyImmunized': lambda x: (x.sum() / len(x)) * 100
    }).reset_index()
    compliance_health.columns = ['Compliance Category', 'Severe Malnutrition Rate', 'Full Immunization Rate']
    
    fig = plot_bar_chart(
        compliance_health,
        'Compliance Category',
        ['Severe Malnutrition Rate', 'Full Immunization Rate'],
        'Health Outcomes by Household Compliance Level'
    )
    st.plotly_chart(fig, use_container_width=True)

