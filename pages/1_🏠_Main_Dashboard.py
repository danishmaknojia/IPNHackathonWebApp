"""
Main Dashboard Page
"""
import streamlit as st
import pandas as pd
from datetime import datetime
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.database import load_all_data
from utils.visualizations import plot_time_series, plot_bar_chart, plot_pie_chart, plot_multi_line
from utils.maps import (
    create_risk_distribution_map,
    create_malnutrition_hotspots_map,
    create_immunization_coverage_map
)
from utils.helpers import (
    add_age_groups, filter_by_date_range, filter_by_location,
    calculate_percentage, format_percentage
)

st.set_page_config(page_title="Main Dashboard", page_icon="🏠", layout="wide")

st.title("🏠 AKU Household Register - Main Dashboard")

# Load data with caching
@st.cache_data
def load_data():
    from data.database import load_all_data
    return load_all_data()

households, members, assessments, deaths = load_data()

# Sidebar filters
st.sidebar.header("Filters")

# Date range filter
date_col = 'dateOfDataCollection'
if date_col in members.columns:
    min_date = pd.to_datetime(members[date_col]).min()
    max_date = pd.to_datetime(members[date_col]).max()
    
    start_date = st.sidebar.date_input(
        "Start Date",
        value=min_date,
        min_value=min_date,
        max_value=max_date
    )
    
    end_date = st.sidebar.date_input(
        "End Date",
        value=max_date,
        min_value=min_date,
        max_value=max_date
    )
else:
    start_date = None
    end_date = None

# Location filter
counties = ['All'] + sorted(households['county'].unique().tolist())
selected_county = st.sidebar.selectbox("County", counties)

# Age group filter
age_groups = ['All', '0-5 months', '6 months - 5 years', '6-18 years', '19-59 years', '60+ years']
selected_age_groups = st.sidebar.multiselect("Age Groups", age_groups, default=['All'])

# Apply filters
members_filtered = members.copy()
if start_date and end_date:
    members_filtered = filter_by_date_range(members_filtered, date_col, start_date, end_date)

if selected_county != 'All':
    members_filtered = filter_by_location(members_filtered, county=selected_county)

members_filtered = add_age_groups(members_filtered)
if 'All' not in selected_age_groups:
    members_filtered = filter_by_location(members_filtered)  # This will be age group filter
    if selected_age_groups:
        members_filtered = members_filtered[members_filtered['ageGroup'].isin(selected_age_groups)]

# Key Metrics
st.header("Key Metrics")

col1, col2, col3, col4 = st.columns(4)

with col1:
    total_households = len(households)
    st.metric("Total Households", f"{total_households:,}")

with col2:
    total_members = len(members_filtered)
    st.metric("Total Members", f"{total_members:,}")

with col3:
    total_assessments = len(assessments)
    st.metric("Total Assessments", f"{total_assessments:,}")

with col4:
    total_deaths = len(deaths)
    st.metric("Total Deaths", f"{total_deaths:,}")

st.divider()

col1, col2, col3, col4 = st.columns(4)

# High-risk children
with col1:
    if len(assessments) > 0:
        high_risk = len(assessments[assessments['riskLevel'] == 3])
        high_risk_pct = calculate_percentage(high_risk, len(assessments))
        st.metric("High-Risk Children", f"{high_risk:,}", f"{high_risk_pct:.1f}%")
    else:
        st.metric("High-Risk Children", "0", "0%")

# Malnutrition rates
with col2:
    members_6_59_months = members_filtered[
        (members_filtered['ageYears'] * 365 + members_filtered['ageMonths'] * 30 + members_filtered['ageDays'] >= 180) &
        (members_filtered['ageYears'] * 365 + members_filtered['ageMonths'] * 30 + members_filtered['ageDays'] <= 1800)
    ]
    if len(members_6_59_months) > 0:
        severe_malnutrition = members_6_59_months['severelyMalnourishedMUACRed'].sum()
        severe_pct = calculate_percentage(severe_malnutrition, len(members_6_59_months))
        st.metric("Severe Malnutrition", f"{severe_malnutrition:,}", f"{severe_pct:.1f}%")
    else:
        st.metric("Severe Malnutrition", "0", "0%")

with col3:
    if len(members_6_59_months) > 0:
        moderate_malnutrition = members_6_59_months['moderatelyMalnourishedMUACYellow'].sum()
        moderate_pct = calculate_percentage(moderate_malnutrition, len(members_6_59_months))
        st.metric("Moderate Malnutrition", f"{moderate_malnutrition:,}", f"{moderate_pct:.1f}%")
    else:
        st.metric("Moderate Malnutrition", "0", "0%")

# Immunization coverage
with col4:
    members_immunizable = members_filtered[
        (members_filtered['ageYears'] * 365 + members_filtered['ageMonths'] * 30 + members_filtered['ageDays'] >= 42)
    ]
    if len(members_immunizable) > 0:
        fully_immunized = members_immunizable['fullyImmunized'].sum()
        immunization_pct = calculate_percentage(fully_immunized, len(members_immunizable))
        st.metric("Fully Immunized", f"{fully_immunized:,}", f"{immunization_pct:.1f}%")
    else:
        st.metric("Fully Immunized", "0", "0%")

st.divider()

col1, col2 = st.columns(2)

# Death rate
with col1:
    if len(members_filtered) > 0:
        death_rate = calculate_percentage(len(deaths), len(members_filtered))
        st.metric("Death Rate", f"{death_rate:.2f}%")

# Household compliance
with col2:
    if len(households) > 0:
        compliance = (
            households['hasAccessToSafeWater'].sum() +
            households['usesTreatedWater'].sum() +
            households['hasHandWashingFacilities'].sum() +
            households['usesFunctionalLatrine'].sum() +
            households['hasRefuseDisposalFacility'].sum()
        ) / (len(households) * 5) * 100
        st.metric("Household Indicator Compliance", f"{compliance:.1f}%")

# Maps Section
st.header("Geographic Distribution")

map_tab1, map_tab2, map_tab3 = st.tabs(["Risk Distribution", "Malnutrition Hotspots", "Immunization Coverage"])

with map_tab1:
    try:
        risk_map = create_risk_distribution_map(households, members, assessments)
        st.plotly_chart(risk_map, use_container_width=True)
    except Exception as e:
        st.error(f"Error creating risk distribution map: {e}")

with map_tab2:
    try:
        malnutrition_map = create_malnutrition_hotspots_map(households, members)
        st.plotly_chart(malnutrition_map, use_container_width=True)
    except Exception as e:
        st.error(f"Error creating malnutrition hotspots map: {e}")

with map_tab3:
    try:
        immunization_map = create_immunization_coverage_map(households, members)
        st.plotly_chart(immunization_map, use_container_width=True)
    except Exception as e:
        st.error(f"Error creating immunization coverage map: {e}")

# Time Series Section
st.header("Trends Over Time")

# Assessment trends
if len(assessments) > 0 and 'entryDateTime' in assessments.columns:
    assessments['entryDateTime'] = pd.to_datetime(assessments['entryDateTime'])
    assessments['year_month'] = assessments['entryDateTime'].dt.to_period('M')
    
    assessment_trends = assessments.groupby('year_month').size().reset_index()
    assessment_trends.columns = ['Period', 'Count']
    assessment_trends['Period'] = assessment_trends['Period'].astype(str)
    
    fig = plot_time_series(assessment_trends, 'Period', 'Count', 'Assessment Trends Over Time')
    st.plotly_chart(fig, use_container_width=True)

# Risk level changes
if len(assessments) > 0 and 'entryDateTime' in assessments.columns:
    risk_trends = assessments.groupby(['year_month', 'riskLevel']).size().reset_index()
    risk_trends.columns = ['Period', 'Risk Level', 'Count']
    risk_trends['Period'] = risk_trends['Period'].astype(str)
    risk_trends['Risk Level'] = risk_trends['Risk Level'].map({1: 'Low', 2: 'Medium', 3: 'High'})
    
    fig = plot_time_series(risk_trends, 'Period', 'Count', 'Risk Level Trends', group_by='Risk Level')
    st.plotly_chart(fig, use_container_width=True)

# Malnutrition trends
members_with_dates = members_filtered.copy()
if 'dateOfDataCollection' in members_with_dates.columns:
    members_with_dates['dateOfDataCollection'] = pd.to_datetime(members_with_dates['dateOfDataCollection'])
    members_with_dates['year_month'] = members_with_dates['dateOfDataCollection'].dt.to_period('M')
    
    members_6_59 = members_with_dates[
        (members_with_dates['ageYears'] * 365 + members_with_dates['ageMonths'] * 30 + members_with_dates['ageDays'] >= 180) &
        (members_with_dates['ageYears'] * 365 + members_with_dates['ageMonths'] * 30 + members_with_dates['ageDays'] <= 1800)
    ]
    
    if len(members_6_59) > 0:
        malnutrition_trends = members_6_59.groupby('year_month').agg({
            'severelyMalnourishedMUACRed': 'sum',
            'moderatelyMalnourishedMUACYellow': 'sum'
        }).reset_index()
        malnutrition_trends['Period'] = malnutrition_trends['year_month'].astype(str)
        
        fig = plot_multi_line(
            malnutrition_trends,
            'Period',
            ['severelyMalnourishedMUACRed', 'moderatelyMalnourishedMUACYellow'],
            'Malnutrition Trends Over Time',
            labels=['Severe', 'Moderate']
        )
        st.plotly_chart(fig, use_container_width=True)

