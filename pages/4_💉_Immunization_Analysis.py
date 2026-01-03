"""
Immunization Analysis Page
"""
import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.database import load_all_data
from models.immunization import (
    load_immunization_model, cluster_immunization_patterns,
    identify_at_risk_areas
)
from utils.visualizations import plot_bar_chart, plot_pie_chart, plot_time_series
from utils.maps import create_immunization_coverage_map
from utils.helpers import add_age_groups, calculate_percentage

st.set_page_config(page_title="Immunization Analysis", page_icon="💉", layout="wide")

st.title("💉 Immunization Analysis")

# Load data
@st.cache_data
def load_data():
    from data.database import load_all_data
    return load_all_data()

households, members, assessments, deaths = load_data()

# Filter to immunizable children (6 weeks+)
members['age_in_days'] = members['ageYears'] * 365 + members['ageMonths'] * 30 + members['ageDays']
members_immunizable = members[members['age_in_days'] >= 42].copy()

# Coverage Overview
st.header("Immunization Coverage Overview")

if len(members_immunizable) > 0:
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        penta1_coverage = calculate_percentage(members_immunizable['penta1Given'].sum(), len(members_immunizable))
        st.metric("Penta1 Coverage", f"{penta1_coverage:.1f}%")
    
    with col2:
        penta3_coverage = calculate_percentage(members_immunizable['penta3Given'].sum(), len(members_immunizable))
        st.metric("Penta3 Coverage", f"{penta3_coverage:.1f}%")
    
    with col3:
        measles_coverage = calculate_percentage(members_immunizable['measlesGiven'].sum(), len(members_immunizable))
        st.metric("Measles Coverage", f"{measles_coverage:.1f}%")
    
    with col4:
        full_coverage = calculate_percentage(members_immunizable['fullyImmunized'].sum(), len(members_immunizable))
        st.metric("Full Immunization", f"{full_coverage:.1f}%")
    
    with col5:
        vit_a_coverage = members_vit_a = members_immunizable[
            (members_immunizable['age_in_days'] >= 180) & (members_immunizable['age_in_days'] <= 1800)
        ]
        if len(members_vit_a) > 0:
            vit_a_cov = calculate_percentage(members_vit_a['vitaminAGiven'].sum(), len(members_vit_a))
            st.metric("Vitamin A Coverage", f"{vit_a_cov:.1f}%")
        else:
            st.metric("Vitamin A Coverage", "N/A")
else:
    st.info("No immunizable children data available")

# Coverage by Vaccine Type
st.header("Coverage by Vaccine Type")

if len(members_immunizable) > 0:
    vaccine_coverage = pd.DataFrame({
        'Vaccine': ['Penta1', 'Penta3', 'Measles', 'Full Immunization'],
        'Coverage': [
            calculate_percentage(members_immunizable['penta1Given'].sum(), len(members_immunizable)),
            calculate_percentage(members_immunizable['penta3Given'].sum(), len(members_immunizable)),
            calculate_percentage(members_immunizable['measlesGiven'].sum(), len(members_immunizable)),
            calculate_percentage(members_immunizable['fullyImmunized'].sum(), len(members_immunizable))
        ]
    })
    
    fig = plot_bar_chart(vaccine_coverage, 'Vaccine', 'Coverage', 'Vaccine Coverage Rates')
    st.plotly_chart(fig, use_container_width=True)

# Coverage by Age Group
st.header("Coverage by Age Group")

if len(members_immunizable) > 0:
    members_immunizable = add_age_groups(members_immunizable)
    
    age_coverage = members_immunizable.groupby('ageGroup').agg({
        'penta1Given': lambda x: (x.sum() / len(x)) * 100,
        'penta3Given': lambda x: (x.sum() / len(x)) * 100,
        'measlesGiven': lambda x: (x.sum() / len(x)) * 100,
        'fullyImmunized': lambda x: (x.sum() / len(x)) * 100
    }).reset_index()
    age_coverage.columns = ['Age Group', 'Penta1', 'Penta3', 'Measles', 'Full']
    
    fig = plot_bar_chart(
        age_coverage,
        'Age Group',
        ['Penta1', 'Penta3', 'Measles', 'Full'],
        'Immunization Coverage by Age Group'
    )
    st.plotly_chart(fig, use_container_width=True)

# Coverage by Location
st.header("Coverage by Location")

if len(members_immunizable) > 0:
    members_with_hh = members_immunizable.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    
    location_coverage = members_with_hh.groupby('county').agg({
        'penta1Given': lambda x: (x.sum() / len(x)) * 100,
        'penta3Given': lambda x: (x.sum() / len(x)) * 100,
        'measlesGiven': lambda x: (x.sum() / len(x)) * 100,
        'fullyImmunized': lambda x: (x.sum() / len(x)) * 100
    }).reset_index()
    location_coverage.columns = ['County', 'Penta1', 'Penta3', 'Measles', 'Full']
    location_coverage = location_coverage.sort_values('Full', ascending=False)
    
    fig = plot_bar_chart(
        location_coverage,
        'County',
        ['Penta1', 'Penta3', 'Measles', 'Full'],
        'Immunization Coverage by County'
    )
    st.plotly_chart(fig, use_container_width=True)

# Coverage Map
st.header("Immunization Coverage Map")

try:
    immunization_map = create_immunization_coverage_map(households, members)
    st.plotly_chart(immunization_map, use_container_width=True)
except Exception as e:
    st.error(f"Error creating map: {e}")

# Coverage Trends Over Time
st.header("Coverage Trends Over Time")

if len(members_immunizable) > 0 and 'dateOfDataCollection' in members_immunizable.columns:
    members_immunizable['dateOfDataCollection'] = pd.to_datetime(members_immunizable['dateOfDataCollection'])
    members_immunizable['year_month'] = members_immunizable['dateOfDataCollection'].dt.to_period('M')
    
    trend_data = members_immunizable.groupby('year_month').agg({
        'penta1Given': lambda x: (x.sum() / len(x)) * 100,
        'penta3Given': lambda x: (x.sum() / len(x)) * 100,
        'measlesGiven': lambda x: (x.sum() / len(x)) * 100,
        'fullyImmunized': lambda x: (x.sum() / len(x)) * 100
    }).reset_index()
    trend_data['Period'] = trend_data['year_month'].astype(str)
    
    from utils.visualizations import plot_multi_line
    fig = plot_multi_line(
        trend_data,
        'Period',
        ['penta1Given', 'penta3Given', 'measlesGiven', 'fullyImmunized'],
        'Immunization Coverage Trends',
        labels=['Penta1', 'Penta3', 'Measles', 'Full']
    )
    st.plotly_chart(fig, use_container_width=True)

# At-Risk Areas
st.header("At-Risk Areas")

try:
    coverage_by_location, at_risk = identify_at_risk_areas(households, members)
    
    if len(at_risk) > 0:
        st.subheader("Areas with Low Immunization Coverage (<80%)")
        
        at_risk_display = at_risk[['county', 'subCounty', 'full_coverage', 'penta1_coverage', 'risk_level']].copy()
        at_risk_display.columns = ['County', 'Sub-County', 'Full Coverage %', 'Penta1 Coverage %', 'Risk Level']
        st.dataframe(at_risk_display, use_container_width=True)
        
        # Visualize at-risk areas
        fig = plot_bar_chart(
            at_risk.sort_values('full_coverage'),
            'subCounty',
            'full_coverage',
            'At-Risk Areas - Full Immunization Coverage',
            color='risk_level'
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No at-risk areas identified")
except Exception as e:
    st.error(f"Error identifying at-risk areas: {e}")

# Immunization Clustering
st.header("Immunization Pattern Clustering")

if st.button("Generate Clusters"):
    try:
        cluster_result, kmeans = cluster_immunization_patterns(households, members)
        
        st.subheader("Household Clusters by Immunization Patterns")
        
        cluster_summary = cluster_result.groupby('cluster_label').agg({
            'householdId': 'count'
        }).reset_index()
        cluster_summary.columns = ['Cluster', 'Household Count']
        
        fig = plot_pie_chart(cluster_summary, 'Cluster', 'Household Count', 'Immunization Pattern Clusters')
        st.plotly_chart(fig, use_container_width=True)
        
        # Show cluster details by location
        cluster_location = cluster_result.groupby(['county', 'cluster_label']).size().reset_index()
        cluster_location.columns = ['County', 'Cluster', 'Count']
        
        fig = plot_bar_chart(
            cluster_location,
            'County',
            'Count',
            'Clusters by County',
            color='Cluster'
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Error generating clusters: {e}")

