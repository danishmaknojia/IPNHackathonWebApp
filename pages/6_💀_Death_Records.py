"""
Death Records Analysis Page
"""
import streamlit as st
import pandas as pd
import sys
import os
from wordcloud import WordCloud
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.database import load_all_data
from utils.visualizations import plot_time_series, plot_distribution, plot_bar_chart
from utils.maps import create_death_records_map
from utils.helpers import add_age_groups, calculate_percentage

st.set_page_config(page_title="Death Records", page_icon="💀", layout="wide")

st.title("💀 Death Records Analysis")

# Load data
@st.cache_data
def load_data():
    from data.database import load_all_data
    return load_all_data()

households, members, assessments, deaths = load_data()

# Death Rate Overview
st.header("Death Rate Overview")

if len(deaths) > 0:
    total_members = len(members)
    death_rate = calculate_percentage(len(deaths), total_members)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Deaths", f"{len(deaths):,}")
    
    with col2:
        st.metric("Death Rate", f"{death_rate:.2f}%")
    
    with col3:
        # Calculate average age at death
        deaths['age_in_days'] = deaths['ageYears'] * 365 + deaths['ageMonths'] * 30 + deaths['ageDays']
        avg_age_days = deaths['age_in_days'].mean()
        avg_age_years = avg_age_days / 365
        st.metric("Average Age at Death", f"{avg_age_years:.1f} years")
else:
    st.info("No death records available")

# Death Rate Trends
st.header("Death Rate Trends Over Time")

if len(deaths) > 0 and 'dateOfDeath' in deaths.columns:
    deaths['dateOfDeath'] = pd.to_datetime(deaths['dateOfDeath'])
    deaths['year_month'] = deaths['dateOfDeath'].dt.to_period('M')
    
    death_trends = deaths.groupby('year_month').size().reset_index()
    death_trends.columns = ['Period', 'Death Count']
    death_trends['Period'] = death_trends['Period'].astype(str)
    
    fig = plot_time_series(death_trends, 'Period', 'Death Count', 'Death Trends Over Time')
    st.plotly_chart(fig, use_container_width=True)
    
    # Monthly death rate
    members['dateOfDataCollection'] = pd.to_datetime(members['dateOfDataCollection'])
    members['year_month'] = members['dateOfDataCollection'].dt.to_period('M')
    
    monthly_members = members.groupby('year_month').size().reset_index()
    monthly_members.columns = ['Period', 'Member Count']
    monthly_members['Period'] = monthly_members['Period'].astype(str)
    
    death_rate_trends = death_trends.merge(monthly_members, on='Period', how='left')
    death_rate_trends['Death Rate'] = (death_rate_trends['Death Count'] / death_rate_trends['Member Count']) * 100
    death_rate_trends = death_rate_trends.fillna(0)
    
    fig = plot_time_series(death_rate_trends, 'Period', 'Death Rate', 'Monthly Death Rate Trends')
    st.plotly_chart(fig, use_container_width=True)

# Age Distribution of Deaths
st.header("Age Distribution of Deaths")

if len(deaths) > 0:
    deaths['age_in_days'] = deaths['ageYears'] * 365 + deaths['ageMonths'] * 30 + deaths['ageDays']
    deaths = add_age_groups(deaths)
    
    age_distribution = deaths['ageGroup'].value_counts().reset_index()
    age_distribution.columns = ['Age Group', 'Count']
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = plot_bar_chart(age_distribution, 'Age Group', 'Count', 'Deaths by Age Group')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Age distribution histogram
        fig = plot_distribution(deaths, 'age_in_days', 'Age Distribution of Deaths (Days)')
        st.plotly_chart(fig, use_container_width=True)
    
    # Age distribution by sex
    age_sex_dist = deaths.groupby(['ageGroup', 'sex']).size().reset_index()
    age_sex_dist.columns = ['Age Group', 'Sex', 'Count']
    
    fig = plot_bar_chart(
        age_sex_dist,
        'Age Group',
        'Count',
        'Deaths by Age Group and Sex',
        color='Sex'
    )
    st.plotly_chart(fig, use_container_width=True)

# Causes Analysis
st.header("Death Causes Analysis")

if len(deaths) > 0 and 'comments' in deaths.columns:
    # Filter out null comments
    deaths_with_comments = deaths[deaths['comments'].notna()].copy()
    
    if len(deaths_with_comments) > 0:
        # Count causes
        cause_counts = deaths_with_comments['comments'].value_counts().reset_index()
        cause_counts.columns = ['Cause', 'Count']
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = plot_bar_chart(cause_counts, 'Cause', 'Count', 'Death Causes', orientation='h')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Word cloud
            if len(deaths_with_comments) > 0:
                text = ' '.join(deaths_with_comments['comments'].astype(str))
                wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
                
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(wordcloud, interpolation='bilinear')
                ax.axis('off')
                st.pyplot(fig)
        
        # Show detailed causes table
        st.subheader("Death Causes Details")
        st.dataframe(cause_counts, use_container_width=True)
    else:
        st.info("No cause information available in death records")

# Geographic Patterns
st.header("Geographic Patterns")

if len(deaths) > 0:
    # Merge with households
    deaths_with_location = deaths.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    
    # Deaths by county
    county_deaths = deaths_with_location.groupby('county').agg({
        'id': 'count',
        'ageYears': 'mean'
    }).reset_index()
    county_deaths.columns = ['County', 'Death Count', 'Average Age']
    county_deaths = county_deaths.sort_values('Death Count', ascending=False)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = plot_bar_chart(county_deaths, 'County', 'Death Count', 'Deaths by County')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Death rate by county
        county_members = members.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
        county_member_count = county_members.groupby('county').size().reset_index()
        county_member_count.columns = ['County', 'Member Count']
        
        county_death_rate = county_deaths.merge(county_member_count, on='County')
        county_death_rate['Death Rate'] = (county_death_rate['Death Count'] / county_death_rate['Member Count']) * 100
        county_death_rate = county_death_rate.sort_values('Death Rate', ascending=False)
        
        fig = plot_bar_chart(county_death_rate, 'County', 'Death Rate', 'Death Rate by County')
        st.plotly_chart(fig, use_container_width=True)
    
    # Map
    try:
        death_map = create_death_records_map(households, deaths)
        st.plotly_chart(death_map, use_container_width=True)
    except Exception as e:
        st.error(f"Error creating map: {e}")

# Stillbirths and Neonatal Deaths
st.header("Stillbirths and Neonatal Deaths")

if len(deaths) > 0:
    # Identify stillbirths and neonates
    deaths['age_in_days'] = deaths['ageYears'] * 365 + deaths['ageMonths'] * 30 + deaths['ageDays']
    
    stillbirths = deaths[deaths['age_in_days'] == 0]
    neonates = deaths[(deaths['age_in_days'] > 0) & (deaths['age_in_days'] <= 28)]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Stillbirths", len(stillbirths))
        if len(stillbirths) > 0:
            st.dataframe(stillbirths[['firstName', 'lastName', 'sex', 'dateOfDeath', 'comments']].head(10))
    
    with col2:
        st.metric("Neonatal Deaths (0-28 days)", len(neonates))
        if len(neonates) > 0:
            st.dataframe(neonates[['firstName', 'lastName', 'sex', 'ageDays', 'dateOfDeath', 'comments']].head(10))

