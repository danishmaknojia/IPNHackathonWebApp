"""
Map visualizations for geographic analysis
"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from config import COUNTIES

# Approximate coordinates for Kenyan counties (for visualization)
COUNTY_COORDINATES = {
    'Nairobi': {'lat': -1.2921, 'lon': 36.8219},
    'Mombasa': {'lat': -4.0435, 'lon': 39.6682},
    'Kisumu': {'lat': -0.0917, 'lon': 34.7680},
    'Nakuru': {'lat': -0.3031, 'lon': 36.0800},
    'Uasin Gishu': {'lat': 0.5143, 'lon': 35.2698}
}


def create_choropleth_map(df, location_col, value_col, title, color_scale='Viridis'):
    """Create choropleth map by county/sub-county"""
    # If location is county, use county coordinates
    if location_col == 'county':
        map_df = df.groupby('county')[value_col].mean().reset_index()
        map_df['lat'] = map_df['county'].map(lambda x: COUNTY_COORDINATES.get(x, {}).get('lat', 0))
        map_df['lon'] = map_df['county'].map(lambda x: COUNTY_COORDINATES.get(x, {}).get('lon', 0))
        
        fig = px.scatter_mapbox(
            map_df,
            lat='lat',
            lon='lon',
            size=value_col,
            color=value_col,
            hover_name='county',
            hover_data={value_col: True, 'lat': False, 'lon': False},
            color_continuous_scale=color_scale,
            size_max=50,
            zoom=6,
            mapbox_style='open-street-map',
            title=title
        )
    else:
        # For sub-county, aggregate and use county coordinates
        map_df = df.groupby(['county', location_col])[value_col].mean().reset_index()
        map_df['lat'] = map_df['county'].map(lambda x: COUNTY_COORDINATES.get(x, {}).get('lat', 0))
        map_df['lon'] = map_df['county'].map(lambda x: COUNTY_COORDINATES.get(x, {}).get('lon', 0))
        
        fig = px.scatter_mapbox(
            map_df,
            lat='lat',
            lon='lon',
            size=value_col,
            color=value_col,
            hover_name=location_col,
            hover_data={value_col: True, 'county': True, 'lat': False, 'lon': False},
            color_continuous_scale=color_scale,
            size_max=50,
            zoom=6,
            mapbox_style='open-street-map',
            title=title
        )
    
    fig.update_layout(
        height=600,
        margin=dict(l=0, r=0, t=50, b=0)
    )
    
    return fig


def create_risk_distribution_map(households, members, assessments):
    """Create map showing risk level distribution"""
    # Merge data
    df = members.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    df = df.merge(assessments, left_on='id', right_on='memberId', how='left', suffixes=('', '_assess'))
    
    # Filter to assessments only
    df = df[df['riskLevel'].notna()].copy()
    
    # Aggregate by county - use a column that definitely exists
    county_risk = df.groupby('county').agg({
        'riskLevel': lambda x: (x == 3).sum() / len(x) * 100,  # High risk percentage
    }).reset_index()
    county_risk['assessment_count'] = df.groupby('county').size().values
    county_risk.columns = ['county', 'high_risk_percentage', 'assessment_count']
    
    # Add coordinates
    county_risk['lat'] = county_risk['county'].map(lambda x: COUNTY_COORDINATES.get(x, {}).get('lat', 0))
    county_risk['lon'] = county_risk['county'].map(lambda x: COUNTY_COORDINATES.get(x, {}).get('lon', 0))
    
    fig = px.scatter_mapbox(
        county_risk,
        lat='lat',
        lon='lon',
        size='assessment_count',
        color='high_risk_percentage',
        hover_name='county',
        hover_data={'high_risk_percentage': ':.1f%', 'assessment_count': True},
        color_continuous_scale='Reds',
        size_max=50,
        zoom=6,
        mapbox_style='open-street-map',
        title='Risk Level Distribution by County'
    )
    
    fig.update_layout(height=600)
    return fig


def create_malnutrition_hotspots_map(households, members):
    """Create map showing malnutrition hotspots"""
    # Merge data
    df = members.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    
    # Filter to children 6-59 months
    df['age_in_days'] = df['ageYears'] * 365 + df['ageMonths'] * 30 + df['ageDays']
    df = df[(df['age_in_days'] >= 180) & (df['age_in_days'] <= 1800)].copy()
    
    # Aggregate by county
    county_malnutrition = df.groupby('county').agg({
        'severelyMalnourishedMUACRed': lambda x: (x.sum() / len(x)) * 100,
        'moderatelyMalnourishedMUACYellow': lambda x: (x.sum() / len(x)) * 100,
    }).reset_index()
    county_malnutrition['member_count'] = df.groupby('county').size().values
    county_malnutrition.columns = ['county', 'severe_rate', 'moderate_rate', 'member_count']
    county_malnutrition['total_malnutrition_rate'] = county_malnutrition['severe_rate'] + county_malnutrition['moderate_rate']
    
    # Add coordinates
    county_malnutrition['lat'] = county_malnutrition['county'].map(lambda x: COUNTY_COORDINATES.get(x, {}).get('lat', 0))
    county_malnutrition['lon'] = county_malnutrition['county'].map(lambda x: COUNTY_COORDINATES.get(x, {}).get('lon', 0))
    
    fig = px.scatter_mapbox(
        county_malnutrition,
        lat='lat',
        lon='lon',
        size='member_count',
        color='total_malnutrition_rate',
        hover_name='county',
        hover_data={
            'severe_rate': ':.1f%',
            'moderate_rate': ':.1f%',
            'total_malnutrition_rate': ':.1f%',
            'member_count': True
        },
        color_continuous_scale='Oranges',
        size_max=50,
        zoom=6,
        mapbox_style='open-street-map',
        title='Malnutrition Hotspots by County'
    )
    
    fig.update_layout(height=600)
    return fig


def create_immunization_coverage_map(households, members):
    """Create map showing immunization coverage"""
    # Merge data
    df = members.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    
    # Filter to children who should be immunized
    df['age_in_days'] = df['ageYears'] * 365 + df['ageMonths'] * 30 + df['ageDays']
    df = df[df['age_in_days'] >= 42].copy()
    
    # Aggregate by county
    county_immunization = df.groupby('county').agg({
        'fullyImmunized': lambda x: (x.sum() / len(x)) * 100,
        'penta1Given': lambda x: (x.sum() / len(x)) * 100,
        'penta3Given': lambda x: (x.sum() / len(x)) * 100,
        'measlesGiven': lambda x: (x.sum() / len(x)) * 100,
    }).reset_index()
    county_immunization['member_count'] = df.groupby('county').size().values
    county_immunization.columns = [
        'county', 'full_coverage', 'penta1_coverage', 'penta3_coverage',
        'measles_coverage', 'member_count'
    ]
    
    # Add coordinates
    county_immunization['lat'] = county_immunization['county'].map(lambda x: COUNTY_COORDINATES.get(x, {}).get('lat', 0))
    county_immunization['lon'] = county_immunization['county'].map(lambda x: COUNTY_COORDINATES.get(x, {}).get('lon', 0))
    
    fig = px.scatter_mapbox(
        county_immunization,
        lat='lat',
        lon='lon',
        size='member_count',
        color='full_coverage',
        hover_name='county',
        hover_data={
            'full_coverage': ':.1f%',
            'penta1_coverage': ':.1f%',
            'penta3_coverage': ':.1f%',
            'measles_coverage': ':.1f%',
            'member_count': True
        },
        color_continuous_scale='Greens',
        size_max=50,
        zoom=6,
        mapbox_style='open-street-map',
        title='Immunization Coverage by County'
    )
    
    fig.update_layout(height=600)
    return fig


def create_household_indicators_map(households, indicator_col, title):
    """Create map showing household indicator compliance"""
    # Aggregate by county
    county_indicators = households.groupby('county').agg({
        indicator_col: lambda x: (x.sum() / len(x)) * 100,
    }).reset_index()
    county_indicators['household_count'] = households.groupby('county').size().values
    county_indicators.columns = ['county', 'compliance_rate', 'household_count']
    
    # Add coordinates
    county_indicators['lat'] = county_indicators['county'].map(lambda x: COUNTY_COORDINATES.get(x, {}).get('lat', 0))
    county_indicators['lon'] = county_indicators['county'].map(lambda x: COUNTY_COORDINATES.get(x, {}).get('lon', 0))
    
    fig = px.scatter_mapbox(
        county_indicators,
        lat='lat',
        lon='lon',
        size='household_count',
        color='compliance_rate',
        hover_name='county',
        hover_data={'compliance_rate': ':.1f%', 'household_count': True},
        color_continuous_scale='Blues',
        size_max=50,
        zoom=6,
        mapbox_style='open-street-map',
        title=title
    )
    
    fig.update_layout(height=600)
    return fig


def create_death_records_map(households, deaths):
    """Create map showing death record distribution"""
    # Merge with households to get location
    df = deaths.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    
    # Aggregate by county
    county_deaths = df.groupby('county').agg({
        'ageYears': 'mean'
    }).reset_index()
    county_deaths['death_count'] = df.groupby('county').size().values
    county_deaths.columns = ['county', 'avg_age', 'death_count']
    
    # Add coordinates
    county_deaths['lat'] = county_deaths['county'].map(lambda x: COUNTY_COORDINATES.get(x, {}).get('lat', 0))
    county_deaths['lon'] = county_deaths['county'].map(lambda x: COUNTY_COORDINATES.get(x, {}).get('lon', 0))
    
    fig = px.scatter_mapbox(
        county_deaths,
        lat='lat',
        lon='lon',
        size='death_count',
        color='avg_age',
        hover_name='county',
        hover_data={'death_count': True, 'avg_age': ':.1f'},
        color_continuous_scale='Purples',
        size_max=50,
        zoom=6,
        mapbox_style='open-street-map',
        title='Death Records Distribution by County'
    )
    
    fig.update_layout(height=600)
    return fig

