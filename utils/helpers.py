"""
Helper utility functions
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def categorize_age_group(age_years, age_months, age_days):
    """Categorize age into groups"""
    age_in_days = age_years * 365 + age_months * 30 + age_days
    
    if age_in_days < 180:  # < 6 months
        return '0-5 months'
    elif age_in_days < 1825:  # < 5 years
        return '6 months - 5 years'
    elif age_in_days < 6570:  # < 18 years
        return '6-18 years'
    elif age_in_days < 21535:  # < 59 years
        return '19-59 years'
    else:
        return '60+ years'


def add_age_groups(df):
    """Add age group column to dataframe"""
    df['ageGroup'] = df.apply(
        lambda row: categorize_age_group(
            row.get('ageYears', 0),
            row.get('ageMonths', 0),
            row.get('ageDays', 0)
        ),
        axis=1
    )
    return df


def filter_by_date_range(df, date_col, start_date, end_date):
    """Filter dataframe by date range"""
    if date_col not in df.columns:
        return df
    
    df[date_col] = pd.to_datetime(df[date_col])
    
    if start_date:
        df = df[df[date_col] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df[date_col] <= pd.to_datetime(end_date)]
    
    return df


def filter_by_location(df, county=None, sub_county=None):
    """Filter dataframe by location"""
    if county and 'county' in df.columns:
        df = df[df['county'] == county]
    
    if sub_county and 'subCounty' in df.columns:
        df = df[df['subCounty'] == sub_county]
    
    return df


def filter_by_age_group(df, age_groups=None):
    """Filter dataframe by age groups"""
    if age_groups and 'ageGroup' in df.columns:
        df = df[df['ageGroup'].isin(age_groups)]
    
    return df


def calculate_percentage(numerator, denominator):
    """Calculate percentage safely"""
    if denominator == 0:
        return 0
    return (numerator / denominator) * 100


def format_percentage(value, decimals=1):
    """Format value as percentage"""
    return f"{value:.{decimals}f}%"


def export_to_csv(df, filename):
    """Export dataframe to CSV"""
    df.to_csv(filename, index=False)
    return filename


def export_to_excel(df, filename, sheet_name='Data'):
    """Export dataframe to Excel"""
    df.to_excel(filename, sheet_name=sheet_name, index=False)
    return filename


def calculate_rates(df, numerator_col, denominator_col=None):
    """Calculate rates from dataframe"""
    if denominator_col:
        return (df[numerator_col].sum() / df[denominator_col].sum()) * 100
    else:
        return (df[numerator_col].sum() / len(df)) * 100


def aggregate_by_location(df, value_cols, location_col='county'):
    """Aggregate data by location"""
    agg_dict = {}
    for col in value_cols:
        if col in df.columns:
            if df[col].dtype == 'bool' or df[col].dtype == 'int64':
                agg_dict[col] = lambda x: (x.sum() / len(x)) * 100
            else:
                agg_dict[col] = 'mean'
    
    return df.groupby(location_col).agg(agg_dict).reset_index()


def calculate_trend(df, date_col, value_col, period='M'):
    """Calculate trend over time"""
    df[date_col] = pd.to_datetime(df[date_col])
    df['period'] = df[date_col].dt.to_period(period)
    
    trend = df.groupby('period')[value_col].agg(['mean', 'count']).reset_index()
    trend['period'] = trend['period'].astype(str)
    
    return trend


def get_summary_stats(df, numeric_cols):
    """Get summary statistics for numeric columns"""
    return df[numeric_cols].describe()


def create_summary_table(df, group_col, value_cols):
    """Create summary table grouped by column"""
    summary = df.groupby(group_col).agg({
        col: ['mean', 'count'] if df[col].dtype in ['int64', 'float64'] else 'count'
        for col in value_cols
    }).reset_index()
    
    # Flatten column names
    summary.columns = [f"{col[0]}_{col[1]}" if col[1] else col[0] for col in summary.columns]
    
    return summary

