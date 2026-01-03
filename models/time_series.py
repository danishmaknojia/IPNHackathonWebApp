"""
Time Series Forecasting for Health Trends
"""
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime, timedelta
from statsmodels.tsa.arima.model import ARIMA
from config import MODELS_DIR, RANDOM_SEED


def prepare_time_series_data(households, members, assessments):
    """Prepare time series data for forecasting"""
    # Merge data
    df = members.merge(households, left_on='householdId', right_on='id', suffixes=('', '_hh'))
    df = df.merge(assessments, left_on='id', right_on='memberId', how='left')
    
    # Convert dates
    df['dateOfDataCollection'] = pd.to_datetime(df['dateOfDataCollection'])
    if 'entryDateTime' in df.columns:
        df['entryDateTime'] = pd.to_datetime(df['entryDateTime'])
    
    return df


def forecast_malnutrition_trends(households, members, assessments):
    """Forecast malnutrition trends by location"""
    df = prepare_time_series_data(households, members, assessments)
    
    # Filter to children 6-59 months
    df['age_in_days'] = df['ageYears'] * 365 + df['ageMonths'] * 30 + df['ageDays']
    df = df[(df['age_in_days'] >= 180) & (df['age_in_days'] <= 1800)].copy()
    
    # Create malnutrition indicator
    df['malnourished'] = (df['severelyMalnourishedMUACRed'].astype(int) |
                          df['moderatelyMalnourishedMUACYellow'].astype(int))
    
    # Aggregate by month and location
    df['year_month'] = df['dateOfDataCollection'].dt.to_period('M')
    
    forecasts = {}
    
    for county in df['county'].unique():
        county_data = df[df['county'] == county].copy()
        
        # Monthly malnutrition rate
        monthly_data = county_data.groupby('year_month').agg({
            'malnourished': 'mean',
            'id': 'count'
        }).reset_index()
        monthly_data.columns = ['date', 'malnutrition_rate', 'count']
        monthly_data['date'] = monthly_data['date'].astype(str)
        monthly_data = monthly_data.sort_values('date')
        
        if len(monthly_data) >= 6:  # Need at least 6 months of data
            try:
                # Fit ARIMA model
                ts = monthly_data['malnutrition_rate'].values
                model = ARIMA(ts, order=(1, 1, 1))
                fitted_model = model.fit()
                
                # Forecast next 6 months
                forecast = fitted_model.forecast(steps=6)
                forecast_dates = pd.date_range(
                    start=monthly_data['date'].iloc[-1],
                    periods=7,
                    freq='M'
                )[1:]  # Skip first date (last known)
                
                forecasts[county] = {
                    'historical': monthly_data,
                    'forecast': forecast,
                    'forecast_dates': forecast_dates,
                    'model': fitted_model
                }
            except Exception as e:
                print(f"Error forecasting for {county}: {e}")
                forecasts[county] = {
                    'historical': monthly_data,
                    'forecast': None,
                    'forecast_dates': None,
                    'model': None
                }
        else:
            forecasts[county] = {
                'historical': monthly_data,
                'forecast': None,
                'forecast_dates': None,
                'model': None
            }
    
    # Save forecasts
    os.makedirs(MODELS_DIR, exist_ok=True)
    forecast_path = os.path.join(MODELS_DIR, 'malnutrition_forecasts.pkl')
    
    # Remove model objects before saving (they're not easily serializable)
    forecasts_save = {}
    for county, data in forecasts.items():
        forecasts_save[county] = {
            'historical': data['historical'],
            'forecast': data['forecast'].tolist() if data['forecast'] is not None else None,
            'forecast_dates': data['forecast_dates'].tolist() if data['forecast_dates'] is not None else None
        }
    
    with open(forecast_path, 'wb') as f:
        pickle.dump(forecasts_save, f)
    
    return forecasts


def forecast_risk_cases(households, members, assessments):
    """Forecast future risk cases"""
    df = prepare_time_series_data(households, members, assessments)
    
    # Filter to assessments only
    df = df[df['riskLevel'].notna()].copy()
    
    # Aggregate by month
    df['year_month'] = pd.to_datetime(df['entryDateTime']).dt.to_period('M')
    
    monthly_risk = df.groupby('year_month').agg({
        'riskLevel': lambda x: (x == 3).sum(),  # High risk cases
        'id': 'count'
    }).reset_index()
    monthly_risk.columns = ['date', 'high_risk_cases', 'total_assessments']
    monthly_risk['date'] = monthly_risk['date'].astype(str)
    monthly_risk = monthly_risk.sort_values('date')
    
    if len(monthly_risk) >= 6:
        try:
            # Fit ARIMA model for high risk cases
            ts = monthly_risk['high_risk_cases'].values
            model = ARIMA(ts, order=(1, 1, 1))
            fitted_model = model.fit()
            
            # Forecast next 6 months
            forecast = fitted_model.forecast(steps=6)
            forecast_dates = pd.date_range(
                start=monthly_risk['date'].iloc[-1],
                periods=7,
                freq='M'
            )[1:]
            
            # Save forecast
            os.makedirs(MODELS_DIR, exist_ok=True)
            forecast_path = os.path.join(MODELS_DIR, 'risk_forecasts.pkl')
            
            forecast_data = {
                'historical': monthly_risk,
                'forecast': forecast.tolist(),
                'forecast_dates': forecast_dates.tolist()
            }
            
            with open(forecast_path, 'wb') as f:
                pickle.dump(forecast_data, f)
            
            return forecast_data
        except Exception as e:
            print(f"Error forecasting risk cases: {e}")
            return {
                'historical': monthly_risk,
                'forecast': None,
                'forecast_dates': None
            }
    else:
        return {
            'historical': monthly_risk,
            'forecast': None,
            'forecast_dates': None
        }


def identify_seasonal_patterns(households, members, assessments):
    """Identify seasonal patterns in health assessments"""
    df = prepare_time_series_data(households, members, assessments)
    
    # Filter to assessments only
    df = df[df['entryDateTime'].notna()].copy()
    df['entryDateTime'] = pd.to_datetime(df['entryDateTime'])
    
    # Extract month and season
    df['month'] = df['entryDateTime'].dt.month
    df['season'] = df['month'].map({
        12: 'Dry', 1: 'Dry', 2: 'Dry',
        3: 'Rainy', 4: 'Rainy', 5: 'Rainy',
        6: 'Dry', 7: 'Dry', 8: 'Dry',
        9: 'Rainy', 10: 'Rainy', 11: 'Rainy'
    })
    
    # Analyze patterns by season
    seasonal_patterns = df.groupby('season').agg({
        'riskLevel': lambda x: (x == 3).mean(),  # High risk rate
        'id': 'count'
    }).reset_index()
    seasonal_patterns.columns = ['season', 'high_risk_rate', 'assessment_count']
    
    # Analyze by month
    monthly_patterns = df.groupby('month').agg({
        'riskLevel': lambda x: (x == 3).mean(),
        'id': 'count'
    }).reset_index()
    monthly_patterns.columns = ['month', 'high_risk_rate', 'assessment_count']
    
    return {
        'seasonal': seasonal_patterns,
        'monthly': monthly_patterns
    }


def load_forecasts():
    """Load saved forecasts"""
    malnutrition_path = os.path.join(MODELS_DIR, 'malnutrition_forecasts.pkl')
    risk_path = os.path.join(MODELS_DIR, 'risk_forecasts.pkl')
    
    malnutrition_forecasts = None
    risk_forecasts = None
    
    if os.path.exists(malnutrition_path):
        with open(malnutrition_path, 'rb') as f:
            malnutrition_forecasts = pickle.load(f)
    
    if os.path.exists(risk_path):
        with open(risk_path, 'rb') as f:
            risk_forecasts = pickle.load(f)
    
    return malnutrition_forecasts, risk_forecasts

