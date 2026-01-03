"""
Main Streamlit Application for AKU Household Register Dashboard
"""
import streamlit as st
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.database import initialize_database, database_exists
from data.database import load_all_data

# Page configuration
st.set_page_config(
    page_title="AKU Household Register Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize database if needed
if not database_exists():
    with st.spinner("Initializing database and generating synthetic data... This may take a few minutes."):
        initialize_database()
        
        # Train models after data generation
        with st.spinner("Training machine learning models..."):
            try:
                from models.risk_prediction import train_risk_model
                from models.malnutrition import train_malnutrition_model
                from models.immunization import train_immunization_model, cluster_immunization_patterns, identify_at_risk_areas
                from models.time_series import forecast_malnutrition_trends, forecast_risk_cases, identify_seasonal_patterns
                from models.clustering import cluster_households, geographic_clustering
                from models.anomaly_detection import detect_anomalies
                
                households, members, assessments, deaths = load_all_data()
                
                # Train models
                train_risk_model(households, members, assessments)
                train_malnutrition_model(households, members)
                train_immunization_model(households, members)
                cluster_immunization_patterns(households, members)
                identify_at_risk_areas(households, members)
                
                # Time series
                forecast_malnutrition_trends(households, members, assessments)
                forecast_risk_cases(households, members, assessments)
                identify_seasonal_patterns(households, members, assessments)
                
                # Clustering
                cluster_households(households, members)
                geographic_clustering(households, members)
                
                # Anomaly detection
                detect_anomalies(households, members, assessments)
                
                st.success("✅ Database initialized and models trained successfully!")
            except Exception as e:
                st.warning(f"⚠️ Some models could not be trained: {e}")
                st.info("You can still use the dashboard, but some ML features may not be available.")
else:
    # Check if models exist, if not offer to train them
    import os
    from config import MODELS_DIR
    
    model_path = os.path.join(MODELS_DIR, 'risk_prediction_model.pkl')
    if not os.path.exists(model_path):
        st.warning("⚠️ ML models not found. Click below to train them.")
        if st.button("Train ML Models"):
            with st.spinner("Training machine learning models... This may take a few minutes."):
                try:
                    from models.risk_prediction import train_risk_model
                    from models.malnutrition import train_malnutrition_model
                    from models.immunization import train_immunization_model, cluster_immunization_patterns, identify_at_risk_areas
                    from models.time_series import forecast_malnutrition_trends, forecast_risk_cases, identify_seasonal_patterns
                    from models.clustering import cluster_households, geographic_clustering
                    from models.anomaly_detection import detect_anomalies
                    
                    households, members, assessments, deaths = load_all_data()
                    
                    # Train models
                    train_risk_model(households, members, assessments)
                    train_malnutrition_model(households, members)
                    train_immunization_model(households, members)
                    cluster_immunization_patterns(households, members)
                    identify_at_risk_areas(households, members)
                    
                    # Time series
                    forecast_malnutrition_trends(households, members, assessments)
                    forecast_risk_cases(households, members, assessments)
                    identify_seasonal_patterns(households, members, assessments)
                    
                    # Clustering
                    cluster_households(households, members)
                    geographic_clustering(households, members)
                    
                    # Anomaly detection
                    detect_anomalies(households, members, assessments)
                    
                    st.success("✅ Models trained successfully!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error training models: {e}")

# Main page content
st.title("🏥 AKU Household Register Dashboard")
st.markdown("""
### Comprehensive Health Data Analysis and Machine Learning Insights

This dashboard provides comprehensive analysis of household health data from the AKU Household Register Android application.
It includes synthetic data generation, machine learning models, and interactive visualizations for healthcare workers
and administrators in Kenya.

#### Features:
- **Main Dashboard**: Key metrics, geographic distribution, and time series trends
- **Health Assessments**: Risk level analysis and prediction
- **Nutrition Analysis**: Malnutrition rates and prediction models
- **Immunization Analysis**: Coverage analysis and at-risk area identification
- **Household Indicators**: Compliance rates and correlations with health outcomes
- **Death Records**: Trends and geographic patterns
- **ML Models**: Interactive prediction tools and model performance metrics

#### Navigation:
Use the sidebar to navigate between different analysis pages.
""")

# Sidebar information
st.sidebar.title("📊 Dashboard Info")
st.sidebar.markdown("""
**AKU Household Register Dashboard**

A comprehensive health data analysis platform for healthcare workers and administrators in Kenya.

### Data Overview
""")

# Load and display summary statistics
@st.cache_data
def get_summary_stats():
    households, members, assessments, deaths = load_all_data()
    return {
        'households': len(households),
        'members': len(members),
        'assessments': len(assessments),
        'deaths': len(deaths)
    }

try:
    stats = get_summary_stats()
    st.sidebar.metric("Households", f"{stats['households']:,}")
    st.sidebar.metric("Members", f"{stats['members']:,}")
    st.sidebar.metric("Assessments", f"{stats['assessments']:,}")
    st.sidebar.metric("Death Records", f"{stats['deaths']:,}")
except Exception as e:
    st.sidebar.error(f"Error loading statistics: {e}")

# Data export section
st.sidebar.markdown("---")
st.sidebar.subheader("📥 Data Export")

if st.sidebar.button("Export All Data"):
    try:
        households, members, assessments, deaths = load_all_data()
        
        # Create export directory
        export_dir = "exports"
        os.makedirs(export_dir, exist_ok=True)
        
        # Export to CSV
        households.to_csv(f"{export_dir}/households.csv", index=False)
        members.to_csv(f"{export_dir}/members.csv", index=False)
        assessments.to_csv(f"{export_dir}/assessments.csv", index=False)
        deaths.to_csv(f"{export_dir}/deaths.csv", index=False)
        
        st.sidebar.success(f"✅ Data exported to {export_dir}/ directory")
    except Exception as e:
        st.sidebar.error(f"Error exporting data: {e}")

# User guide
st.sidebar.markdown("---")
st.sidebar.subheader("📖 User Guide")

with st.sidebar.expander("How to Use"):
    st.markdown("""
    1. **Navigate**: Use the sidebar or page menu to navigate between sections
    2. **Filter**: Use filters on each page to analyze specific subsets of data
    3. **Interact**: Click on charts and visualizations for more details
    4. **Predict**: Use ML model pages for interactive predictions
    5. **Export**: Use the export button to download data
    """)

with st.sidebar.expander("About the Data"):
    st.markdown("""
    This dashboard uses **synthetic data** generated to simulate real household health register data.
    
    The data includes:
    - Household information and indicators
    - Household member demographics and health status
    - Health assessments for children under 5
    - Death records
    
    All data follows MOH 513 guidelines and includes realistic correlations.
    """)

with st.sidebar.expander("Machine Learning Models"):
    st.markdown("""
    The dashboard includes several ML models:
    
    - **Risk Prediction**: Classifies children into Low/Medium/High risk
    - **Malnutrition Prediction**: Predicts severe/moderate malnutrition
    - **Immunization Prediction**: Predicts full immunization likelihood
    - **Time Series Forecasting**: Forecasts future trends
    - **Clustering**: Groups households by health indicators
    - **Anomaly Detection**: Identifies unusual patterns
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>AKU Household Register Dashboard | Built with Streamlit</p>
    <p>For healthcare workers and administrators in Kenya</p>
</div>
""", unsafe_allow_html=True)

