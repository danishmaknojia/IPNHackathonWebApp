# AKU Household Register Streamlit Dashboard

A comprehensive Streamlit dashboard for visualizing and analyzing data from the AKU Household Register Android application. The dashboard uses synthetic data generation and machine learning to provide insights for healthcare workers and administrators in Kenya.

## Features

### 📊 Dashboard Pages

1. **Main Dashboard** - Key metrics, geographic distribution maps, and time series trends
2. **Health Assessments** - Risk level distribution, trends, and interactive risk prediction
3. **Nutrition Analysis** - Malnutrition rates by age, location, gender, and prediction model performance
4. **Immunization Analysis** - Coverage by vaccine type, age group, location, and at-risk area identification
5. **Household Indicators** - Compliance rates for 6 indicators and correlations with health outcomes
6. **Death Records** - Death rate trends, age distribution, causes analysis, and geographic patterns
7. **ML Models** - Model performance metrics and interactive prediction tools

### 🤖 Machine Learning Models

1. **Risk Prediction Model** - XGBoost classifier predicting risk levels (Low/Medium/High) for children
2. **Malnutrition Prediction** - Binary classification for severe/moderate malnutrition
3. **Immunization Coverage Analysis** - Prediction and clustering of immunization patterns
4. **Time Series Forecasting** - ARIMA models for malnutrition trends and risk cases
5. **Clustering Analysis** - K-means clustering of households by health/socioeconomic indicators
6. **Anomaly Detection** - Isolation Forest for detecting unusual patterns and data quality issues

### 📈 Visualizations

- Interactive maps (choropleth, risk distribution, hotspots)
- Time series charts
- Bar charts, pie charts, histograms
- Correlation heatmaps
- ROC curves and precision-recall curves
- Confusion matrices
- Feature importance visualizations

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the Streamlit app:
```bash
streamlit run app.py
```

The app will automatically:
- Create the SQLite database if it doesn't exist
- Generate synthetic data (500-1000 households)
- Train all machine learning models
- Load the dashboard

**Note**: The first run may take several minutes as it generates data and trains models. Subsequent runs will be faster as data and models are cached.

## Project Structure

```
IPNSummitStreamlit/
├── app.py                    # Main Streamlit entry point
├── requirements.txt          # Python dependencies
├── config.py                # Configuration parameters
├── data/
│   ├── __init__.py
│   ├── generator.py         # Synthetic data generation
│   └── database.py          # SQLite database operations
├── models/
│   ├── __init__.py
│   ├── risk_prediction.py   # Risk level classification
│   ├── malnutrition.py      # Malnutrition prediction
│   ├── immunization.py      # Immunization coverage analysis
│   ├── time_series.py       # Forecasting models
│   ├── clustering.py        # Household clustering
│   ├── anomaly_detection.py # Anomaly detection
│   └── saved/               # Trained models (auto-generated)
├── pages/
│   ├── 1_🏠_Main_Dashboard.py
│   ├── 2_📊_Health_Assessments.py
│   ├── 3_🍎_Nutrition_Analysis.py
│   ├── 4_💉_Immunization_Analysis.py
│   ├── 5_🏡_Household_Indicators.py
│   ├── 6_💀_Death_Records.py
│   └── 7_🤖_ML_Models.py
├── utils/
│   ├── __init__.py
│   ├── visualizations.py    # Reusable plot functions
│   ├── maps.py              # Map visualizations
│   └── helpers.py           # Utility functions
└── README.md                # This file
```

## Data Schema

### Households Table
- Basic information: household number, CHU name, CHW name, location (county, sub-county, division, location, sub-location, village)
- Household indicators (Boolean): safe water access, treated water, hand washing facilities, functional latrine, refuse disposal
- Timestamps: start date, end date, created/updated dates

### Household Members Table
- Demographics: name, age (years/months/days), sex, relationship to household head
- Basic: orphan status, birth certificate
- Education & Maternity: school attendance, pregnancy status, MCH booklet, ANC visits, skilled birth attendant
- Nutrition: breastfeeding, food diversity, malnutrition indicators (MUAC)
- Immunization: penta1, penta3, measles, full immunization, vitamin A
- Health: LLIN use, chronic illness, cough, HIV status, disability
- Timestamps: data collection date, created/updated dates

### Health Assessments Table
- Assessment data: entry date/time, health worker ID
- JSON fields: health assessment, development assessment, nutritional assessment
- Risk level: 1 (Low), 2 (Medium), 3 (High)
- Timestamp: created date

### Death Records Table
- Demographics: name, age, sex
- Death information: date of death, comments (cause)
- Relationship: household ID, member ID (nullable for stillbirths)
- Timestamp: created date

## Configuration

Edit `config.py` to customize:
- Number of households to generate (default: 750)
- Counties and sub-counties
- Age distribution percentages
- Data generation seed for reproducibility

## Usage

### Navigation
- Use the sidebar menu or page icons to navigate between sections
- Each page has filters for date range, location, and age group

### Data Export
- Click "Export All Data" in the sidebar to export all tables to CSV files in the `exports/` directory

### Interactive Predictions
- Go to the "ML Models" page or specific analysis pages
- Fill in the input forms
- Click "Predict" to get model predictions

### Filters
- Most pages have filters in the sidebar
- Filters include: date range, county, sub-county, age group
- Filters are applied across all visualizations on the page

## Machine Learning Models

### Training
Models are automatically trained on first run. To retrain:
1. Delete the `models/saved/` directory
2. Restart the app

### Model Details

**Risk Prediction**
- Algorithm: XGBoost Classifier
- Features: age, sex, immunization status, nutrition indicators, household indicators, chronic illness, disability
- Output: Risk level (1=Low, 2=Medium, 3=High)

**Malnutrition Prediction**
- Algorithm: XGBoost Classifier
- Features: age, breastfeeding, food diversity, household water/sanitation, immunization
- Output: Binary (malnourished/not malnourished)
- Metrics: ROC AUC, precision, recall, confusion matrix

**Immunization Prediction**
- Algorithm: XGBoost Classifier
- Features: age, sex, location, household indicators
- Output: Binary (fully immunized/not fully immunized)

**Time Series Forecasting**
- Algorithm: ARIMA
- Forecasts: Malnutrition trends by location, future risk cases
- Period: 6 months ahead

**Clustering**
- Algorithm: K-means
- Groups: Households by health/socioeconomic indicators
- Clusters: Low/Medium/High risk

**Anomaly Detection**
- Algorithm: Isolation Forest
- Detects: Unusual patterns, data quality issues, sudden changes

## Performance

- Data loading is cached using `@st.cache_data`
- Models are saved to disk and loaded on startup
- Database queries are optimized with indexes
- Large datasets are processed efficiently with pandas

## Troubleshooting

### Database not found
- The database is automatically created on first run
- If issues occur, delete `data/household_register.db` and restart

### Models not available
- Models are trained automatically on first run
- If training fails, check the console for error messages
- Some models may not train if there's insufficient data

### Map visualizations not loading
- Ensure you have an internet connection (maps use OpenStreetMap)
- Check that plotly is properly installed

### Memory issues
- Reduce `NUM_HOUSEHOLDS` in `config.py`
- Close other applications to free up memory

## Dependencies

See `requirements.txt` for the complete list. Key dependencies:
- streamlit
- pandas
- numpy
- scikit-learn
- xgboost
- plotly
- matplotlib
- seaborn
- folium
- faker
- sqlalchemy
- statsmodels (for ARIMA)
- wordcloud

## License

This project is for demonstration purposes. The synthetic data follows MOH 513 guidelines and includes realistic correlations but is not real patient data.

## Support

For issues or questions, please refer to the code comments or documentation within each module.

## Acknowledgments

- Built for AKU Household Register Android application
- Designed for healthcare workers and administrators in Kenya
- Follows MOH 513 data collection guidelines

