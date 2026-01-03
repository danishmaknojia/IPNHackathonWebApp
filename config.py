"""
Configuration parameters for AKU Household Register Dashboard
"""
import os

# Data Generation Parameters
NUM_HOUSEHOLDS = 750  # Between 500-1000
MIN_MEMBERS_PER_HOUSEHOLD = 3
MAX_MEMBERS_PER_HOUSEHOLD = 8
MIN_ASSESSMENTS_PER_CHILD = 2
MAX_ASSESSMENTS_PER_CHILD = 5
DEATH_RATE_PERCENTAGE = 0.03  # 3% (between 2-5%)

# Age Distribution (must sum to 100%)
AGE_DISTRIBUTION = {
    '0-5': 0.18,      # 15-20%
    '6-18': 0.28,     # 25-30%
    '19-59': 0.42,    # 40-45%
    '60+': 0.12       # 10-15%
}

# Kenyan Counties
COUNTIES = [
    'Nairobi',
    'Mombasa',
    'Kisumu',
    'Nakuru',
    'Uasin Gishu'
]

# Sub-counties for each county (sample)
SUB_COUNTIES = {
    'Nairobi': ['Westlands', 'Langata', 'Kasarani', 'Embakasi', 'Starehe'],
    'Mombasa': ['Changamwe', 'Jomvu', 'Kisauni', 'Nyali', 'Likoni'],
    'Kisumu': ['Kisumu Central', 'Kisumu East', 'Kisumu West', 'Muhoroni', 'Nyando'],
    'Nakuru': ['Nakuru Town', 'Naivasha', 'Njoro', 'Rongai', 'Subukia'],
    'Uasin Gishu': ['Eldoret East', 'Eldoret West', 'Moiben', 'Soy', 'Turbo']
}

# Database Configuration
DB_PATH = os.path.join(os.path.dirname(__file__), 'data', 'household_register.db')
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models', 'saved')

# Model Configuration
RANDOM_SEED = 42
TRAIN_TEST_SPLIT = 0.2

# Risk Level Definitions
RISK_LEVELS = {
    1: 'Low',
    2: 'Medium',
    3: 'High'
}

# Relationship to Household Head
RELATIONSHIP_TO_HHH = {
    1: 'Head of Household',
    2: 'Spouse',
    3: 'Child',
    4: 'Parent',
    5: 'Sibling',
    6: 'Other Relative',
    7: 'Non-Relative'
}

# Chronic Illness Codes
CHRONIC_ILLNESS = {
    1: 'Hypertension',
    2: 'Diabetes',
    3: 'Asthma',
    4: 'HIV',
    5: 'Other'
}

# Disability Codes
DISABILITY = {
    1: 'Physical',
    2: 'Visual',
    3: 'Hearing',
    4: 'Intellectual',
    5: 'Speech',
    6: 'Other'
}

# Family Planning Methods
FP_METHODS = {
    1: 'Condoms',
    2: 'Pills',
    3: 'Injectable'
}

# Date Ranges
START_DATE = '2020-01-01'
END_DATE = '2024-12-31'
ASSESSMENT_PERIOD_MONTHS = 12  # Assessments over 6-12 months

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

