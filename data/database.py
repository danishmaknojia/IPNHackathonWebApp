"""
Database operations for AKU Household Register
"""
import sqlite3
import pandas as pd
from datetime import datetime
from config import DB_PATH
import os


def create_database():
    """Create SQLite database with schema"""
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Create Households table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS households (
            id INTEGER PRIMARY KEY,
            householdNumber TEXT UNIQUE NOT NULL,
            chuName TEXT,
            mchuCode TEXT,
            linkFacility TEXT,
            chwName TEXT,
            villageName TEXT,
            county TEXT,
            subCounty TEXT,
            division TEXT,
            location TEXT,
            subLocation TEXT,
            startDate DATE,
            endDate DATE,
            hasAccessToSafeWater BOOLEAN,
            usesTreatedWater BOOLEAN,
            hasHandWashingFacilities BOOLEAN,
            usesFunctionalLatrine BOOLEAN,
            hasRefuseDisposalFacility BOOLEAN,
            createdAt TIMESTAMP,
            updatedAt TIMESTAMP
        )
    """)
    
    # Create Household Members table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS household_members (
            id INTEGER PRIMARY KEY,
            householdId INTEGER NOT NULL,
            individualCode TEXT UNIQUE NOT NULL,
            firstName TEXT,
            middleName TEXT,
            lastName TEXT,
            ageYears INTEGER,
            ageMonths INTEGER,
            ageDays INTEGER,
            sex TEXT,
            relationshipToHHH INTEGER,
            dateOfDataCollection DATE,
            isOrphan BOOLEAN,
            hasBirthCertificate BOOLEAN,
            inSchool BOOLEAN,
            isPregnant BOOLEAN,
            hasMCHBooklet BOOLEAN,
            anc4PlusTimes INTEGER,
            skilledBirthAttendant BOOLEAN,
            exclusivelyBreastfeeding BOOLEAN,
            usingFPMethods INTEGER,
            children6to23Months3PlusFoodGroups BOOLEAN,
            severelyMalnourishedMUACRed BOOLEAN,
            moderatelyMalnourishedMUACYellow BOOLEAN,
            penta1Given BOOLEAN,
            penta3Given BOOLEAN,
            measlesGiven BOOLEAN,
            fullyImmunized BOOLEAN,
            vitaminAGiven BOOLEAN,
            llinUse BOOLEAN,
            knownChronicIllness TEXT,
            cough2WeeksPlus BOOLEAN,
            knowsHIVStatus BOOLEAN,
            disability TEXT,
            remarks TEXT,
            dateOfDeath DATE,
            createdAt TIMESTAMP,
            updatedAt TIMESTAMP,
            FOREIGN KEY (householdId) REFERENCES households(id)
        )
    """)
    
    # Create Health Assessments table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS health_assessments (
            id INTEGER PRIMARY KEY,
            memberId INTEGER NOT NULL,
            entryDateTime TIMESTAMP,
            enteredByHealthWorkerId TEXT,
            healthAssessment TEXT,
            developmentAssessment TEXT,
            nutritionalAssessment TEXT,
            riskLevel INTEGER,
            createdAt TIMESTAMP,
            FOREIGN KEY (memberId) REFERENCES household_members(id)
        )
    """)
    
    # Create Death Records table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS death_records (
            id INTEGER PRIMARY KEY,
            householdId INTEGER NOT NULL,
            memberId INTEGER,
            dateOfDeath DATE,
            individualCode TEXT,
            firstName TEXT,
            middleName TEXT,
            lastName TEXT,
            ageYears INTEGER,
            ageMonths INTEGER,
            ageDays INTEGER,
            sex TEXT,
            comments TEXT,
            createdAt TIMESTAMP,
            FOREIGN KEY (householdId) REFERENCES households(id),
            FOREIGN KEY (memberId) REFERENCES household_members(id)
        )
    """)
    
    # Create indexes for performance
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_members_household ON household_members(householdId)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_assessments_member ON health_assessments(memberId)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_deaths_household ON death_records(householdId)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_households_county ON households(county)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_households_subcounty ON households(subCounty)")
    
    conn.commit()
    conn.close()
    print(f"Database created at {DB_PATH}")


def insert_households(households):
    """Insert households into database"""
    conn = sqlite3.connect(DB_PATH)
    
    df = pd.DataFrame(households)
    df.to_sql('households', conn, if_exists='append', index=False)
    
    conn.close()
    print(f"Inserted {len(households)} households")


def insert_members(members):
    """Insert household members into database"""
    conn = sqlite3.connect(DB_PATH)
    
    df = pd.DataFrame(members)
    df.to_sql('household_members', conn, if_exists='append', index=False)
    
    conn.close()
    print(f"Inserted {len(members)} members")


def insert_assessments(assessments):
    """Insert health assessments into database"""
    conn = sqlite3.connect(DB_PATH)
    
    df = pd.DataFrame(assessments)
    df.to_sql('health_assessments', conn, if_exists='append', index=False)
    
    conn.close()
    print(f"Inserted {len(assessments)} assessments")


def insert_deaths(deaths):
    """Insert death records into database"""
    conn = sqlite3.connect(DB_PATH)
    
    df = pd.DataFrame(deaths)
    df.to_sql('death_records', conn, if_exists='append', index=False)
    
    conn.close()
    print(f"Inserted {len(deaths)} death records")


def load_households():
    """Load all households from database"""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM households", conn)
    conn.close()
    return df


def load_members():
    """Load all household members from database"""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM household_members", conn)
    conn.close()
    return df


def load_assessments():
    """Load all health assessments from database"""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM health_assessments", conn)
    conn.close()
    return df


def load_deaths():
    """Load all death records from database"""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM death_records", conn)
    conn.close()
    return df


def load_all_data():
    """Load all data from database"""
    households = load_households()
    members = load_members()
    assessments = load_assessments()
    deaths = load_deaths()
    return households, members, assessments, deaths


def get_joined_data():
    """Get joined data for analysis"""
    conn = sqlite3.connect(DB_PATH)
    
    query = """
        SELECT 
            h.*,
            m.id as member_id,
            m.individualCode,
            m.firstName,
            m.middleName,
            m.lastName,
            m.ageYears,
            m.ageMonths,
            m.ageDays,
            m.sex,
            m.relationshipToHHH,
            m.isOrphan,
            m.hasBirthCertificate,
            m.inSchool,
            m.isPregnant,
            m.hasMCHBooklet,
            m.anc4PlusTimes,
            m.skilledBirthAttendant,
            m.exclusivelyBreastfeeding,
            m.usingFPMethods,
            m.children6to23Months3PlusFoodGroups,
            m.severelyMalnourishedMUACRed,
            m.moderatelyMalnourishedMUACYellow,
            m.penta1Given,
            m.penta3Given,
            m.measlesGiven,
            m.fullyImmunized,
            m.vitaminAGiven,
            m.llinUse,
            m.knownChronicIllness,
            m.cough2WeeksPlus,
            m.knowsHIVStatus,
            m.disability,
            ha.id as assessment_id,
            ha.entryDateTime,
            ha.riskLevel,
            ha.healthAssessment,
            ha.developmentAssessment,
            ha.nutritionalAssessment
        FROM households h
        LEFT JOIN household_members m ON h.id = m.householdId
        LEFT JOIN health_assessments ha ON m.id = ha.memberId
    """
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def database_exists():
    """Check if database exists and has data"""
    if not os.path.exists(DB_PATH):
        return False
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("SELECT COUNT(*) FROM households")
    count = cursor.fetchone()[0]
    
    conn.close()
    return count > 0


def initialize_database():
    """Initialize database with synthetic data if it doesn't exist"""
    if database_exists():
        print("Database already exists with data")
        return
    
    print("Creating database and generating data...")
    create_database()
    
    from data.generator import generate_all_data
    households, members, assessments, deaths = generate_all_data()
    
    insert_households(households)
    insert_members(members)
    insert_assessments(assessments)
    insert_deaths(deaths)
    
    print("Database initialized successfully!")

