"""
Synthetic data generation for AKU Household Register
"""
import random
import json
from datetime import datetime, timedelta
from faker import Faker
import numpy as np
from config import (
    NUM_HOUSEHOLDS, MIN_MEMBERS_PER_HOUSEHOLD, MAX_MEMBERS_PER_HOUSEHOLD,
    MIN_ASSESSMENTS_PER_CHILD, MAX_ASSESSMENTS_PER_CHILD, DEATH_RATE_PERCENTAGE,
    AGE_DISTRIBUTION, COUNTIES, SUB_COUNTIES, RANDOM_SEED,
    START_DATE, END_DATE, ASSESSMENT_PERIOD_MONTHS,
    RELATIONSHIP_TO_HHH, CHRONIC_ILLNESS, DISABILITY, FP_METHODS
)

# Initialize Faker with Kenyan locale
fake = Faker(['en_KE'])
Faker.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


class HouseholdGenerator:
    """Generate household data"""
    
    def __init__(self):
        self.household_counter = 1
        self.start_date = datetime.strptime(START_DATE, '%Y-%m-%d')
        self.end_date = datetime.strptime(END_DATE, '%Y-%m-%d')
    
    def generate_household(self):
        """Generate a single household record"""
        county = random.choice(COUNTIES)
        sub_county = random.choice(SUB_COUNTIES[county])
        
        # Generate realistic location hierarchy
        division = f"{sub_county} Division"
        location = f"{fake.city()} Location"
        sub_location = f"{fake.street_name()} Sub-Location"
        village = f"{fake.street_name()} Village"
        
        # Generate CHU/CHW names
        chu_name = f"CHU {fake.first_name()}"
        mchu_code = f"MCHU{random.randint(1000, 9999)}"
        chw_name = f"{fake.first_name()} {fake.last_name()}"
        link_facility = f"{fake.company()} Health Center"
        
        # Generate dates
        start_date = fake.date_between_dates(self.start_date, self.end_date - timedelta(days=365))
        end_date = fake.date_between_dates(start_date, self.end_date)
        
        # Generate household indicators with correlations
        # Poor water/sanitation correlates with health issues
        has_access_to_safe_water = random.random() > 0.25
        uses_treated_water = has_access_to_safe_water and random.random() > 0.3
        has_hand_washing_facilities = random.random() > 0.2
        uses_functional_latrine = random.random() > 0.15
        has_refuse_disposal_facility = random.random() > 0.3
        
        now = datetime.now()
        
        return {
            'id': self.household_counter,
            'householdNumber': f"HH{self.household_counter:06d}",
            'chuName': chu_name,
            'mchuCode': mchu_code,
            'linkFacility': link_facility,
            'chwName': chw_name,
            'villageName': village,
            'county': county,
            'subCounty': sub_county,
            'division': division,
            'location': location,
            'subLocation': sub_location,
            'startDate': start_date,
            'endDate': end_date,
            'hasAccessToSafeWater': has_access_to_safe_water,
            'usesTreatedWater': uses_treated_water,
            'hasHandWashingFacilities': has_hand_washing_facilities,
            'usesFunctionalLatrine': uses_functional_latrine,
            'hasRefuseDisposalFacility': has_refuse_disposal_facility,
            'createdAt': now,
            'updatedAt': now
        }
    
    def generate_all(self, num_households):
        """Generate all households"""
        households = []
        for _ in range(num_households):
            household = self.generate_household()
            households.append(household)
            self.household_counter += 1
        return households


class MemberGenerator:
    """Generate household member data"""
    
    def __init__(self, households):
        self.households = households
        self.member_counter = 1
        self.individual_code_counter = 1
    
    def calculate_age_in_days(self, age_years, age_months, age_days):
        """Convert age to days"""
        return age_years * 365 + age_months * 30 + age_days
    
    def generate_age(self, age_group):
        """Generate age based on age group"""
        if age_group == '0-5':
            age_years = random.randint(0, 4)
            age_months = random.randint(0, 11) if age_years < 5 else 0
            age_days = random.randint(0, 29) if age_years == 0 and age_months < 6 else 0
        elif age_group == '6-18':
            age_years = random.randint(6, 17)
            age_months = random.randint(0, 11)
            age_days = 0
        elif age_group == '19-59':
            age_years = random.randint(19, 58)
            age_months = random.randint(0, 11)
            age_days = 0
        else:  # 60+
            age_years = random.randint(60, 85)
            age_months = random.randint(0, 11)
            age_days = 0
        
        return age_years, age_months, age_days
    
    def generate_member(self, household_id, household_data, is_head=False):
        """Generate a single household member"""
        # Select age group based on distribution
        age_group = np.random.choice(
            list(AGE_DISTRIBUTION.keys()),
            p=list(AGE_DISTRIBUTION.values())
        )
        
        age_years, age_months, age_days = self.generate_age(age_group)
        age_in_days = self.calculate_age_in_days(age_years, age_months, age_days)
        
        # Generate sex
        sex = random.choice(['M', 'F'])
        
        # Generate name
        if sex == 'M':
            first_name = fake.first_name_male()
        else:
            first_name = fake.first_name_female()
        middle_name = fake.first_name() if random.random() > 0.3 else None
        last_name = fake.last_name()
        
        # Relationship to HHH
        if is_head:
            relationship_to_hhh = 1
        else:
            relationship_to_hhh = random.choice([2, 3, 4, 5, 6, 7])
        
        # Date of data collection
        date_of_collection = fake.date_between_dates(
            household_data['startDate'],
            household_data['endDate']
        )
        
        # Basic fields
        is_orphan = random.random() < 0.05
        has_birth_certificate = random.random() > 0.3
        
        # Age-conditional fields
        in_school = False
        if 6 <= age_years <= 18:
            in_school = random.random() > 0.15
        
        is_pregnant = False
        if sex == 'F' and 15 <= age_years <= 49:
            is_pregnant = random.random() < 0.08
        
        has_mch_booklet = False
        anc4_plus_times = 0
        skilled_birth_attendant = False
        if sex == 'F' and 15 <= age_years <= 49:
            has_mch_booklet = random.random() > 0.4
            if is_pregnant or random.random() < 0.3:
                anc4_plus_times = random.randint(0, 8) if random.random() > 0.2 else 0
                skilled_birth_attendant = random.random() > 0.25
        
        # Nutrition fields
        exclusively_breastfeeding = False
        if age_in_days < 180:  # < 6 months
            exclusively_breastfeeding = random.random() > 0.3
        
        using_fp_methods = 0
        if sex == 'F' and 15 <= age_years <= 49 and not is_pregnant:
            if random.random() < 0.4:
                using_fp_methods = random.choice([1, 2, 3])
        
        children_6to23_months_3plus_food_groups = False
        if 180 <= age_in_days <= 690:  # 6-23 months
            children_6to23_months_3plus_food_groups = random.random() > 0.35
        
        severely_malnourished_muac_red = False
        moderately_malnourished_muac_yellow = False
        if 180 <= age_in_days <= 1800:  # 6-59 months
            malnutrition_risk = random.random()
            if malnutrition_risk < 0.05:
                severely_malnourished_muac_red = True
            elif malnutrition_risk < 0.15:
                moderately_malnourished_muac_yellow = True
        
        # Correlate malnutrition with household indicators
        if not household_data['hasAccessToSafeWater'] or not household_data['usesFunctionalLatrine']:
            if 180 <= age_in_days <= 1800:
                if random.random() < 0.3:
                    if not severely_malnourished_muac_red:
                        moderately_malnourished_muac_yellow = True
        
        # Immunization fields (age-appropriate)
        penta1_given = False
        penta3_given = False
        measles_given = False
        fully_immunized = False
        vitamin_a_given = False
        
        if age_in_days >= 42:  # 6 weeks for penta1
            penta1_given = random.random() > 0.15
            if age_in_days >= 98 and penta1_given:  # 14 weeks for penta3
                penta3_given = random.random() > 0.2
                if age_in_days >= 270 and penta3_given:  # 9 months for measles
                    measles_given = random.random() > 0.15
                    if measles_given and age_in_days >= 180:
                        fully_immunized = random.random() > 0.25
                        if 180 <= age_in_days <= 1800:  # 6-59 months
                            vitamin_a_given = random.random() > 0.3
        
        # Health fields
        llin_use = False
        if age_in_days >= 180:  # 6 months+
            llin_use = random.random() > 0.4
        
        known_chronic_illness = []
        if age_years >= 5:
            num_illnesses = np.random.poisson(0.15)
            if num_illnesses > 0:
                known_chronic_illness = random.sample(list(CHRONIC_ILLNESS.keys()), 
                                                      min(num_illnesses, len(CHRONIC_ILLNESS)))
        
        cough_2_weeks_plus = random.random() < 0.08
        
        knows_hiv_status = False
        if age_years >= 15:
            knows_hiv_status = random.random() > 0.3
        
        disability_list = []
        if random.random() < 0.05:
            num_disabilities = random.randint(1, 2)
            disability_list = random.sample(list(DISABILITY.keys()), 
                                           min(num_disabilities, len(DISABILITY)))
        
        remarks = None
        if random.random() < 0.1:
            remarks = fake.sentence()
        
        date_of_death = None  # Will be handled by DeathRecordGenerator
        
        now = datetime.now()
        
        return {
            'id': self.member_counter,
            'householdId': household_id,
            'individualCode': f"IND{self.individual_code_counter:08d}",
            'firstName': first_name,
            'middleName': middle_name,
            'lastName': last_name,
            'ageYears': age_years,
            'ageMonths': age_months,
            'ageDays': age_days,
            'sex': sex,
            'relationshipToHHH': relationship_to_hhh,
            'dateOfDataCollection': date_of_collection,
            'isOrphan': is_orphan,
            'hasBirthCertificate': has_birth_certificate,
            'inSchool': in_school,
            'isPregnant': is_pregnant,
            'hasMCHBooklet': has_mch_booklet,
            'anc4PlusTimes': anc4_plus_times,
            'skilledBirthAttendant': skilled_birth_attendant,
            'exclusivelyBreastfeeding': exclusively_breastfeeding,
            'usingFPMethods': using_fp_methods,
            'children6to23Months3PlusFoodGroups': children_6to23_months_3plus_food_groups,
            'severelyMalnourishedMUACRed': severely_malnourished_muac_red,
            'moderatelyMalnourishedMUACYellow': moderately_malnourished_muac_yellow,
            'penta1Given': penta1_given,
            'penta3Given': penta3_given,
            'measlesGiven': measles_given,
            'fullyImmunized': fully_immunized,
            'vitaminAGiven': vitamin_a_given,
            'llinUse': llin_use,
            'knownChronicIllness': ','.join(map(str, known_chronic_illness)) if known_chronic_illness else None,
            'cough2WeeksPlus': cough_2_weeks_plus,
            'knowsHIVStatus': knows_hiv_status,
            'disability': ','.join(map(str, disability_list)) if disability_list else None,
            'remarks': remarks,
            'dateOfDeath': date_of_death,
            'createdAt': now,
            'updatedAt': now
        }
    
    def generate_all(self):
        """Generate all members for all households"""
        members = []
        for household in self.households:
            num_members = random.randint(MIN_MEMBERS_PER_HOUSEHOLD, MAX_MEMBERS_PER_HOUSEHOLD)
            
            # First member is head of household
            head = self.generate_member(household['id'], household, is_head=True)
            members.append(head)
            self.member_counter += 1
            self.individual_code_counter += 1
            
            # Generate remaining members
            for _ in range(num_members - 1):
                member = self.generate_member(household['id'], household, is_head=False)
                members.append(member)
                self.member_counter += 1
                self.individual_code_counter += 1
        
        return members


class HealthAssessmentGenerator:
    """Generate health assessment data"""
    
    def __init__(self, members, households):
        self.members = members
        self.households = households
        self.assessment_counter = 1
        self.household_dict = {h['id']: h for h in households}
        self.member_dict = {m['id']: m for m in members}
    
    def calculate_age_in_days(self, member):
        """Calculate member age in days"""
        return member['ageYears'] * 365 + member['ageMonths'] * 30 + member['ageDays']
    
    def generate_assessment(self, member_id, member):
        """Generate a single health assessment"""
        household = self.household_dict[member['householdId']]
        age_in_days = self.calculate_age_in_days(member)
        
        # Only generate assessments for children under 5
        if age_in_days >= 1825:  # 5 years = 1825 days
            return None
        
        # Generate assessment date within the assessment period
        collection_date = member['dateOfDataCollection']
        end_date = min(
            household['endDate'],
            collection_date + timedelta(days=ASSESSMENT_PERIOD_MONTHS * 30)
        )
        
        entry_date_time = fake.date_time_between_dates(
            collection_date,
            end_date
        )
        
        entered_by_health_worker_id = f"HW{random.randint(1000, 9999)}"
        
        # Generate health assessment JSON
        health_assessment = {
            'general_health': random.choice(['Good', 'Fair', 'Poor']),
            'fever': random.choice([True, False]),
            'diarrhea': random.choice([True, False]),
            'cough': member.get('cough2WeeksPlus', False),
            'difficulty_breathing': random.random() < 0.1,
            'skin_condition': random.choice(['Normal', 'Rash', 'Other']),
            'hydration_status': random.choice(['Normal', 'Mild', 'Moderate', 'Severe'])
        }
        
        # Generate development assessment JSON
        development_assessment = {
            'motor_skills': random.choice(['Normal', 'Delayed', 'Advanced']),
            'social_skills': random.choice(['Normal', 'Delayed', 'Advanced']),
            'language': random.choice(['Normal', 'Delayed', 'Advanced']),
            'concerns': random.choice([None, 'Speech delay', 'Motor delay', 'Social delay'])
        }
        
        # Generate nutritional assessment JSON
        nutritional_assessment = {
            'muac': random.uniform(11.0, 16.0),
            'weight': random.uniform(5.0, 20.0),
            'height': random.uniform(50.0, 110.0),
            'wasting': random.choice(['None', 'Moderate', 'Severe']),
            'stunting': random.choice(['None', 'Moderate', 'Severe']),
            'feeding_practices': random.choice(['Exclusive breastfeeding', 'Mixed feeding', 'Complementary'])
        }
        
        # Calculate risk level based on multiple factors
        risk_level = 1  # Low
        
        # Increase risk based on malnutrition
        if member.get('severelyMalnourishedMUACRed'):
            risk_level = 3
        elif member.get('moderatelyMalnourishedMUACYellow'):
            risk_level = 2
        
        # Increase risk based on household indicators
        if not household['hasAccessToSafeWater']:
            risk_level = min(3, risk_level + 1)
        if not household['usesFunctionalLatrine']:
            risk_level = min(3, risk_level + 1)
        
        # Increase risk based on immunization
        if age_in_days >= 270 and not member.get('measlesGiven'):
            risk_level = min(3, risk_level + 1)
        
        # Increase risk based on chronic illness
        if member.get('knownChronicIllness'):
            risk_level = min(3, risk_level + 1)
        
        # Increase risk based on disability
        if member.get('disability'):
            risk_level = min(3, risk_level + 1)
        
        now = datetime.now()
        
        return {
            'id': self.assessment_counter,
            'memberId': member_id,
            'entryDateTime': entry_date_time,
            'enteredByHealthWorkerId': entered_by_health_worker_id,
            'healthAssessment': json.dumps(health_assessment),
            'developmentAssessment': json.dumps(development_assessment),
            'nutritionalAssessment': json.dumps(nutritional_assessment),
            'riskLevel': risk_level,
            'createdAt': now
        }
    
    def generate_all(self):
        """Generate all health assessments"""
        assessments = []
        
        # Group members by household for assessment generation
        members_by_household = {}
        for member in self.members:
            hh_id = member['householdId']
            if hh_id not in members_by_household:
                members_by_household[hh_id] = []
            members_by_household[hh_id].append(member)
        
        for household_id, household_members in members_by_household.items():
            for member in household_members:
                age_in_days = self.calculate_age_in_days(member)
                
                # Only generate assessments for children under 5
                if age_in_days < 1825:
                    num_assessments = random.randint(MIN_ASSESSMENTS_PER_CHILD, MAX_ASSESSMENTS_PER_CHILD)
                    
                    for _ in range(num_assessments):
                        assessment = self.generate_assessment(member['id'], member)
                        if assessment:
                            assessments.append(assessment)
                            self.assessment_counter += 1
        
        return assessments


class DeathRecordGenerator:
    """Generate death record data"""
    
    def __init__(self, members, households):
        self.members = members
        self.households = households
        self.death_counter = 1
        self.household_dict = {h['id']: h for h in households}
        self.member_dict = {m['id']: m for m in members}
    
    def generate_death_record(self, member=None, household_id=None):
        """Generate a single death record"""
        if member:
            # Death of existing member
            household = self.household_dict[member['householdId']]
            date_of_death = fake.date_between_dates(
                member['dateOfDataCollection'],
                household['endDate']
            )
            
            return {
                'id': self.death_counter,
                'householdId': member['householdId'],
                'memberId': member['id'],
                'dateOfDeath': date_of_death,
                'individualCode': member['individualCode'],
                'firstName': member['firstName'],
                'middleName': member['middleName'],
                'lastName': member['lastName'],
                'ageYears': member['ageYears'],
                'ageMonths': member['ageMonths'],
                'ageDays': member['ageDays'],
                'sex': member['sex'],
                'comments': random.choice(['Natural causes', 'Illness', 'Accident', 'Other'])
            }
        else:
            # Stillbirth or death before registration
            household = self.household_dict[household_id]
            date_of_death = fake.date_between_dates(
                household['startDate'],
                household['endDate']
            )
            
            sex = random.choice(['M', 'F'])
            if sex == 'M':
                first_name = fake.first_name_male()
            else:
                first_name = fake.first_name_female()
            
            # Stillbirths are typically 0 age
            age_years = 0
            age_months = 0
            age_days = random.randint(0, 7)  # Neonate
            
            return {
                'id': self.death_counter,
                'householdId': household_id,
                'memberId': None,
                'dateOfDeath': date_of_death,
                'individualCode': None,
                'firstName': first_name,
                'middleName': fake.first_name() if random.random() > 0.5 else None,
                'lastName': fake.last_name(),
                'ageYears': age_years,
                'ageMonths': age_months,
                'ageDays': age_days,
                'sex': sex,
                'comments': random.choice(['Stillbirth', 'Neonate death', 'Early infant death'])
            }
    
    def generate_all(self):
        """Generate all death records"""
        deaths = []
        total_members = len(self.members)
        num_deaths = int(total_members * DEATH_RATE_PERCENTAGE)
        
        # Focus on neonates and elderly
        # Sort members by age
        members_by_age = sorted(
            self.members,
            key=lambda m: m['ageYears'] * 365 + m['ageMonths'] * 30 + m['ageDays']
        )
        
        # Select deaths: 40% neonates (0-1 month), 30% elderly (60+), 20% infants (1-12 months), 10% other
        neonate_count = int(num_deaths * 0.4)
        elderly_count = int(num_deaths * 0.3)
        infant_count = int(num_deaths * 0.2)
        other_count = num_deaths - neonate_count - elderly_count - infant_count
        
        # Select neonates (age < 30 days)
        neonates = [m for m in members_by_age if m['ageDays'] < 30 and m['ageMonths'] == 0 and m['ageYears'] == 0]
        selected_neonates = random.sample(neonates, min(neonate_count, len(neonates)))
        
        # Select elderly (60+ years)
        elderly = [m for m in members_by_age if m['ageYears'] >= 60]
        selected_elderly = random.sample(elderly, min(elderly_count, len(elderly)))
        
        # Select infants (1-12 months)
        infants = [m for m in members_by_age if 30 <= m['ageDays'] < 365 and m['ageYears'] == 0]
        selected_infants = random.sample(infants, min(infant_count, len(infants)))
        
        # Select others
        others = [m for m in members_by_age if m not in selected_neonates + selected_elderly + selected_infants]
        selected_others = random.sample(others, min(other_count, len(others)))
        
        # Generate death records for selected members
        for member in selected_neonates + selected_elderly + selected_infants + selected_others:
            death = self.generate_death_record(member=member)
            death['createdAt'] = datetime.now()
            deaths.append(death)
            self.death_counter += 1
        
        # Generate some stillbirths (2-5% of deaths)
        num_stillbirths = max(1, int(num_deaths * 0.03))
        households_without_deaths = [h for h in self.households if h['id'] not in [d['householdId'] for d in deaths]]
        
        for _ in range(min(num_stillbirths, len(households_without_deaths))):
            household = random.choice(households_without_deaths)
            death = self.generate_death_record(household_id=household['id'])
            death['createdAt'] = datetime.now()
            deaths.append(death)
            self.death_counter += 1
        
        return deaths


def generate_all_data():
    """Generate all synthetic data"""
    print("Generating households...")
    household_gen = HouseholdGenerator()
    households = household_gen.generate_all(NUM_HOUSEHOLDS)
    
    print("Generating household members...")
    member_gen = MemberGenerator(households)
    members = member_gen.generate_all()
    
    print("Generating health assessments...")
    assessment_gen = HealthAssessmentGenerator(members, households)
    assessments = assessment_gen.generate_all()
    
    print("Generating death records...")
    death_gen = DeathRecordGenerator(members, households)
    deaths = death_gen.generate_all()
    
    print(f"Generated {len(households)} households, {len(members)} members, "
          f"{len(assessments)} assessments, {len(deaths)} death records")
    
    return households, members, assessments, deaths

