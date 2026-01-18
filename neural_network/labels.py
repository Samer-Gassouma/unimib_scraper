"""
Profile Key Definitions

All possible output labels for the neural network.
Each label corresponds to a field in the applicant profile.
"""

# All profile keys the NN can predict
PROFILE_KEYS = [
    # Special
    "UNKNOWN",  # For fields that don't match any profile key
    "SKIP",     # For fields that should be skipped (buttons, etc.)
    
    # Personal Data
    "personal.first_name",
    "personal.last_name",
    "personal.full_name",
    "personal.gender",
    "personal.date_of_birth",
    "personal.place_of_birth",
    "personal.country_of_birth",
    "personal.nationality",
    "personal.second_nationality",
    "personal.marital_status",
    
    # Passport/Documents
    "passport.passport_number",
    "passport.passport_issue_date",
    "passport.passport_expiry_date",
    "passport.passport_issuing_country",
    "passport.passport_issuing_authority",
    "passport.national_id_number",
    "passport.tax_code",
    
    # Contact Information
    "contact.email",
    "contact.phone_country_code",
    "contact.phone_number",
    "contact.alternative_phone",
    "contact.current_address_street",
    "contact.current_address_city",
    "contact.current_address_postal_code",
    "contact.current_address_country",
    "contact.current_address_region",
    "contact.permanent_address_street",
    "contact.permanent_address_city",
    "contact.permanent_address_country",
    "contact.permanent_address_postal_code",
    
    # Education - High School
    "education.highest_qualification",
    "education.high_school_name",
    "education.high_school_city",
    "education.high_school_country",
    "education.high_school_graduation_date",
    "education.high_school_graduation_year",
    "education.high_school_gpa",
    "education.high_school_diploma_type",
    
    # Education - University
    "education.university_name",
    "education.university_city",
    "education.university_country",
    "education.university_degree",
    "education.university_field_of_study",
    "education.university_start_date",
    "education.university_graduation_date",
    "education.university_graduation_year",
    "education.university_gpa",
    "education.university_gpa_scale",
    "education.thesis_title",
    "education.credits_earned",
    "education.study_language",
    
    # Home University
    "home_university.sending_institution_name",
    "home_university.sending_institution_code",
    "home_university.sending_institution_country",
    "home_university.sending_institution_city",
    "home_university.sending_institution_contact",
    "home_university.academic_coordinator_name",
    "home_university.current_study_level",
    "home_university.current_year_of_study",
    "home_university.expected_graduation_date",
    
    # Language Skills
    "languages.native_language",
    "languages.english_level",
    "languages.english_reading",
    "languages.english_writing",
    "languages.english_speaking",
    "languages.english_listening",
    "languages.english_certificate_type",
    "languages.english_certificate_score",
    "languages.english_certificate_date",
    "languages.italian_level",
    "languages.italian_reading",
    "languages.italian_writing",
    "languages.italian_speaking",
    "languages.italian_listening",
    "languages.french_level",
    "languages.other_languages",
    "languages.study_experience",
    "languages.language_test_info",
    
    # Study Program
    "study_program.program_choice_1",
    "study_program.program_choice_2",
    "study_program.program_choice_3",
    "study_program.mobility_type",
    "study_program.mobility_period",
    "study_program.start_semester",
    "study_program.study_duration",
    "study_program.academic_year",
    
    # Employment
    "employment.employment_status",
    "employment.employer_name",
    "employment.job_title",
    "employment.employment_start_date",
    "employment.employment_end_date",
    "employment.work_experience_years",
    "employment.job_description",
    
    # Visa/Immigration
    "visa.visa_required",
    "visa.visa_type",
    "visa.current_visa_status",
    "visa.residence_permit",
    "visa.residence_permit_type",
    "visa.residence_permit_expiry",
    "visa.entry_date",
    "visa.stay_duration",
    "visa.application_center",
    
    # Additional Info
    "additional.disability",
    "additional.disability_details",
    "additional.dietary_requirements",
    "additional.medical_conditions",
    "additional.emergency_contact_name",
    "additional.emergency_contact_relation",
    "additional.emergency_contact_phone",
    "additional.emergency_contact_email",
    "additional.motivation_statement",
    "additional.research_interests",
    "additional.extracurricular_activities",
    "additional.achievements",
    "additional.publications",
    "additional.information_source",
    "additional.additional_requests",
]

# Create mappings
KEY_TO_IDX = {key: idx for idx, key in enumerate(PROFILE_KEYS)}
IDX_TO_KEY = {idx: key for idx, key in enumerate(PROFILE_KEYS)}

NUM_CLASSES = len(PROFILE_KEYS)

# Semantic groupings for context-aware training
SECTION_GROUPS = {
    "personal": [k for k in PROFILE_KEYS if k.startswith("personal.")],
    "passport": [k for k in PROFILE_KEYS if k.startswith("passport.")],
    "contact": [k for k in PROFILE_KEYS if k.startswith("contact.")],
    "education": [k for k in PROFILE_KEYS if k.startswith("education.")],
    "home_university": [k for k in PROFILE_KEYS if k.startswith("home_university.")],
    "languages": [k for k in PROFILE_KEYS if k.startswith("languages.")],
    "study_program": [k for k in PROFILE_KEYS if k.startswith("study_program.")],
    "employment": [k for k in PROFILE_KEYS if k.startswith("employment.")],
    "visa": [k for k in PROFILE_KEYS if k.startswith("visa.")],
    "additional": [k for k in PROFILE_KEYS if k.startswith("additional.")],
}


def get_section_for_key(key: str) -> str:
    """Get the section name for a profile key"""
    if "." in key:
        return key.split(".")[0]
    return "unknown"

