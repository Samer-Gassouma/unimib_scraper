"""
Data Collector for Training Data

Scrapes form fields from the application and saves them for labeling.
Also provides synthetic data generation for initial training.
"""

import json
import os
import re
import random
from typing import List, Dict, Any, Optional
from datetime import datetime
from dataclasses import dataclass, asdict

from .labels import PROFILE_KEYS, KEY_TO_IDX


@dataclass
class FieldSample:
    """A single training sample"""
    context: str          # The text context from the DOM
    label: str            # The profile key (e.g., "personal.first_name")
    section: str          # The form section (e.g., "Profile", "Education")
    field_type: str       # Input type (text, dropdown, date, etc.)
    source: str           # "scraped" or "synthetic"
    timestamp: str = ""
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict:
        return asdict(self)


class FieldDataCollector:
    """
    Collects and manages training data for the field classifier.
    
    Features:
    - Scrape real form fields from the application
    - Generate synthetic training data
    - Save/load datasets
    - Export for labeling
    """
    
    # Synthetic data templates for each profile key
    SYNTHETIC_TEMPLATES = {
        "personal.first_name": [
            "First name", "Given name", "Forename", "Nome", "First Name *",
            "Applicant first name", "Your first name", "First name (as in passport)"
        ],
        "personal.last_name": [
            "Last name", "Family name", "Surname", "Cognome", "Last Name *",
            "Applicant surname", "Your last name", "Family name (as in passport)"
        ],
        "personal.full_name": [
            "Full name", "Name", "Complete name", "Applicant name",
            "Your name", "Full legal name", "Name as it appears on passport"
        ],
        "personal.gender": [
            "Gender", "Sex", "Sesso", "Gender *", "Male/Female",
            "Select gender", "Your gender"
        ],
        "personal.date_of_birth": [
            "Date of birth", "Birthday", "Birth date", "DOB", "Data di nascita",
            "Date of Birth *", "Born on", "Birthdate", "When were you born"
        ],
        "personal.place_of_birth": [
            "Place of birth", "Birth place", "City of birth", "Birthplace",
            "Luogo di nascita", "Where were you born", "Born in (city)"
        ],
        "personal.country_of_birth": [
            "Country of birth", "Birth country", "Nation of birth",
            "Paese di nascita", "Country where you were born"
        ],
        "personal.nationality": [
            "Nationality", "Citizenship", "Citizen of", "Nazionalità",
            "Your nationality", "Country of citizenship"
        ],
        "passport.passport_number": [
            "Passport number", "Passport no.", "Travel document number",
            "Numero passaporto", "Document number", "Passport #"
        ],
        "passport.passport_issue_date": [
            "Passport issue date", "Issue date", "Date of issue",
            "Data rilascio", "When was passport issued", "Issued on"
        ],
        "passport.passport_expiry_date": [
            "Passport expiry date", "Expiry date", "Expiration date",
            "Valid until", "Data scadenza", "Passport valid until"
        ],
        "passport.passport_issuing_country": [
            "Issuing country", "Country of issue", "Passport issued by",
            "Paese rilascio", "Which country issued your passport"
        ],
        "contact.email": [
            "Email", "Email address", "E-mail", "Indirizzo email",
            "Your email", "Contact email", "Email *"
        ],
        "contact.phone_number": [
            "Phone number", "Telephone", "Mobile", "Cell phone", "Telefono",
            "Phone", "Mobile number", "Contact number", "Tel"
        ],
        "contact.current_address_street": [
            "Street address", "Address", "Street", "Via", "Indirizzo",
            "Current address", "Home address", "Residential address"
        ],
        "contact.current_address_city": [
            "City", "Town", "Città", "Current city", "City of residence"
        ],
        "contact.current_address_postal_code": [
            "Postal code", "ZIP code", "Postcode", "CAP", "ZIP",
            "Post code", "Postal/ZIP code"
        ],
        "contact.current_address_country": [
            "Country", "Nation", "Paese", "Country of residence",
            "Current country"
        ],
        "education.high_school_name": [
            "High school name", "Secondary school", "Liceo", "School name",
            "Name of high school", "Secondary school name"
        ],
        "education.high_school_graduation_year": [
            "High school graduation year", "Year of graduation",
            "Graduation year (secondary)", "When did you graduate high school"
        ],
        "education.university_name": [
            "University name", "Institution name", "College name", "Università",
            "Name of university", "Higher education institution"
        ],
        "education.university_degree": [
            "Degree", "Qualification", "Degree type", "Laurea",
            "Type of degree", "Academic degree"
        ],
        "education.university_field_of_study": [
            "Field of study", "Major", "Discipline", "Study field",
            "Area of study", "Subject", "Course of study"
        ],
        "education.university_graduation_year": [
            "Graduation year", "Year of degree", "University graduation year",
            "When did you graduate", "Degree year"
        ],
        "education.university_gpa": [
            "GPA", "Grade point average", "Academic grade", "Final grade",
            "Voto di laurea", "University grade", "Cumulative GPA"
        ],
        "languages.native_language": [
            "Native language", "Mother tongue", "First language", "Lingua madre",
            "Primary language", "Native tongue"
        ],
        "languages.english_level": [
            "English level", "English proficiency", "Level of English",
            "Inglese", "English language level", "How well do you speak English"
        ],
        "languages.english_certificate_type": [
            "English certificate", "English test", "Language certificate",
            "Certificato inglese", "IELTS/TOEFL", "English proficiency test"
        ],
        "languages.english_certificate_score": [
            "English score", "IELTS score", "TOEFL score", "Test score",
            "Certificate score", "English test score"
        ],
        "languages.italian_level": [
            "Italian level", "Italian proficiency", "Level of Italian",
            "Italiano", "How well do you speak Italian"
        ],
        "home_university.sending_institution_name": [
            "Sending institution", "Home institution", "Origin university",
            "Current university", "Home university name"
        ],
        "home_university.current_study_level": [
            "Current study level", "Level of study", "Study cycle",
            "Academic level", "Degree level currently enrolled"
        ],
        "home_university.current_year_of_study": [
            "Year of study", "Study year", "Current year",
            "Which year are you in"
        ],
        "employment.employment_status": [
            "Employment status", "Current employment", "Work status",
            "Stato occupazionale", "Are you employed"
        ],
        "visa.visa_required": [
            "Visa required", "Need visa", "Do you require a visa",
            "Visto necessario", "Will you need a visa"
        ],
        "additional.emergency_contact_name": [
            "Emergency contact name", "Emergency contact", "Contatto emergenza",
            "Person to contact in emergency"
        ],
        "additional.emergency_contact_phone": [
            "Emergency contact phone", "Emergency phone", "Emergency telephone",
            "Phone number for emergency contact"
        ],
    }
    
    def __init__(self, data_dir: str = "training_data"):
        """Initialize the data collector"""
        self.data_dir = data_dir
        self.samples: List[FieldSample] = []
        os.makedirs(data_dir, exist_ok=True)
    
    def add_scraped_sample(
        self,
        context: str,
        label: str,
        section: str = "",
        field_type: str = "text"
    ):
        """Add a scraped sample from the form"""
        sample = FieldSample(
            context=context,
            label=label,
            section=section,
            field_type=field_type,
            source="scraped"
        )
        self.samples.append(sample)
    
    def generate_synthetic_data(self, samples_per_key: int = 20) -> int:
        """
        Generate synthetic training data using templates.
        
        Args:
            samples_per_key: Number of samples to generate per profile key
            
        Returns:
            Number of samples generated
        """
        count = 0
        
        for key, templates in self.SYNTHETIC_TEMPLATES.items():
            for _ in range(samples_per_key):
                # Pick a template
                template = random.choice(templates)
                
                # Add variations
                context = self._add_variation(template)
                
                sample = FieldSample(
                    context=context,
                    label=key,
                    section=key.split(".")[0] if "." in key else "",
                    field_type=self._infer_field_type(key),
                    source="synthetic"
                )
                self.samples.append(sample)
                count += 1
        
        # Add UNKNOWN samples
        unknown_contexts = [
            "Submit", "Save", "Cancel", "Next", "Previous",
            "Upload file", "Download", "Print", "Help",
            "Terms and conditions", "Privacy policy", "Accept",
            "Required", "Optional", "Please fill", "Select one"
        ]
        for ctx in unknown_contexts:
            for _ in range(samples_per_key // 2):
                sample = FieldSample(
                    context=self._add_variation(ctx),
                    label="UNKNOWN",
                    section="",
                    field_type="button",
                    source="synthetic"
                )
                self.samples.append(sample)
                count += 1
        
        return count
    
    def _add_variation(self, text: str) -> str:
        """Add random variations to text for data augmentation"""
        variations = [
            lambda t: t,  # Original
            lambda t: t.lower(),  # Lowercase
            lambda t: t.upper(),  # Uppercase
            lambda t: t + " *",  # Required marker
            lambda t: t + ":",  # Colon
            lambda t: "Enter " + t.lower(),  # Prefix
            lambda t: t + " (required)",  # Suffix
            lambda t: re.sub(r'_', ' ', t),  # Replace underscores
            lambda t: t.replace(" ", "_"),  # Add underscores
        ]
        
        variation = random.choice(variations)
        return variation(text)
    
    def _infer_field_type(self, key: str) -> str:
        """Infer the field type from the key"""
        key_lower = key.lower()
        
        if "date" in key_lower or "birth" in key_lower or "expiry" in key_lower:
            return "date"
        if "country" in key_lower or "nationality" in key_lower or "gender" in key_lower:
            return "dropdown"
        if "level" in key_lower or "status" in key_lower or "type" in key_lower:
            return "dropdown"
        if "email" in key_lower:
            return "email"
        if "phone" in key_lower or "telephone" in key_lower:
            return "phone"
        if "statement" in key_lower or "description" in key_lower:
            return "textarea"
        
        return "text"
    
    def save(self, filename: str = "training_data.json"):
        """Save samples to JSON file"""
        filepath = os.path.join(self.data_dir, filename)
        data = [s.to_dict() for s in self.samples]
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"Saved {len(self.samples)} samples to {filepath}")
        return filepath
    
    def load(self, filename: str = "training_data.json"):
        """Load samples from JSON file"""
        filepath = os.path.join(self.data_dir, filename)
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.samples = [FieldSample(**d) for d in data]
        print(f"Loaded {len(self.samples)} samples from {filepath}")
        return len(self.samples)
    
    def export_for_labeling(self, filename: str = "unlabeled_fields.json"):
        """Export scraped samples for manual labeling"""
        unlabeled = [s for s in self.samples if s.source == "scraped" and s.label == "UNKNOWN"]
        
        filepath = os.path.join(self.data_dir, filename)
        data = [{"context": s.context, "label": "", "section": s.section} for s in unlabeled]
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"Exported {len(data)} unlabeled samples to {filepath}")
        return filepath
    
    def import_labeled(self, filename: str = "labeled_fields.json"):
        """Import manually labeled samples"""
        filepath = os.path.join(self.data_dir, filename)
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        count = 0
        for item in data:
            if item.get("label") and item["label"] in PROFILE_KEYS:
                sample = FieldSample(
                    context=item["context"],
                    label=item["label"],
                    section=item.get("section", ""),
                    field_type=item.get("field_type", "text"),
                    source="labeled"
                )
                self.samples.append(sample)
                count += 1
        
        print(f"Imported {count} labeled samples")
        return count
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the collected data"""
        stats = {
            "total_samples": len(self.samples),
            "by_source": {},
            "by_label": {},
            "by_section": {}
        }
        
        for sample in self.samples:
            # By source
            stats["by_source"][sample.source] = stats["by_source"].get(sample.source, 0) + 1
            
            # By label
            stats["by_label"][sample.label] = stats["by_label"].get(sample.label, 0) + 1
            
            # By section
            if sample.section:
                stats["by_section"][sample.section] = stats["by_section"].get(sample.section, 0) + 1
        
        return stats

