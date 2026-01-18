#!/usr/bin/env python3
"""
Auto-Labeler for Scraped Form Data

Uses heuristics and fuzzy matching to automatically label form fields.
Then allows manual review and correction.
"""

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from difflib import SequenceMatcher

from labels import PROFILE_KEYS, KEY_TO_IDX


class AutoLabeler:
    """
    Automatically labels form fields based on heuristics and fuzzy matching.
    """
    
    # Comprehensive keyword mappings
    LABEL_PATTERNS = {
        # Personal Information
        'personal.first_name': [
            r'\bfirst\s*name\b', r'\bgiven\s*name\b', r'\bforename\b',
            r'\bnome\b', r'\bprenom\b', r'\bnombre\b'
        ],
        'personal.last_name': [
            r'\blast\s*name\b', r'\bfamily\s*name\b', r'\bsurname\b',
            r'\bcognome\b', r'\bnom\b', r'\bapellido\b'
        ],
        'personal.full_name': [
            r'\bfull\s*name\b', r'\bcomplete\s*name\b', r'\blegal\s*name\b',
            r'\bname\s*as\s*in\s*passport\b'
        ],
        'personal.gender': [
            r'\bgender\b', r'\bsex\b', r'\bsesso\b', r'\bmale.?female\b'
        ],
        'personal.date_of_birth': [
            r'\bdate\s*(of)?\s*birth\b', r'\bbirth\s*date\b', r'\bdob\b',
            r'\bdata\s*(di)?\s*nascita\b', r'\bbirthday\b', r'\bborn\s*on\b'
        ],
        'personal.place_of_birth': [
            r'\bplace\s*(of)?\s*birth\b', r'\bbirth\s*place\b',
            r'\bluogo\s*(di)?\s*nascita\b', r'\bborn\s*in\b', r'\bbirth\s*city\b'
        ],
        'personal.country_of_birth': [
            r'\bcountry\s*(of)?\s*birth\b', r'\bbirth\s*country\b',
            r'\bpaese\s*(di)?\s*nascita\b', r'\bnation\s*(of)?\s*birth\b'
        ],
        'personal.nationality': [
            r'\bnationality\b', r'\bcitizenship\b', r'\bnazionalità\b',
            r'\bcitizen\s*of\b'
        ],
        'personal.second_nationality': [
            r'\bsecond\s*nationality\b', r'\bdual\s*citizenship\b',
            r'\bother\s*nationality\b'
        ],
        'personal.marital_status': [
            r'\bmarital\s*status\b', r'\bmarried\b', r'\bsingle\b',
            r'\bstato\s*civile\b'
        ],
        
        # Passport & Documents
        'passport.passport_number': [
            r'\bpassport\s*(number|no\.?|#)\b', r'\btravel\s*document\s*(number|no\.?)\b',
            r'\bnumero\s*passaporto\b', r'\bdocument\s*number\b'
        ],
        'passport.passport_issue_date': [
            r'\b(passport\s*)?(issue|issued)\s*date\b', r'\bdata\s*rilascio\b',
            r'\bwhen\s*(was\s*)?(it\s*)?issued\b', r'\bissued\s*on\b'
        ],
        'passport.passport_expiry_date': [
            r'\b(passport\s*)?(expiry|expiration|valid\s*until)\s*date\b',
            r'\bdata\s*scadenza\b', r'\bvalid\s*(until|through)\b',
            r'\bexpires?\b'
        ],
        'passport.passport_issuing_country': [
            r'\bissuing\s*country\b', r'\bcountry\s*(of)?\s*issue\b',
            r'\bpaese\s*rilascio\b', r'\bissued\s*by\s*\(country\)\b'
        ],
        'passport.passport_issuing_authority': [
            r'\bissuing\s*authority\b', r'\bissued\s*by\b', r'\bauthority\b'
        ],
        'passport.national_id_number': [
            r'\bnational\s*id\b', r'\bid\s*number\b', r'\bcodice\s*fiscale\b',
            r'\btax\s*id\b'
        ],
        
        # Contact Information
        'contact.email': [
            r'\bemail\b', r'\be-mail\b', r'\bmail\b', r'\bindirizzo\s*email\b'
        ],
        'contact.phone_number': [
            r'\bphone\b', r'\btelephone\b', r'\bmobile\b', r'\bcell\b',
            r'\btel\b', r'\btelefono\b', r'\bcontact\s*number\b'
        ],
        'contact.phone_country_code': [
            r'\bcountry\s*code\b', r'\bphone\s*prefix\b', r'\bdialing\s*code\b'
        ],
        'contact.current_address_street': [
            r'\bstreet\s*(address)?\b', r'\baddress\s*(line\s*1)?\b',
            r'\bvia\b', r'\bindirizzo\b', r'\bresidential\s*address\b',
            r'\bcurrent\s*address\b', r'\bhome\s*address\b'
        ],
        'contact.current_address_city': [
            r'\bcity\b', r'\btown\b', r'\bcittà\b', r'\bmunicipality\b',
            r'\bcurrent\s*city\b', r'\bcity\s*of\s*residence\b'
        ],
        'contact.current_address_postal_code': [
            r'\bpostal\s*code\b', r'\bzip\s*code\b', r'\bpostcode\b',
            r'\bcap\b', r'\bzip\b'
        ],
        'contact.current_address_country': [
            r'\bcountry\s*(of\s*residence)?\b', r'\bnation\b', r'\bpaese\b',
            r'\bcurrent\s*country\b', r'\bresidence\s*country\b'
        ],
        'contact.current_address_region': [
            r'\bregion\b', r'\bprovince\b', r'\bstate\b', r'\bregione\b',
            r'\bprovincia\b'
        ],
        
        # Education - High School
        'education.high_school_name': [
            r'\bhigh\s*school\s*(name)?\b', r'\bsecondary\s*school\b',
            r'\bliceo\b', r'\bschool\s*name\b', r'\bistituto\b'
        ],
        'education.high_school_city': [
            r'\bhigh\s*school\s*city\b', r'\bschool\s*city\b',
            r'\bschool\s*location\b'
        ],
        'education.high_school_country': [
            r'\bhigh\s*school\s*country\b', r'\bschool\s*country\b'
        ],
        'education.high_school_graduation_date': [
            r'\bhigh\s*school\s*graduation\s*date\b',
            r'\bsecondary\s*graduation\b'
        ],
        'education.high_school_graduation_year': [
            r'\bgraduation\s*year\s*\(high\s*school\)\b',
            r'\bhigh\s*school\s*(graduation\s*)?year\b',
            r'\byear\s*of\s*diploma\b', r'\banno\s*diploma\b'
        ],
        'education.high_school_gpa': [
            r'\bhigh\s*school\s*(gpa|grade)\b', r'\bdiploma\s*grade\b',
            r'\bvoto\s*diploma\b'
        ],
        'education.high_school_diploma_type': [
            r'\bdiploma\s*type\b', r'\btype\s*of\s*diploma\b',
            r'\bhigh\s*school\s*type\b'
        ],
        
        # Education - University
        'education.university_name': [
            r'\buniversity\s*(name)?\b', r'\bcollege\s*(name)?\b',
            r'\buniversità\b', r'\binstitution\s*(name)?\b',
            r'\bhigher\s*education\s*institution\b'
        ],
        'education.university_city': [
            r'\buniversity\s*city\b', r'\binstitution\s*city\b'
        ],
        'education.university_country': [
            r'\buniversity\s*country\b', r'\binstitution\s*country\b'
        ],
        'education.university_degree': [
            r'\bdegree\s*(type|title)?\b', r'\bqualification\b',
            r'\blaurea\b', r'\bacademic\s*degree\b'
        ],
        'education.university_field_of_study': [
            r'\bfield\s*of\s*study\b', r'\bmajor\b', r'\bdiscipline\b',
            r'\bstudy\s*field\b', r'\bsubject\b', r'\bcourse\s*of\s*study\b',
            r'\barea\s*of\s*study\b', r'\bspecialization\b'
        ],
        'education.university_start_date': [
            r'\buniversity\s*start\b', r'\bstart\s*of\s*studies\b',
            r'\benrollment\s*date\b', r'\bstarted\s*studying\b'
        ],
        'education.university_graduation_date': [
            r'\buniversity\s*graduation\s*date\b', r'\bgraduation\s*date\b',
            r'\bdata\s*laurea\b', r'\bdegree\s*date\b'
        ],
        'education.university_graduation_year': [
            r'\buniversity\s*graduation\s*year\b', r'\byear\s*of\s*graduation\b',
            r'\bgraduation\s*year\b', r'\banno\s*laurea\b'
        ],
        'education.university_gpa': [
            r'\bgpa\b', r'\bgrade\s*point\s*average\b', r'\bfinal\s*grade\b',
            r'\buniversity\s*grade\b', r'\bvoto\s*(di\s*)?laurea\b',
            r'\bacademic\s*grade\b', r'\bcumulative\s*gpa\b'
        ],
        'education.university_gpa_scale': [
            r'\bgpa\s*scale\b', r'\bgrading\s*scale\b', r'\bout\s*of\b'
        ],
        'education.thesis_title': [
            r'\bthesis\s*title\b', r'\bdissertation\b', r'\btesi\b'
        ],
        'education.credits_earned': [
            r'\bcredits\s*earned\b', r'\bects\b', r'\bcfu\b'
        ],
        
        # Home University / Exchange
        'home_university.sending_institution_name': [
            r'\bsending\s*institution\b', r'\bhome\s*institution\b',
            r'\bhome\s*university\b', r'\borigin\s*university\b',
            r'\bcurrent\s*university\b'
        ],
        'home_university.sending_institution_code': [
            r'\binstitution\s*code\b', r'\berasmus\s*code\b'
        ],
        'home_university.sending_institution_country': [
            r'\bsending\s*institution\s*country\b', r'\bhome\s*institution\s*country\b'
        ],
        'home_university.academic_coordinator_name': [
            r'\bcoordinator\s*name\b', r'\bacademic\s*coordinator\b',
            r'\bsupervisor\b'
        ],
        'home_university.current_study_level': [
            r'\bcurrent\s*study\s*level\b', r'\blevel\s*of\s*study\b',
            r'\bstudy\s*cycle\b', r'\bacademic\s*level\b',
            r'\bbachelor|master|phd|doctorate\b'
        ],
        'home_university.current_year_of_study': [
            r'\byear\s*of\s*study\b', r'\bstudy\s*year\b', r'\bcurrent\s*year\b',
            r'\bwhich\s*year\b'
        ],
        'home_university.expected_graduation_date': [
            r'\bexpected\s*graduation\b', r'\bplanned\s*graduation\b'
        ],
        
        # Languages
        'languages.native_language': [
            r'\bnative\s*language\b', r'\bmother\s*tongue\b',
            r'\bfirst\s*language\b', r'\blingua\s*madre\b'
        ],
        'languages.english_level': [
            r'\benglish\s*(language\s*)?(level|proficiency)\b',
            r'\blevel\s*of\s*english\b', r'\benglish\s*skills\b'
        ],
        'languages.english_reading': [
            r'\benglish\s*reading\b', r'\breading\s*\(english\)\b'
        ],
        'languages.english_writing': [
            r'\benglish\s*writing\b', r'\bwriting\s*\(english\)\b'
        ],
        'languages.english_speaking': [
            r'\benglish\s*speaking\b', r'\bspeaking\s*\(english\)\b'
        ],
        'languages.english_listening': [
            r'\benglish\s*listening\b', r'\blistening\s*\(english\)\b'
        ],
        'languages.english_certificate_type': [
            r'\benglish\s*certificate\b', r'\bielts\b', r'\btoefl\b',
            r'\bcambridge\b', r'\blanguage\s*certificate\b'
        ],
        'languages.english_certificate_score': [
            r'\benglish\s*score\b', r'\bielts\s*score\b', r'\btoefl\s*score\b',
            r'\bcertificate\s*score\b'
        ],
        'languages.english_certificate_date': [
            r'\bcertificate\s*date\b', r'\btest\s*date\b'
        ],
        'languages.italian_level': [
            r'\bitalian\s*(language\s*)?(level|proficiency)\b',
            r'\blevel\s*of\s*italian\b', r'\bitaliano\b'
        ],
        'languages.french_level': [
            r'\bfrench\s*(language\s*)?(level|proficiency)\b',
            r'\bfrançais\b'
        ],
        
        # Study Program
        'study_program.program_choice_1': [
            r'\bprogram\s*choice\s*1\b', r'\bfirst\s*choice\b',
            r'\bprimary\s*program\b'
        ],
        'study_program.program_choice_2': [
            r'\bprogram\s*choice\s*2\b', r'\bsecond\s*choice\b'
        ],
        'study_program.mobility_type': [
            r'\bmobility\s*type\b', r'\bexchange\s*type\b'
        ],
        'study_program.mobility_period': [
            r'\bmobility\s*period\b', r'\bexchange\s*period\b'
        ],
        'study_program.start_semester': [
            r'\bstart\s*semester\b', r'\bsemester\b', r'\bterm\b'
        ],
        'study_program.study_duration': [
            r'\bduration\b', r'\bstudy\s*duration\b', r'\bhow\s*long\b'
        ],
        'study_program.academic_year': [
            r'\bacademic\s*year\b', r'\byear\s*of\s*study\b'
        ],
        
        # Employment
        'employment.employment_status': [
            r'\bemployment\s*status\b', r'\bwork\s*status\b',
            r'\bcurrently\s*employed\b'
        ],
        'employment.employer_name': [
            r'\bemployer\s*(name)?\b', r'\bcompany\s*(name)?\b'
        ],
        'employment.job_title': [
            r'\bjob\s*title\b', r'\bposition\b', r'\brole\b'
        ],
        'employment.work_experience_years': [
            r'\bwork\s*experience\b', r'\byears\s*of\s*experience\b'
        ],
        
        # Visa
        'visa.visa_required': [
            r'\bvisa\s*required\b', r'\bneed\s*visa\b', r'\brequire\s*visa\b'
        ],
        'visa.visa_type': [
            r'\bvisa\s*type\b', r'\btype\s*of\s*visa\b'
        ],
        'visa.residence_permit': [
            r'\bresidence\s*permit\b', r'\bpermesso\s*soggiorno\b'
        ],
        
        # Additional
        'additional.emergency_contact_name': [
            r'\bemergency\s*contact\s*(name)?\b', r'\bcontatto\s*emergenza\b'
        ],
        'additional.emergency_contact_phone': [
            r'\bemergency\s*contact\s*phone\b', r'\bemergency\s*phone\b'
        ],
        'additional.emergency_contact_relation': [
            r'\brelationship\b', r'\brelation\s*to\s*applicant\b'
        ],
        'additional.disability': [
            r'\bdisability\b', r'\bspecial\s*needs\b', r'\bdisabilità\b'
        ],
        'additional.dietary_requirements': [
            r'\bdietary\b', r'\bfood\s*requirements\b', r'\ballergies\b'
        ],
        'additional.motivation_statement': [
            r'\bmotivation\b', r'\bpersonal\s*statement\b', r'\bstatement\s*of\s*purpose\b'
        ],
        
        # Skip/Unknown
        'SKIP': [
            r'\bsubmit\b', r'\bsave\b', r'\bcancel\b', r'\bnext\b',
            r'\bprevious\b', r'\bback\b', r'\breset\b', r'\bclear\b',
            r'\bupload\b', r'\bdownload\b', r'\bprint\b'
        ],
    }
    
    def __init__(self):
        self.stats = {
            'total': 0,
            'auto_labeled': 0,
            'needs_review': 0,
            'skipped': 0
        }
    
    def label_field(self, field: Dict) -> Tuple[str, float]:
        """
        Label a single field using heuristics.
        
        Returns:
            (label, confidence) tuple
        """
        context = field.get('context', '')
        label_text = field.get('label', '')
        name = field.get('name', '')
        placeholder = field.get('placeholder', '')
        
        # Build search text
        search_text = f"{context} {label_text} {name} {placeholder}".lower()
        
        best_match = None
        best_score = 0
        
        # Check patterns
        for profile_key, patterns in self.LABEL_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, search_text, re.IGNORECASE):
                    # Calculate match score
                    score = len(re.findall(pattern, search_text, re.IGNORECASE))
                    if score > best_score:
                        best_score = score
                        best_match = profile_key
        
        if best_match:
            confidence = min(0.95, 0.5 + best_score * 0.15)
            return best_match, confidence
        
        # Fuzzy match against profile keys
        best_fuzzy = None
        best_fuzzy_score = 0
        
        for profile_key in PROFILE_KEYS:
            key_words = profile_key.replace('.', ' ').replace('_', ' ')
            score = SequenceMatcher(None, search_text, key_words).ratio()
            if score > best_fuzzy_score and score > 0.4:
                best_fuzzy_score = score
                best_fuzzy = profile_key
        
        if best_fuzzy:
            return best_fuzzy, best_fuzzy_score * 0.7  # Lower confidence for fuzzy
        
        return 'UNKNOWN', 0.1
    
    def auto_label_file(self, input_path: str, output_path: str = None) -> Dict:
        """
        Auto-label all fields in a file.
        
        Args:
            input_path: Path to to_label.json
            output_path: Path to save labeled data
            
        Returns:
            Statistics dict
        """
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        fields = data.get('fields', [])
        self.stats['total'] = len(fields)
        
        labeled_fields = []
        
        for field in fields:
            label, confidence = self.label_field(field)
            
            field['auto_label'] = label
            field['confidence'] = confidence
            
            if confidence >= 0.7:
                field['final_key'] = label
                self.stats['auto_labeled'] += 1
            elif label == 'SKIP':
                field['final_key'] = 'SKIP'
                self.stats['skipped'] += 1
            else:
                field['final_key'] = ''  # Needs manual review
                self.stats['needs_review'] += 1
            
            labeled_fields.append(field)
        
        output_data = {
            'total': len(labeled_fields),
            'auto_labeled': self.stats['auto_labeled'],
            'needs_review': self.stats['needs_review'],
            'fields': labeled_fields
        }
        
        # Save
        if output_path is None:
            output_path = input_path.replace('.json', '_labeled.json')
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Auto-labeled {self.stats['auto_labeled']}/{self.stats['total']} fields")
        print(f"  Needs review: {self.stats['needs_review']}")
        print(f"  Saved to: {output_path}")
        
        return self.stats
    
    def interactive_review(self, file_path: str):
        """Interactive CLI for reviewing and correcting labels"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        fields = data.get('fields', [])
        
        # Filter fields needing review
        to_review = [f for f in fields if not f.get('final_key') or f.get('confidence', 0) < 0.7]
        
        print(f"\n{'='*60}")
        print(f"INTERACTIVE LABEL REVIEW")
        print(f"{'='*60}")
        print(f"Fields to review: {len(to_review)}")
        print("\nCommands: Enter number to select, 's' to skip, 'q' to quit")
        print("-" * 60)
        
        # Show available labels grouped
        print("\nAvailable labels (use number or type key):")
        for i, key in enumerate(PROFILE_KEYS[:30]):  # Show first 30
            print(f"  {i:3d}. {key}")
        print(f"  ... and {len(PROFILE_KEYS)-30} more")
        print("-" * 60)
        
        for i, field in enumerate(to_review):
            print(f"\n[{i+1}/{len(to_review)}] Field:")
            print(f"  Context: {field.get('context', '')[:80]}")
            print(f"  Label: {field.get('label', '')}")
            print(f"  Name: {field.get('name', '')}")
            print(f"  Suggested: {field.get('auto_label', 'UNKNOWN')} ({field.get('confidence', 0):.0%})")
            
            if field.get('options'):
                print(f"  Options: {', '.join(field['options'][:3])}")
            
            try:
                choice = input("\nLabel (number/key/s/q): ").strip()
                
                if choice.lower() == 'q':
                    break
                elif choice.lower() == 's':
                    field['final_key'] = 'SKIP'
                elif choice.isdigit():
                    idx = int(choice)
                    if 0 <= idx < len(PROFILE_KEYS):
                        field['final_key'] = PROFILE_KEYS[idx]
                        print(f"  → {PROFILE_KEYS[idx]}")
                elif choice in PROFILE_KEYS:
                    field['final_key'] = choice
                    print(f"  → {choice}")
                else:
                    # Search for key
                    matches = [k for k in PROFILE_KEYS if choice.lower() in k.lower()]
                    if matches:
                        print(f"  Matches: {matches[:5]}")
                        field['final_key'] = matches[0]
                        print(f"  → {matches[0]}")
                    else:
                        field['final_key'] = field.get('auto_label', 'UNKNOWN')
                        print(f"  → Using auto: {field['final_key']}")
                        
            except KeyboardInterrupt:
                break
        
        # Save
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ Saved to {file_path}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Auto-label scraped form data")
    parser.add_argument("input", type=str, help="Input JSON file (to_label.json)")
    parser.add_argument("--output", "-o", type=str, help="Output file path")
    parser.add_argument("--review", "-r", action="store_true", help="Interactive review mode")
    
    args = parser.parse_args()
    
    labeler = AutoLabeler()
    
    if args.review:
        labeler.interactive_review(args.input)
    else:
        labeler.auto_label_file(args.input, args.output)


if __name__ == "__main__":
    main()

