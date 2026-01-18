"""
Context Engine for Form Understanding
Analyzes form structure and provides contextual intelligence for field filling
"""
import re
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class FieldCategory(Enum):
    """Categories of form fields for specialized handling"""
    TEXT = "text"
    EMAIL = "email"
    PHONE = "phone"
    DATE = "date"
    DATE_PICKER = "date_picker"
    DROPDOWN = "dropdown"
    SEMANTIC_DROPDOWN = "semantic_dropdown"  # Semantic UI dropdowns
    CHECKBOX = "checkbox"
    RADIO = "radio"
    TEXTAREA = "textarea"
    FILE_UPLOAD = "file_upload"
    COUNTRY_SELECT = "country_select"
    YEAR_SELECT = "year_select"


@dataclass
class FieldContext:
    """Context information for a form field"""
    label: str
    element_id: str
    element_name: str
    category: FieldCategory
    is_required: bool
    current_value: str
    placeholder: str
    parent_section: str
    surrounding_text: str
    validation_pattern: Optional[str] = None
    options: List[str] = field(default_factory=list)  # For dropdowns
    error_message: Optional[str] = None
    
    def get_search_context(self) -> str:
        """Generate search context for AI matching"""
        parts = [self.label]
        
        if self.placeholder and self.placeholder != self.label:
            parts.append(self.placeholder)
        
        if self.parent_section:
            parts.insert(0, self.parent_section)
        
        if self.surrounding_text:
            # Extract first meaningful words from surrounding text
            words = self.surrounding_text.split()[:5]
            if words:
                parts.append(' '.join(words))
        
        return ' '.join(parts)


@dataclass
class FormContext:
    """Context for an entire form section/tab"""
    section_name: str
    section_type: str  # e.g., "personal", "education", "contact"
    fields: List[FieldContext] = field(default_factory=list)
    required_fields: List[FieldContext] = field(default_factory=list)
    has_errors: bool = False
    error_count: int = 0
    filled_count: int = 0
    
    def get_completion_status(self) -> Tuple[int, int]:
        """Get (filled, required) counts"""
        filled = sum(1 for f in self.required_fields if f.current_value)
        return filled, len(self.required_fields)


class ContextEngine:
    """
    Intelligent context engine that understands form structure and provides
    contextual guidance for the field analyzer and form filler.
    
    Responsibilities:
    - Analyze page structure to identify form sections
    - Extract field metadata and context
    - Detect field categories and special handling requirements
    - Track form completion state
    - Provide section-aware context for AI matching
    """
    
    # Patterns for detecting field categories
    FIELD_PATTERNS = {
        FieldCategory.EMAIL: [r'email', r'e-mail', r'mail'],
        FieldCategory.PHONE: [r'phone', r'telephone', r'mobile', r'cell', r'tel'],
        FieldCategory.DATE: [r'date', r'birth', r'expiry', r'issue', r'when'],
        FieldCategory.COUNTRY_SELECT: [r'country', r'nation', r'paese'],
        FieldCategory.YEAR_SELECT: [r'year\s*(of|$)', r'anno'],
    }
    
    # Section detection patterns
    SECTION_PATTERNS = {
        "personal": [r'personal', r'name', r'birth', r'identity', r'gender'],
        "passport": [r'passport', r'document', r'id\s*card', r'travel'],
        "contact": [r'contact', r'address', r'phone', r'email', r'residence'],
        "education": [r'education', r'school', r'university', r'degree', r'academic'],
        "home_university": [r'home\s*university', r'sending', r'origin'],
        "languages": [r'language', r'english', r'italian', r'proficiency'],
        "study_program": [r'program', r'course', r'study', r'mobility'],
        "employment": [r'employment', r'work', r'job', r'occupation'],
        "visa": [r'visa', r'permit', r'immigration'],
        "documents": [r'document', r'upload', r'attach', r'file'],
        "additional": [r'additional', r'extra', r'other', r'emergency'],
    }
    
    def __init__(self):
        self.current_section: Optional[FormContext] = None
        self.sections_history: List[FormContext] = []
    
    def analyze_element(self, element_data: Dict[str, Any]) -> FieldContext:
        """
        Analyze a form element and create a FieldContext.
        
        Args:
            element_data: Dictionary with element attributes from Selenium
            
        Returns:
            FieldContext with full field analysis
        """
        # Extract basic info
        label = element_data.get('label', '')
        element_id = element_data.get('id', '')
        element_name = element_data.get('name', '')
        element_type = element_data.get('type', 'text')
        tag_name = element_data.get('tag_name', 'input')
        classes = element_data.get('classes', '')
        placeholder = element_data.get('placeholder', '')
        current_value = element_data.get('value', '')
        is_required = element_data.get('required', False)
        parent_html = element_data.get('parent_html', '')
        container_text = element_data.get('container_text', '')
        
        # Detect field category
        category = self._detect_category(
            label=label,
            element_type=element_type,
            tag_name=tag_name,
            classes=classes,
            parent_html=parent_html
        )
        
        # Extract options for dropdowns
        options = element_data.get('options', [])
        
        # Detect parent section
        parent_section = self._detect_section_from_context(container_text, label)
        
        # Extract validation pattern
        validation_pattern = element_data.get('pattern', None)
        
        return FieldContext(
            label=label,
            element_id=element_id,
            element_name=element_name,
            category=category,
            is_required=is_required,
            current_value=current_value,
            placeholder=placeholder,
            parent_section=parent_section,
            surrounding_text=container_text[:200] if container_text else '',
            validation_pattern=validation_pattern,
            options=options
        )
    
    def _detect_category(self, label: str, element_type: str, tag_name: str, 
                        classes: str, parent_html: str) -> FieldCategory:
        """Detect the category of a form field"""
        label_lower = label.lower()
        classes_lower = classes.lower()
        parent_lower = parent_html.lower()
        
        # Check for specific element types first
        if tag_name == 'select':
            # Check for special select types
            for pattern in self.FIELD_PATTERNS[FieldCategory.COUNTRY_SELECT]:
                if re.search(pattern, label_lower):
                    return FieldCategory.COUNTRY_SELECT
            for pattern in self.FIELD_PATTERNS[FieldCategory.YEAR_SELECT]:
                if re.search(pattern, label_lower):
                    return FieldCategory.YEAR_SELECT
            return FieldCategory.DROPDOWN
        
        if tag_name == 'textarea':
            return FieldCategory.TEXTAREA
        
        if element_type == 'checkbox':
            return FieldCategory.CHECKBOX
        
        if element_type == 'radio':
            return FieldCategory.RADIO
        
        if element_type == 'file':
            return FieldCategory.FILE_UPLOAD
        
        # Check for Semantic UI dropdown (input inside dropdown container)
        if 'search' in classes_lower and 'dropdown' in parent_lower:
            return FieldCategory.SEMANTIC_DROPDOWN
        
        # Check for date picker
        if 'date' in classes_lower or 'calendar' in parent_lower or 'picker' in parent_lower:
            return FieldCategory.DATE_PICKER
        
        # Pattern-based detection
        for category, patterns in self.FIELD_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, label_lower, re.IGNORECASE):
                    if category == FieldCategory.DATE:
                        return FieldCategory.DATE_PICKER
                    return category
        
        # Check element type for email
        if element_type == 'email':
            return FieldCategory.EMAIL
        
        if element_type == 'tel':
            return FieldCategory.PHONE
        
        if element_type == 'date':
            return FieldCategory.DATE_PICKER
        
        return FieldCategory.TEXT
    
    def _detect_section_from_context(self, context_text: str, field_label: str) -> str:
        """Detect the section name from surrounding context"""
        text_lower = (context_text + ' ' + field_label).lower()
        
        for section_name, patterns in self.SECTION_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, text_lower, re.IGNORECASE):
                    return section_name
        
        return ""
    
    def analyze_form_section(self, section_name: str, fields: List[Dict[str, Any]]) -> FormContext:
        """
        Analyze a complete form section/tab.
        
        Args:
            section_name: Name of the section (from tab text)
            fields: List of field data dictionaries
            
        Returns:
            FormContext with complete section analysis
        """
        # Detect section type
        section_type = self._detect_section_from_context(section_name, "")
        if not section_type:
            section_type = section_name.lower().replace(' ', '_')
        
        # Analyze all fields
        field_contexts = [self.analyze_element(f) for f in fields]
        
        # Separate required fields
        required_fields = [f for f in field_contexts if f.is_required]
        
        # Check for errors
        error_count = sum(1 for f in field_contexts if f.error_message)
        
        # Count filled
        filled_count = sum(1 for f in required_fields if f.current_value)
        
        form_context = FormContext(
            section_name=section_name,
            section_type=section_type,
            fields=field_contexts,
            required_fields=required_fields,
            has_errors=error_count > 0,
            error_count=error_count,
            filled_count=filled_count
        )
        
        self.current_section = form_context
        return form_context
    
    def get_filling_strategy(self, field: FieldContext) -> Dict[str, Any]:
        """
        Get the filling strategy for a specific field.
        
        Returns a strategy dictionary with:
        - method: How to fill the field (type, click, select, etc.)
        - wait_after: Time to wait after filling
        - verify: Whether to verify the fill
        - special_handling: Any special handling instructions
        """
        strategy = {
            "method": "type",
            "wait_after": 0.2,
            "verify": True,
            "special_handling": None,
            "clear_first": True
        }
        
        if field.category == FieldCategory.SEMANTIC_DROPDOWN:
            strategy.update({
                "method": "semantic_dropdown",
                "wait_after": 0.5,
                "special_handling": "search_and_select",
                "clear_first": True
            })
        
        elif field.category == FieldCategory.DROPDOWN:
            strategy.update({
                "method": "select",
                "wait_after": 0.3,
                "special_handling": "select_by_text_or_value"
            })
        
        elif field.category == FieldCategory.DATE_PICKER:
            strategy.update({
                "method": "date_picker",
                "wait_after": 0.5,
                "special_handling": "handle_multi_step_picker"
            })
        
        elif field.category == FieldCategory.CHECKBOX:
            strategy.update({
                "method": "checkbox",
                "wait_after": 0.1,
                "clear_first": False,
                "special_handling": "check_if_should_check"
            })
        
        elif field.category == FieldCategory.RADIO:
            strategy.update({
                "method": "radio",
                "wait_after": 0.1,
                "clear_first": False,
                "special_handling": "find_matching_option"
            })
        
        elif field.category == FieldCategory.FILE_UPLOAD:
            strategy.update({
                "method": "file_upload",
                "wait_after": 1.0,
                "special_handling": "handle_file_dialog"
            })
        
        elif field.category in [FieldCategory.COUNTRY_SELECT, FieldCategory.YEAR_SELECT]:
            strategy.update({
                "method": "smart_select",
                "wait_after": 0.3,
                "special_handling": "fuzzy_match_option"
            })
        
        return strategy
    
    def suggest_error_recovery(self, field: FieldContext, error_type: str) -> List[Dict[str, Any]]:
        """
        Suggest recovery strategies for a field with an error.
        
        Args:
            field: The field context
            error_type: Type of error encountered
            
        Returns:
            List of recovery strategies to try
        """
        strategies = []
        
        # Strategy 1: Try alternative format
        if field.category in [FieldCategory.DATE, FieldCategory.DATE_PICKER]:
            strategies.append({
                "action": "reformat_date",
                "description": "Try alternative date format",
                "formats": ["YYYY-MM-DD", "DD/MM/YYYY", "YYYY-MM"]
            })
        
        # Strategy 2: Clear and refill
        strategies.append({
            "action": "clear_and_refill",
            "description": "Clear field completely and refill",
            "wait_before": 0.5
        })
        
        # Strategy 3: For dropdowns, try partial match
        if field.category in [FieldCategory.DROPDOWN, FieldCategory.SEMANTIC_DROPDOWN]:
            strategies.append({
                "action": "fuzzy_select",
                "description": "Try partial match on dropdown options",
                "threshold": 0.6
            })
        
        # Strategy 4: Use first available option (for required dropdowns)
        if field.is_required and field.category in [FieldCategory.DROPDOWN, FieldCategory.SEMANTIC_DROPDOWN]:
            strategies.append({
                "action": "select_first_valid",
                "description": "Select first non-empty option",
                "skip_placeholder": True
            })
        
        # Strategy 5: Skip if optional
        if not field.is_required:
            strategies.append({
                "action": "skip",
                "description": "Skip optional field with error"
            })
        
        return strategies
    
    def get_section_summary(self) -> str:
        """Get a human-readable summary of the current section"""
        if not self.current_section:
            return "No section loaded"
        
        s = self.current_section
        filled, required = s.get_completion_status()
        
        summary = f"Section: {s.section_name}\n"
        summary += f"Type: {s.section_type}\n"
        summary += f"Fields: {len(s.fields)} total, {len(s.required_fields)} required\n"
        summary += f"Progress: {filled}/{required} required fields filled\n"
        
        if s.has_errors:
            summary += f"⚠️ Errors: {s.error_count} fields with errors\n"
        
        return summary

