"""
AI-Powered Field Analyzer
Uses semantic embeddings to match form fields to applicant data
"""
import re
import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum

# AI imports with fallback
try:
    from sentence_transformers import SentenceTransformer, util
    import torch
    AI_AVAILABLE = True
except ImportError:
    AI_AVAILABLE = False
    print("⚠️ AI libraries not available. Install: pip install sentence-transformers torch")

logger = logging.getLogger(__name__)


class FieldType(Enum):
    """Types of form fields"""
    TEXT = "text"
    EMAIL = "email"
    PHONE = "phone"
    DATE = "date"
    DROPDOWN = "dropdown"
    CHECKBOX = "checkbox"
    RADIO = "radio"
    TEXTAREA = "textarea"
    FILE = "file"
    HIDDEN = "hidden"


@dataclass
class FieldMatch:
    """Result of field matching"""
    field_label: str
    matched_key: str
    matched_value: Any
    confidence: float
    section: str
    alternatives: List[Tuple[str, float]] = None  # Alternative matches with scores
    
    def __post_init__(self):
        if self.alternatives is None:
            self.alternatives = []


class FieldAnalyzer:
    """
    AI-powered analyzer that semantically matches form fields to applicant data.
    
    Key features:
    - Semantic similarity using sentence embeddings
    - Context-aware matching (boosts same-section matches)
    - Multi-strategy matching with fallbacks
    - Confidence scoring with alternatives
    """
    
    # Field label synonyms for fallback matching
    LABEL_SYNONYMS = {
        "first name": ["given name", "forename", "nome", "first"],
        "last name": ["family name", "surname", "cognome", "last"],
        "full name": ["name", "complete name", "applicant name"],
        "date of birth": ["birthday", "birth date", "dob", "data di nascita"],
        "email": ["email address", "e-mail", "indirizzo email"],
        "phone": ["telephone", "mobile", "cell", "telefono"],
        "country": ["nation", "paese", "nationality"],
        "city": ["town", "città"],
        "address": ["street", "via", "indirizzo"],
        "postal code": ["zip code", "zip", "cap", "postcode"],
        "passport": ["travel document", "passaporto"],
        "university": ["institution", "college", "università"],
        "degree": ["qualification", "laurea", "diploma"],
        "gpa": ["grade", "score", "voto"],
    }
    
    # Section keywords for context detection
    SECTION_KEYWORDS = {
        "personal": ["personal", "name", "birth", "gender", "nationality", "identity"],
        "passport": ["passport", "document", "id", "travel", "identification"],
        "contact": ["contact", "address", "phone", "email", "mobile"],
        "education": ["education", "school", "university", "degree", "study", "academic"],
        "home_university": ["home", "sending", "origin", "current institution"],
        "languages": ["language", "english", "italian", "proficiency", "certificate"],
        "study_program": ["program", "course", "mobility", "semester"],
        "employment": ["employment", "work", "job", "experience", "employer"],
        "visa": ["visa", "permit", "immigration", "residence"],
        "additional": ["emergency", "disability", "medical", "motivation"]
    }
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", similarity_threshold: float = 0.45):
        """
        Initialize the field analyzer.
        
        Args:
            model_name: Sentence transformer model to use
            similarity_threshold: Minimum confidence score for matches
        """
        self.model = None
        self.model_name = model_name
        self.similarity_threshold = similarity_threshold
        self.device = "cpu"
        
        # Data storage
        self.data_dict: Dict[str, Dict] = {}
        self.data_keys: List[str] = []
        self.data_embeddings = None
        
        # Current context
        self.current_section: str = ""
        self.section_boost: float = 0.15
        
        self._load_model()
    
    def _load_model(self):
        """Load the sentence transformer model"""
        if not AI_AVAILABLE:
            logger.warning("AI libraries not available, using fallback matching only")
            return
        
        try:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Loading AI model on {self.device}...")
            self.model = SentenceTransformer(self.model_name, device=self.device)
            logger.info("✓ AI model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load AI model: {e}")
            self.model = None
    
    def load_applicant_data(self, profile_data: Dict[str, Dict]):
        """
        Load applicant data for matching.
        
        Args:
            profile_data: Flattened dictionary from ApplicantProfile.to_flat_dict()
        """
        self.data_dict = profile_data
        self.data_keys = list(profile_data.keys())
        
        if self.model:
            # Pre-compute embeddings for all data labels
            labels = [self.data_dict[k].get('label', k.split('.')[-1]) for k in self.data_keys]
            self.data_embeddings = self.model.encode(labels, convert_to_tensor=True)
            logger.info(f"✓ Loaded {len(self.data_keys)} data fields with embeddings")
        else:
            logger.info(f"✓ Loaded {len(self.data_keys)} data fields (no embeddings)")
    
    def set_section_context(self, section_name: str):
        """
        Set the current section context for matching.
        This boosts matches from the same section.
        
        Args:
            section_name: Name of the current form section
        """
        # Try to detect section from name
        section_lower = section_name.lower()
        
        for section_key, keywords in self.SECTION_KEYWORDS.items():
            if any(kw in section_lower for kw in keywords):
                self.current_section = section_key
                logger.debug(f"Section context set to: {section_key}")
                return
        
        self.current_section = section_lower
    
    def find_match(self, field_label: str, field_context: Optional[str] = None) -> Optional[FieldMatch]:
        """
        Find the best matching data for a form field.
        
        Args:
            field_label: The label/name of the form field
            field_context: Additional context (e.g., placeholder, surrounding text)
            
        Returns:
            FieldMatch object with the best match, or None if no good match found
        """
        if not field_label or not self.data_dict:
            return None
        
        # Clean and normalize the label
        clean_label = self._clean_label(field_label)
        
        if len(clean_label) < 2:
            return None
        
        # Build search text with context
        search_text = clean_label
        if field_context:
            search_text = f"{field_context} {clean_label}"
        if self.current_section:
            search_text = f"{self.current_section} {search_text}"
        
        # Try AI matching first
        if self.model and self.data_embeddings is not None:
            match = self._ai_match(search_text, clean_label)
            if match:
                return match
        
        # Fallback to rule-based matching
        return self._fallback_match(clean_label)
    
    def _clean_label(self, label: str) -> str:
        """Clean and normalize a field label"""
        # Remove common noise
        label = re.sub(r'\*|required|\(.*?\)|\[.*?\]', '', label, flags=re.IGNORECASE)
        label = label.strip().lower()
        # Normalize whitespace
        label = ' '.join(label.split())
        return label
    
    def _ai_match(self, search_text: str, original_label: str) -> Optional[FieldMatch]:
        """Perform AI-based semantic matching"""
        try:
            # Encode the search text
            query_embedding = self.model.encode(search_text, convert_to_tensor=True)
            
            # Compute similarities
            similarities = util.cos_sim(query_embedding, self.data_embeddings)[0]
            
            # Apply section boost
            boosted_scores = similarities.clone()
            if self.current_section:
                for i, key in enumerate(self.data_keys):
                    data = self.data_dict[key]
                    if data.get('section', '').lower() == self.current_section:
                        boosted_scores[i] += self.section_boost
            
            # Get top matches
            top_k = min(5, len(self.data_keys))
            top_indices = torch.topk(boosted_scores, top_k).indices.tolist()
            
            # Build alternatives list
            alternatives = []
            for idx in top_indices[1:]:  # Skip the best match
                key = self.data_keys[idx]
                score = boosted_scores[idx].item()
                if score >= self.similarity_threshold * 0.8:  # Include close alternatives
                    alternatives.append((key, score))
            
            # Check best match
            best_idx = top_indices[0]
            best_score = boosted_scores[best_idx].item()
            
            if best_score >= self.similarity_threshold:
                best_key = self.data_keys[best_idx]
                data = self.data_dict[best_key]
                
                # Format the value appropriately
                value = self._format_value(data.get('value', ''), original_label)
                
                logger.debug(f"AI match: '{original_label}' → '{data.get('label')}' ({best_score:.2f})")
                
                return FieldMatch(
                    field_label=original_label,
                    matched_key=best_key,
                    matched_value=value,
                    confidence=best_score,
                    section=data.get('section', ''),
                    alternatives=alternatives
                )
            
            return None
            
        except Exception as e:
            logger.error(f"AI matching error: {e}")
            return None
    
    def _fallback_match(self, label: str) -> Optional[FieldMatch]:
        """Rule-based fallback matching using synonyms and keyword matching"""
        best_match = None
        best_score = 0.0
        
        label_words = set(label.split())
        
        for key, data in self.data_dict.items():
            data_label = data.get('label', key.split('.')[-1]).lower()
            section = data.get('section', '')
            
            # Calculate word overlap score
            data_words = set(data_label.split())
            overlap = len(label_words & data_words)
            total = max(len(label_words), len(data_words))
            score = overlap / total if total > 0 else 0
            
            # Check synonyms
            for base_label, synonyms in self.LABEL_SYNONYMS.items():
                if base_label in label or any(syn in label for syn in synonyms):
                    if base_label in data_label or any(syn in data_label for syn in synonyms):
                        score += 0.5
            
            # Section boost
            if self.current_section and self.current_section in section.lower():
                score += self.section_boost
            
            if score > best_score:
                best_score = score
                best_match = (key, data)
        
        if best_match and best_score >= 0.3:
            key, data = best_match
            value = self._format_value(data.get('value', ''), label)
            
            logger.debug(f"Fallback match: '{label}' → '{data.get('label')}' ({best_score:.2f})")
            
            return FieldMatch(
                field_label=label,
                matched_key=key,
                matched_value=value,
                confidence=min(best_score, 1.0),
                section=data.get('section', '')
            )
        
        return None
    
    def _format_value(self, value: Any, label: str) -> Any:
        """Format value based on the field context"""
        if not value:
            return ""
        
        value_str = str(value).strip()
        label_lower = label.lower()
        
        # Date formatting
        date_keywords = ['date', 'birth', 'expiry', 'issue', 'graduation']
        if any(kw in label_lower for kw in date_keywords):
            # Try to ensure YYYY-MM-DD format
            if re.match(r'^\d{4}-\d{2}-\d{2}$', value_str):
                return value_str
            
            # Handle other formats
            for pattern, converter in [
                (r'^(\d{1,2})/(\d{1,2})/(\d{4})$', lambda m: f"{m.group(3)}-{m.group(1).zfill(2)}-{m.group(2).zfill(2)}"),
                (r'^(\d{4})-(\d{1,2})$', lambda m: f"{m.group(1)}-{m.group(2).zfill(2)}-15"),
                (r'^(\d{4})$', lambda m: value_str),  # Just year, return as-is
            ]:
                match = re.match(pattern, value_str)
                if match:
                    return converter(match)
        
        # Year-only fields
        if 'year' in label_lower and 'graduation' not in label_lower:
            match = re.match(r'(\d{4})', value_str)
            if match:
                return match.group(1)
        
        return value_str
    
    def get_suggestions(self, field_label: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Get top-k suggestions for a field, even below threshold.
        Useful for error recovery and manual intervention.
        
        Args:
            field_label: The field label to match
            top_k: Number of suggestions to return
            
        Returns:
            List of (data_key, confidence) tuples
        """
        if not self.model or not self.data_embeddings:
            return []
        
        clean_label = self._clean_label(field_label)
        query_embedding = self.model.encode(clean_label, convert_to_tensor=True)
        similarities = util.cos_sim(query_embedding, self.data_embeddings)[0]
        
        top_k = min(top_k, len(self.data_keys))
        top_indices = torch.topk(similarities, top_k).indices.tolist()
        
        return [(self.data_keys[idx], similarities[idx].item()) for idx in top_indices]
    
    def explain_match(self, match: FieldMatch) -> str:
        """
        Generate a human-readable explanation of why a match was made.
        Useful for debugging and transparency.
        """
        explanation = f"Field '{match.field_label}' matched to '{match.matched_key}'\n"
        explanation += f"  • Confidence: {match.confidence:.2%}\n"
        explanation += f"  • Section: {match.section}\n"
        explanation += f"  • Value: {match.matched_value}\n"
        
        if match.alternatives:
            explanation += "  • Alternatives:\n"
            for alt_key, alt_score in match.alternatives[:3]:
                explanation += f"    - {alt_key}: {alt_score:.2%}\n"
        
        return explanation

