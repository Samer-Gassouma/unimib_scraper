"""
Field Predictor

Uses the trained neural network to predict profile keys for form fields.
Integrates with the automation system.
"""

import os
import torch
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

from .model import FieldClassifierNN, create_model
from .labels import IDX_TO_KEY, KEY_TO_IDX, PROFILE_KEYS, NUM_CLASSES, get_section_for_key


@dataclass
class FieldPrediction:
    """Prediction result for a form field"""
    field_context: str          # The input context
    predicted_key: str          # Best matching profile key
    confidence: float           # Confidence score (0-1)
    top_k_predictions: List[Tuple[str, float]]  # Top-k alternatives
    section: str                # Predicted section
    
    def is_confident(self, threshold: float = 0.5) -> bool:
        """Check if prediction meets confidence threshold"""
        return self.confidence >= threshold
    
    def to_dict(self) -> Dict:
        return {
            "field_context": self.field_context,
            "predicted_key": self.predicted_key,
            "confidence": self.confidence,
            "top_k": self.top_k_predictions,
            "section": self.section
        }


class FieldPredictor:
    """
    Neural network-based field predictor.
    
    Uses a trained model to predict which profile key
    a form field should be filled with.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        encoder_model: str = "all-MiniLM-L6-v2",
        device: str = "auto",
        confidence_threshold: float = 0.5
    ):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to trained model (.pt file)
            encoder_model: SentenceTransformer model for embeddings
            device: Device to run on
            confidence_threshold: Minimum confidence for predictions
        """
        # Set device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        self.confidence_threshold = confidence_threshold
        
        # Load encoder
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            print(f"Loading encoder: {encoder_model}")
            self.encoder = SentenceTransformer(encoder_model)
        else:
            raise ImportError("sentence-transformers required for prediction")
        
        # Load model
        self.model = None
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            print("⚠️ No model loaded. Call load_model() or train a new model.")
    
    def load_model(self, model_path: str):
        """Load a trained model"""
        print(f"Loading model from: {model_path}")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Get model config
        config = checkpoint.get('model_config', {})
        embedding_dim = config.get('embedding_dim', 384)
        num_classes = config.get('num_classes', NUM_CLASSES)
        
        # Create and load model
        self.model = create_model(
            embedding_dim=embedding_dim,
            num_classes=num_classes
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"✓ Model loaded ({num_classes} classes)")
    
    def predict(self, context: str) -> FieldPrediction:
        """
        Predict the profile key for a field context.
        
        Args:
            context: The field context (label, placeholder, etc.)
            
        Returns:
            FieldPrediction with the result
        """
        if self.model is None:
            raise RuntimeError("No model loaded")
        
        # Encode context
        embedding = self.encoder.encode(context, convert_to_tensor=True)
        embedding = embedding.unsqueeze(0).to(self.device)  # Add batch dim
        
        # Get prediction
        self.model.eval()
        with torch.no_grad():
            logits = self.model(embedding)
            probs = torch.softmax(logits, dim=-1)
            
            # Top prediction
            confidence, predicted_idx = torch.max(probs, dim=-1)
            predicted_key = IDX_TO_KEY[predicted_idx.item()]
            
            # Top-k predictions
            top_k = 5
            top_probs, top_indices = torch.topk(probs, top_k, dim=-1)
            top_predictions = [
                (IDX_TO_KEY[idx.item()], prob.item())
                for idx, prob in zip(top_indices[0], top_probs[0])
            ]
        
        return FieldPrediction(
            field_context=context,
            predicted_key=predicted_key,
            confidence=confidence.item(),
            top_k_predictions=top_predictions,
            section=get_section_for_key(predicted_key)
        )
    
    def predict_batch(self, contexts: List[str]) -> List[FieldPrediction]:
        """
        Predict profile keys for multiple field contexts.
        
        Args:
            contexts: List of field contexts
            
        Returns:
            List of FieldPrediction objects
        """
        if self.model is None:
            raise RuntimeError("No model loaded")
        
        # Encode all contexts
        embeddings = self.encoder.encode(contexts, convert_to_tensor=True)
        embeddings = embeddings.to(self.device)
        
        # Get predictions
        self.model.eval()
        with torch.no_grad():
            logits = self.model(embeddings)
            probs = torch.softmax(logits, dim=-1)
            
            # Get top-k for each
            top_k = 5
            top_probs, top_indices = torch.topk(probs, top_k, dim=-1)
        
        # Build results
        predictions = []
        for i, context in enumerate(contexts):
            predicted_idx = top_indices[i][0].item()
            predicted_key = IDX_TO_KEY[predicted_idx]
            confidence = top_probs[i][0].item()
            
            top_predictions = [
                (IDX_TO_KEY[idx.item()], prob.item())
                for idx, prob in zip(top_indices[i], top_probs[i])
            ]
            
            predictions.append(FieldPrediction(
                field_context=context,
                predicted_key=predicted_key,
                confidence=confidence,
                top_k_predictions=top_predictions,
                section=get_section_for_key(predicted_key)
            ))
        
        return predictions
    
    def get_value_for_field(
        self,
        context: str,
        profile_data: Dict[str, Any]
    ) -> Tuple[Optional[str], FieldPrediction]:
        """
        Get the value to fill in a field.
        
        Args:
            context: Field context from the DOM
            profile_data: Flattened applicant profile data
            
        Returns:
            (value, prediction) tuple
        """
        # Get prediction
        prediction = self.predict(context)
        
        # Skip if not confident
        if not prediction.is_confident(self.confidence_threshold):
            return None, prediction
        
        # Skip special keys
        if prediction.predicted_key in ["UNKNOWN", "SKIP"]:
            return None, prediction
        
        # Get value from profile
        key = prediction.predicted_key
        
        # Try to get value (handle nested keys)
        if key in profile_data:
            value = profile_data[key]
            if isinstance(value, dict):
                value = value.get('value', value)
            return value, prediction
        
        # Try section.field format
        parts = key.split(".")
        if len(parts) == 2:
            section, field = parts
            section_data = profile_data.get(section, {})
            if isinstance(section_data, dict) and field in section_data:
                value = section_data[field]
                if isinstance(value, dict):
                    value = value.get('value', value)
                return value, prediction
        
        return None, prediction
    
    def analyze_form_fields(
        self,
        fields: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Analyze a list of form fields and add predictions.
        
        Args:
            fields: List of field info dicts from ElementDetector
            
        Returns:
            Fields with added 'prediction' key
        """
        # Extract contexts
        contexts = []
        for field in fields:
            context_parts = [
                field.get('label', ''),
                field.get('placeholder', ''),
                field.get('name', '')
            ]
            context = ' '.join(filter(None, context_parts))
            contexts.append(context)
        
        # Batch predict
        predictions = self.predict_batch(contexts)
        
        # Add predictions to fields
        for field, prediction in zip(fields, predictions):
            field['nn_prediction'] = prediction.to_dict()
            field['nn_key'] = prediction.predicted_key
            field['nn_confidence'] = prediction.confidence
        
        return fields
    
    def explain_prediction(self, prediction: FieldPrediction) -> str:
        """Generate human-readable explanation of a prediction"""
        lines = [
            f"Field: '{prediction.field_context}'",
            f"Prediction: {prediction.predicted_key}",
            f"Confidence: {prediction.confidence:.1%}",
            f"Section: {prediction.section}",
            "",
            "Top alternatives:"
        ]
        
        for key, conf in prediction.top_k_predictions[1:]:  # Skip first (already shown)
            lines.append(f"  - {key}: {conf:.1%}")
        
        if prediction.confidence < self.confidence_threshold:
            lines.append(f"\n⚠️ Low confidence (< {self.confidence_threshold:.0%})")
        
        return "\n".join(lines)


def load_predictor(model_dir: str = "models") -> FieldPredictor:
    """
    Convenience function to load the latest trained model.
    
    Args:
        model_dir: Directory containing trained models
        
    Returns:
        FieldPredictor instance
    """
    # Look for latest model
    latest_path = os.path.join(model_dir, "field_classifier_latest.pt")
    
    if os.path.exists(latest_path):
        return FieldPredictor(model_path=latest_path)
    
    # Find any .pt file
    if os.path.exists(model_dir):
        for f in os.listdir(model_dir):
            if f.endswith(".pt"):
                return FieldPredictor(model_path=os.path.join(model_dir, f))
    
    raise FileNotFoundError(f"No trained model found in {model_dir}")

