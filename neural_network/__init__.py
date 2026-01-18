"""
Neural Network Module for Form Field Classification

This module provides a neural network that learns to map
form field contexts to applicant profile keys.
"""

from .model import FieldClassifierNN
from .predictor import FieldPredictor
from .trainer import FieldTrainer
from .data_collector import FieldDataCollector
from .labels import PROFILE_KEYS, KEY_TO_IDX, IDX_TO_KEY

__all__ = [
    'FieldClassifierNN',
    'FieldPredictor', 
    'FieldTrainer',
    'FieldDataCollector',
    'PROFILE_KEYS',
    'KEY_TO_IDX',
    'IDX_TO_KEY'
]

