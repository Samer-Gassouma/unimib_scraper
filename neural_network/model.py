"""
Neural Network Model for Field Classification

Architecture:
- Input: Text embedding from SentenceTransformer (384 dim)
- Hidden layers with dropout and batch normalization
- Output: Softmax over profile keys
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

from .labels import NUM_CLASSES


class FieldClassifierNN(nn.Module):
    """
    Neural network for classifying form field contexts to profile keys.
    
    Architecture:
    - Embedding layer (from pretrained SentenceTransformer)
    - FC1: 384 -> 256 with BatchNorm, ReLU, Dropout
    - FC2: 256 -> 128 with BatchNorm, ReLU, Dropout  
    - FC3: 128 -> NUM_CLASSES (softmax)
    """
    
    def __init__(
        self,
        embedding_dim: int = 384,  # all-MiniLM-L6-v2 output dim
        hidden_dim1: int = 256,
        hidden_dim2: int = 128,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        
        # Layer 1
        self.fc1 = nn.Linear(embedding_dim, hidden_dim1)
        self.bn1 = nn.BatchNorm1d(hidden_dim1)
        self.dropout1 = nn.Dropout(dropout)
        
        # Layer 2
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.bn2 = nn.BatchNorm1d(hidden_dim2)
        self.dropout2 = nn.Dropout(dropout)
        
        # Output layer
        self.fc3 = nn.Linear(hidden_dim2, num_classes)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, embedding_dim)
            
        Returns:
            Logits tensor of shape (batch_size, num_classes)
        """
        # Layer 1
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout1(x)
        
        # Layer 2
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout2(x)
        
        # Output
        x = self.fc3(x)
        
        return x
    
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get predictions with confidence scores.
        
        Args:
            x: Input tensor of shape (batch_size, embedding_dim)
            
        Returns:
            (predicted_classes, confidence_scores) tuple
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=-1)
            confidence, predicted = torch.max(probs, dim=-1)
        return predicted, confidence
    
    def predict_top_k(self, x: torch.Tensor, k: int = 3) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get top-k predictions with confidence scores.
        
        Args:
            x: Input tensor
            k: Number of top predictions
            
        Returns:
            (top_k_classes, top_k_scores) tuple
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=-1)
            top_scores, top_classes = torch.topk(probs, k, dim=-1)
        return top_classes, top_scores


class FieldClassifierWithAttention(nn.Module):
    """
    Enhanced model with self-attention for better context understanding.
    Uses multi-head attention before classification.
    """
    
    def __init__(
        self,
        embedding_dim: int = 384,
        num_heads: int = 4,
        hidden_dim: int = 256,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        
        # Self-attention layer
        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Feed-forward layers
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with attention"""
        # Add sequence dimension for attention
        x = x.unsqueeze(1)  # (batch, 1, embed_dim)
        
        # Self-attention
        attn_out, _ = self.attention(x, x, x)
        
        # Remove sequence dimension
        x = attn_out.squeeze(1)  # (batch, embed_dim)
        
        # Classification
        return self.ffn(x)


def create_model(
    model_type: str = "standard",
    embedding_dim: int = 384,
    **kwargs
) -> nn.Module:
    """
    Factory function to create models.
    
    Args:
        model_type: "standard" or "attention"
        embedding_dim: Dimension of input embeddings
        **kwargs: Additional model parameters
        
    Returns:
        Neural network model
    """
    if model_type == "standard":
        return FieldClassifierNN(embedding_dim=embedding_dim, **kwargs)
    elif model_type == "attention":
        return FieldClassifierWithAttention(embedding_dim=embedding_dim, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

