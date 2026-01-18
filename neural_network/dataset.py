"""
PyTorch Dataset for Field Classification

Handles data loading, embedding computation, and batching.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional
import numpy as np
import json

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

from .labels import KEY_TO_IDX, PROFILE_KEYS
from .data_collector import FieldSample


class FieldDataset(Dataset):
    """
    PyTorch Dataset for field classification training.
    
    Features:
    - Computes embeddings using SentenceTransformer
    - Supports train/val split
    - Caches embeddings for efficiency
    """
    
    def __init__(
        self,
        samples: List[FieldSample],
        encoder_model: str = "all-MiniLM-L6-v2",
        precompute_embeddings: bool = True
    ):
        """
        Initialize the dataset.
        
        Args:
            samples: List of FieldSample objects
            encoder_model: SentenceTransformer model name
            precompute_embeddings: Whether to compute embeddings upfront
        """
        self.samples = samples
        self.encoder_model_name = encoder_model
        self.encoder = None
        self.embeddings: Optional[torch.Tensor] = None
        self.labels: Optional[torch.Tensor] = None
        
        if precompute_embeddings:
            self._compute_embeddings()
    
    def _compute_embeddings(self):
        """Compute embeddings for all samples"""
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers required for embedding computation")
        
        print(f"Computing embeddings for {len(self.samples)} samples...")
        
        # Load encoder
        self.encoder = SentenceTransformer(self.encoder_model_name)
        
        # Get contexts and labels
        contexts = [s.context for s in self.samples]
        label_indices = [KEY_TO_IDX.get(s.label, KEY_TO_IDX["UNKNOWN"]) for s in self.samples]
        
        # Compute embeddings
        embeddings = self.encoder.encode(
            contexts,
            convert_to_tensor=True,
            show_progress_bar=True
        )
        
        self.embeddings = embeddings.cpu()
        self.labels = torch.tensor(label_indices, dtype=torch.long)
        
        print(f"Embeddings shape: {self.embeddings.shape}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample.
        
        Returns:
            (embedding, label) tuple
        """
        if self.embeddings is not None:
            return self.embeddings[idx], self.labels[idx]
        else:
            # Compute embedding on-the-fly
            context = self.samples[idx].context
            label_idx = KEY_TO_IDX.get(self.samples[idx].label, KEY_TO_IDX["UNKNOWN"])
            
            if self.encoder is None:
                self.encoder = SentenceTransformer(self.encoder_model_name)
            
            embedding = self.encoder.encode(context, convert_to_tensor=True)
            return embedding, torch.tensor(label_idx, dtype=torch.long)
    
    def get_embedding_dim(self) -> int:
        """Get the embedding dimension"""
        if self.embeddings is not None:
            return self.embeddings.shape[1]
        return 384  # Default for all-MiniLM-L6-v2
    
    @staticmethod
    def split_dataset(
        samples: List[FieldSample],
        train_ratio: float = 0.8,
        shuffle: bool = True
    ) -> Tuple[List[FieldSample], List[FieldSample]]:
        """
        Split samples into train and validation sets.
        
        Args:
            samples: All samples
            train_ratio: Fraction for training
            shuffle: Whether to shuffle before splitting
            
        Returns:
            (train_samples, val_samples) tuple
        """
        if shuffle:
            samples = samples.copy()
            np.random.shuffle(samples)
        
        split_idx = int(len(samples) * train_ratio)
        return samples[:split_idx], samples[split_idx:]
    
    def save_embeddings(self, filepath: str):
        """Save precomputed embeddings to file"""
        if self.embeddings is None:
            raise ValueError("No embeddings to save")
        
        torch.save({
            'embeddings': self.embeddings,
            'labels': self.labels,
            'contexts': [s.context for s in self.samples],
            'label_names': [s.label for s in self.samples]
        }, filepath)
        print(f"Saved embeddings to {filepath}")
    
    def load_embeddings(self, filepath: str):
        """Load precomputed embeddings from file"""
        data = torch.load(filepath)
        self.embeddings = data['embeddings']
        self.labels = data['labels']
        print(f"Loaded embeddings from {filepath}")


def create_dataloaders(
    train_samples: List[FieldSample],
    val_samples: List[FieldSample],
    batch_size: int = 32,
    encoder_model: str = "all-MiniLM-L6-v2"
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation DataLoaders.
    
    Args:
        train_samples: Training samples
        val_samples: Validation samples
        batch_size: Batch size
        encoder_model: Embedding model name
        
    Returns:
        (train_loader, val_loader) tuple
    """
    train_dataset = FieldDataset(train_samples, encoder_model)
    val_dataset = FieldDataset(val_samples, encoder_model)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    return train_loader, val_loader

