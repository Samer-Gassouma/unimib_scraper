#!/usr/bin/env python3
"""
Train Neural Network from Scraped Data

Combines:
1. Real scraped + labeled data from the website
2. Augmented variations of scraped data
3. Synthetic data for coverage

Creates a robust model trained on real form contexts.
"""

import sys
import os
import json
import random
import re
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sentence_transformers import SentenceTransformer

from neural_network.model import FieldClassifierNN, create_model
from neural_network.labels import PROFILE_KEYS, KEY_TO_IDX, IDX_TO_KEY, NUM_CLASSES
from neural_network.data_collector import FieldDataCollector, FieldSample
from neural_network.dataset import FieldDataset


class DataAugmenter:
    """Augment training data with variations"""
    
    @staticmethod
    def augment(text: str, num_variations: int = 5) -> List[str]:
        """Generate variations of a text"""
        variations = [text]  # Original
        
        augmentations = [
            # Case variations
            lambda t: t.lower(),
            lambda t: t.upper(),
            lambda t: t.title(),
            
            # Punctuation
            lambda t: t + " *",
            lambda t: t + ":",
            lambda t: t.rstrip('*: '),
            
            # Word order (for multi-word)
            lambda t: ' '.join(reversed(t.split())) if len(t.split()) > 1 else t,
            
            # Add common prefixes
            lambda t: "Enter " + t.lower(),
            lambda t: "Your " + t.lower(),
            lambda t: "Please enter " + t.lower(),
            lambda t: "Select " + t.lower(),
            
            # Add common suffixes
            lambda t: t + " (required)",
            lambda t: t + " (optional)",
            
            # Replace spaces
            lambda t: t.replace(' ', '_'),
            lambda t: t.replace(' ', '-'),
            lambda t: re.sub(r'[_-]', ' ', t),
            
            # Abbreviations
            lambda t: re.sub(r'\bnumber\b', 'no.', t, flags=re.I),
            lambda t: re.sub(r'\baddress\b', 'addr', t, flags=re.I),
            lambda t: re.sub(r'\btelephone\b', 'tel', t, flags=re.I),
            
            # Remove words
            lambda t: ' '.join(t.split()[:-1]) if len(t.split()) > 1 else t,
            lambda t: ' '.join(t.split()[1:]) if len(t.split()) > 1 else t,
        ]
        
        random.shuffle(augmentations)
        
        for aug_fn in augmentations[:num_variations]:
            try:
                var = aug_fn(text)
                if var and var != text and var not in variations:
                    variations.append(var)
            except:
                pass
        
        return variations[:num_variations + 1]


class ScrapedDataLoader:
    """Load and process scraped data for training"""
    
    def __init__(self, data_dir: str = None):
        if data_dir is None:
            # Default to training_data in same directory as this module
            self.data_dir = Path(__file__).parent / "training_data"
        else:
            self.data_dir = Path(data_dir)
    
    def load_labeled_data(self, filename: str = "scraped_training_data.json") -> List[FieldSample]:
        """Load labeled data from scraped data or auto-labeler output"""
        # Try multiple file names
        filenames_to_try = [
            filename,
            "scraped_training_data.json",
            "to_label.json",
            "to_label_labeled.json",
            "labeled_data.json",
            "training_samples.json"
        ]
        
        filepath = None
        for fname in filenames_to_try:
            fp = self.data_dir / fname
            if fp.exists():
                filepath = fp
                break
        
        if not filepath:
            print(f"⚠️ No labeled data found in {self.data_dir}")
            return []
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        samples = []
        
        # Handle different formats
        if isinstance(data, list):
            fields = data
        elif isinstance(data, dict):
            fields = data.get('fields', [data])
        else:
            fields = []
        
        for field in fields:
            # Get the label - try multiple keys
            label = (field.get('label') or 
                     field.get('final_key') or 
                     field.get('auto_label') or '')
            
            # Skip empty or UNKNOWN labels
            if not label or label == 'UNKNOWN':
                continue
            
            # Skip if not a valid profile key
            if label not in PROFILE_KEYS:
                # Try to find a close match
                for pk in PROFILE_KEYS:
                    if label.lower() in pk.lower() or pk.lower() in label.lower():
                        label = pk
                        break
                else:
                    continue
            
            # Get context
            context = field.get('context', '')
            if not context:
                context = ' | '.join(filter(None, [
                    field.get('original_label', ''),
                    field.get('label', ''),
                    field.get('name', ''),
                    field.get('placeholder', '')
                ]))
            
            if not context or len(context) < 2:
                continue
            
            samples.append(FieldSample(
                context=context,
                label=label,
                section=field.get('tab', field.get('section', '')),
                field_type=field.get('field_type', 'text'),
                source='scraped'
            ))
        
        print(f"✓ Loaded {len(samples)} labeled samples from {filepath}")
        return samples
    
    def load_raw_scraped(self, filename: str = None) -> List[Dict]:
        """Load raw scraped data"""
        # Find most recent raw file
        if filename is None:
            raw_files = list(self.data_dir.glob("raw_scraped_*.json"))
            if not raw_files:
                return []
            filename = max(raw_files, key=lambda p: p.stat().st_mtime).name
        
        filepath = self.data_dir / filename
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return data.get('fields', [])


class EnhancedTrainer:
    """
    Enhanced trainer that combines scraped and synthetic data.
    """
    
    def __init__(self, model_dir: str = "models", data_dir: str = "training_data"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        self.model: Optional[nn.Module] = None
        self.encoder: Optional[SentenceTransformer] = None
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }
    
    def prepare_training_data(
        self,
        augment_factor: int = 5,
        synthetic_samples_per_key: int = 15,
        include_synthetic: bool = True
    ) -> Tuple[List[FieldSample], List[FieldSample]]:
        """
        Prepare combined training data.
        
        Args:
            augment_factor: How many augmented versions per scraped sample
            synthetic_samples_per_key: Synthetic samples per profile key
            include_synthetic: Whether to include synthetic data
            
        Returns:
            (train_samples, val_samples) tuple
        """
        all_samples = []
        
        # 1. Load scraped + labeled data
        loader = ScrapedDataLoader(str(self.data_dir))
        scraped_samples = loader.load_labeled_data()
        
        if scraped_samples:
            # Augment scraped data
            augmented_samples = []
            for sample in scraped_samples:
                # Add original
                augmented_samples.append(sample)
                
                # Add augmented versions
                variations = DataAugmenter.augment(sample.context, augment_factor)
                for var in variations[1:]:  # Skip original
                    augmented_samples.append(FieldSample(
                        context=var,
                        label=sample.label,
                        section=sample.section,
                        field_type=sample.field_type,
                        source='augmented'
                    ))
            
            all_samples.extend(augmented_samples)
            print(f"✓ Scraped data: {len(scraped_samples)} → {len(augmented_samples)} (augmented)")
        
        # 2. Generate synthetic data
        if include_synthetic:
            collector = FieldDataCollector(str(self.data_dir))
            count = collector.generate_synthetic_data(synthetic_samples_per_key)
            all_samples.extend(collector.samples)
            print(f"✓ Synthetic data: {count} samples")
        
        # 3. Balance classes (optional)
        all_samples = self._balance_classes(all_samples)
        
        print(f"\n📊 Total training data: {len(all_samples)} samples")
        
        # 4. Split
        random.shuffle(all_samples)
        split_idx = int(len(all_samples) * 0.85)
        
        train_samples = all_samples[:split_idx]
        val_samples = all_samples[split_idx:]
        
        print(f"   Training: {len(train_samples)}")
        print(f"   Validation: {len(val_samples)}")
        
        return train_samples, val_samples
    
    def _balance_classes(self, samples: List[FieldSample], max_per_class: int = 100) -> List[FieldSample]:
        """Balance classes to prevent over-representation"""
        by_label = {}
        for sample in samples:
            if sample.label not in by_label:
                by_label[sample.label] = []
            by_label[sample.label].append(sample)
        
        balanced = []
        for label, label_samples in by_label.items():
            if len(label_samples) > max_per_class:
                balanced.extend(random.sample(label_samples, max_per_class))
            else:
                balanced.extend(label_samples)
        
        return balanced
    
    def train(
        self,
        train_samples: List[FieldSample],
        val_samples: List[FieldSample],
        epochs: int = 50,
        batch_size: int = 32,
        lr: float = 0.001,
        patience: int = 10
    ) -> Dict:
        """
        Train the model.
        
        Args:
            train_samples: Training data
            val_samples: Validation data
            epochs: Max training epochs
            batch_size: Batch size
            lr: Learning rate
            patience: Early stopping patience
            
        Returns:
            Training history
        """
        print(f"\n{'='*60}")
        print("STARTING TRAINING")
        print(f"{'='*60}\n")
        
        # Create datasets
        print("Computing embeddings...")
        train_dataset = FieldDataset(train_samples)
        val_dataset = FieldDataset(val_samples)
        
        # Create dataloaders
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
        
        # Create model
        embedding_dim = train_dataset.get_embedding_dim()
        self.model = create_model(
            model_type="standard",
            embedding_dim=embedding_dim,
            hidden_dim1=256,
            hidden_dim2=128,
            num_classes=NUM_CLASSES,
            dropout=0.3
        )
        self.model = self.model.to(self.device)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        # Training loop
        best_val_loss = float('inf')
        best_model_state = None
        patience_counter = 0
        
        for epoch in range(epochs):
            # Train
            self.model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            for embeddings, labels in train_loader:
                embeddings = embeddings.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(embeddings)
                loss = criterion(outputs, labels)
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                
                train_loss += loss.item() * embeddings.size(0)
                _, predicted = torch.max(outputs, 1)
                train_correct += (predicted == labels).sum().item()
                train_total += labels.size(0)
            
            train_loss /= train_total
            train_acc = train_correct / train_total
            
            # Validate
            self.model.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for embeddings, labels in val_loader:
                    embeddings = embeddings.to(self.device)
                    labels = labels.to(self.device)
                    
                    outputs = self.model(embeddings)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item() * embeddings.size(0)
                    _, predicted = torch.max(outputs, 1)
                    val_correct += (predicted == labels).sum().item()
                    val_total += labels.size(0)
            
            val_loss /= val_total
            val_acc = val_correct / val_total
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            
            # Print progress
            print(f"Epoch {epoch+1:3d}/{epochs} | "
                  f"Train: {train_loss:.4f} ({train_acc:.1%}) | "
                  f"Val: {val_loss:.4f} ({val_acc:.1%})")
            
            # Scheduler step
            scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss - 0.001:
                best_val_loss = val_loss
                best_model_state = self.model.state_dict().copy()
                patience_counter = 0
                print(f"  ✓ New best model (val_loss: {val_loss:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\n⚠️ Early stopping at epoch {epoch+1}")
                    break
        
        # Restore best model
        if best_model_state:
            self.model.load_state_dict(best_model_state)
        
        return self.history
    
    def save_model(self, name: str = "field_classifier"):
        """Save the trained model"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save with timestamp
        model_path = self.model_dir / f"{name}_{timestamp}.pt"
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'embedding_dim': self.model.embedding_dim,
                'num_classes': self.model.num_classes
            },
            'history': self.history
        }, model_path)
        
        # Also save as latest
        latest_path = self.model_dir / f"{name}_latest.pt"
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'embedding_dim': self.model.embedding_dim,
                'num_classes': self.model.num_classes
            },
            'history': self.history
        }, latest_path)
        
        print(f"\n✓ Model saved to {model_path}")
        print(f"✓ Latest: {latest_path}")
        
        return str(model_path)
    
    def test_model(self, test_contexts: List[str] = None):
        """Quick test of the model"""
        if test_contexts is None:
            test_contexts = [
                "First name",
                "Cognome",
                "Date of birth",
                "Email",
                "Passport number",
                "University name",
                "English level",
                "Submit",
                "Country of birth",
                "Field of study"
            ]
        
        print(f"\n{'='*60}")
        print("MODEL TEST")
        print(f"{'='*60}\n")
        
        if self.encoder is None:
            self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        
        self.model.eval()
        
        for context in test_contexts:
            embedding = self.encoder.encode(context, convert_to_tensor=True)
            embedding = embedding.unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                logits = self.model(embedding)
                probs = torch.softmax(logits, dim=-1)
                confidence, predicted = torch.max(probs, dim=-1)
                
                key = IDX_TO_KEY[predicted.item()]
                conf = confidence.item()
            
            status = "✅" if conf > 0.7 else "⚠️" if conf > 0.4 else "❌"
            print(f"{status} '{context}' → {key} ({conf:.1%})")


def run_full_training(
    epochs: int = 50,
    augment: int = 5,
    synthetic: int = 15
):
    """Run full training pipeline"""
    print("\n" + "🧠" * 30)
    print("ENHANCED NEURAL NETWORK TRAINING")
    print("🧠" * 30 + "\n")
    
    trainer = EnhancedTrainer()
    
    # Prepare data
    train_samples, val_samples = trainer.prepare_training_data(
        augment_factor=augment,
        synthetic_samples_per_key=synthetic,
        include_synthetic=True
    )
    
    # Train
    trainer.train(
        train_samples,
        val_samples,
        epochs=epochs
    )
    
    # Save
    trainer.save_model("field_classifier")
    
    # Test
    trainer.test_model()
    
    print("\n✅ Training complete!")
    return trainer


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Train NN from scraped data")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--augment", type=int, default=5, help="Augmentation factor")
    parser.add_argument("--synthetic", type=int, default=15, help="Synthetic samples per key")
    parser.add_argument("--data-dir", type=str, default="training_data", help="Data directory")
    
    args = parser.parse_args()
    
    trainer = EnhancedTrainer(data_dir=args.data_dir)
    
    train_samples, val_samples = trainer.prepare_training_data(
        augment_factor=args.augment,
        synthetic_samples_per_key=args.synthetic
    )
    
    trainer.train(train_samples, val_samples, epochs=args.epochs)
    trainer.save_model("field_classifier")
    trainer.test_model()


if __name__ == "__main__":
    main()

