"""
Neural Network Trainer

Handles model training with:
- Learning rate scheduling
- Early stopping
- Model checkpointing
- Training visualization
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import json

from .model import FieldClassifierNN, create_model
from .dataset import FieldDataset, create_dataloaders
from .data_collector import FieldDataCollector, FieldSample
from .labels import NUM_CLASSES, IDX_TO_KEY


class FieldTrainer:
    """
    Trainer for the field classifier neural network.
    
    Features:
    - Automatic data generation and loading
    - Training with validation
    - Learning rate scheduling
    - Early stopping
    - Model saving/loading
    """
    
    def __init__(
        self,
        model: Optional[nn.Module] = None,
        device: str = "auto",
        model_dir: str = "models"
    ):
        """
        Initialize the trainer.
        
        Args:
            model: Neural network model (created if None)
            device: Device to train on ("auto", "cpu", or "cuda")
            model_dir: Directory to save models
        """
        # Set device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Initialize model
        self.model = model if model else create_model()
        self.model = self.model.to(self.device)
        
        # Training state
        self.optimizer = None
        self.scheduler = None
        self.criterion = nn.CrossEntropyLoss()
        
        # History
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'lr': []
        }
        
        # Model directory
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
    
    def prepare_data(
        self,
        data_collector: Optional[FieldDataCollector] = None,
        generate_synthetic: bool = True,
        synthetic_samples_per_key: int = 30,
        train_ratio: float = 0.8
    ) -> Tuple[DataLoader, DataLoader]:
        """
        Prepare training and validation data.
        
        Args:
            data_collector: Data collector with samples
            generate_synthetic: Whether to generate synthetic data
            synthetic_samples_per_key: Number of synthetic samples per key
            train_ratio: Train/val split ratio
            
        Returns:
            (train_loader, val_loader) tuple
        """
        if data_collector is None:
            data_collector = FieldDataCollector()
        
        if generate_synthetic:
            count = data_collector.generate_synthetic_data(synthetic_samples_per_key)
            print(f"Generated {count} synthetic samples")
        
        # Split data
        train_samples, val_samples = FieldDataset.split_dataset(
            data_collector.samples,
            train_ratio=train_ratio
        )
        
        print(f"Training samples: {len(train_samples)}")
        print(f"Validation samples: {len(val_samples)}")
        
        # Create dataloaders
        return create_dataloaders(train_samples, val_samples)
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
        lr: float = 0.001,
        weight_decay: float = 0.01,
        patience: int = 10,
        min_delta: float = 0.001
    ) -> Dict[str, List[float]]:
        """
        Train the model.
        
        Args:
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            epochs: Number of epochs
            lr: Learning rate
            weight_decay: L2 regularization
            patience: Early stopping patience
            min_delta: Minimum improvement for early stopping
            
        Returns:
            Training history dictionary
        """
        # Setup optimizer and scheduler
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )
        
        # Early stopping
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        print(f"\n{'='*60}")
        print("Starting training...")
        print(f"{'='*60}\n")
        
        for epoch in range(epochs):
            # Training phase
            train_loss, train_acc = self._train_epoch(train_loader)
            
            # Validation phase
            val_loss, val_acc = self._validate_epoch(val_loader)
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)
            
            # Print progress
            print(f"Epoch {epoch+1:3d}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2%} | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2%} | "
                  f"LR: {current_lr:.6f}")
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            # Early stopping check
            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = self.model.state_dict().copy()
                print(f"  ✓ New best model (val_loss: {val_loss:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\n⚠️ Early stopping triggered after {epoch+1} epochs")
                    break
        
        # Restore best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            print(f"\n✓ Restored best model (val_loss: {best_val_loss:.4f})")
        
        return self.history
    
    def _train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """Run one training epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for embeddings, labels in train_loader:
            embeddings = embeddings.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(embeddings)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item() * embeddings.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
        
        avg_loss = total_loss / total
        accuracy = correct / total
        return avg_loss, accuracy
    
    def _validate_epoch(self, val_loader: DataLoader) -> Tuple[float, float]:
        """Run one validation epoch"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for embeddings, labels in val_loader:
                embeddings = embeddings.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(embeddings)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item() * embeddings.size(0)
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
        
        avg_loss = total_loss / total
        accuracy = correct / total
        return avg_loss, accuracy
    
    def save_model(self, name: str = "field_classifier"):
        """Save the trained model"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save model weights
        model_path = os.path.join(self.model_dir, f"{name}_{timestamp}.pt")
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'embedding_dim': self.model.embedding_dim,
                'num_classes': self.model.num_classes
            },
            'history': self.history
        }, model_path)
        
        # Also save as "latest"
        latest_path = os.path.join(self.model_dir, f"{name}_latest.pt")
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'embedding_dim': self.model.embedding_dim,
                'num_classes': self.model.num_classes
            },
            'history': self.history
        }, latest_path)
        
        print(f"✓ Model saved to {model_path}")
        return model_path
    
    def load_model(self, path: str):
        """Load a trained model"""
        checkpoint = torch.load(path, map_location=self.device)
        
        # Recreate model if needed
        config = checkpoint.get('model_config', {})
        if config:
            self.model = create_model(
                embedding_dim=config.get('embedding_dim', 384),
                num_classes=config.get('num_classes', NUM_CLASSES)
            )
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.history = checkpoint.get('history', self.history)
        
        print(f"✓ Model loaded from {path}")
    
    def evaluate(self, test_loader: DataLoader) -> Dict[str, float]:
        """
        Evaluate the model on test data.
        
        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        correct = 0
        total = 0
        predictions = []
        actuals = []
        
        with torch.no_grad():
            for embeddings, labels in test_loader:
                embeddings = embeddings.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(embeddings)
                _, predicted = torch.max(outputs, 1)
                
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
                
                predictions.extend(predicted.cpu().numpy())
                actuals.extend(labels.cpu().numpy())
        
        accuracy = correct / total
        
        # Per-class accuracy
        class_correct = {}
        class_total = {}
        for pred, actual in zip(predictions, actuals):
            key = IDX_TO_KEY[actual]
            class_total[key] = class_total.get(key, 0) + 1
            if pred == actual:
                class_correct[key] = class_correct.get(key, 0) + 1
        
        return {
            'accuracy': accuracy,
            'total_samples': total,
            'correct': correct,
            'class_accuracy': {
                k: class_correct.get(k, 0) / v 
                for k, v in class_total.items()
            }
        }


def quick_train(
    epochs: int = 30,
    samples_per_key: int = 30,
    model_name: str = "field_classifier"
) -> FieldTrainer:
    """
    Quick function to train a new model from scratch.
    
    Args:
        epochs: Number of training epochs
        samples_per_key: Synthetic samples per profile key
        model_name: Name for saving the model
        
    Returns:
        Trained FieldTrainer instance
    """
    print("\n" + "🧠" * 30)
    print("NEURAL NETWORK TRAINING")
    print("🧠" * 30 + "\n")
    
    # Create trainer
    trainer = FieldTrainer()
    
    # Prepare data
    train_loader, val_loader = trainer.prepare_data(
        generate_synthetic=True,
        synthetic_samples_per_key=samples_per_key
    )
    
    # Train
    trainer.train(
        train_loader,
        val_loader,
        epochs=epochs
    )
    
    # Save
    trainer.save_model(model_name)
    
    # Evaluate
    results = trainer.evaluate(val_loader)
    print(f"\nFinal Accuracy: {results['accuracy']:.2%}")
    
    return trainer

