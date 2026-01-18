#!/usr/bin/env python3
"""
Neural Network CLI

Command-line interface for training and testing the field classifier.
"""

import argparse
import sys
import os

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from neural_network.trainer import FieldTrainer, quick_train
from neural_network.predictor import FieldPredictor, load_predictor
from neural_network.data_collector import FieldDataCollector
from neural_network.labels import PROFILE_KEYS


def cmd_train(args):
    """Train a new model"""
    print("\n" + "="*60)
    print("TRAINING NEURAL NETWORK")
    print("="*60 + "\n")
    
    trainer = quick_train(
        epochs=args.epochs,
        samples_per_key=args.samples,
        model_name=args.name
    )
    
    print("\n✅ Training complete!")


def cmd_test(args):
    """Test the model with sample inputs"""
    print("\n" + "="*60)
    print("TESTING NEURAL NETWORK")
    print("="*60 + "\n")
    
    try:
        predictor = load_predictor(args.model_dir)
    except FileNotFoundError:
        print("❌ No trained model found. Run 'train' first.")
        return
    
    # Test samples
    test_contexts = [
        "First name",
        "Last name",
        "Date of birth",
        "Email address",
        "Passport number",
        "University name",
        "High school graduation year",
        "English level",
        "Current address",
        "Phone number",
        "Gender",
        "Nationality",
        "Field of study",
        "GPA",
        "Emergency contact",
        "Submit",  # Should be UNKNOWN
        "Save",    # Should be UNKNOWN
    ]
    
    print(f"Testing with {len(test_contexts)} samples:\n")
    print("-" * 60)
    
    correct = 0
    for context in test_contexts:
        prediction = predictor.predict(context)
        
        # Simple heuristic to check if prediction makes sense
        context_lower = context.lower()
        key_lower = prediction.predicted_key.lower()
        
        # Check if context keywords appear in the key
        is_sensible = any(word in key_lower for word in context_lower.split())
        
        status = "✅" if prediction.confidence > 0.5 else "⚠️"
        print(f"{status} '{context}'")
        print(f"   → {prediction.predicted_key} ({prediction.confidence:.1%})")
        print()
    
    print("-" * 60)


def cmd_predict(args):
    """Predict for a specific input"""
    try:
        predictor = load_predictor(args.model_dir)
    except FileNotFoundError:
        print("❌ No trained model found. Run 'train' first.")
        return
    
    prediction = predictor.predict(args.context)
    print(predictor.explain_prediction(prediction))


def cmd_interactive(args):
    """Interactive prediction mode"""
    print("\n" + "="*60)
    print("INTERACTIVE PREDICTION MODE")
    print("="*60)
    print("Enter field contexts to predict. Type 'quit' to exit.\n")
    
    try:
        predictor = load_predictor(args.model_dir)
    except FileNotFoundError:
        print("❌ No trained model found. Run 'train' first.")
        return
    
    while True:
        try:
            context = input("\n🔍 Enter field context: ").strip()
            
            if context.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not context:
                continue
            
            prediction = predictor.predict(context)
            print(f"\n{predictor.explain_prediction(prediction)}")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break


def cmd_generate_data(args):
    """Generate synthetic training data"""
    print("\n" + "="*60)
    print("GENERATING SYNTHETIC DATA")
    print("="*60 + "\n")
    
    collector = FieldDataCollector(data_dir=args.output)
    count = collector.generate_synthetic_data(samples_per_key=args.samples)
    filepath = collector.save()
    
    stats = collector.get_stats()
    print(f"\n📊 Generated {count} samples")
    print(f"   Labels: {len(stats['by_label'])}")
    print(f"   Saved to: {filepath}")


def cmd_list_labels(args):
    """List all profile keys"""
    print("\n" + "="*60)
    print("PROFILE KEYS (Labels)")
    print("="*60 + "\n")
    
    current_section = ""
    for key in PROFILE_KEYS:
        if "." in key:
            section = key.split(".")[0]
            if section != current_section:
                current_section = section
                print(f"\n[{section.upper()}]")
            print(f"  - {key}")
        else:
            print(f"  - {key}")


def main():
    parser = argparse.ArgumentParser(
        description="Neural Network CLI for Field Classification",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train a new model")
    train_parser.add_argument("--epochs", type=int, default=30, help="Training epochs")
    train_parser.add_argument("--samples", type=int, default=30, help="Samples per key")
    train_parser.add_argument("--name", type=str, default="field_classifier", help="Model name")
    
    # Test command
    test_parser = subparsers.add_parser("test", help="Test the model")
    test_parser.add_argument("--model-dir", type=str, default="models", help="Model directory")
    
    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Predict for a context")
    predict_parser.add_argument("context", type=str, help="Field context to predict")
    predict_parser.add_argument("--model-dir", type=str, default="models", help="Model directory")
    
    # Interactive command
    interactive_parser = subparsers.add_parser("interactive", help="Interactive mode")
    interactive_parser.add_argument("--model-dir", type=str, default="models", help="Model directory")
    
    # Generate data command
    generate_parser = subparsers.add_parser("generate-data", help="Generate synthetic data")
    generate_parser.add_argument("--samples", type=int, default=30, help="Samples per key")
    generate_parser.add_argument("--output", type=str, default="training_data", help="Output directory")
    
    # List labels command
    subparsers.add_parser("labels", help="List all profile keys")
    
    args = parser.parse_args()
    
    if args.command == "train":
        cmd_train(args)
    elif args.command == "test":
        cmd_test(args)
    elif args.command == "predict":
        cmd_predict(args)
    elif args.command == "interactive":
        cmd_interactive(args)
    elif args.command == "generate-data":
        cmd_generate_data(args)
    elif args.command == "labels":
        cmd_list_labels(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

