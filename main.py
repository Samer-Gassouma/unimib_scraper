#!/usr/bin/env python3
"""
UNIMIB AI Bot - Main Entry Point
AI-powered university application automation
"""

import argparse
import sys
import json
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from orchestrator import UnimibOrchestrator
from data import ApplicantProfile, MockProfileGenerator
from config import config
from utils import setup_logger

logger = setup_logger("main")


def run_full_automation(headless: bool = False, profile_path: str = None):
    """
    Run the complete automation flow.
    
    Args:
        headless: Run browser in headless mode
        profile_path: Optional path to a pre-filled profile JSON
    """
    print("\n" + "🎓" * 30)
    print("UNIMIB AI BOT v2.0")
    print("AI-Powered University Application Automation")
    print("🎓" * 30 + "\n")
    
    # Load profile if provided
    profile = None
    if profile_path and Path(profile_path).exists():
        logger.info(f"Loading profile from: {profile_path}")
        profile = ApplicantProfile.load(profile_path)
    
    # Create orchestrator
    orchestrator = UnimibOrchestrator(headless=headless)
    
    # Initialize
    orchestrator.initialize(profile=profile)
    
    # Run complete automation
    result = orchestrator.run_complete_automation()
    
    # Print summary
    if result.get("status") == "success":
        print("\n" + "✅" * 30)
        print("AUTOMATION COMPLETED SUCCESSFULLY!")
        print("✅" * 30)
        
        reg = result.get("registration", {})
        print(f"\n📧 Email: {reg.get('email')}")
        print(f"🔒 Password: {reg.get('password')}")
        print(f"👤 Name: {reg.get('name')}")
        
        filling = result.get("form_filling", {})
        print(f"\n📊 Form Filling Results:")
        print(f"   Fields filled: {filling.get('total_filled', 0)}")
        print(f"   Errors: {filling.get('total_errors', 0)}")
        
        print(f"\n📁 Results saved to: {config.data_dir}/")
    else:
        print("\n" + "❌" * 30)
        print("AUTOMATION FAILED")
        print("❌" * 30)
        print(f"Stage: {result.get('stage', 'unknown')}")
        print(f"Error: {result.get('message', 'Unknown error')}")
    
    return result


def run_registration_only(headless: bool = False):
    """Run only the registration flow"""
    print("\n🔐 Running registration only...")
    
    orchestrator = UnimibOrchestrator(headless=headless)
    orchestrator.initialize()
    
    success = orchestrator.run_registration_flow()
    
    if success:
        print("\n✅ Registration completed!")
        print(f"📧 Email: {orchestrator.profile.registration_email}")
        print(f"🔒 Password: {orchestrator.profile.registration_password}")
    else:
        print("\n❌ Registration failed!")
    
    return success


def run_form_filling_only(headless: bool = False, application_url: str = None):
    """Run only the form filling flow (requires existing session)"""
    if not application_url:
        print("❌ Application URL required for form-filling-only mode")
        return False
    
    print("\n🤖 Running AI form filling only...")
    
    orchestrator = UnimibOrchestrator(headless=headless)
    orchestrator.initialize()
    
    # Navigate to application
    orchestrator.browser.navigate(application_url)
    
    # Run form filling
    results = orchestrator.run_form_filling_flow()
    
    print(f"\n📊 Filled {results.get('total_filled', 0)} fields")
    print(f"❌ Errors: {results.get('total_errors', 0)}")
    
    return results


def generate_mock_profile(output_path: str = None):
    """Generate a mock applicant profile"""
    print("\n🎲 Generating mock profile...")
    
    profile = MockProfileGenerator.generate()
    
    output_path = output_path or "mock_profile.json"
    profile.save(output_path)
    
    print(f"✅ Profile saved to: {output_path}")
    print(f"   Name: {profile.personal.full_name}")
    print(f"   Nationality: {profile.personal.nationality}")
    print(f"   Education: {profile.education.university_name}")
    
    return profile


def test_ai_matching():
    """Test AI field matching"""
    from ai_core import FieldAnalyzer
    
    print("\n🧪 Testing AI field matching...")
    
    analyzer = FieldAnalyzer()
    
    # Generate mock profile
    profile = MockProfileGenerator.generate()
    flat_data = profile.to_flat_dict()
    analyzer.load_applicant_data(flat_data)
    
    # Test labels
    test_labels = [
        "First name",
        "Date of birth",
        "Passport number",
        "University name",
        "English level",
        "Email address",
        "Current address",
        "High school graduation year"
    ]
    
    print("\n" + "-" * 60)
    for label in test_labels:
        match = analyzer.find_match(label)
        if match:
            print(f"✅ '{label}'")
            print(f"   → {match.matched_key}: {match.matched_value}")
            print(f"   Confidence: {match.confidence:.2%}")
        else:
            print(f"❌ '{label}' - No match found")
        print()
    print("-" * 60)


def train_neural_network(args):
    """Train the neural network for field classification"""
    from neural_network.trainer import quick_train
    
    print("\n" + "🧠" * 30)
    print("TRAINING NEURAL NETWORK")
    print("🧠" * 30 + "\n")
    
    trainer = quick_train(
        epochs=getattr(args, 'epochs', 30),
        samples_per_key=getattr(args, 'samples', 30),
        model_name="field_classifier"
    )
    
    print("\n✅ Neural network training complete!")
    return 0


def test_neural_network(args):
    """Test the trained neural network"""
    from neural_network.predictor import load_predictor
    
    print("\n🧪 Testing Neural Network...")
    
    try:
        predictor = load_predictor("models")
    except FileNotFoundError:
        print("❌ No trained model found. Run with --train-nn first.")
        return 1
    
    test_contexts = [
        "First name",
        "Last name",
        "Date of birth",
        "Email address",
        "Passport number",
        "University name",
        "English level",
        "Current city",
        "Phone number",
        "Save",  # Should predict UNKNOWN/SKIP
    ]
    
    print("\n" + "-" * 60)
    for context in test_contexts:
        prediction = predictor.predict(context)
        status = "✅" if prediction.confidence > 0.5 else "⚠️"
        print(f"{status} '{context}'")
        print(f"   → {prediction.predicted_key} ({prediction.confidence:.1%})")
    print("-" * 60)
    
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="UNIMIB AI Bot - Automated University Application",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                          # Full automation
  python main.py --headless               # Run in headless mode
  python main.py --profile profile.json   # Use custom profile
  python main.py --mode register          # Registration only
  python main.py --mode fill --url URL    # Form filling only
  python main.py --test-ai                # Test AI matching
  python main.py --generate-profile       # Generate mock profile
  
Neural Network Commands:
  python main.py --train-nn               # Train with synthetic data
  python main.py --train-nn --epochs 50   # Train with custom epochs
  python main.py --test-nn                # Test neural network
  
Data Collection Pipeline:
  python main.py --scrape-data -e EMAIL -p PASSWORD    # Scrape form fields
  python main.py --label-data                          # Auto-label scraped data  
  python main.py --train-scraped                       # Train on real data
        """
    )
    
    parser.add_argument(
        "--mode", "-m",
        choices=["full", "register", "fill", "nn"],
        default="full",
        help="Automation mode: full, register, fill, nn (neural network)"
    )
    
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run browser in headless mode"
    )
    
    parser.add_argument(
        "--profile", "-p",
        type=str,
        help="Path to applicant profile JSON"
    )
    
    parser.add_argument(
        "--url",
        type=str,
        help="Application URL (for fill mode)"
    )
    
    parser.add_argument(
        "--test-ai",
        action="store_true",
        help="Test AI field matching"
    )
    
    parser.add_argument(
        "--generate-profile",
        action="store_true",
        help="Generate a mock profile and exit"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output path for generated profile"
    )
    
    # Neural Network arguments
    parser.add_argument(
        "--train-nn",
        action="store_true",
        help="Train the neural network for field classification"
    )
    
    parser.add_argument(
        "--test-nn",
        action="store_true",
        help="Test the trained neural network"
    )
    
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Number of training epochs for neural network"
    )
    
    parser.add_argument(
        "--samples",
        type=int,
        default=30,
        help="Synthetic samples per key for training"
    )
    
    # Data collection arguments
    parser.add_argument(
        "--scrape-data",
        action="store_true",
        help="Scrape form fields from website for training data"
    )
    
    parser.add_argument(
        "--label-data",
        action="store_true",
        help="Auto-label scraped data"
    )
    
    parser.add_argument(
        "--train-scraped",
        action="store_true",
        help="Train NN on scraped + labeled data"
    )
    
    parser.add_argument(
        "--email", "-e",
        type=str,
        help="Email for login (used with --scrape-data)"
    )
    
    parser.add_argument(
        "--password", "-P",
        type=str,
        help="Password for login (used with --scrape-data)"
    )
    
    args = parser.parse_args()
    
    # Handle special modes first
    if args.test_ai:
        test_ai_matching()
        return 0
    
    if args.generate_profile:
        generate_mock_profile(args.output)
        return 0
    
    if args.train_nn:
        return train_neural_network(args)
    
    if args.test_nn:
        return test_neural_network(args)
    
    # Data collection pipeline
    if args.scrape_data:
        from neural_network.scrape_training_data import run_scraper
        
        # If email and password provided, use them; otherwise do full registration
        full_flow = not (args.email and args.password)
        
        result = run_scraper(
            email=args.email,
            password=args.password,
            url=args.url,
            headless=args.headless,
            full_flow=full_flow
        )
        return 0 if result else 1
    
    if args.label_data:
        from neural_network.auto_labeler import AutoLabeler
        labeler = AutoLabeler()
        data_path = "neural_network/training_data/to_label.json"
        if os.path.exists(data_path):
            labeler.auto_label_file(data_path)
        else:
            print(f"❌ No data to label. Run --scrape-data first.")
        return 0
    
    if args.train_scraped:
        from neural_network.train_from_scraped import run_full_training
        run_full_training(
            epochs=getattr(args, 'epochs', 50),
            augment=5,
            synthetic=getattr(args, 'samples', 15)
        )
        return 0
    
    # Run automation
    try:
        # Neural Network mode
        if args.mode == "nn":
            from orchestrator_nn import NeuralNetworkOrchestrator
            
            print("\n" + "🧠" * 30)
            print("UNIMIB AI BOT - NEURAL NETWORK MODE")
            print("🧠" * 30 + "\n")
            
            orchestrator = NeuralNetworkOrchestrator(headless=args.headless)
            orchestrator.initialize()
            
            result = orchestrator.run_complete_automation()
            
            if result.get("status") == "success":
                print("\n✅ Neural Network automation completed!")
                return 0
            else:
                print("\n❌ Automation failed")
                return 1
        
        if args.mode == "full":
            result = run_full_automation(
                headless=args.headless,
                profile_path=args.profile
            )
            return 0 if result.get("status") == "success" else 1
        
        elif args.mode == "register":
            success = run_registration_only(headless=args.headless)
            return 0 if success else 1
        
        elif args.mode == "fill":
            results = run_form_filling_only(
                headless=args.headless,
                application_url=args.url
            )
            return 0 if results else 1
        
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user")
        return 130
    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

