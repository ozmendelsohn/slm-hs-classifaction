"""
HS Code Classification - Quickstart Script

This script automates the entire setup process:
1. Checks dependencies
2. Generates dataset
3. Trains model
4. Runs inference demo

Run this for a complete end-to-end setup!
"""

import subprocess
import sys
import os
from pathlib import Path


def print_section(title: str):
    """Print a formatted section header."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60 + "\n")


def check_python_version():
    """Check if Python version is adequate."""
    print_section("Checking Python Version")

    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")

    if version.major < 3 or (version.major == 3 and version.minor < 11):
        print("\n❌ Error: Python 3.11 or higher is required!")
        print(f"   Current version: {version.major}.{version.minor}.{version.micro}")
        print("\nPlease upgrade Python and try again.")
        return False

    print("✓ Python version is adequate")
    return True


def check_dependencies():
    """Check if required packages are installed."""
    print_section("Checking Dependencies")

    required_packages = [
        "torch",
        "transformers",
        "peft",
        "datasets",
        "accelerate"
    ]

    missing_packages = []

    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package} is installed")
        except ImportError:
            print(f"✗ {package} is NOT installed")
            missing_packages.append(package)

    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("\nPlease install dependencies first:")
        print("  uv sync")
        return False

    print("\n✓ All dependencies are installed")
    return True


def generate_dataset():
    """Generate the training dataset."""
    print_section("Step 1: Generating Dataset")

    # Check if dataset already exists
    data_dir = Path("data")
    train_file = data_dir / "train.jsonl"
    val_file = data_dir / "val.jsonl"

    if train_file.exists() and val_file.exists():
        print("⚠️  Dataset already exists!")
        response = input("Do you want to regenerate? (y/N): ").strip().lower()
        if response != 'y':
            print("Skipping dataset generation...")
            return True

    # Run dataset generation
    print("Running: python generate_dataset.py\n")

    try:
        result = subprocess.run(
            [sys.executable, "generate_dataset.py"],
            check=True,
            capture_output=False,
            text=True
        )
        print("\n✓ Dataset generated successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Dataset generation failed!")
        print(f"Error: {e}")
        return False


def train_model():
    """Train the LoRA model."""
    print_section("Step 2: Training Model")

    # Check if model already exists
    adapter_dir = Path("lora-adapter")
    if adapter_dir.exists() and (adapter_dir / "adapter_config.json").exists():
        print("⚠️  Trained model already exists!")
        response = input("Do you want to retrain? (y/N): ").strip().lower()
        if response != 'y':
            print("Skipping model training...")
            return True

    print("Running: python train_lora.py\n")
    print("⚠️  This may take several hours depending on your hardware!")
    print("   You can interrupt with Ctrl+C and resume later.\n")

    response = input("Do you want to continue? (Y/n): ").strip().lower()
    if response == 'n':
        print("Skipping model training...")
        return True

    try:
        result = subprocess.run(
            [sys.executable, "train_lora.py"],
            check=True,
            capture_output=False,
            text=True
        )
        print("\n✓ Model trained successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Training failed!")
        print(f"Error: {e}")
        return False
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user!")
        print("You can resume training later by running:")
        print("  python train_lora.py")
        return False


def run_inference_demo():
    """Run inference demo."""
    print_section("Step 3: Running Inference Demo")

    print("Running: python inference.py demo\n")

    try:
        result = subprocess.run(
            [sys.executable, "inference.py", "demo"],
            check=True,
            capture_output=False,
            text=True
        )
        print("\n✓ Inference demo completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Inference demo failed!")
        print(f"Error: {e}")
        return False


def print_next_steps():
    """Print next steps for the user."""
    print_section("Setup Complete! 🎉")

    print("Your HS Code Classification system is ready to use!\n")

    print("What you can do next:\n")

    print("1. Run interactive mode:")
    print("   python inference.py interactive\n")

    print("2. Use the Python API:")
    print("   from inference import HSCodeClassifier")
    print("   classifier = HSCodeClassifier()")
    print("   code = classifier.predict('Fresh organic apples')")
    print("   print(f'HS Code: {code}')\n")

    print("3. Customize the dataset:")
    print("   - Edit generate_dataset.py to add more HS codes")
    print("   - Regenerate: python generate_dataset.py")
    print("   - Retrain: python train_lora.py\n")

    print("4. Deploy as an API:")
    print("   - Check USAGE_EXAMPLES.md for Flask/FastAPI examples\n")

    print("5. Read the documentation:")
    print("   - COMPLETE_GUIDE.md - Comprehensive guide")
    print("   - QUICK_REFERENCE.md - Command cheat sheet")
    print("   - USAGE_EXAMPLES.md - Code examples\n")

    print("=" * 60)


def main():
    """Main quickstart function."""
    print("=" * 60)
    print("HS Code Classification - Quickstart Setup")
    print("=" * 60)

    print("\nThis script will:")
    print("  1. Check dependencies")
    print("  2. Generate training dataset (50,000 samples)")
    print("  3. Train the LoRA model (may take hours)")
    print("  4. Run inference demo")

    print("\n⚠️  Note: The entire process may take several hours!")
    print("   You can run each step individually if preferred.\n")

    response = input("Do you want to continue? (Y/n): ").strip().lower()
    if response == 'n':
        print("\nQuickstart cancelled.")
        print("\nTo run steps individually:")
        print("  1. python generate_dataset.py")
        print("  2. python train_lora.py")
        print("  3. python inference.py demo")
        sys.exit(0)

    # Step 0: Check Python version
    if not check_python_version():
        sys.exit(1)

    # Step 0.5: Check dependencies
    if not check_dependencies():
        sys.exit(1)

    # Step 1: Generate dataset
    if not generate_dataset():
        print("\n❌ Quickstart failed at dataset generation!")
        sys.exit(1)

    # Step 2: Train model
    if not train_model():
        print("\n❌ Quickstart failed at model training!")
        print("\nYou can complete the setup later by running:")
        print("  python train_lora.py")
        print("  python inference.py demo")
        sys.exit(1)

    # Step 3: Run inference demo
    if not run_inference_demo():
        print("\n❌ Quickstart failed at inference demo!")
        print("\nThe model is trained but inference failed.")
        print("Try running manually:")
        print("  python inference.py demo")
        sys.exit(1)

    # Print next steps
    print_next_steps()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Quickstart interrupted by user!")
        print("\nYou can run individual steps:")
        print("  python generate_dataset.py")
        print("  python train_lora.py")
        print("  python inference.py demo")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
