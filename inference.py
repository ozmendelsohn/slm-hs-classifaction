"""
HS Code Classification - Inference Script

This script provides inference capabilities for the trained HS code classification model.
Supports demo mode, interactive mode, and programmatic API usage.
"""

import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from typing import List, Optional


class HSCodeClassifier:
    """HS Code Classification using fine-tuned SLM."""

    def __init__(
        self,
        model_path: str = "facebook/MobileLLM-Pro",
        adapter_path: str = "./lora-adapter",
        device: Optional[str] = None
    ):
        """
        Initialize the HS Code classifier.

        Args:
            model_path: Path to the base model
            adapter_path: Path to the LoRA adapter
            device: Device to use ('cuda', 'cpu', or None for auto)
        """
        # Set device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"Loading model on {self.device}...")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load base model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
            trust_remote_code=True
        )

        # Load LoRA adapter
        try:
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            print("✓ Model and adapter loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading adapter: {e}")
            print(f"Make sure you've trained the model first:")
            print(f"  python train_lora.py")
            raise

        self.model.eval()

    def predict(self, description: str, max_length: int = 10) -> str:
        """
        Predict HS code for a product description.

        Args:
            description: Product description
            max_length: Maximum tokens to generate

        Returns:
            Predicted HS code (6 digits)
        """
        # Format prompt
        prompt = f"Classify the following product into an HS code: {description}\nAnswer:"

        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                temperature=0.1,  # Low temperature for more deterministic output
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # Decode
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract HS code (should be 6 digits after "Answer:")
        try:
            # Split by "Answer:" and get the part after it
            answer_part = generated_text.split("Answer:")[-1].strip()

            # Extract first 6 digits
            hs_code = ""
            for char in answer_part:
                if char.isdigit():
                    hs_code += char
                    if len(hs_code) == 6:
                        break

            # Validate
            if len(hs_code) == 6:
                return hs_code
            else:
                return "000000"  # Return unclassifiable if format is wrong

        except Exception:
            return "000000"

    def batch_predict(self, descriptions: List[str], batch_size: int = 8) -> List[str]:
        """
        Predict HS codes for multiple descriptions.

        Args:
            descriptions: List of product descriptions
            batch_size: Batch size for processing

        Returns:
            List of predicted HS codes
        """
        predictions = []

        for i in range(0, len(descriptions), batch_size):
            batch = descriptions[i:i + batch_size]
            for description in batch:
                hs_code = self.predict(description)
                predictions.append(hs_code)

        return predictions


def demo_mode(classifier: HSCodeClassifier):
    """Run demo mode with predefined examples."""
    print("\n" + "=" * 60)
    print("Demo Mode - Testing with example products")
    print("=" * 60 + "\n")

    # Example products
    examples = [
        "Fresh red apples from Washington state",
        "Arabica coffee beans, not roasted, 1kg bag",
        "Roasted coffee, medium roast, ground, 500g",
        "Craft IPA beer, 330ml bottle",
        "Red wine, Cabernet Sauvignon, France, 750ml",
        "Blue jeans, cotton, size 32",
        "White dress shirt, cotton, size L",
        "Nike running shoes, size 10, black",
        "Crystal wine glasses, set of 6",
        "Intel Core i7 processor, 64-bit",
        "Oak desk, varnished finish, modern style",
        "Frozen shrimp, large, 1kg, peeled",
        "Assam black tea, loose leaf, 250g",
        "Basmati rice, white, 5kg",
        "Raw cane sugar, organic, 1kg",
        "Ethanol 95%, industrial grade, 5L",
        "Crude oil, light sweet, barrel",
        "Polypropylene pellets, homopolymer, 25kg",
        "Raw cotton, upland, premium grade, 500kg",
        "Ferro-chromium, high carbon, 1 ton",
        "Railway rails, steel, 25m",
        "Rotary gear pump, electric, industrial",
        "Apple iPhone 14, 128GB, black",
        "Toyota Camry 2023, 2.5L, gasoline",
        "Oak office desk, executive style",
        "Random miscellaneous items"
    ]

    for i, example in enumerate(examples, 1):
        hs_code = classifier.predict(example)
        print(f"{i}. \"{example}\"")
        print(f"   → HS Code: {hs_code}\n")


def interactive_mode(classifier: HSCodeClassifier):
    """Run interactive mode where user can input descriptions."""
    print("\n" + "=" * 60)
    print("Interactive Mode")
    print("=" * 60)
    print("\nEnter product descriptions to classify.")
    print("Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            # Get user input
            description = input("Enter product description: ").strip()

            if description.lower() in ['quit', 'exit', 'q']:
                print("\nExiting...")
                break

            if not description:
                print("Please enter a description.\n")
                continue

            # Predict
            hs_code = classifier.predict(description)
            print(f"Predicted HS Code: {hs_code}\n")

        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}\n")


def main():
    """Main function."""
    # Check command line arguments
    mode = sys.argv[1] if len(sys.argv) > 1 else "demo"

    if mode not in ["demo", "interactive"]:
        print("Usage: python inference.py [demo|interactive]")
        print("\nModes:")
        print("  demo        - Run demo with predefined examples")
        print("  interactive - Interactive mode for custom input")
        sys.exit(1)

    # Initialize classifier
    print("=" * 60)
    print("HS Code Classifier - Inference")
    print("=" * 60 + "\n")

    try:
        classifier = HSCodeClassifier(
            model_path="facebook/MobileLLM-Pro",
            adapter_path="./lora-adapter"
        )
    except Exception as e:
        print(f"\n❌ Failed to load model: {e}")
        print("\nMake sure you have:")
        print("  1. Generated the dataset: python generate_dataset.py")
        print("  2. Trained the model: python train_lora.py")
        sys.exit(1)

    # Run selected mode
    if mode == "demo":
        demo_mode(classifier)
    elif mode == "interactive":
        interactive_mode(classifier)

    print("\n" + "=" * 60)
    print("Thank you for using the HS Code Classifier!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
