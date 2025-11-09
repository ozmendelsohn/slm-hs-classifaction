"""
Test inference with the fine-tuned LoRA model
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Configuration
BASE_MODEL = "HuggingFaceTB/SmolLM-135M"
ADAPTER_PATH = "./lora-adapter-test"

def test_inference():
    """Test inference with the fine-tuned model."""

    print("=" * 60)
    print("Testing Fine-Tuned HS Code Classification Model")
    print("=" * 60)

    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    # Load base model
    print(f"Loading base model: {BASE_MODEL}")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        device_map=None,
        trust_remote_code=True
    )

    # Load LoRA adapter
    print(f"Loading LoRA adapter from: {ADAPTER_PATH}")
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

    print("\n✓ Model loaded successfully!")

    # Test cases
    test_cases = [
        "Classify the following product into an HS code: Fresh red apples from Washington",
        "Classify the following product into an HS code: Roasted coffee beans, Arabica",
        "Classify the following product into an HS code: Cotton men's trousers",
        "Classify the following product into an HS code: iPhone smartphone 128GB",
        "Classify the following product into an HS code: Wooden office desk",
    ]

    print("\n" + "=" * 60)
    print("Testing Predictions")
    print("=" * 60)

    for i, test_input in enumerate(test_cases, 1):
        print(f"\nTest {i}:")
        print(f"Input: {test_input}")

        # Tokenize
        inputs = tokenizer(
            test_input + "\nAnswer:",
            return_tensors="pt",
            truncation=True,
            max_length=256
        )

        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=10,
                num_beams=1,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        # Decode
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract the predicted HS code (should be 6 digits after "Answer:")
        if "Answer:" in response:
            prediction = response.split("Answer:")[-1].strip().split()[0]
        else:
            prediction = response[len(test_input):].strip()

        print(f"Prediction: {prediction}")

    print("\n" + "=" * 60)
    print("✓ Inference test complete!")
    print("=" * 60)

    print("\nModel is successfully fine-tuned and can generate predictions!")
    print("\nNote: These are quick tests. For production use:")
    print("  - Train on full dataset (50,000 samples)")
    print("  - Train for more epochs (3+)")
    print("  - Use GPU for better performance")
    print("  - Evaluate accuracy on validation set")

if __name__ == "__main__":
    test_inference()
