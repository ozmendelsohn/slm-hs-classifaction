"""
HS Code Classification - LoRA Fine-tuning Test Script (Reduced for CPU testing)

This is a test version with reduced parameters to verify fine-tuning works.
"""

import json
import os
from pathlib import Path
from typing import Dict, List

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset


# Configuration
# Using SmolLM as an open alternative to MobileLLM-Pro (which is gated)
MODEL_NAME = "HuggingFaceTB/SmolLM-135M"  # Open alternative, 135M parameters
ADAPTER_OUTPUT_DIR = "./lora-adapter-test"
DATA_DIR = "./data"

# Reduced settings for CPU testing
MAX_TRAIN_SAMPLES = 1000  # Use only 1000 samples for quick test
MAX_VAL_SAMPLES = 100     # Use only 100 validation samples


def load_dataset_from_jsonl(file_path: str, max_samples: int = None) -> List[Dict]:
    """Load dataset from JSONL file."""
    data = []
    with open(file_path, 'r') as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            data.append(json.loads(line))
    return data


def prepare_training_data(examples: List[Dict], tokenizer) -> Dataset:
    """
    Prepare data for training.

    Format each example as: {prompt}{completion}
    """
    formatted_texts = []

    for example in examples:
        # Format: instruction + product description -> HS code
        text = f"{example['prompt']}\nAnswer: {example['completion']}"
        formatted_texts.append(text)

    # Tokenize
    tokenized = tokenizer(
        formatted_texts,
        truncation=True,
        max_length=256,  # Reduced from 512 for faster processing
        padding=False,
        return_tensors=None
    )

    # Create dataset
    dataset_dict = {
        "input_ids": tokenized["input_ids"],
        "attention_mask": tokenized["attention_mask"],
    }

    dataset = Dataset.from_dict(dataset_dict)
    return dataset


def main():
    """Main training function."""
    print("=" * 60)
    print("HS Code Classification - LoRA Fine-tuning TEST")
    print("=" * 60)
    print("\n⚠️  This is a TEST version with reduced parameters:")
    print(f"   - Training samples: {MAX_TRAIN_SAMPLES}")
    print(f"   - Validation samples: {MAX_VAL_SAMPLES}")
    print(f"   - Epochs: 1")
    print(f"   - Max sequence length: 256")
    print()

    # Check if data exists
    train_file = Path(DATA_DIR) / "train.jsonl"
    val_file = Path(DATA_DIR) / "val.jsonl"

    if not train_file.exists() or not val_file.exists():
        print("\n❌ Error: Training data not found!")
        print(f"Please run 'python generate_dataset.py' first to create the dataset.")
        print(f"Expected files:")
        print(f"  - {train_file}")
        print(f"  - {val_file}")
        return

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Add padding token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load and prepare datasets (with limits)
    print(f"Loading training data (max {MAX_TRAIN_SAMPLES} samples)...")
    train_examples = load_dataset_from_jsonl(train_file, MAX_TRAIN_SAMPLES)
    print(f"  Training samples: {len(train_examples)}")

    print(f"Loading validation data (max {MAX_VAL_SAMPLES} samples)...")
    val_examples = load_dataset_from_jsonl(val_file, MAX_VAL_SAMPLES)
    print(f"  Validation samples: {len(val_examples)}")

    print("\nPreparing datasets for training...")
    train_dataset = prepare_training_data(train_examples, tokenizer)
    val_dataset = prepare_training_data(val_examples, tokenizer)

    # Load base model
    print(f"\nLoading base model: {MODEL_NAME}")
    print("This may take a few minutes...")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,  # Use float32 for CPU
        device_map=None,  # No device_map for CPU
        trust_remote_code=True
    )

    # Configure LoRA
    print("\nConfiguring LoRA...")
    lora_config = LoraConfig(
        r=8,                               # Reduced rank from 16 to 8
        lora_alpha=16,                     # Reduced scaling factor
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    # Apply LoRA to the model
    print("Applying LoRA to model...")
    model = get_peft_model(model, lora_config)

    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n📊 Model Statistics:")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable %: {100 * trainable_params / total_params:.2f}%")

    # Training arguments (optimized for CPU testing)
    print("\nConfiguring training arguments...")
    training_args = TrainingArguments(
        output_dir=ADAPTER_OUTPUT_DIR,
        num_train_epochs=1,                # Only 1 epoch for testing
        per_device_train_batch_size=2,     # Smaller batch size
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,     # More accumulation steps
        learning_rate=2e-4,
        warmup_steps=50,                   # Reduced warmup
        logging_steps=50,                  # More frequent logging
        save_steps=500,
        eval_strategy="steps",             # Changed from evaluation_strategy to eval_strategy
        eval_steps=250,                    # More frequent eval
        save_total_limit=1,
        bf16=False,                        # No BF16 on CPU
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False,
        report_to="none",
    )

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )

    # Initialize trainer
    print("\nInitializing trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    # Train
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    print("\nRunning on CPU - this will be slower than GPU.")
    print("Progress will be logged every 50 steps.\n")

    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user!")
        print("Saving current checkpoint...")

    # Save the final model
    print("\n" + "=" * 60)
    print("Training complete! Saving model...")
    print("=" * 60)

    model.save_pretrained(ADAPTER_OUTPUT_DIR)
    tokenizer.save_pretrained(ADAPTER_OUTPUT_DIR)

    print(f"\n✓ Test model saved to: {ADAPTER_OUTPUT_DIR}")
    print("\nTest training completed successfully!")
    print("\nFor full training, use: uv run python train_lora.py")


if __name__ == "__main__":
    # Check for GPU
    if torch.cuda.is_available():
        print(f"🎮 GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("⚠️  No GPU detected - training will use CPU (slower)")
        print("   This is expected for testing purposes")

    print()
    main()
