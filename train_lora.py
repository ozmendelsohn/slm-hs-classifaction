"""
HS Code Classification - LoRA Fine-tuning Script

This script fine-tunes the MobileLLM-Pro model using LoRA (Low-Rank Adaptation)
for HS code classification.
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
MODEL_NAME = "facebook/MobileLLM-Pro"
ADAPTER_OUTPUT_DIR = "./lora-adapter"
DATA_DIR = "./data"


def load_dataset_from_jsonl(file_path: str) -> List[Dict]:
    """Load dataset from JSONL file."""
    data = []
    with open(file_path, 'r') as f:
        for line in f:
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
        max_length=512,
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
    print("HS Code Classification - LoRA Fine-tuning")
    print("=" * 60)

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
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Add padding token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load and prepare datasets
    print("Loading training data...")
    train_examples = load_dataset_from_jsonl(train_file)
    print(f"  Training samples: {len(train_examples)}")

    print("Loading validation data...")
    val_examples = load_dataset_from_jsonl(val_file)
    print(f"  Validation samples: {len(val_examples)}")

    print("\nPreparing datasets for training...")
    train_dataset = prepare_training_data(train_examples, tokenizer)
    val_dataset = prepare_training_data(val_examples, tokenizer)

    # Load base model
    print(f"\nLoading base model: {MODEL_NAME}")
    print("This may take a few minutes...")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True
    )

    # Configure LoRA
    print("\nConfiguring LoRA...")
    lora_config = LoraConfig(
        r=16,                              # Rank of the update matrices
        lora_alpha=32,                     # Scaling factor
        target_modules=["q_proj", "v_proj"],  # Which modules to apply LoRA to
        lora_dropout=0.05,                 # Dropout probability
        bias="none",                       # Bias training strategy
        task_type=TaskType.CAUSAL_LM,     # Task type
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

    # Training arguments
    print("\nConfiguring training arguments...")
    training_args = TrainingArguments(
        output_dir=ADAPTER_OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        warmup_steps=500,
        logging_steps=100,
        save_steps=1000,
        eval_steps=500,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        evaluation_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False,
        report_to="none",  # Disable wandb, tensorboard, etc.
    )

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False  # We're doing causal LM, not masked LM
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
    print("\nThis may take several hours depending on your hardware.")
    print("Progress will be logged every 100 steps.\n")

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

    print(f"\n✓ Model saved to: {ADAPTER_OUTPUT_DIR}")
    print("\nYou can now use the trained model for inference:")
    print("  python inference.py demo")
    print("  python inference.py interactive")


if __name__ == "__main__":
    # Check for GPU
    if torch.cuda.is_available():
        print(f"🎮 GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("⚠️  No GPU detected - training will use CPU (slower)")
        print("   Consider using a GPU for faster training")

    print()
    main()
