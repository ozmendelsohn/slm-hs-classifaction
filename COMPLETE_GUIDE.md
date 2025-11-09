# Complete Guide: HS Code Classification with Small Language Models

## Table of Contents
1. [Introduction](#1-introduction)
2. [Prerequisites](#2-prerequisites)
3. [Installation & Setup](#3-installation--setup)
4. [Understanding the Dataset](#4-understanding-the-dataset)
5. [Generating the Dataset](#5-generating-the-dataset)
6. [Understanding LoRA Fine-tuning](#6-understanding-lora-fine-tuning)
7. [Training the Model](#7-training-the-model)
8. [Running Inference](#8-running-inference)
9. [Customization Guide](#9-customization-guide)
10. [Production Deployment](#10-production-deployment)
11. [Troubleshooting](#11-troubleshooting)
12. [Performance Optimization](#12-performance-optimization)
13. [API Integration](#13-api-integration)
14. [Testing & Validation](#14-testing--validation)

---

## 1. Introduction

### What is this project?

This project implements an **HS Code Classification system** using a fine-tuned Small Language Model (SLM). It takes product descriptions as input and predicts the appropriate Harmonized System (HS) code for customs classification.

### Key Features

- **50,000+ training samples** across 25 HS code categories
- **LoRA fine-tuning** for efficient model adaptation
- **Special handling** for unclassifiable items (code 000000)
- **Production-ready** with API integration examples
- **Lightweight** - runs on consumer hardware

### Architecture Overview

```
Input: "Fresh red apples from Washington state"
   ↓
[MobileLLM-Pro + LoRA Adapter]
   ↓
Output: "080810"
```

---

## 2. Prerequisites

### System Requirements

- **Python**: 3.11 or higher
- **RAM**: 8GB minimum, 16GB recommended
- **GPU**: NVIDIA GPU with 6GB+ VRAM (optional but recommended)
- **Storage**: 10GB free space

### Knowledge Requirements

- Basic Python programming
- Understanding of command-line interfaces
- Familiarity with machine learning concepts (helpful but not required)

---

## 3. Installation & Setup

### Step 1: Install uv

If you don't have uv installed:

```bash
# On macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# On Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Step 2: Clone the Repository

```bash
git clone <repository-url>
cd slm-hs-classifaction
```

### Step 3: Install Dependencies

```bash
# uv will automatically create a virtual environment and install dependencies
uv sync
```

This will install:
- PyTorch (deep learning framework)
- Transformers (Hugging Face library)
- PEFT (Parameter-Efficient Fine-Tuning)
- Datasets (data handling)
- Accelerate (distributed training)
- BitsAndBytes (quantization)
- Additional utilities

### Step 4: Verify Installation

```bash
uv run python -c "import torch; print(f'PyTorch: {torch.__version__}')"
uv run python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
```

---

## 4. Understanding the Dataset

### HS Code Structure

An HS code is a 6-digit number that classifies products:
- **First 2 digits**: Chapter (general category)
- **Next 2 digits**: Heading (specific category)
- **Last 2 digits**: Subheading (detailed classification)

Example: `080810`
- `08`: Edible fruit and nuts
- `08`: Apples, pears, and quinces
- `10`: Apples

### Dataset Categories

The dataset includes 25 common HS codes plus a special unclassifiable category:

| HS Code | Category | Examples |
|---------|----------|----------|
| 080810 | Apples | Fresh apples, dried apples |
| 090111 | Coffee | Coffee beans, roasted coffee |
| 220300 | Beer | Lager, ale, craft beer |
| 620342 | Trousers (cotton) | Jeans, cotton pants |
| 640399 | Footwear | Sneakers, boots |
| 000000 | Unclassifiable | Ambiguous or unclear items |

*See the full list in `generate_dataset.py`*

### Dataset Format

Each sample follows this format:

```json
{
  "prompt": "Classify the following product into an HS code: Fresh organic apples",
  "completion": "080810"
}
```

### Dataset Split

- **Training set**: 45,000 samples (90%)
- **Validation set**: 5,000 samples (10%)

---

## 5. Generating the Dataset

### Quick Start

```bash
uv run python generate_dataset.py
```

### What Happens

1. **Initialization**: Sets up random seed for reproducibility
2. **Sample Generation**: Creates 50,000 diverse product descriptions
3. **Splitting**: Divides into train (90%) and validation (10%) sets
4. **Saving**: Writes to `data/train.jsonl` and `data/val.jsonl`
5. **Statistics**: Saves distribution info to `data/dataset_stats.json`

### Output Files

```
data/
├── train.jsonl          # 45,000 training samples
├── val.jsonl            # 5,000 validation samples
├── dataset_stats.json   # Distribution statistics
└── full_dataset.json    # Preview of first 1,000 samples
```

### Customizing Sample Generation

To modify the templates, edit the `HS_CODES` dictionary in `generate_dataset.py`:

```python
HS_CODES = {
    "080810": {
        "category": "Apples",
        "templates": [
            "Fresh {adj} apples from {origin}",
            "{type} apples, {condition}",
            # Add more templates
        ],
        "variables": {
            "adj": ["red", "green", "organic"],
            "origin": ["Washington", "New Zealand"],
            # Add more variables
        }
    }
}
```

### Scaling the Dataset

To generate more samples:

```python
# In generate_dataset.py
DATASET_SIZE = 100000  # Change from 50000
```

---

## 6. Understanding LoRA Fine-tuning

### What is LoRA?

**LoRA (Low-Rank Adaptation)** is a technique that fine-tunes only a small subset of model parameters, making training:
- **Faster**: Less computation required
- **Cheaper**: Lower memory requirements
- **Efficient**: Smaller adapter files (MBs instead of GBs)

### How It Works

Instead of updating all model weights:
1. Freeze the base model (MobileLLM-Pro)
2. Add small trainable "adapter" layers
3. Train only the adapters
4. Merge adapters with base model for inference

### Benefits

- **Original model preserved**: Can switch between tasks
- **Low resource usage**: Trains on consumer GPUs
- **Quick experiments**: Test different configurations easily

---

## 7. Training the Model

### Quick Start

```bash
uv run python train_lora.py
```

### Training Process

The script will:
1. Load the MobileLLM-Pro base model
2. Configure LoRA adapters
3. Load training and validation data
4. Train for specified epochs
5. Save the fine-tuned adapter

### Training Configuration

Default settings in `train_lora.py`:

```python
# LoRA Configuration
lora_config = LoraConfig(
    r=16,                    # Rank of adapter matrices
    lora_alpha=32,          # Scaling factor
    target_modules=["q_proj", "v_proj"],  # Which layers to adapt
    lora_dropout=0.05,      # Dropout for regularization
)

# Training Configuration
training_args = TrainingArguments(
    num_train_epochs=3,     # Number of passes through data
    per_device_train_batch_size=4,  # Samples per batch
    learning_rate=2e-4,     # Step size for optimization
    warmup_steps=500,       # Gradual learning rate increase
)
```

### Monitoring Training

Watch for these metrics:
- **Loss**: Should decrease over time
- **Learning rate**: Follows warmup schedule
- **Steps/second**: Training speed

Example output:
```
Epoch 1/3
Step 100: loss=1.234, lr=0.0001
Step 200: loss=0.987, lr=0.0002
...
Training complete! Model saved to ./lora-adapter
```

### Training Time Estimates

- **CPU only**: 6-12 hours
- **GPU (GTX 1080)**: 2-4 hours
- **GPU (RTX 3090)**: 1-2 hours

### Adjusting Training Parameters

**To improve accuracy:**
- Increase `num_train_epochs` (e.g., 5)
- Increase `r` in LoRA config (e.g., 32)
- Decrease `learning_rate` (e.g., 1e-4)

**To speed up training:**
- Decrease `num_train_epochs` (e.g., 2)
- Increase `per_device_train_batch_size` (if GPU memory allows)
- Reduce dataset size

---

## 8. Running Inference

### Three Inference Modes

#### 1. Demo Mode

Test with built-in examples:

```bash
uv run python inference.py demo
```

Output:
```
Example 1: "Fresh red apples from Washington state"
Predicted HS Code: 080810

Example 2: "Arabica coffee beans, 1kg bag"
Predicted HS Code: 090111
...
```

#### 2. Interactive Mode

Classify your own products:

```bash
uv run python inference.py interactive
```

```
Enter product description (or 'quit' to exit): Colombian ground coffee
Predicted HS Code: 090121

Enter product description (or 'quit' to exit): Nike running shoes
Predicted HS Code: 640399
```

#### 3. Batch Mode (Programmatic)

Use in your Python code:

```python
from inference import HSCodeClassifier

# Initialize classifier
classifier = HSCodeClassifier(
    model_path="facebook/MobileLLM-Pro",
    adapter_path="./lora-adapter"
)

# Single prediction
code = classifier.predict("Fresh strawberries")
print(f"HS Code: {code}")

# Batch predictions
products = [
    "Fresh strawberries",
    "Roasted coffee beans",
    "Cotton t-shirt"
]
codes = classifier.batch_predict(products)
for product, code in zip(products, codes):
    print(f"{product} → {code}")
```

### Understanding Outputs

- **6-digit code**: Successfully classified
- **000000**: Unclassifiable or ambiguous product
- **Confidence**: Available via `predict_with_confidence()` method

---

## 9. Customization Guide

### Adding New HS Codes

1. **Edit `generate_dataset.py`**:

```python
HS_CODES["121190"] = {  # New code for vegetables
    "category": "Vegetables and plants",
    "templates": [
        "Fresh {vegetable} from {origin}",
        "Organic {vegetable}, {quantity}",
    ],
    "variables": {
        "vegetable": ["basil", "mint", "oregano"],
        "origin": ["California", "Italy", "Mexico"],
        "quantity": ["100g", "500g", "1kg"]
    }
}
```

2. **Regenerate dataset**:
```bash
uv run python generate_dataset.py
```

3. **Retrain model**:
```bash
uv run python train_lora.py
```

### Modifying Training Parameters

**For more accurate predictions:**
```python
# In train_lora.py
training_args = TrainingArguments(
    num_train_epochs=5,              # More training
    per_device_train_batch_size=2,   # Smaller batches
    gradient_accumulation_steps=4,   # Effective batch size of 8
    learning_rate=1e-4,              # Lower learning rate
)
```

**For faster training:**
```python
training_args = TrainingArguments(
    num_train_epochs=2,              # Less training
    per_device_train_batch_size=8,   # Larger batches
    learning_rate=3e-4,              # Higher learning rate
)
```

### Changing the Base Model

To use a different base model:

```python
# In train_lora.py and inference.py
model_name = "microsoft/phi-2"  # Instead of MobileLLM-Pro
```

Compatible models:
- `microsoft/phi-2` (2.7B parameters)
- `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- `google/flan-t5-base`

---

## 10. Production Deployment

### Option 1: Flask API

Create `app.py`:

```python
from flask import Flask, request, jsonify
from inference import HSCodeClassifier

app = Flask(__name__)
classifier = HSCodeClassifier(
    model_path="facebook/MobileLLM-Pro",
    adapter_path="./lora-adapter"
)

@app.route('/classify', methods=['POST'])
def classify():
    data = request.json
    description = data.get('description', '')

    if not description:
        return jsonify({'error': 'No description provided'}), 400

    hs_code = classifier.predict(description)
    return jsonify({
        'description': description,
        'hs_code': hs_code
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

Run:
```bash
uv add flask
uv run python app.py
```

Test:
```bash
curl -X POST http://localhost:5000/classify \
  -H "Content-Type: application/json" \
  -d '{"description":"Fresh organic apples"}'
```

### Option 2: FastAPI

Create `api.py`:

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from inference import HSCodeClassifier

app = FastAPI()
classifier = HSCodeClassifier(
    model_path="facebook/MobileLLM-Pro",
    adapter_path="./lora-adapter"
)

class ProductRequest(BaseModel):
    description: str

class ProductResponse(BaseModel):
    description: str
    hs_code: str

@app.post("/classify", response_model=ProductResponse)
async def classify(request: ProductRequest):
    if not request.description:
        raise HTTPException(status_code=400, detail="Description required")

    hs_code = classifier.predict(request.description)
    return ProductResponse(
        description=request.description,
        hs_code=hs_code
    )
```

Run:
```bash
uv add fastapi uvicorn
uv run uvicorn api:app --reload
```

Access docs: `http://localhost:8000/docs`

### Option 3: Docker Deployment

Create `Dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install uv
RUN pip install uv

# Copy project files
COPY pyproject.toml .
COPY *.py .
COPY lora-adapter ./lora-adapter

# Install dependencies
RUN uv sync

# Expose port
EXPOSE 5000

# Run application
CMD ["uv", "run", "python", "app.py"]
```

Build and run:
```bash
docker build -t hs-classifier .
docker run -p 5000:5000 hs-classifier
```

---

## 11. Troubleshooting

### Common Issues

#### Issue 1: CUDA Out of Memory

**Error**: `RuntimeError: CUDA out of memory`

**Solutions**:
```python
# Reduce batch size
per_device_train_batch_size=2  # Instead of 4

# Enable gradient checkpointing
gradient_checkpointing=True

# Use CPU instead
device="cpu"
```

#### Issue 2: Slow Training

**Solutions**:
- Use GPU if available
- Reduce dataset size for testing
- Decrease number of epochs
- Increase batch size (if memory allows)

#### Issue 3: Poor Predictions

**Symptoms**: Wrong HS codes or too many 000000 predictions

**Solutions**:
- Train for more epochs
- Increase dataset diversity
- Check if product descriptions match training data style
- Increase LoRA rank (`r=32` instead of `r=16`)

#### Issue 4: Model Not Loading

**Error**: `OSError: lora-adapter not found`

**Solution**: Ensure training completed successfully:
```bash
ls -la lora-adapter/
# Should show adapter_config.json and adapter_model.bin
```

#### Issue 5: Import Errors

**Error**: `ModuleNotFoundError: No module named 'transformers'`

**Solution**:
```bash
uv sync  # Reinstall dependencies
```

---

## 12. Performance Optimization

### Speed Improvements

#### 1. Use GPU Acceleration

```python
# In inference.py
classifier = HSCodeClassifier(
    model_path="facebook/MobileLLM-Pro",
    adapter_path="./lora-adapter",
    device="cuda"  # Use GPU
)
```

#### 2. Batch Processing

```python
# Process multiple items at once
products = ["item1", "item2", "item3", ...]
codes = classifier.batch_predict(products, batch_size=8)
```

#### 3. Model Quantization

```python
from transformers import BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(
    load_in_8bit=True  # 8-bit quantization
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quantization_config
)
```

### Accuracy Improvements

#### 1. Larger Dataset

```python
# Generate more samples
DATASET_SIZE = 100000  # Instead of 50000
```

#### 2. More Training Epochs

```python
num_train_epochs=5  # Instead of 3
```

#### 3. Better LoRA Configuration

```python
lora_config = LoraConfig(
    r=32,              # Higher rank
    lora_alpha=64,     # Higher alpha
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # More modules
)
```

### Memory Optimization

```python
# Gradient accumulation
gradient_accumulation_steps=4

# Smaller batch size
per_device_train_batch_size=1

# Mixed precision training
fp16=True  # For NVIDIA GPUs
bf16=True  # For newer GPUs (A100, etc.)
```

---

## 13. API Integration

### REST API Example

```python
import requests

def classify_product(description):
    response = requests.post(
        "http://localhost:5000/classify",
        json={"description": description}
    )
    return response.json()['hs_code']

# Usage
code = classify_product("Fresh organic apples")
print(f"HS Code: {code}")
```

### Bulk Processing API

```python
from flask import Flask, request, jsonify
from inference import HSCodeClassifier

app = Flask(__name__)
classifier = HSCodeClassifier()

@app.route('/classify_bulk', methods=['POST'])
def classify_bulk():
    data = request.json
    descriptions = data.get('descriptions', [])

    codes = classifier.batch_predict(descriptions)

    results = [
        {'description': desc, 'hs_code': code}
        for desc, code in zip(descriptions, codes)
    ]

    return jsonify({'results': results})
```

### Webhooks Integration

```python
import requests

@app.route('/classify', methods=['POST'])
def classify_with_webhook():
    data = request.json
    description = data['description']
    webhook_url = data.get('webhook_url')

    # Classify
    hs_code = classifier.predict(description)

    # Send result to webhook
    if webhook_url:
        requests.post(webhook_url, json={
            'description': description,
            'hs_code': hs_code
        })

    return jsonify({'hs_code': hs_code})
```

---

## 14. Testing & Validation

### Unit Tests

Create `test_classifier.py`:

```python
import pytest
from inference import HSCodeClassifier

@pytest.fixture
def classifier():
    return HSCodeClassifier(
        model_path="facebook/MobileLLM-Pro",
        adapter_path="./lora-adapter"
    )

def test_apple_classification(classifier):
    result = classifier.predict("Fresh red apples")
    assert result == "080810"

def test_coffee_classification(classifier):
    result = classifier.predict("Arabica coffee beans")
    assert result == "090111"

def test_batch_prediction(classifier):
    products = ["Fresh apples", "Coffee beans"]
    results = classifier.batch_predict(products)
    assert len(results) == 2
    assert results[0] == "080810"
```

Run tests:
```bash
uv add pytest --dev
uv run pytest test_classifier.py
```

### Validation Metrics

```python
from sklearn.metrics import accuracy_score, classification_report
import json

# Load validation data
val_data = []
with open('data/val.jsonl', 'r') as f:
    for line in f:
        val_data.append(json.loads(line))

# Get predictions
classifier = HSCodeClassifier()
true_labels = [item['completion'] for item in val_data]
descriptions = [item['prompt'].replace("Classify the following product into an HS code: ", "")
                for item in val_data]
predictions = classifier.batch_predict(descriptions)

# Calculate metrics
accuracy = accuracy_score(true_labels, predictions)
report = classification_report(true_labels, predictions)

print(f"Accuracy: {accuracy:.2%}")
print(report)
```

### Integration Tests

```python
def test_api_endpoint():
    import requests

    response = requests.post(
        "http://localhost:5000/classify",
        json={"description": "Fresh apples"}
    )

    assert response.status_code == 200
    data = response.json()
    assert 'hs_code' in data
    assert len(data['hs_code']) == 6
```

---

## Appendix

### A. HS Code Reference

Complete list of 25 categories in the dataset:
- 080810: Apples
- 090111: Coffee (not roasted)
- 090121: Coffee (roasted)
- 220300: Beer
- 220421: Wine
- 620342: Trousers (cotton)
- 620520: Shirts (cotton, men's)
- 640399: Footwear
- 701310: Glassware
- 854219: Computer chips
- 940360: Wooden furniture
- And 14 more...

### B. Useful Resources

- [Hugging Face Transformers Docs](https://huggingface.co/docs/transformers)
- [PEFT Documentation](https://huggingface.co/docs/peft)
- [WCO HS Code Database](https://www.wcoomd.org/)

### C. Quick Command Reference

```bash
# Setup
uv sync

# Generate data
uv run python generate_dataset.py

# Train model
uv run python train_lora.py

# Run inference
uv run python inference.py demo
uv run python inference.py interactive

# Run tests
uv run pytest

# Start API
uv run python app.py
```

---

**Congratulations!** You now have a complete understanding of the HS Code Classification system. Start with the Quick Start commands and customize as needed for your use case.
