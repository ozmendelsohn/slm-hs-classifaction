# Quick Reference: HS Code Classification

## Command Cheat Sheet

### Setup Commands

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone repository
git clone <repository-url>
cd slm-hs-classifaction

# Install dependencies
uv sync

# Verify installation
uv run python -c "import torch; print(torch.__version__)"
```

### Data Generation

```bash
# Generate default dataset (50K samples)
uv run python generate_dataset.py

# Check generated files
ls -lh data/

# View dataset statistics
cat data/dataset_stats.json

# Preview samples
head -n 5 data/train.jsonl
```

### Training

```bash
# Train with default settings
uv run python train_lora.py

# Monitor GPU usage (if using GPU)
watch -n 1 nvidia-smi

# Check training output
ls -lh lora-adapter/
```

### Inference

```bash
# Run demo mode
uv run python inference.py demo

# Run interactive mode
uv run python inference.py interactive

# Run with Python API
uv run python -c "from inference import HSCodeClassifier; c = HSCodeClassifier(); print(c.predict('Fresh apples'))"
```

### Testing

```bash
# Install pytest
uv add pytest --dev

# Run tests
uv run pytest

# Run with verbose output
uv run pytest -v

# Run specific test
uv run pytest test_classifier.py::test_apple_classification
```

### Deployment

```bash
# Install Flask
uv add flask

# Run API server
uv run python app.py

# Test API
curl -X POST http://localhost:5000/classify \
  -H "Content-Type: application/json" \
  -d '{"description":"Fresh apples"}'
```

---

## Configuration Snippets

### LoRA Configuration

```python
from peft import LoraConfig

# Minimal (fastest, less accurate)
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"]
)

# Balanced (recommended)
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"]
)

# High Accuracy (slower, more accurate)
lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
)
```

### Training Arguments

```python
from transformers import TrainingArguments

# Fast training (for testing)
training_args = TrainingArguments(
    output_dir="./lora-adapter",
    num_train_epochs=1,
    per_device_train_batch_size=8,
    learning_rate=3e-4,
)

# Balanced (recommended)
training_args = TrainingArguments(
    output_dir="./lora-adapter",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    learning_rate=2e-4,
    warmup_steps=500,
)

# High quality (longer training)
training_args = TrainingArguments(
    output_dir="./lora-adapter",
    num_train_epochs=5,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=1e-4,
    warmup_steps=1000,
)
```

### Inference Usage

```python
from inference import HSCodeClassifier

# Initialize
classifier = HSCodeClassifier(
    model_path="facebook/MobileLLM-Pro",
    adapter_path="./lora-adapter",
    device="cuda"  # or "cpu"
)

# Single prediction
code = classifier.predict("Fresh organic apples")

# Batch prediction
codes = classifier.batch_predict([
    "Fresh apples",
    "Coffee beans",
    "Running shoes"
])

# With confidence (if implemented)
code, confidence = classifier.predict_with_confidence("Fresh apples")
```

---

## File Sizes

### Before Training
- `data/train.jsonl`: ~15-20 MB
- `data/val.jsonl`: ~2-3 MB
- `data/dataset_stats.json`: ~1 KB
- **Total**: ~20 MB

### After Training
- `lora-adapter/`: ~50 MB
- Model cache (`~/.cache/huggingface/`): ~1.5 GB
- **Total**: ~1.6 GB

---

## Common Issues & Fixes

### Issue: CUDA Out of Memory

**Error**:
```
RuntimeError: CUDA out of memory
```

**Fix**:
```python
# In train_lora.py, reduce batch size
per_device_train_batch_size=1  # Instead of 4

# Or use gradient accumulation
per_device_train_batch_size=1
gradient_accumulation_steps=4  # Effective batch size of 4
```

### Issue: Module Not Found

**Error**:
```
ModuleNotFoundError: No module named 'transformers'
```

**Fix**:
```bash
uv sync  # Reinstall dependencies
```

### Issue: Model Not Found

**Error**:
```
OSError: lora-adapter not found
```

**Fix**:
```bash
# Check if training completed
ls -la lora-adapter/

# If empty, retrain
uv run python train_lora.py
```

### Issue: Slow Training

**Symptoms**: Training takes > 12 hours

**Fix**:
```bash
# Check if GPU is being used
uv run python -c "import torch; print(torch.cuda.is_available())"

# If False, install CUDA-enabled PyTorch
# Or reduce dataset size for testing
```

### Issue: Poor Accuracy

**Symptoms**: Wrong predictions or too many 000000

**Fix**:
```python
# Train longer
num_train_epochs=5  # Instead of 3

# Increase LoRA rank
r=32  # Instead of 16

# Generate more data
DATASET_SIZE=100000  # In generate_dataset.py
```

---

## Environment Variables

```bash
# Force CPU usage
export CUDA_VISIBLE_DEVICES=""

# Limit GPU usage to specific device
export CUDA_VISIBLE_DEVICES=0

# Disable Hugging Face progress bars
export HF_HUB_DISABLE_PROGRESS_BARS=1

# Set cache directory
export HF_HOME=/path/to/cache
```

---

## Dataset Statistics

### Default Distribution
```json
{
  "total_samples": 50000,
  "train_samples": 45000,
  "val_samples": 5000,
  "num_categories": 26,
  "avg_samples_per_category": 1923
}
```

### Sample Counts by Category
| HS Code | Count |
|---------|-------|
| 080810  | ~2000 |
| 090111  | ~2000 |
| 090121  | ~2000 |
| ...     | ...   |
| 000000  | ~2000 |

---

## Performance Benchmarks

### Training Time
| Hardware | Time (3 epochs) |
|----------|-----------------|
| CPU (Intel i7) | 8-12 hours |
| GTX 1080 | 2-4 hours |
| RTX 3090 | 1-2 hours |
| A100 | 30-60 min |

### Inference Speed
| Hardware | Predictions/sec |
|----------|-----------------|
| CPU | 5-10 |
| GTX 1080 | 50-80 |
| RTX 3090 | 100-150 |
| A100 | 200-300 |

---

## Useful Snippets

### Check Dataset Balance

```python
import json
from collections import Counter

# Load data
with open('data/train.jsonl', 'r') as f:
    data = [json.loads(line) for line in f]

# Count by HS code
codes = [item['completion'] for item in data]
distribution = Counter(codes)

# Print distribution
for code, count in sorted(distribution.items()):
    print(f"{code}: {count}")
```

### Validate Model Output

```python
from inference import HSCodeClassifier

# Test cases
test_cases = {
    "Fresh red apples": "080810",
    "Arabica coffee beans": "090111",
    "Cotton jeans": "620342"
}

classifier = HSCodeClassifier()

for desc, expected in test_cases.items():
    predicted = classifier.predict(desc)
    status = "✓" if predicted == expected else "✗"
    print(f"{status} {desc}: {predicted} (expected {expected})")
```

### Export to CSV

```python
import json
import csv

# Read JSONL
with open('data/train.jsonl', 'r') as f:
    data = [json.loads(line) for line in f]

# Write CSV
with open('data/train.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['prompt', 'completion'])
    writer.writeheader()
    writer.writerows(data)
```

---

## API Endpoints

### Flask Example

```python
# POST /classify
{
  "description": "Fresh organic apples"
}

# Response
{
  "hs_code": "080810",
  "description": "Fresh organic apples"
}
```

### cURL Examples

```bash
# Single classification
curl -X POST http://localhost:5000/classify \
  -H "Content-Type: application/json" \
  -d '{"description":"Fresh apples"}'

# Batch classification (if implemented)
curl -X POST http://localhost:5000/classify_bulk \
  -H "Content-Type: application/json" \
  -d '{"descriptions":["Fresh apples","Coffee beans"]}'
```

---

## Docker Commands

```bash
# Build image
docker build -t hs-classifier .

# Run container
docker run -p 5000:5000 hs-classifier

# Run with GPU support
docker run --gpus all -p 5000:5000 hs-classifier

# Run in background
docker run -d -p 5000:5000 --name hs-api hs-classifier

# View logs
docker logs hs-api

# Stop container
docker stop hs-api
```

---

## Git Workflow

```bash
# Initial setup
git init
git add .
git commit -m "Initial commit"
git remote add origin <repository-url>
git push -u origin main

# Add changes
git add .
git commit -m "Add feature X"
git push

# Create branch
git checkout -b feature/new-category
git push -u origin feature/new-category
```

---

## Monitoring Training

### Using tensorboard (if added)

```bash
# During training
uv add tensorboard
tensorboard --logdir=./lora-adapter/runs

# Open http://localhost:6006
```

### Manual monitoring

```bash
# Watch GPU usage
watch -n 1 nvidia-smi

# Monitor disk usage
du -sh lora-adapter/

# Check process
ps aux | grep python
```

---

## Backup & Recovery

```bash
# Backup trained model
tar -czf lora-adapter-backup.tar.gz lora-adapter/

# Backup data
tar -czf data-backup.tar.gz data/

# Restore
tar -xzf lora-adapter-backup.tar.gz
tar -xzf data-backup.tar.gz
```

---

## Quick Debugging

```python
# Check model loading
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("facebook/MobileLLM-Pro")
print(f"Model loaded: {type(model)}")

# Check LoRA adapter
from peft import PeftModel
adapter = PeftModel.from_pretrained(model, "./lora-adapter")
print(f"Adapter loaded: {type(adapter)}")

# Check data format
import json
with open('data/train.jsonl', 'r') as f:
    sample = json.loads(f.readline())
    print(f"Sample: {sample}")
    assert 'prompt' in sample and 'completion' in sample
```

---

## Resource Links

- **Hugging Face**: https://huggingface.co/
- **PEFT Docs**: https://huggingface.co/docs/peft
- **LoRA Paper**: https://arxiv.org/abs/2106.09685
- **WCO HS Database**: https://www.wcoomd.org/

---

**Need more help?** Check [COMPLETE_GUIDE.md](COMPLETE_GUIDE.md) for detailed explanations!
