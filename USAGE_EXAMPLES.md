# Usage Examples: HS Code Classification

This document provides practical code examples for using the HS Code Classification system in various scenarios.

## Table of Contents
1. [Basic Usage](#basic-usage)
2. [Programmatic API](#programmatic-api)
3. [Batch Processing](#batch-processing)
4. [Web API Integration](#web-api-integration)
5. [Custom Data Pipeline](#custom-data-pipeline)
6. [Production Deployment](#production-deployment)
7. [Testing Examples](#testing-examples)

---

## 1. Basic Usage

### Command Line - Demo Mode

```bash
# Run with pre-defined examples
uv run python inference.py demo
```

**Output**:
```
Loading model...
Model loaded successfully!

Testing with example products:

Example 1: "Fresh red apples from Washington state"
Predicted HS Code: 080810

Example 2: "Arabica coffee beans, not roasted, 1kg bag"
Predicted HS Code: 090111

Example 3: "Nike running shoes, size 10, mesh upper"
Predicted HS Code: 640399
...
```

### Command Line - Interactive Mode

```bash
# Interactive classification
uv run python inference.py interactive
```

**Session**:
```
HS Code Classifier - Interactive Mode
Type 'quit' to exit

Enter product description: Fresh organic strawberries
Predicted HS Code: 080810

Enter product description: Ground coffee, 500g
Predicted HS Code: 090121

Enter product description: quit
Exiting...
```

---

## 2. Programmatic API

### Basic Single Prediction

```python
from inference import HSCodeClassifier

# Initialize classifier
classifier = HSCodeClassifier(
    model_path="facebook/MobileLLM-Pro",
    adapter_path="./lora-adapter"
)

# Classify a product
product_description = "Fresh organic apples from Washington"
hs_code = classifier.predict(product_description)

print(f"Product: {product_description}")
print(f"HS Code: {hs_code}")
```

**Output**:
```
Product: Fresh organic apples from Washington
HS Code: 080810
```

### Multiple Classifications

```python
from inference import HSCodeClassifier

classifier = HSCodeClassifier()

# List of products to classify
products = [
    "Fresh red apples",
    "Roasted coffee beans, 1kg",
    "Cotton blue jeans, size 32",
    "Nike running shoes",
    "Beer, craft IPA, 330ml"
]

# Classify each product
print("Classification Results:")
print("-" * 60)
for product in products:
    hs_code = classifier.predict(product)
    print(f"{product:40s} → {hs_code}")
```

**Output**:
```
Classification Results:
------------------------------------------------------------
Fresh red apples                         → 080810
Roasted coffee beans, 1kg                → 090121
Cotton blue jeans, size 32               → 620342
Nike running shoes                       → 640399
Beer, craft IPA, 330ml                   → 220300
```

### Using GPU for Faster Inference

```python
import torch
from inference import HSCodeClassifier

# Check if GPU is available
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Initialize with GPU
classifier = HSCodeClassifier(
    model_path="facebook/MobileLLM-Pro",
    adapter_path="./lora-adapter",
    device=device
)

# Classify
hs_code = classifier.predict("Fresh apples")
print(f"HS Code: {hs_code}")
```

---

## 3. Batch Processing

### Process Large Dataset

```python
import json
from inference import HSCodeClassifier
from tqdm import tqdm

# Load your product data
with open('products.jsonl', 'r') as f:
    products = [json.loads(line) for line in f]

# Initialize classifier
classifier = HSCodeClassifier()

# Process in batches
batch_size = 16
results = []

for i in tqdm(range(0, len(products), batch_size)):
    batch = products[i:i+batch_size]
    descriptions = [p['description'] for p in batch]

    # Batch predict
    hs_codes = classifier.batch_predict(descriptions, batch_size=batch_size)

    # Store results
    for product, code in zip(batch, hs_codes):
        results.append({
            'product_id': product['id'],
            'description': product['description'],
            'hs_code': code
        })

# Save results
with open('classified_products.jsonl', 'w') as f:
    for result in results:
        f.write(json.dumps(result) + '\n')

print(f"Processed {len(results)} products")
```

### CSV Processing

```python
import csv
from inference import HSCodeClassifier

# Initialize classifier
classifier = HSCodeClassifier()

# Read input CSV
with open('products.csv', 'r') as infile:
    reader = csv.DictReader(infile)
    products = list(reader)

# Classify
for product in products:
    product['hs_code'] = classifier.predict(product['description'])

# Write output CSV
with open('products_classified.csv', 'w', newline='') as outfile:
    fieldnames = products[0].keys()
    writer = csv.DictWriter(outfile, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(products)

print(f"Classified {len(products)} products")
print("Output saved to products_classified.csv")
```

### Parallel Processing

```python
from inference import HSCodeClassifier
from concurrent.futures import ThreadPoolExecutor
import json

def classify_product(product):
    """Classify a single product"""
    classifier = HSCodeClassifier()  # Each thread gets its own classifier
    return {
        'id': product['id'],
        'description': product['description'],
        'hs_code': classifier.predict(product['description'])
    }

# Load products
with open('products.jsonl', 'r') as f:
    products = [json.loads(line) for line in f]

# Process in parallel
with ThreadPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(classify_product, products))

# Save results
with open('classified_products.jsonl', 'w') as f:
    for result in results:
        f.write(json.dumps(result) + '\n')
```

---

## 4. Web API Integration

### Flask API Server

```python
# app.py
from flask import Flask, request, jsonify
from inference import HSCodeClassifier
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# Initialize classifier once at startup
classifier = HSCodeClassifier(
    model_path="facebook/MobileLLM-Pro",
    adapter_path="./lora-adapter"
)

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy'}), 200

@app.route('/classify', methods=['POST'])
def classify():
    """Classify a single product"""
    try:
        data = request.json

        if not data or 'description' not in data:
            return jsonify({'error': 'Missing description field'}), 400

        description = data['description']

        if not description.strip():
            return jsonify({'error': 'Description cannot be empty'}), 400

        # Classify
        hs_code = classifier.predict(description)

        return jsonify({
            'description': description,
            'hs_code': hs_code,
            'success': True
        }), 200

    except Exception as e:
        logging.error(f"Error: {str(e)}")
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/classify/batch', methods=['POST'])
def classify_batch():
    """Classify multiple products"""
    try:
        data = request.json

        if not data or 'descriptions' not in data:
            return jsonify({'error': 'Missing descriptions field'}), 400

        descriptions = data['descriptions']

        if not isinstance(descriptions, list):
            return jsonify({'error': 'descriptions must be a list'}), 400

        # Batch classify
        hs_codes = classifier.batch_predict(descriptions)

        results = [
            {'description': desc, 'hs_code': code}
            for desc, code in zip(descriptions, hs_codes)
        ]

        return jsonify({
            'results': results,
            'count': len(results),
            'success': True
        }), 200

    except Exception as e:
        logging.error(f"Error: {str(e)}")
        return jsonify({'error': str(e), 'success': False}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
```

### FastAPI Server

```python
# api.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
from inference import HSCodeClassifier
import logging

app = FastAPI(title="HS Code Classifier API")
logging.basicConfig(level=logging.INFO)

# Initialize classifier
classifier = HSCodeClassifier()

class ProductRequest(BaseModel):
    description: str = Field(..., min_length=1, description="Product description")

class ProductResponse(BaseModel):
    description: str
    hs_code: str

class BatchRequest(BaseModel):
    descriptions: List[str] = Field(..., min_items=1, description="List of product descriptions")

class BatchResponse(BaseModel):
    results: List[ProductResponse]
    count: int

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {"status": "healthy"}

@app.post("/classify", response_model=ProductResponse)
async def classify(request: ProductRequest):
    """Classify a single product"""
    try:
        hs_code = classifier.predict(request.description)
        return ProductResponse(
            description=request.description,
            hs_code=hs_code
        )
    except Exception as e:
        logging.error(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/classify/batch", response_model=BatchResponse)
async def classify_batch(request: BatchRequest):
    """Classify multiple products"""
    try:
        hs_codes = classifier.batch_predict(request.descriptions)
        results = [
            ProductResponse(description=desc, hs_code=code)
            for desc, code in zip(request.descriptions, hs_codes)
        ]
        return BatchResponse(results=results, count=len(results))
    except Exception as e:
        logging.error(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Run with: uv run uvicorn api:app --reload
```

### Client Examples

#### Python Client

```python
import requests

# Single classification
response = requests.post(
    "http://localhost:5000/classify",
    json={"description": "Fresh organic apples"}
)
result = response.json()
print(f"HS Code: {result['hs_code']}")

# Batch classification
response = requests.post(
    "http://localhost:5000/classify/batch",
    json={"descriptions": [
        "Fresh apples",
        "Coffee beans",
        "Running shoes"
    ]}
)
results = response.json()
for item in results['results']:
    print(f"{item['description']} → {item['hs_code']}")
```

#### JavaScript Client

```javascript
// Single classification
fetch('http://localhost:5000/classify', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({description: 'Fresh organic apples'})
})
.then(response => response.json())
.then(data => console.log('HS Code:', data.hs_code));

// Batch classification
fetch('http://localhost:5000/classify/batch', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({
    descriptions: ['Fresh apples', 'Coffee beans', 'Running shoes']
  })
})
.then(response => response.json())
.then(data => {
  data.results.forEach(item => {
    console.log(`${item.description} → ${item.hs_code}`);
  });
});
```

#### cURL Examples

```bash
# Health check
curl http://localhost:5000/health

# Single classification
curl -X POST http://localhost:5000/classify \
  -H "Content-Type: application/json" \
  -d '{"description":"Fresh organic apples"}'

# Batch classification
curl -X POST http://localhost:5000/classify/batch \
  -H "Content-Type: application/json" \
  -d '{"descriptions":["Fresh apples","Coffee beans","Running shoes"]}'
```

---

## 5. Custom Data Pipeline

### E-commerce Integration

```python
from inference import HSCodeClassifier
import shopify  # Example e-commerce API

# Initialize
classifier = HSCodeClassifier()
shopify.initialize(api_key="your-key", shop_url="your-shop")

# Get products
products = shopify.Product.find()

# Classify and update
for product in products:
    # Generate description from product data
    description = f"{product.title} - {product.description}"

    # Classify
    hs_code = classifier.predict(description)

    # Add HS code to product metadata
    product.metafields.create({
        'namespace': 'customs',
        'key': 'hs_code',
        'value': hs_code,
        'value_type': 'string'
    })

    print(f"Updated {product.title}: {hs_code}")
```

### Database Integration

```python
from inference import HSCodeClassifier
import sqlite3

# Initialize
classifier = HSCodeClassifier()
conn = sqlite3.connect('products.db')
cursor = conn.cursor()

# Get unclassified products
cursor.execute("SELECT id, description FROM products WHERE hs_code IS NULL")
products = cursor.fetchall()

# Classify and update
for product_id, description in products:
    hs_code = classifier.predict(description)

    cursor.execute(
        "UPDATE products SET hs_code = ? WHERE id = ?",
        (hs_code, product_id)
    )

conn.commit()
conn.close()

print(f"Classified {len(products)} products")
```

### Webhook Integration

```python
from flask import Flask, request
from inference import HSCodeClassifier
import requests

app = Flask(__name__)
classifier = HSCodeClassifier()

@app.route('/webhook/product-created', methods=['POST'])
def product_created():
    """Handle new product webhook"""
    data = request.json

    # Extract description
    description = data.get('description', '')

    # Classify
    hs_code = classifier.predict(description)

    # Send result to callback URL
    callback_url = data.get('callback_url')
    if callback_url:
        requests.post(callback_url, json={
            'product_id': data.get('id'),
            'hs_code': hs_code
        })

    return {'hs_code': hs_code}, 200

if __name__ == '__main__':
    app.run(port=5001)
```

---

## 6. Production Deployment

### Docker Compose Example

```yaml
# docker-compose.yml
version: '3.8'

services:
  hs-classifier:
    build: .
    ports:
      - "5000:5000"
    environment:
      - MODEL_PATH=facebook/MobileLLM-Pro
      - ADAPTER_PATH=/app/lora-adapter
      - WORKERS=4
    volumes:
      - ./lora-adapter:/app/lora-adapter
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

### Kubernetes Deployment

```yaml
# deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: hs-classifier
spec:
  replicas: 3
  selector:
    matchLabels:
      app: hs-classifier
  template:
    metadata:
      labels:
        app: hs-classifier
    spec:
      containers:
      - name: hs-classifier
        image: hs-classifier:latest
        ports:
        - containerPort: 5000
        resources:
          limits:
            nvidia.com/gpu: 1
        env:
        - name: MODEL_PATH
          value: "facebook/MobileLLM-Pro"
        - name: ADAPTER_PATH
          value: "/app/lora-adapter"
---
apiVersion: v1
kind: Service
metadata:
  name: hs-classifier-service
spec:
  selector:
    app: hs-classifier
  ports:
  - protocol: TCP
    port: 80
    targetPort: 5000
  type: LoadBalancer
```

### Load Testing

```python
import requests
import time
from concurrent.futures import ThreadPoolExecutor

def classify_product(i):
    """Single classification request"""
    start = time.time()
    response = requests.post(
        "http://localhost:5000/classify",
        json={"description": f"Test product {i}"}
    )
    duration = time.time() - start
    return response.status_code == 200, duration

# Run load test
num_requests = 1000
with ThreadPoolExecutor(max_workers=10) as executor:
    results = list(executor.map(classify_product, range(num_requests)))

# Analyze results
successes = sum(1 for success, _ in results if success)
durations = [d for _, d in results]
avg_duration = sum(durations) / len(durations)

print(f"Success rate: {successes}/{num_requests} ({successes/num_requests*100:.1f}%)")
print(f"Average latency: {avg_duration*1000:.2f}ms")
print(f"Requests/second: {num_requests/sum(durations):.2f}")
```

---

## 7. Testing Examples

### Unit Tests

```python
# test_classifier.py
import pytest
from inference import HSCodeClassifier

@pytest.fixture
def classifier():
    """Fixture to initialize classifier once"""
    return HSCodeClassifier(
        model_path="facebook/MobileLLM-Pro",
        adapter_path="./lora-adapter"
    )

def test_apple_classification(classifier):
    """Test apple classification"""
    result = classifier.predict("Fresh red apples")
    assert result == "080810"

def test_coffee_classification(classifier):
    """Test coffee classification"""
    result = classifier.predict("Arabica coffee beans, not roasted")
    assert result == "090111"

def test_batch_prediction(classifier):
    """Test batch prediction"""
    products = [
        "Fresh apples",
        "Coffee beans",
        "Running shoes"
    ]
    results = classifier.batch_predict(products)
    assert len(results) == 3
    assert all(len(code) == 6 for code in results)

def test_empty_input(classifier):
    """Test handling of empty input"""
    with pytest.raises(ValueError):
        classifier.predict("")

def test_invalid_input_type(classifier):
    """Test handling of invalid input type"""
    with pytest.raises(TypeError):
        classifier.predict(123)
```

### Integration Tests

```python
# test_api.py
import pytest
import requests

BASE_URL = "http://localhost:5000"

def test_health_endpoint():
    """Test health check"""
    response = requests.get(f"{BASE_URL}/health")
    assert response.status_code == 200
    assert response.json()['status'] == 'healthy'

def test_classify_endpoint():
    """Test classification endpoint"""
    response = requests.post(
        f"{BASE_URL}/classify",
        json={"description": "Fresh organic apples"}
    )
    assert response.status_code == 200
    data = response.json()
    assert 'hs_code' in data
    assert len(data['hs_code']) == 6

def test_batch_endpoint():
    """Test batch classification"""
    response = requests.post(
        f"{BASE_URL}/classify/batch",
        json={"descriptions": ["Fresh apples", "Coffee beans"]}
    )
    assert response.status_code == 200
    data = response.json()
    assert 'results' in data
    assert len(data['results']) == 2

def test_invalid_request():
    """Test error handling"""
    response = requests.post(
        f"{BASE_URL}/classify",
        json={}
    )
    assert response.status_code == 400
```

### Validation Script

```python
# validate_model.py
from inference import HSCodeClassifier
import json

# Load validation data
with open('data/val.jsonl', 'r') as f:
    val_data = [json.loads(line) for line in f]

# Initialize classifier
classifier = HSCodeClassifier()

# Validate
correct = 0
total = len(val_data)

for item in val_data:
    description = item['prompt'].replace("Classify the following product into an HS code: ", "")
    expected = item['completion']
    predicted = classifier.predict(description)

    if predicted == expected:
        correct += 1

accuracy = correct / total * 100
print(f"Validation Accuracy: {accuracy:.2f}% ({correct}/{total})")
```

---

## Advanced Examples

### Custom Preprocessing

```python
from inference import HSCodeClassifier

class CustomClassifier(HSCodeClassifier):
    """Classifier with custom preprocessing"""

    def preprocess(self, text):
        """Clean and normalize text"""
        # Remove extra whitespace
        text = ' '.join(text.split())
        # Convert to lowercase
        text = text.lower()
        # Remove special characters
        text = ''.join(c for c in text if c.isalnum() or c.isspace())
        return text

    def predict(self, description):
        """Predict with preprocessing"""
        cleaned = self.preprocess(description)
        return super().predict(cleaned)

# Usage
classifier = CustomClassifier()
code = classifier.predict("  FRESH!!!  Organic...APPLES  ")
print(f"HS Code: {code}")
```

### Confidence Scoring

```python
from inference import HSCodeClassifier
import torch

class ConfidentClassifier(HSCodeClassifier):
    """Classifier with confidence scores"""

    def predict_with_confidence(self, description):
        """Return prediction and confidence"""
        # Generate with output scores
        inputs = self.tokenizer(description, return_tensors="pt")
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=6,
            return_dict_in_generate=True,
            output_scores=True
        )

        # Extract prediction
        prediction = self.tokenizer.decode(
            outputs.sequences[0],
            skip_special_tokens=True
        )

        # Calculate confidence (simplified)
        scores = outputs.scores
        confidence = torch.softmax(scores[0][0], dim=0).max().item()

        return prediction, confidence

# Usage
classifier = ConfidentClassifier()
code, conf = classifier.predict_with_confidence("Fresh apples")
print(f"HS Code: {code} (confidence: {conf:.2%})")
```

---

**More examples?** Check the [COMPLETE_GUIDE.md](COMPLETE_GUIDE.md) for detailed implementation guides!
