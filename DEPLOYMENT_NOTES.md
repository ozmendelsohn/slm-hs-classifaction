# Deployment Notes

## Environment Requirements

This project requires **internet access** to download the base model from HuggingFace:
- Model: `facebook/MobileLLM-Pro`
- Downloaded automatically on first run via HuggingFace Hub

## Quick Start (with Internet Access)

```bash
# 1. Install dependencies
uv sync

# 2. Generate training data
uv run python generate_dataset.py

# 3. Train the model (requires internet for first-time model download)
uv run python train_lora.py

# 4. Run inference
uv run python inference.py demo
```

## Offline/Air-Gapped Environments

If deploying to an environment without internet access:

1. **Pre-download the model** in an internet-connected environment:
   ```bash
   python -c "from transformers import AutoModel; AutoModel.from_pretrained('facebook/MobileLLM-Pro')"
   ```

2. **Cache location**: Models are cached in `~/.cache/huggingface/`

3. **Transfer the cache** to the offline environment

4. Set `HF_HOME` environment variable to point to the cache:
   ```bash
   export HF_HOME=/path/to/huggingface/cache
   ```

## System Tested

✅ Dataset generation - **Working** (50,000 samples generated)
✅ Data validation - **All tests passed**
✅ Script syntax - **All scripts valid**
✅ Dependencies - **All installed via uv**

⏳ Model training - **Requires internet access** (not testable in sandboxed environment)
⏳ Inference - **Requires trained model**

## Production Checklist

- [ ] Ensure internet connectivity for initial setup
- [ ] Run on machine with GPU for faster training (1-4 hours vs 8-12 hours CPU)
- [ ] Verify HuggingFace Hub access
- [ ] Check disk space (10GB+ recommended)
- [ ] Review documentation in COMPLETE_GUIDE.md
