"""
Quick validation tests for the HS Code Classification system
"""

import json
import sys
from pathlib import Path

def test_dataset_exists():
    """Test that dataset files exist"""
    print("Testing dataset files...")

    data_dir = Path("data")
    required_files = ["train.jsonl", "val.jsonl", "dataset_stats.json"]

    for file in required_files:
        file_path = data_dir / file
        if not file_path.exists():
            print(f"  ✗ Missing: {file}")
            return False
        print(f"  ✓ Found: {file}")

    return True

def test_dataset_format():
    """Test dataset format is correct"""
    print("\nTesting dataset format...")

    train_file = Path("data/train.jsonl")

    # Check first line
    with open(train_file, 'r') as f:
        first_line = f.readline()
        sample = json.loads(first_line)

        # Verify required keys
        if "prompt" not in sample:
            print("  ✗ Missing 'prompt' key")
            return False
        if "completion" not in sample:
            print("  ✗ Missing 'completion' key")
            return False

        # Verify HS code format (6 digits)
        hs_code = sample["completion"]
        if not isinstance(hs_code, str) or len(hs_code) != 6 or not hs_code.isdigit():
            print(f"  ✗ Invalid HS code format: {hs_code}")
            return False

        print(f"  ✓ Format is valid")
        print(f"    Sample prompt: {sample['prompt'][:60]}...")
        print(f"    Sample completion: {sample['completion']}")

    return True

def test_imports():
    """Test that required modules can be imported"""
    print("\nTesting Python module imports...")

    required_modules = [
        "torch",
        "transformers",
        "peft",
        "datasets",
        "accelerate",
        "tqdm"
    ]

    all_ok = True
    for module in required_modules:
        try:
            __import__(module)
            print(f"  ✓ {module}")
        except ImportError as e:
            print(f"  ✗ {module}: {e}")
            all_ok = False

    return all_ok

def test_scripts_syntax():
    """Test that scripts have valid syntax"""
    print("\nTesting script syntax...")

    scripts = [
        "generate_dataset.py",
        "train_lora.py",
        "inference.py",
        "quickstart.py"
    ]

    all_ok = True
    for script in scripts:
        try:
            with open(script, 'r') as f:
                compile(f.read(), script, 'exec')
            print(f"  ✓ {script}")
        except SyntaxError as e:
            print(f"  ✗ {script}: {e}")
            all_ok = False

    return all_ok

def test_dataset_statistics():
    """Test dataset statistics"""
    print("\nTesting dataset statistics...")

    with open("data/dataset_stats.json", 'r') as f:
        stats = json.load(f)

    print(f"  Total samples: {stats['total_samples']}")
    print(f"  Training samples: {stats['train_samples']}")
    print(f"  Validation samples: {stats['val_samples']}")
    print(f"  Number of HS codes: {stats['num_hs_codes']}")

    # Verify counts match
    if stats['train_samples'] + stats['val_samples'] != stats['total_samples']:
        print("  ✗ Sample counts don't match!")
        return False

    print("  ✓ Statistics are consistent")
    return True

def main():
    """Run all tests"""
    print("=" * 60)
    print("HS Code Classification System - Validation Tests")
    print("=" * 60 + "\n")

    tests = [
        ("Dataset Files", test_dataset_exists),
        ("Dataset Format", test_dataset_format),
        ("Dataset Statistics", test_dataset_statistics),
        ("Python Imports", test_imports),
        ("Script Syntax", test_scripts_syntax),
    ]

    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n  ✗ Test failed with exception: {e}")
            results.append((test_name, False))

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for test_name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"  {status}: {test_name}")

    print(f"\nOverall: {passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 All tests passed! System is ready to use.")
        print("\nNext steps:")
        print("  1. Train the model: uv run python train_lora.py")
        print("  2. Run inference: uv run python inference.py demo")
        return 0
    else:
        print("\n⚠️  Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
