"""
HS Code Classification Dataset Generator

This script generates a synthetic dataset for training an HS code classification model.
It creates diverse product descriptions and their corresponding HS codes.
"""

import json
import random
import os
from pathlib import Path
from typing import Dict, List

# Set random seed for reproducibility
random.seed(42)

# Define HS codes with templates and variables for generation
HS_CODES = {
    "080810": {
        "category": "Apples",
        "templates": [
            "Fresh {adj} apples from {origin}",
            "{type} apples, {condition}",
            "Apples - {variety}, {packaging}",
            "{adj} {type} apples, {weight}",
            "Organic {variety} apples, {origin}",
            "{condition} {type} apples from {origin}",
            "Premium {variety} apples, {packaging}",
            "{weight} of fresh {adj} apples",
            "{type} apples, {condition}, {weight}",
            "Freshly harvested {variety} apples",
        ],
        "variables": {
            "adj": ["red", "green", "golden", "organic", "fresh", "crisp"],
            "origin": ["Washington", "New Zealand", "Chile", "Poland", "China", "USA"],
            "type": ["Gala", "Fuji", "Granny Smith", "Honeycrisp", "Red Delicious"],
            "condition": ["fresh", "organic", "premium quality", "grade A"],
            "variety": ["Gala", "Fuji", "Pink Lady", "Braeburn", "Jazz"],
            "packaging": ["10kg box", "5kg bag", "bulk", "individual units"],
            "weight": ["1kg", "5kg", "10kg", "25kg", "500g"]
        }
    },
    "090111": {
        "category": "Coffee, not roasted",
        "templates": [
            "{type} coffee beans, not roasted, {origin}",
            "Arabica green coffee from {origin}",
            "Unroasted {type} coffee, {weight}",
            "{origin} {type} coffee beans, green",
            "Coffee beans - {type}, not roasted, {grade}",
            "Green coffee: {type}, {origin}",
            "{weight} of {type} green coffee beans",
            "Unprocessed {type} coffee from {origin}",
            "{grade} {type} coffee beans, {weight}",
            "Raw {origin} coffee beans"
        ],
        "variables": {
            "type": ["Arabica", "Robusta", "Liberica"],
            "origin": ["Colombia", "Brazil", "Ethiopia", "Vietnam", "Kenya"],
            "weight": ["1kg", "5kg", "10kg", "60kg bag", "100kg"],
            "grade": ["premium", "specialty grade", "fair trade", "organic"]
        }
    },
    "090121": {
        "category": "Coffee, roasted",
        "templates": [
            "Roasted {type} coffee beans, {roast} roast",
            "{origin} roasted coffee, {weight}",
            "{roast} roast coffee from {origin}",
            "Ground {type} coffee, {roast} roast, {weight}",
            "{weight} of roasted {type} coffee",
            "Roasted and ground coffee - {origin}",
            "{type} coffee beans, {roast} roast, {packaging}",
            "{origin} {roast} roast coffee, {form}",
            "Premium roasted {type} coffee, {weight}",
            "{form} coffee, {roast} roast, {origin}"
        ],
        "variables": {
            "type": ["Arabica", "blend", "single origin"],
            "origin": ["Colombian", "Ethiopian", "Brazilian", "Italian"],
            "roast": ["light", "medium", "dark", "espresso"],
            "weight": ["250g", "500g", "1kg", "5kg"],
            "packaging": ["vacuum sealed", "250g bag", "500g tin"],
            "form": ["whole bean", "ground", "coarse ground", "fine ground"]
        }
    },
    "220300": {
        "category": "Beer made from malt",
        "templates": [
            "{type} beer, {volume}",
            "{style} beer from {origin}",
            "{brand} {type} beer, {packaging}",
            "{volume} {style} beer",
            "Craft {style} beer, {abv}",
            "{type} beer, {packaging}, {origin}",
            "{style} beer, {abv}, {volume}",
            "{brand} beer - {style}",
            "{packaging} of {type} beer",
            "{origin} {style} beer, {volume}"
        ],
        "variables": {
            "type": ["lager", "ale", "stout", "pilsner"],
            "style": ["IPA", "wheat beer", "pale ale", "amber ale", "porter"],
            "volume": ["330ml", "500ml", "1L", "24x330ml case"],
            "origin": ["Germany", "Belgium", "USA", "Czech Republic"],
            "brand": ["craft", "premium", "imported"],
            "abv": ["4.5% ABV", "5% ABV", "6% ABV", "7% ABV"],
            "packaging": ["bottles", "cans", "kegs", "6-pack"]
        }
    },
    "220421": {
        "category": "Wine of fresh grapes",
        "templates": [
            "{color} wine, {variety}, {origin}",
            "{origin} {variety} wine, {vintage}",
            "{volume} of {color} {variety} wine",
            "{brand} {color} wine from {origin}",
            "{variety} wine, {vintage}, {volume}",
            "{origin} wine - {variety}, {color}",
            "{vintage} {variety} {color} wine",
            "{color} wine, {variety}, {packaging}",
            "Premium {variety} wine, {origin}",
            "{variety} {color} wine, {volume}, {vintage}"
        ],
        "variables": {
            "color": ["red", "white", "rosé", "sparkling"],
            "variety": ["Cabernet Sauvignon", "Merlot", "Chardonnay", "Pinot Noir"],
            "origin": ["France", "Italy", "Spain", "California", "Australia"],
            "vintage": ["2020", "2021", "2022", "non-vintage"],
            "volume": ["750ml", "1.5L", "375ml"],
            "brand": ["estate", "reserve", "grand cru"],
            "packaging": ["bottle", "box", "case of 12"]
        }
    },
    "620342": {
        "category": "Men's or boys' trousers of cotton",
        "templates": [
            "{style} trousers, {color}, size {size}",
            "Cotton {style} pants, {color}",
            "Men's {color} {style}, {size}",
            "{brand} {style} trousers, cotton, {color}",
            "{color} cotton pants, {style} fit",
            "{style} {color} trousers, {size}, cotton",
            "Cotton {style} for men, {color}",
            "{size} {color} {style} pants",
            "{brand} cotton trousers, {color}, {style}",
            "Men's {style} cotton pants, {size}"
        ],
        "variables": {
            "style": ["jeans", "chinos", "cargo pants", "dress pants"],
            "color": ["blue", "black", "khaki", "navy", "grey"],
            "size": ["30", "32", "34", "36", "38", "M", "L", "XL"],
            "brand": ["classic", "slim fit", "regular fit", "relaxed fit"]
        }
    },
    "620520": {
        "category": "Men's or boys' shirts of cotton",
        "templates": [
            "{style} shirt, {color}, size {size}",
            "Cotton {style} shirt, {color}",
            "Men's {color} {style} shirt",
            "{brand} {style} shirt, cotton, {size}",
            "{color} cotton shirt, {style}",
            "{style} {color} shirt, size {size}",
            "Cotton {style} for men, {color}",
            "{size} {color} {style} shirt",
            "{brand} cotton shirt, {color}",
            "Men's {style} cotton shirt, {size}"
        ],
        "variables": {
            "style": ["dress", "casual", "polo", "button-down", "oxford"],
            "color": ["white", "blue", "black", "grey", "striped"],
            "size": ["S", "M", "L", "XL", "XXL"],
            "brand": ["slim fit", "regular fit", "classic", "modern fit"]
        }
    },
    "640399": {
        "category": "Footwear",
        "templates": [
            "{type} shoes, {brand}, size {size}",
            "{brand} {type}, {color}",
            "{color} {type} shoes, size {size}",
            "{type} footwear, {material}, {size}",
            "{brand} {material} {type}, {color}",
            "{type} shoes - {color}, {material}",
            "{size} {brand} {type} shoes",
            "{material} {type}, {color}, size {size}",
            "{type} {brand} shoes, {size}",
            "{color} {material} {type}"
        ],
        "variables": {
            "type": ["running", "sneakers", "boots", "casual", "athletic"],
            "brand": ["Nike", "Adidas", "Puma", "Reebok", "New Balance"],
            "color": ["black", "white", "blue", "red", "grey"],
            "size": ["8", "9", "10", "11", "42", "43", "44"],
            "material": ["leather", "mesh", "synthetic", "canvas"]
        }
    },
    "701310": {
        "category": "Glassware for table/kitchen",
        "templates": [
            "{type} glassware, {count}",
            "{material} {type}, set of {count}",
            "{type} - {material}, {size}",
            "{count} piece {type} set",
            "{material} {type} {size}",
            "{type} glassware set, {count} pieces",
            "{size} {material} {type}",
            "{type} set - {count} pieces, {material}",
            "{material} {type}, {size}, pack of {count}",
            "Glassware: {type}, {material}"
        ],
        "variables": {
            "type": ["drinking glasses", "wine glasses", "tumblers", "mugs"],
            "material": ["crystal", "glass", "tempered glass"],
            "count": ["4", "6", "12", "24"],
            "size": ["250ml", "350ml", "500ml", "small", "medium", "large"]
        }
    },
    "854219": {
        "category": "Electronic integrated circuits",
        "templates": [
            "{type} chip, {spec}",
            "{brand} {type} processor, {spec}",
            "{spec} {type} IC",
            "Integrated circuit: {type}, {spec}",
            "{type} microchip, {spec}",
            "{brand} {spec} {type}",
            "{type} semiconductor, {spec}",
            "{spec} {type} chip",
            "{type} IC, {spec}, {brand}",
            "Computer chip - {type}, {spec}"
        ],
        "variables": {
            "type": ["processor", "memory", "controller", "GPU"],
            "brand": ["Intel", "AMD", "Samsung", "TSMC"],
            "spec": ["64-bit", "32-bit", "multi-core", "high-performance"]
        }
    },
    "940360": {
        "category": "Wooden furniture",
        "templates": [
            "{type} furniture, {material} wood",
            "{material} {type}, {finish}",
            "{type} - {material} wood, {style}",
            "{finish} {material} {type}",
            "{style} {type}, {material} wood",
            "Wooden {type}, {finish} finish",
            "{material} {type} furniture, {style}",
            "{type} made of {material} wood",
            "{style} style {material} {type}",
            "{finish} {type}, {material}"
        ],
        "variables": {
            "type": ["table", "chair", "desk", "bookshelf", "cabinet"],
            "material": ["oak", "pine", "mahogany", "walnut", "teak"],
            "finish": ["natural", "varnished", "polished", "stained"],
            "style": ["modern", "rustic", "classic", "contemporary"]
        }
    },
    "030617": {
        "category": "Frozen shrimps and prawns",
        "templates": [
            "Frozen {type}, {size}",
            "{size} frozen {type}, {weight}",
            "{type} - frozen, {processing}",
            "{weight} of frozen {size} {type}",
            "Frozen {processing} {type}",
            "{type}, {size}, frozen, {weight}",
            "{processing} frozen {type}, {size}",
            "Frozen seafood: {type}, {size}",
            "{size} {type}, frozen, {processing}",
            "{weight} frozen {type}"
        ],
        "variables": {
            "type": ["shrimp", "prawns", "tiger prawns"],
            "size": ["small", "medium", "large", "jumbo", "16/20 count"],
            "weight": ["1kg", "2kg", "5kg", "10kg"],
            "processing": ["peeled", "deveined", "tail-on", "raw", "cooked"]
        }
    },
    "090240": {
        "category": "Black tea",
        "templates": [
            "{type} black tea, {origin}",
            "{origin} tea, {grade}",
            "{grade} {type} tea, {packaging}",
            "Black tea from {origin}, {weight}",
            "{type} tea - {origin}, {grade}",
            "{weight} of {origin} black tea",
            "{grade} black tea, {type}",
            "{origin} {type} tea, {packaging}",
            "Black tea: {type}, {origin}",
            "{packaging} of {grade} {type} tea"
        ],
        "variables": {
            "type": ["Ceylon", "Assam", "Darjeeling", "English Breakfast"],
            "origin": ["India", "Sri Lanka", "Kenya", "China"],
            "grade": ["premium", "organic", "fair trade", "first flush"],
            "packaging": ["loose leaf", "tea bags", "100g package"],
            "weight": ["100g", "250g", "500g", "1kg"]
        }
    },
    "100630": {
        "category": "Semi-milled or wholly milled rice",
        "templates": [
            "{type} rice, {processing}, {weight}",
            "{origin} {type} rice, {weight}",
            "{processing} {type} rice, {grade}",
            "{weight} of {type} rice",
            "{grade} {type} rice from {origin}",
            "{type} rice - {processing}, {weight}",
            "{origin} rice, {type}, {processing}",
            "{processing} rice, {type}, {weight}",
            "{type} {processing} rice, {origin}",
            "{weight} {grade} {type} rice"
        ],
        "variables": {
            "type": ["white", "jasmine", "basmati", "long grain", "parboiled"],
            "processing": ["semi-milled", "wholly milled", "polished"],
            "weight": ["1kg", "5kg", "10kg", "25kg", "50kg"],
            "origin": ["Thailand", "India", "Vietnam", "USA"],
            "grade": ["premium", "grade A", "organic"]
        }
    },
    "170111": {
        "category": "Raw cane sugar",
        "templates": [
            "Raw cane sugar, {grade}, {weight}",
            "{origin} cane sugar, {weight}",
            "{grade} raw sugar, {packaging}",
            "Cane sugar - raw, {origin}",
            "{weight} of raw cane sugar",
            "{origin} raw cane sugar, {grade}",
            "Raw sugar from {origin}, {weight}",
            "{packaging} raw cane sugar"
        ],
        "variables": {
            "grade": ["unrefined", "organic", "fair trade", "demerara"],
            "weight": ["1kg", "5kg", "25kg", "50kg"],
            "origin": ["Brazil", "India", "Thailand", "Colombia"],
            "packaging": ["bulk", "bags", "50kg sacks"]
        }
    },
    "220710": {
        "category": "Undenatured ethyl alcohol",
        "templates": [
            "Ethanol {purity}, {volume}",
            "{purity} ethyl alcohol, {grade}",
            "Undenatured ethanol, {purity}",
            "{grade} ethanol, {volume}",
            "Ethyl alcohol - {purity}, {usage}",
            "{volume} of {purity} ethanol",
            "{usage} grade ethanol, {purity}",
            "Pure ethanol, {purity}, {volume}"
        ],
        "variables": {
            "purity": ["95%", "96%", "99.9%"],
            "volume": ["1L", "5L", "20L", "200L"],
            "grade": ["industrial", "pharmaceutical", "food grade"],
            "usage": ["technical", "medical", "beverage"]
        }
    },
    "270900": {
        "category": "Petroleum oils, crude",
        "templates": [
            "Crude oil, {type}, {volume}",
            "{origin} crude petroleum, {grade}",
            "{grade} crude oil, {type}",
            "Petroleum oil - crude, {origin}",
            "{type} crude oil, {volume}",
            "{volume} of {grade} crude petroleum",
            "Crude oil from {origin}, {type}",
            "{grade} petroleum, {volume}"
        ],
        "variables": {
            "type": ["light", "heavy", "sweet", "sour"],
            "origin": ["Saudi", "Brent", "WTI", "Dubai"],
            "grade": ["premium", "standard"],
            "volume": ["barrel", "1000 barrels", "tanker"]
        }
    },
    "390210": {
        "category": "Polypropylene in primary forms",
        "templates": [
            "Polypropylene {form}, {grade}",
            "{grade} PP resin, {form}",
            "PP {form}, {weight}",
            "{weight} of {grade} polypropylene",
            "Polypropylene resin, {form}, {grade}",
            "{form} polypropylene, {grade}",
            "{grade} PP, {form}, {weight}",
            "PP resin - {form}, {grade}"
        ],
        "variables": {
            "form": ["pellets", "granules", "powder"],
            "grade": ["homopolymer", "copolymer", "impact", "random"],
            "weight": ["25kg", "1000kg", "1 ton"]
        }
    },
    "520100": {
        "category": "Cotton, not carded or combed",
        "templates": [
            "Raw cotton, {grade}, {weight}",
            "{origin} cotton, {type}",
            "{type} cotton, {grade}, {weight}",
            "Cotton fiber - {grade}, {origin}",
            "{weight} of {type} cotton",
            "{grade} raw cotton from {origin}",
            "{type} cotton, {weight}, {grade}",
            "Unprocessed cotton, {origin}"
        ],
        "variables": {
            "type": ["upland", "pima", "organic"],
            "grade": ["premium", "medium staple", "long staple"],
            "weight": ["100kg", "500kg", "1 ton"],
            "origin": ["USA", "India", "China", "Egypt"]
        }
    },
    "720241": {
        "category": "Ferro-chromium",
        "templates": [
            "Ferro-chromium, {grade}, {weight}",
            "{grade} FeCr, {carbon} carbon",
            "Ferrochrome {carbon}, {weight}",
            "{weight} of {grade} ferro-chromium",
            "FeCr alloy, {carbon} carbon, {grade}",
            "{carbon} ferro-chromium, {weight}",
            "{grade} ferrochrome, {carbon}",
            "Ferro-chromium alloy, {grade}"
        ],
        "variables": {
            "grade": ["high carbon", "medium carbon", "low carbon"],
            "carbon": ["HC", "MC", "LC"],
            "weight": ["1 ton", "10 tons", "100 tons"]
        }
    },
    "730210": {
        "category": "Rails of iron or steel",
        "templates": [
            "{type} rails, {material}, {length}",
            "Railway {type}, {weight}",
            "{material} rails, {type}, {length}",
            "{length} {type} rails",
            "{type} railway tracks, {material}",
            "{weight} {material} rails",
            "Railroad {type}, {length}, {material}",
            "{type} rails - {material}, {weight}"
        ],
        "variables": {
            "type": ["railway", "railroad", "tramway", "crane"],
            "material": ["steel", "iron"],
            "length": ["12m", "25m", "standard gauge"],
            "weight": ["per meter", "60kg/m", "50kg/m"]
        }
    },
    "841360": {
        "category": "Rotary positive displacement pumps",
        "templates": [
            "{type} pump, {power}, {application}",
            "Rotary {type} pump, {power}",
            "{application} {type} pump, {power}",
            "{power} {type} rotary pump",
            "{type} pump for {application}, {power}",
            "Industrial {type} pump, {power}",
            "{type} rotary pump - {power}, {application}",
            "{power} pump, {type}, {application}"
        ],
        "variables": {
            "type": ["gear", "screw", "lobe", "vane"],
            "power": ["electric", "hydraulic", "pneumatic"],
            "application": ["industrial", "oil transfer", "chemical processing"]
        }
    },
    "851712": {
        "category": "Smartphones",
        "templates": [
            "{brand} smartphone, {storage}, {color}",
            "{model} phone, {storage}",
            "{brand} {model}, {color}, {storage}",
            "Smartphone - {brand}, {storage}, {color}",
            "{storage} {brand} phone, {color}",
            "{brand} {model} smartphone, {storage}",
            "{color} {brand} phone, {storage}",
            "{model} {storage} smartphone",
            "{brand} phone - {model}, {storage}",
            "{storage} smartphone, {brand}"
        ],
        "variables": {
            "brand": ["Apple", "Samsung", "Huawei", "Xiaomi"],
            "model": ["iPhone", "Galaxy", "P-series", "Mi"],
            "storage": ["64GB", "128GB", "256GB", "512GB"],
            "color": ["black", "white", "blue", "silver"]
        }
    },
    "870323": {
        "category": "Automobiles, 1500-3000cc",
        "templates": [
            "{brand} {model}, {engine}, {year}",
            "{year} {brand} sedan, {engine}",
            "{model} car, {engine}, {fuel}",
            "{brand} {model} - {engine}, {year}",
            "{fuel} {brand} {model}, {engine}",
            "{year} {brand} {model} automobile",
            "{engine} {brand} car, {fuel}",
            "{model} {year}, {engine}, {brand}",
            "{brand} passenger car, {engine}",
            "{fuel} powered {brand} {model}"
        ],
        "variables": {
            "brand": ["Toyota", "Honda", "Volkswagen", "Ford", "BMW"],
            "model": ["Camry", "Accord", "Passat", "Fusion", "3-Series"],
            "engine": ["2.0L", "2.5L", "1.8L turbo", "2.0L turbo"],
            "year": ["2020", "2021", "2022", "2023"],
            "fuel": ["gasoline", "diesel", "hybrid"]
        }
    },
    "940330": {
        "category": "Wooden furniture for offices",
        "templates": [
            "Office {type}, {material} wood, {finish}",
            "{material} office {type}, {style}",
            "{type} for office, {material}, {finish}",
            "{style} office {type}, {material} wood",
            "Wooden office {type}, {finish} finish",
            "{material} {type}, {finish}, office use",
            "Office furniture: {type}, {material}",
            "{finish} {material} office {type}",
            "{type} - {material} wood, {style}",
            "{style} {material} office {type}"
        ],
        "variables": {
            "type": ["desk", "cabinet", "bookshelf", "filing cabinet", "conference table"],
            "material": ["oak", "pine", "walnut", "mahogany"],
            "finish": ["natural", "varnished", "laminated"],
            "style": ["modern", "executive", "contemporary", "traditional"]
        }
    },
    "000000": {
        "category": "Unclassifiable",
        "templates": [
            "Miscellaneous {type}",
            "Random {type} items",
            "Mixed {type}",
            "Unspecified {type}",
            "Various {type} products",
            "Assorted {type}",
            "{type} - unclear specification",
            "General {type}",
            "Unknown {type} item",
            "{type} product, unspecified",
            "Ambiguous {type}",
            "Mixed lot of {type}",
            "{type} - no clear category",
            "Uncertain {type}",
            "Mystery {type}",
            "{type} items, various",
            "Unidentified {type}",
            "General merchandise - {type}",
            "{type} goods, mixed",
            "Unclear {type} description"
        ],
        "variables": {
            "type": ["goods", "items", "products", "merchandise", "materials", "stuff"]
        }
    }
}


def generate_sample(hs_code: str, code_info: Dict) -> Dict:
    """Generate a single training sample for a given HS code."""
    template = random.choice(code_info["templates"])
    variables = code_info["variables"]

    # Fill in the template with random variables
    description = template
    for var_name, var_options in variables.items():
        placeholder = f"{{{var_name}}}"
        if placeholder in description:
            description = description.replace(placeholder, random.choice(var_options))

    # Create the prompt-completion pair
    return {
        "prompt": f"Classify the following product into an HS code: {description}",
        "completion": hs_code
    }


def generate_dataset(num_samples: int = 50000, train_ratio: float = 0.9) -> tuple:
    """
    Generate a complete dataset with train/val split.

    Args:
        num_samples: Total number of samples to generate
        train_ratio: Proportion of samples for training

    Returns:
        Tuple of (train_data, val_data, statistics)
    """
    print(f"Generating {num_samples} samples...")

    # Calculate samples per HS code
    num_codes = len(HS_CODES)
    samples_per_code = num_samples // num_codes

    all_samples = []

    # Generate samples for each HS code
    for hs_code, code_info in HS_CODES.items():
        print(f"Generating {samples_per_code} samples for {hs_code} ({code_info['category']})")
        for _ in range(samples_per_code):
            sample = generate_sample(hs_code, code_info)
            all_samples.append(sample)

    # Shuffle all samples
    random.shuffle(all_samples)

    # Split into train and validation
    split_idx = int(len(all_samples) * train_ratio)
    train_data = all_samples[:split_idx]
    val_data = all_samples[split_idx:]

    # Calculate statistics
    statistics = {
        "total_samples": len(all_samples),
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "num_hs_codes": num_codes,
        "samples_per_code": samples_per_code,
        "hs_codes": list(HS_CODES.keys()),
        "categories": {code: info["category"] for code, info in HS_CODES.items()}
    }

    return train_data, val_data, statistics


def save_dataset(train_data: List[Dict], val_data: List[Dict], statistics: Dict):
    """Save dataset to files."""
    # Create data directory
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    # Save training data
    train_file = data_dir / "train.jsonl"
    print(f"Saving training data to {train_file}...")
    with open(train_file, 'w') as f:
        for sample in train_data:
            f.write(json.dumps(sample) + '\n')

    # Save validation data
    val_file = data_dir / "val.jsonl"
    print(f"Saving validation data to {val_file}...")
    with open(val_file, 'w') as f:
        for sample in val_data:
            f.write(json.dumps(sample) + '\n')

    # Save statistics
    stats_file = data_dir / "dataset_stats.json"
    print(f"Saving statistics to {stats_file}...")
    with open(stats_file, 'w') as f:
        json.dump(statistics, f, indent=2)

    # Save a preview of the full dataset (first 1000 samples)
    preview_file = data_dir / "full_dataset.json"
    print(f"Saving preview to {preview_file}...")
    preview_data = train_data[:1000]
    with open(preview_file, 'w') as f:
        json.dump(preview_data, f, indent=2)

    print("\n✓ Dataset generation complete!")
    print(f"  Training samples: {len(train_data)}")
    print(f"  Validation samples: {len(val_data)}")
    print(f"  Total samples: {len(train_data) + len(val_data)}")
    print(f"  Number of HS codes: {statistics['num_hs_codes']}")


def main():
    """Main function to generate and save the dataset."""
    print("=" * 60)
    print("HS Code Classification Dataset Generator")
    print("=" * 60)

    # Generate dataset
    train_data, val_data, statistics = generate_dataset(
        num_samples=50000,
        train_ratio=0.9
    )

    # Save to files
    save_dataset(train_data, val_data, statistics)

    # Display sample data
    print("\n" + "=" * 60)
    print("Sample Data (first 5 training examples):")
    print("=" * 60)
    for i, sample in enumerate(train_data[:5], 1):
        print(f"\n{i}. Prompt: {sample['prompt']}")
        print(f"   Completion: {sample['completion']}")


if __name__ == "__main__":
    main()
