"""
Free Dataset Downloader and Cacher for Multimodal Medical Assistant.
Enables 1-click loading of free public medical datasets from Hugging Face & Open-access repositories.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.dataset_loader import MedicalDatasetCatalog

def download_and_preview(dataset_name: str, num_samples: int = 5):
    print("=" * 70)
    print(f"   FREE MEDICAL DATASET INGESTION: {dataset_name}")
    print("=" * 70)

    catalog = MedicalDatasetCatalog.list_available_datasets()
    if dataset_name not in catalog:
        print(f"Error: Unknown dataset '{dataset_name}'. Available free datasets:")
        for k, v in catalog.items():
            print(f"  • {k} ({v['hf_id']}): {v['type']}")
        return

    info = catalog[dataset_name]
    print(f"Dataset Name:  {dataset_name}")
    print(f"Hugging Face:  {info['hf_id']}")
    print(f"Type:          {info['type']}")
    print(f"Modalities:    {', '.join(info['modalities'])}")
    print(f"Description:   {info['description']}")
    print(f"License:       {info['free_access']}")
    print("-" * 70)

    try:
        samples = MedicalDatasetCatalog.load_hf_dataset(dataset_name, split="train", limit=num_samples)
        print(f"\nSuccessfully streamed {len(samples)} sample records:")
        for i, sample in enumerate(samples):
            print(f"\n[Sample {i+1}]:")
            keys_to_show = list(sample.keys())[:6]
            for k in keys_to_show:
                val = str(sample[k])
                if len(val) > 120:
                    val = val[:120] + "... [truncated]"
                print(f"  - {k}: {val}")
        print("\n" + "=" * 70)
        print(f"✅ Dataset '{dataset_name}' verified and accessible.")
    except Exception as e:
        print(f"Download note: {e}")
        print("To load live streams, ensure 'datasets' is installed: pip install datasets")

def main():
    parser = argparse.ArgumentParser(description="Download & Cache Free Hugging Face Medical Datasets")
    parser.add_argument(
        "--dataset",
        choices=list(MedicalDatasetCatalog.list_available_datasets().keys()),
        default="VQA-RAD",
        help="Free medical dataset to stream or download"
    )
    parser.add_argument("--samples", type=int, default=3, help="Number of preview records")
    parser.add_argument("--list", action="store_true", help="List all available free datasets")

    args = parser.parse_args()

    if args.list:
        print("Available Free Hugging Face Medical Datasets:")
        for k, v in MedicalDatasetCatalog.list_available_datasets().items():
            print(f"\n• {k}:")
            print(f"  HF Identifier: {v['hf_id']}")
            print(f"  Modalities:    {', '.join(v['modalities'])}")
            print(f"  Use Case:      {v['use_case']}")
    else:
        download_and_preview(args.dataset, num_samples=args.samples)

if __name__ == "__main__":
    main()
