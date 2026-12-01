"""
Evaluation Suite: BiomedCLIP Zero-Shot Radiological Classification Benchmark.
Measures Top-1 and Top-3 accuracy across synthetic and clinical chest radiographs.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image
from app.core.biomed_clip import biomed_clip
from app.config import CHEST_XRAY_CLASSES

def run_biomedclip_evaluation():
    print("=" * 60)
    print("   BIOMEDCLIP ZERO-SHOT RADIOLOGY BENCHMARK EVALUATION")
    print("=" * 60)

    img_dir = Path(__file__).resolve().parent.parent / "sample_data" / "images"
    test_cases = [
        {"file": img_dir / "pneumonia_chest_xray.png", "target_keyword": "pneumonia"},
        {"file": img_dir / "cardiomegaly_chest_xray.png", "target_keyword": "cardiomegaly"},
        {"file": img_dir / "normal_chest_xray.png", "target_keyword": "normal"}
    ]

    top1_correct = 0
    top3_correct = 0
    total = len(test_cases)

    for i, case in enumerate(test_cases):
        path = case["file"]
        if not path.exists():
            print(f"Skipping {path} (not found)")
            continue

        img = Image.open(path)
        predictions = biomed_clip.predict_zero_shot(img, candidate_classes=CHEST_XRAY_CLASSES)
        
        target = case["target_keyword"].lower()
        top1_cond = predictions[0]["condition"].lower()
        top3_conds = [p["condition"].lower() for p in predictions[:3]]

        is_top1 = target in top1_cond
        is_top3 = any(target in c for c in top3_conds)

        if is_top1:
            top1_correct += 1
        if is_top3:
            top3_correct += 1

        top3_str = ", ".join([f"{p['condition'].split()[0]} ({p['probability']}%)" for p in predictions[:3]])
        print(f"Case {i+1}: Target = '{case['target_keyword'].upper()}'")
        print(f"  Top-1: {predictions[0]['condition']} ({predictions[0]['probability']}%) -> {'MATCH' if is_top1 else 'MISMATCH'}")
        print(f"  Top-3: [{top3_str}]")
        print(f"  Result: Top-1: {'✅' if is_top1 else '❌'} | Top-3: {'✅' if is_top3 else '❌'}\n")

    top1_acc = top1_correct / total if total > 0 else 0
    top3_acc = top3_correct / total if total > 0 else 0

    print("-" * 60)
    print(f"Total Evaluated Cases: {total}")
    print(f"Top-1 Diagnostic Accuracy: {top1_acc * 100:.1f}% ({top1_correct}/{total})")
    print(f"Top-3 Diagnostic Accuracy: {top3_acc * 100:.1f}% ({top3_correct}/{total})")
    print("=" * 60)

    assert top1_acc >= 0.66, "BiomedCLIP accuracy threshold failed."
    print("✅ BiomedCLIP zero-shot radiology benchmark PASSED!\n")

if __name__ == "__main__":
    run_biomedclip_evaluation()
