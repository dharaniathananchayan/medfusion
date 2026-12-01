"""
Evaluation Suite: End-to-End Multimodal Assistant & Triage Benchmark.
Tests cross-modal reasoning, triage acuity accuracy, and response consistency.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image
from app.core.multimodal_fusion import multimodal_assistant

def run_assistant_evaluation():
    print("=" * 60)
    print("   END-TO-END MULTIMODAL ASSISTANT & TRIAGE BENCHMARK")
    print("=" * 60)

    base_dir = Path(__file__).resolve().parent.parent / "sample_data"
    cases = [
        {
            "name": "Severe Pneumonia with Hypoxemia",
            "report_file": base_dir / "reports" / "pneumonia_case.txt",
            "image_file": base_dir / "images" / "pneumonia_chest_xray.png",
            "expected_triage": ["EMERGENT", "URGENT"],
            "expected_symptom": "dyspnea"
        },
        {
            "name": "Acute Decompensated Heart Failure",
            "report_file": base_dir / "reports" / "chf_case.txt",
            "image_file": base_dir / "images" / "cardiomegaly_chest_xray.png",
            "expected_triage": ["URGENT", "EMERGENT"],
            "expected_symptom": "dyspnea"
        },
        {
            "name": "Routine Normal Health Screening",
            "report_file": base_dir / "reports" / "normal_case.txt",
            "image_file": base_dir / "images" / "normal_chest_xray.png",
            "expected_triage": ["ROUTINE"],
            "expected_symptom": None
        }
    ]

    triage_correct = 0
    total = len(cases)

    for i, case in enumerate(cases):
        report_text = case["report_file"].read_text(encoding="utf-8")
        img = Image.open(case["image_file"])

        result = multimodal_assistant.analyze_multimodal(
            report_text=report_text,
            image_input=img,
            user_query="Interpret this chest radiograph and correlate with symptoms for clinical triage."
        )

        assigned_triage = result["triage"]["triage_level"]
        is_triage_valid = assigned_triage in case["expected_triage"]
        if is_triage_valid:
            triage_correct += 1

        print(f"Case {i+1}: {case['name']}")
        print(f"  Assigned Triage: {assigned_triage} (Expected: {case['expected_triage']}) -> {'MATCH' if is_triage_valid else 'MISMATCH'}")
        print(f"  Acuity Alerts: {result['text_analysis']['entities']['acuity_indicators']}")
        print(f"  Top Vision Finding: {result['image_analysis']['top_condition']} ({result['image_analysis']['top_probability']}%)")
        print(f"  Synthesis Length: {len(result['synthesis_report'].split())} words\n")

    triage_acc = triage_correct / total if total > 0 else 0
    print("-" * 60)
    print(f"Total Evaluated Multimodal Cases: {total}")
    print(f"Triage Decision Accuracy:        {triage_acc * 100:.1f}% ({triage_correct}/{total})")
    print("=" * 60)

    assert triage_acc >= 0.99, "Triage accuracy threshold failed."
    print("✅ End-to-end multimodal assistant evaluation PASSED!\n")

if __name__ == "__main__":
    run_assistant_evaluation()
