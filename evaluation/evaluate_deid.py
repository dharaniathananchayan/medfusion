"""
Evaluation Suite: HIPAA Safe Harbor De-identification Benchmark.
Measures Precision, Recall, and F1-Score for PHI entities (Names, MRNs, Dates, Locations).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.deidentification import deidentifier

TEST_CORPUS = [
    {
        "text": "Patient Name: Michael Chang, MRN: 9283719, Exam Date: 10/14/2026. Attending: Dr. Alan Grant. Admitted to Mercy Hospital.",
        "expected_phi": ["Michael Chang", "9283719", "10/14/2026", "Alan Grant", "Mercy Hospital"]
    },
    {
        "text": "Pt: Sarah Connor. ID: MRN482014. DOB: 05/21/1972. Dr. Miles Bennett reviewed chest radiograph at Mayo Medical Center.",
        "expected_phi": ["Sarah Connor", "MRN482014", "05/21/1972", "Miles Bennett", "Mayo Medical Center"]
    },
    {
        "text": "Clinical history for Mr. Walter White, age 52, resident of 308 Negra Arroyo Lane. Contact: (505) 555-1234. Sputum culture pending.",
        "expected_phi": ["Walter White", "308 Negra Arroyo Lane", "(505) 555-1234"]
    },
    {
        "text": "Discharge summary on 11/02/2026. Patient: James Gordon. MRN: 11029384. Facility: Gotham General Hospital.",
        "expected_phi": ["11/02/2026", "James Gordon", "11029384", "Gotham General Hospital"]
    }
]

def run_deid_evaluation():
    print("=" * 60)
    print("   HIPAA DE-IDENTIFICATION BENCHMARK EVALUATION")
    print("=" * 60)

    total_expected = 0
    total_detected = 0
    true_positives = 0

    for i, item in enumerate(TEST_CORPUS):
        raw_text = item["text"]
        expected = item["expected_phi"]
        total_expected += len(expected)

        sanitized, redactions = deidentifier.deidentify_text(raw_text)
        detected_strings = [r["original"].strip() for r in redactions]
        total_detected += len(detected_strings)

        for exp in expected:
            if exp not in sanitized:
                true_positives += 1

        print(f"Sample {i+1}:")
        print(f"  Expected PHI ({len(expected)}): {expected}")
        print(f"  Detected PHI ({len(redactions)}): {[r['category'] + ':' + r['original'] for r in redactions]}")
        print(f"  Sanitized: {sanitized}\n")

    false_positives = max(0, total_detected - true_positives)
    false_negatives = max(0, total_expected - true_positives)

    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print("-" * 60)
    print(f"Total Gold Standard PHI Tokens: {total_expected}")
    print(f"Successfully Redacted (TP):     {true_positives}")
    print(f"False Negatives (Missed PHI):   {false_negatives}")
    print(f"De-identification Precision:    {precision:.4f} ({precision*100:.1f}%)")
    print(f"De-identification Recall:       {recall:.4f} ({recall*100:.1f}%)")
    print(f"De-identification F1-Score:     {f1:.4f} ({f1*100:.1f}%)")
    print("=" * 60)

    assert recall >= 0.85, f"Recall threshold failed: {recall}"
    print("✅ HIPAA De-identification validation PASSED!\n")

if __name__ == "__main__":
    run_deid_evaluation()
