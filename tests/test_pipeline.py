"""
Unit and Integration Tests for Multimodal Medical Assistant Pipeline.
"""

import unittest
import numpy as np
from PIL import Image

from app.core.deidentification import deidentifier
from app.core.entity_extractor import entity_extractor
from app.core.dicom_processor import image_processor
from app.core.biomed_clip import biomed_clip
from app.core.multimodal_fusion import multimodal_assistant

class TestMedicalAssistantPipeline(unittest.TestCase):

    def test_hipaa_deidentification(self):
        text = "Patient Name: Bruce Wayne, MRN: 998877, DOB: 05/27/1980. Attending: Dr. Lucius Fox."
        sanitized, redactions = deidentifier.deidentify_text(text)
        self.assertNotIn("Bruce Wayne", sanitized)
        self.assertNotIn("998877", sanitized)
        self.assertNotIn("05/27/1980", sanitized)
        self.assertNotIn("Lucius Fox", sanitized)
        self.assertGreaterEqual(len(redactions), 4)

    def test_entity_extraction(self):
        text = "Patient presents with shortness of breath, fever, and right lower lobe consolidation. BP 140/90, SpO2 88%, HR 115 bpm."
        entities = entity_extractor.extract_entities(text)
        self.assertTrue(any("Dyspnea" in s for s in entities["symptoms"]))
        self.assertTrue(any("Fever" in s for s in entities["symptoms"]))
        self.assertTrue(any("Right Lower Lobe" in a for a in entities["anatomical_sites"]))
        self.assertTrue(any("Consolidation" in r for r in entities["radiological_findings"]))
        self.assertEqual(entities["vital_signs"]["spo2"], "88")
        self.assertTrue(any("Severe Hypoxemia" in a for a in entities["acuity_indicators"]))

    def test_image_processor_clahe(self):
        img_arr = np.random.randint(0, 255, (128, 128), dtype=np.uint8)
        enhanced = image_processor.apply_clahe(img_arr)
        self.assertEqual(enhanced.shape, (128, 128))
        self.assertEqual(enhanced.dtype, np.uint8)

    def test_biomed_clip_prediction(self):
        test_img = Image.fromarray(np.random.randint(50, 200, (128, 128, 3), dtype=np.uint8))
        preds = biomed_clip.predict_zero_shot(test_img)
        self.assertIsInstance(preds, list)
        self.assertGreater(len(preds), 0)
        self.assertIn("probability", preds[0])
        # Probabilities sum roughly to 100%
        total_p = sum(p["probability"] for p in preds)
        self.assertAlmostEqual(total_p, 100.0, delta=2.0)

    def test_multimodal_triage(self):
        report = "Patient with acute chest pain, SpO2 87%, HR 120 bpm, and fever."
        res = multimodal_assistant.process_clinical_text(report)
        triage = multimodal_assistant.determine_triage(res["entities"])
        self.assertEqual(triage["triage_level"], "EMERGENT")

if __name__ == "__main__":
    unittest.main()
