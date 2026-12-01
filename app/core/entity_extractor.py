"""
Clinical Entity Extraction and Normalization Engine.
Extracts clinical concepts (symptoms, anatomical locations, findings, diagnoses,
vitals, medications) and maps them to normalized medical representations.
"""

import re
from typing import Dict, Any, List

class ClinicalEntityExtractor:
    """
    Rule-based and pattern-enhanced clinical entity extraction & normalization.
    """

    ENTITIES_DICTIONARY = {
        "SYMPTOMS": {
            r"\b(shortness of breath|dyspnea|breathlessness)\b": "Dyspnea (SNOMED: 267036007)",
            r"\b(cough|productive cough|dry cough|hemoptysis)\b": "Cough (SNOMED: 49727002)",
            r"\b(fever|febrile|pyrexia|chills)\b": "Fever (SNOMED: 386661006)",
            r"\b(chest pain|pleuritic chest pain|substernal pressure)\b": "Chest Pain (SNOMED: 29857009)",
            r"\b(fatigue|lethargy|malaise)\b": "Fatigue (SNOMED: 84229001)",
            r"\b(orthopnea|paroxysmal nocturnal dyspnea|pnd)\b": "Orthopnea (SNOMED: 60862001)",
            r"\b(wheezing|stridor|rales|crackles)\b": "Abnormal Breath Sounds (SNOMED: 52653008)"
        },
        "ANATOMICAL_SITES": {
            r"\b(right lower lobe|rll)\b": "Right Lower Lobe (Lungs)",
            r"\b(left lower lobe|lll)\b": "Left Lower Lobe (Lungs)",
            r"\b(right upper lobe|rul)\b": "Right Upper Lobe (Lungs)",
            r"\b(left upper lobe|lul)\b": "Left Upper Lobe (Lungs)",
            r"\b(right middle lobe|rml)\b": "Right Middle Lobe (Lungs)",
            r"\b(costophrenic angle|costophrenic sulcus)\b": "Costophrenic Angle",
            r"\b(cardiomediastinal silhouette|cardiac silhouette|heart)\b": "Cardiac Silhouette",
            r"\b(pleura|pleural space)\b": "Pleural Space",
            r"\b(thoracic spine|ribs|clavicle)\b": "Thoracic Cage"
        },
        "RADIOLOGICAL_FINDINGS": {
            r"\b(consolidation|airspace consolidation)\b": "Consolidation (RadLex: RID4325)",
            r"\b(opacity|infiltrate|ground-glass opacity|ggo)\b": "Pulmonary Opacity (RadLex: RID4344)",
            r"\b(pleural effusion|blunting)\b": "Pleural Effusion (RadLex: RID4333)",
            r"\b(cardiomegaly|enlarged heart)\b": "Cardiomegaly (RadLex: RID4339)",
            r"\b(pneumothorax)\b": "Pneumothorax (RadLex: RID4338)",
            r"\b(atelectasis|volume loss)\b": "Atelectasis (RadLex: RID4328)",
            r"\b(pulmonary edema|vascular congestion)\b": "Pulmonary Edema (RadLex: RID4342)",
            r"\b(fracture|cortical disruption)\b": "Fracture (RadLex: RID4705)"
        },
        "DIAGNOSES": {
            r"\b(pneumonia|bacterial pneumonia|viral pneumonia|cap)\b": "Pneumonia (ICD-10: J18.9)",
            r"\b(congestive heart failure|chf|heart failure)\b": "Congestive Heart Failure (ICD-10: I50.9)",
            r"\b(copd|chronic obstructive pulmonary disease)\b": "COPD (ICD-10: J44.9)",
            r"\b(pulmonary embolism|pe)\b": "Pulmonary Embolism (ICD-10: I26.9)",
            r"\b(acute respiratory distress syndrome|ards)\b": "ARDS (ICD-10: J80)"
        },
        "MEDICATIONS": {
            r"\b(ceftriaxone|rocephin)\b": "Ceftriaxone (Antibiotic)",
            r"\b(azithromycin|zithromax)\b": "Azithromycin (Macrolide Antibiotic)",
            r"\b(furosemide|lasix)\b": "Furosemide (Loop Diuretic)",
            r"\b(albuterol|ventolin)\b": "Albuterol (Bronchodilator)",
            r"\b(aspirin|asa)\b": "Aspirin (Antiplatelet)",
            r"\b(lisinopril|zestril)\b": "Lisinopril (ACE Inhibitor)",
            r"\b(metoprolol|lopressor)\b": "Metoprolol (Beta Blocker)"
        }
    }

    VITAL_REGEXES = {
        "heart_rate": r"(?i)\b(?:hr|pulse|heart\s*rate)\s*[:=]?\s*(\d{2,3})\s*(?:bpm)?\b",
        "blood_pressure": r"(?i)\b(?:bp|blood\s*pressure)\s*[:=]?\s*(\d{2,3}/\d{2,3})\s*(?:mmhg)?\b",
        "spo2": r"(?i)\b(?:spo2|oxygen\s*saturation|o2\s*sat)\s*[:=]?\s*(\d{2,3})%?\b",
        "temperature": r"(?i)\b(?:temp|temperature)\s*[:=]?\s*(\d{2,3}(?:\.\d)?)\s*(?:°?[cf])?\b",
        "respiratory_rate": r"(?i)\b(?:rr|respiratory\s*rate)\s*[:=]?\s*(\d{1,2})\s*(?:bpm|breaths/min)?\b"
    }

    def extract_entities(self, text: str) -> Dict[str, Any]:
        """
        Extracts structured entities, vitals, and normalized concepts from text.
        """
        extracted = {
            "symptoms": [],
            "anatomical_sites": [],
            "radiological_findings": [],
            "suspected_diagnoses": [],
            "medications": [],
            "vital_signs": {},
            "acuity_indicators": []
        }

        # Extract vitals
        for vital_name, regex in self.VITAL_REGEXES.items():
            match = re.search(regex, text)
            if match:
                extracted["vital_signs"][vital_name] = match.group(1)

        # Extract medical concepts
        for category, patterns in self.ENTITIES_DICTIONARY.items():
            key = category.lower()
            if key not in extracted:
                key = "radiological_findings" if "finding" in key else key
            for pat, normalized in patterns.items():
                if re.search(pat, text, re.IGNORECASE):
                    if key in extracted:
                        if normalized not in extracted[key]:
                            extracted[key].append(normalized)

        # Determine acuity indicators
        vitals = extracted["vital_signs"]
        if "spo2" in vitals:
            try:
                spo2_val = float(vitals["spo2"])
                if spo2_val < 90:
                    extracted["acuity_indicators"].append(f"Severe Hypoxemia (SpO2 {spo2_val}% < 90%)")
                elif spo2_val < 94:
                    extracted["acuity_indicators"].append(f"Mild-to-Moderate Hypoxemia (SpO2 {spo2_val}%)")
            except ValueError:
                pass

        if "heart_rate" in vitals:
            try:
                hr_val = float(vitals["heart_rate"])
                if hr_val > 110:
                    extracted["acuity_indicators"].append(f"Tachycardia (HR {hr_val} bpm > 110)")
            except ValueError:
                pass

        if "temperature" in vitals:
            try:
                temp_val = float(vitals["temperature"])
                if temp_val >= 38.3 or temp_val >= 101.0:
                    extracted["acuity_indicators"].append(f"High Fever (Temp {temp_val})")
            except ValueError:
                pass

        return extracted

entity_extractor = ClinicalEntityExtractor()
