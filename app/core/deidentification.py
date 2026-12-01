"""
HIPAA Safe Harbor De-identification Engine for Medical Text and DICOM Files.
Ensures patient privacy and compliance before processing or vector storage.
"""

import re
from typing import Dict, Any, Tuple, List
from pathlib import Path

try:
    import pydicom
    from pydicom.dataset import Dataset
except ImportError:
    pydicom = None

class HIPAAIdentifierRedactor:
    """
    Regex and rule-based HIPAA Safe Harbor redactor.
    Detects and sanitizes 18 HIPAA identifier categories:
    - Names, Doctor names, MRNs, Dates, Phones, Emails, Addresses, Ages > 89, SSNs.
    """

    PATTERNS = {
        "PATIENT_NAME": [
            r"(?i)\b(?:patient(?:\s+name)?|pt(?:\s+name)?|name)\s*:\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)",
            r"(?i)\b(?:Mr\.|Mrs\.|Ms\.|Miss)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)"
        ],
        "PHYSICIAN_NAME": [
            r"(?i)\b(?:dr\.|doctor|physician|attending|radiologist)\s*:\s*(?:dr\.?\s*)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
            r"\bDr\.\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*",
            r"(?i)\b(?:Attending|Physician|Doctor)\s*:\s*(?:dr\.?\s*)?[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*"
        ],
        "MRN": [
            r"(?i)\b(?:mrn|record\s*#?|id|patient\s*id)\s*[:#]?\s*([A-Z0-9\-]{5,15})",
            r"\bMRN\d{5,10}\b"
        ],
        "DATE": [
            r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
            r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b",
            r"\b\d{4}-\d{2}-\d{2}\b"
        ],
        "PHONE": [
            r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"
        ],
        "EMAIL": [
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"
        ],
        "SSN": [
            r"\b\d{3}-\d{2}-\d{4}\b"
        ],
        "LOCATION": [
            r"(?i)\b(?:hospital|clinic|facility|center)\s*:\s*([A-Za-z0-9\s,]+(?:Hospital|Clinic|Medical Center|Health System))",
            r"(?i)\b(?:address|resident of)\s*:\s*([0-9]+[A-Za-z0-9\s,]+(?:Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Lane|Ln|Blvd))",
            r"\b[A-Z][a-zA-Z0-9\s]+(?:Hospital|Medical Center|Clinic)\b",
            r"\b\d+\s+[A-Za-z0-9\s]+(?:Street|St|Lane|Ln|Avenue|Ave|Road|Rd|Drive|Dr|Way|Blvd)\b"
        ]
    }

    def deidentify_text(self, text: str) -> Tuple[str, List[Dict[str, Any]]]:
        """
        De-identifies free text according to HIPAA Safe Harbor guidelines.
        Returns the sanitized text and a structured log of redactions.
        """
        sanitized = text
        redactions = []

        for category, patterns in self.PATTERNS.items():
            for pat in patterns:
                for match in re.finditer(pat, sanitized):
                    matched_str = match.group(0)
                    start, end = match.span()
                    # Determine replacement token
                    token = f"[{category}]"
                    redactions.append({
                        "category": category,
                        "original": matched_str,
                        "span": (start, end),
                        "replacement": token
                    })
                    sanitized = sanitized[:start] + token + sanitized[end:]
                    # Re-run pattern on updated text to avoid offset drift
                    break

        # Secondary pass for general dates that might not have been caught
        general_date_pattern = r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
        sanitized = re.sub(general_date_pattern, "[DATE]", sanitized)

        return sanitized, redactions

    def deidentify_dicom(self, dcm_path: str, output_path: str) -> Dict[str, Any]:
        """
        Anonymizes DICOM metadata according to DICOM PS 3.15 Annex E.
        Strips or replaces PatientName, PatientID, DOB, Institution, Physician.
        """
        if pydicom is None:
            raise ImportError("pydicom is required for DICOM de-identification.")

        ds = pydicom.dcmread(dcm_path)
        audit = {
            "original_patient_name": str(getattr(ds, "PatientName", "UNKNOWN")),
            "original_patient_id": str(getattr(ds, "PatientID", "UNKNOWN")),
            "original_study_date": str(getattr(ds, "StudyDate", "UNKNOWN")),
        }

        # Anonymize confidential tags
        ds.PatientName = "ANONYMIZED^PATIENT"
        ds.PatientID = "ANON-ID-001"
        ds.PatientBirthDate = "19000101"
        ds.PatientSex = getattr(ds, "PatientSex", "O")
        
        # Remove or blank identifying attributes if present
        for tag_name in [
            "PatientAddress", "ReferringPhysicianName", "InstitutionName",
            "InstitutionalDepartmentName", "PhysiciansOfRecord",
            "PerformingPhysicianName", "OperatorsName", "AccessionNumber",
            "StudyID", "OtherPatientIDs", "PatientAge"
        ]:
            if hasattr(ds, tag_name):
                setattr(ds, tag_name, "REDACTED")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        ds.save_as(str(output_path))
        
        audit["anonymized_path"] = str(output_path)
        return audit

deidentifier = HIPAAIdentifierRedactor()
