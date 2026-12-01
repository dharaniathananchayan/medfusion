"""
Configuration settings for Multimodal Medical Assistant.
100% Free & Open-Source Tech Stack (Hugging Face + Open-source models).
"""

from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "sample_data"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
(UPLOAD_DIR / "images").mkdir(parents=True, exist_ok=True)
(UPLOAD_DIR / "reports").mkdir(parents=True, exist_ok=True)

# Free Hugging Face Models
# 1. Text LLM (Free open-weight instruction models on Hugging Face)
# Default lightweight model for CPU/local deployment: Qwen/Qwen2.5-1.5B-Instruct or Phi-3-mini
HF_TEXT_MODEL_ID = os.getenv("HF_TEXT_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
# Alternative medical specialist model: "BioMistral/BioMistral-7B"
HF_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")

# 2. Multimodal Medical Vision (BiomedCLIP from Microsoft on Hugging Face)
BIOMED_CLIP_MODEL_NAME = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"

# 3. Clinical Sentence Transformer (BioBERT / PubMedBERT embeddings)
CLINICAL_EMBEDDING_MODEL = os.getenv(
    "CLINICAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
# Alternative clinical embedding model: "pritamdeka/S-PubMedBert-MS-MARCO" or "emilyalsentzer/Bio_ClinicalBERT"

# Clinical Diagnostic Target Classes for BiomedCLIP Zero-Shot Screening
CHEST_XRAY_CLASSES = [
    "Normal chest radiograph with clear lung fields and normal cardiac silhouette",
    "Pneumonia with focal airspace opacity and consolidation",
    "Cardiomegaly with enlarged cardiac silhouette",
    "Pleural effusion with blunting of the costophrenic angle",
    "Pneumothorax with visible pleural line and absence of lung markings",
    "Atelectasis with volume loss and linear opacification",
    "Pulmonary edema with bilateral perihilar haziness and vascular congestion",
    "Bone fracture or structural thoracic cage deformity"
]

PATHOLOGY_CLASSES = [
    "Benign histological tissue with orderly cellular architecture",
    "Malignant invasive carcinoma with marked nuclear pleomorphism and mitotic figures",
    "Acute inflammatory infiltrate with neutrophil predominance",
    "Granulomatous inflammation with multinucleated giant cells",
    "Tissue necrosis with loss of cellular nuclei"
]

TRIAGE_LEVELS = {
    "EMERGENT": {
        "color": "red",
        "description": "Immediate life-threatening conditions (e.g., tension pneumothorax, severe respiratory distress, acute myocardial infarction).",
        "urgency": "Immediate medical intervention within minutes"
    },
    "URGENT": {
        "color": "amber",
        "description": "Potentially serious conditions requiring prompt medical attention (e.g., active pneumonia with fever, progressive pleural effusion, acute fracture).",
        "urgency": "Evaluation within 1-2 hours"
    },
    "ROUTINE": {
        "color": "green",
        "description": "Stable or chronic conditions (e.g., chronic bronchitis, normal screening exam, mild stable cardiomegaly).",
        "urgency": "Routine outpatient follow-up"
    }
}
