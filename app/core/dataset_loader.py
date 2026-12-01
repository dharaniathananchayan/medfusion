"""
Free Dataset Ingestion and Preprocessing Loader for Multimodal Medical Assistant.
Provides automated loaders for public, open-access medical datasets on Hugging Face & NIH.
"""

from typing import List, Dict, Any, Optional, Iterator
from pathlib import Path
import json

class MedicalDatasetCatalog:
    """
    Catalog and loader for 100% free, open-access medical datasets.
    Zero licensing fees, zero paid APIs.
    """

    DATASETS = {
        "VQA-RAD": {
            "hf_id": "flaviagiammarino/vqa-rad",
            "type": "Multimodal (Radiology Image + Clinician Q&A)",
            "modalities": ["Chest X-Ray", "CT", "MRI"],
            "description": "Visual Question Answering on radiology images created by board-certified radiologists.",
            "free_access": "Public on Hugging Face (no credentials needed)",
            "use_case": "Cross-modal reasoning, visual diagnostic QA"
        },
        "ROCO": {
            "hf_id": "michaelfeil/roco",
            "type": "Multimodal Image-Caption",
            "modalities": ["X-Ray", "CT", "MRI", "Ultrasound", "Histopathology"],
            "description": "81,000+ radiology and pathology images paired with captions extracted from PubMed Central.",
            "free_access": "Public on Hugging Face & GitHub",
            "use_case": "BiomedCLIP alignment, zero-shot image-report matching"
        },
        "IU-Xray (OpenI)": {
            "hf_id": "davanstrien/open-i",
            "type": "Multimodal Radiology (Image + Full Report)",
            "modalities": ["Frontal and Lateral Chest X-Rays"],
            "description": "7,470 frontal/lateral chest radiographs paired with 3,955 de-identified radiology reports (Findings, Impression, Indication).",
            "free_access": "Completely open from U.S. National Library of Medicine (NIH OpenI)",
            "use_case": "End-to-end report generation, clinical entity extraction"
        },
        "MTSamples": {
            "hf_id": "tomaarsen/mtsamples-transcriptions",
            "type": "Clinical Text / EHR",
            "modalities": ["De-identified Medical Transcriptions"],
            "description": "5,000+ real transcribed clinical notes across 40 medical specialties (Radiology, Discharge Summaries, Consultations).",
            "free_access": "Open-access public domain",
            "use_case": "HIPAA de-identification benchmarking, clinical entity extraction, symptom-to-diagnosis triage"
        },
        "MedQuAD": {
            "hf_id": "keivalya/MedQuAD-MedicalQnADataset",
            "type": "Medical Clinical Knowledge Q&A",
            "modalities": ["Textual QA"],
            "description": "47,457 medical question-answer pairs compiled from 12 trusted NIH institutes covering diseases, symptoms, drugs, and guidelines.",
            "free_access": "Open-access on Hugging Face",
            "use_case": "Clinical assistant chatbot grounding, RAG semantic search"
        },
        "NIH ChestX-ray14": {
            "hf_id": "alkzar90/NIH-Chest-X-ray-dataset",
            "type": "Radiological Diagnostic Benchmark",
            "modalities": ["Chest X-Rays"],
            "description": "112,120 frontal chest radiographs of 30,805 unique patients labeled with 14 clinical findings (Pneumonia, Cardiomegaly, Effusion, etc.).",
            "free_access": "Public NIH Clinical Center dataset",
            "use_case": "BiomedCLIP zero-shot evaluation, disease screening benchmark"
        }
    }

    @classmethod
    def list_available_datasets(cls) -> Dict[str, Any]:
        """Returns metadata and loading instructions for all free medical datasets."""
        return cls.DATASETS

    @staticmethod
    def load_hf_dataset(dataset_name: str, split: str = "train", limit: Optional[int] = None):
        """
        Dynamically streams or loads a dataset from Hugging Face Datasets without requiring paid access.
        """
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("Please install datasets via 'pip install datasets' to use Hugging Face dataset streams.")

        catalog = MedicalDatasetCatalog.DATASETS
        if dataset_name not in catalog:
            raise ValueError(f"Dataset {dataset_name} not in catalog. Choose from: {list(catalog.keys())}")

        hf_id = catalog[dataset_name]["hf_id"]
        print(f"[DatasetLoader] Loading free dataset '{dataset_name}' from Hugging Face ({hf_id})...")
        ds = load_dataset(hf_id, split=split, streaming=(limit is not None))
        
        if limit is not None:
            samples = []
            for i, example in enumerate(ds):
                if i >= limit:
                    break
                samples.append(example)
            return samples
        return ds

dataset_catalog = MedicalDatasetCatalog()
