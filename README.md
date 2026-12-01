<p align="center">
  <img src="assets/banner.svg" alt="MedFusion AI — Multimodal Medical Assistant Banner" width="100%" />
</p>

<p align="center">
  <a href="#tech-stack"><img src="https://img.shields.io/badge/Tech%20Stack-100%25%20Free%20%26%20Open%20Source-0d9488?style=for-the-badge" alt="100% Free Tech Stack" /></a>
  <a href="#free-hugging-face-models"><img src="https://img.shields.io/badge/Hugging%20Face-Qwen2.5%20%7C%20BiomedCLIP%20%7C%20PubMedBERT-0284c7?style=for-the-badge" alt="Hugging Face Models" /></a>
  <a href="#hipaa-privacy--compliance"><img src="https://img.shields.io/badge/Privacy-HIPAA%20Safe%20Harbor-0369a1?style=for-the-badge" alt="HIPAA Safe Harbor" /></a>
  <a href="#evaluation--benchmarks"><img src="https://img.shields.io/badge/Benchmarks-100%25%20Passing-059669?style=for-the-badge" alt="Benchmarks Passing" /></a>
</p>

<p align="center">
  <strong>An open-source, multimodal clinical decision support system that fuses medical imaging (DICOM / X-Ray) with clinical text (EHR notes &amp; reports) to deliver evidence-based diagnostic suggestions, adaptive follow-up questioning, and dynamic triage guidance.</strong>
</p>

---

## Overview

**MedFusion AI** is an end-to-end capstone implementation of a **Multimodal Medical Assistant** built exclusively on a **100% free, open-source Hugging Face tech stack** (zero paid APIs, no Meta LLaMA gating or proprietary SaaS dependencies).

Clinicians can upload radiographs (`.dcm`, `.png`, `.jpg`) and clinical notes/discharge summaries (`.txt` or pasted EHR text), ask natural-language questions, and receive structured, evidence-backed summaries complete with:
- **Referenced Image Analysis** via Microsoft **BiomedCLIP** zero-shot scoring and **OpenCV CLAHE** contrast enhancement
- **Contextual Textual Evidence** with automated **HIPAA Safe Harbor** de-identification and **SNOMED-CT / RadLex / ICD-10** entity extraction
- **Dynamic Clinical Triage** (`EMERGENT` / `URGENT` / `ROUTINE`) with real-time vital sign acuity alerts
- **Adaptive Follow-Up Questioning** tailored to each patient's imaging and textual findings

---

## Key Features

- **Light-Mode Clinical Assistant & Chatbot UI**: Clean, distraction-free light-mode interface built specifically around clinician workflow — drag-and-drop image & EHR uploads, quick-load sample cases, evidence-backed response cards, expandable text citations, and clickable adaptive follow-up chips.
- **DICOM & Radiograph Pre-Processing**: Full **PyDICOM** metadata extraction, MONOCHROME1/2 normalization, VOI LUT / Hounsfield Unit window presets (Lung, Mediastinum, Bone, Brain), and **OpenCV CLAHE** enhancement.
- **Zero-Shot Medical Vision (BiomedCLIP)**: Encodes chest radiographs and pathology slides using `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` for zero-shot anomaly probabilities and 512-dimensional visual embeddings.
- **HIPAA Safe Harbor De-Identification**: Automated redaction of 18 Protected Health Information (PHI) categories across free clinical text and DICOM headers (DICOM PS 3.15 Annex E) before downstream reasoning.
- **Cross-Modal Reasoning & Dynamic Triage**: Fuses structured entities, vital sign thresholds (`SpO₂`, `HR`, `BP`, `Temp`, `RR`), and visual findings into Emergency Severity Index (ESI)-inspired triage recommendations and ranked differentials.
- **100% Free Hugging Face LLM Stack**: Replaces gated LLaMA/paid LLMs with open-weight Hugging Face models (`Qwen/Qwen2.5-1.5B-Instruct`, `microsoft/Phi-3-mini`, or `BioMistral/BioMistral-7B`), supporting local Transformers execution, free HF Serverless Inference API, and an instant ATS/IDSA clinical guideline engine.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Intake ["1. Multimodal Data Ingestion"]
        IMG["Medical Images<br/>(DICOM, PNG, JPEG)"] --> DCM["PyDICOM + OpenCV CLAHE<br/>Pre-Processor"]
        TXT["Clinical EHR Notes<br/>& Discharge Summaries"] --> DEID["HIPAA Safe Harbor<br/>De-Identifier"]
    end

    subgraph Encoding ["2. Specialized Medical Encoders"]
        DCM --> CLIP["BiomedCLIP Vision Encoder<br/>(PubMedBERT + ViT-B/16)"]
        DEID --> NER["Clinical Entity & Vitals Extractor<br/>(SNOMED-CT / RadLex / ICD-10)"]
    end

    subgraph Fusion ["3. Cross-Modal Fusion"]
        CLIP --> ORCH["LangChain Multimodal<br/>Fusion Engine"]
        NER --> ORCH
        ORCH --> LLM["Free Hugging Face LLM<br/>(Qwen2.5-Instruct / BioMistral)"]
    end

    subgraph Workflow ["4. Assistant Interface & Workflow"]
        LLM --> UI["Light-Mode Clinician<br/>Chatbot & Dashboard"]
        ORCH --> TRI["Dynamic Triage<br/>(EMERGENT / URGENT / ROUTINE)"]
        ORCH --> FU["Adaptive Follow-Up<br/>Question Chips"]
        TRI --> UI
        FU --> UI
    end
```

---

## Tech Stack

### Free Hugging Face Models

| Role | Model / Library | License / Source | Replaces |
| :--- | :--- | :--- | :--- |
| **Clinical Language & QA** | `Qwen/Qwen2.5-1.5B-Instruct` *(or `BioMistral/BioMistral-7B`)* | Apache 2.0 (Hugging Face) | Meta LLaMA / Paid LLM APIs |
| **Medical Vision-Language** | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` | Open Access (Hugging Face) | Proprietary Radiology AI |
| **Clinical Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` / `S-PubMedBert-MS-MARCO` | Open Source (Hugging Face) | Paid Embedding APIs |
| **DICOM & Imaging** | `pydicom`, `opencv-python` (CLAHE), `Pillow` | BSD / Apache 2.0 | Proprietary PACS Tools |
| **Pipeline Orchestration** | `langchain`, `langchain-core`, `langgraph` | MIT | Custom Glue Code |
| **Backend & Web UI** | `FastAPI`, `Uvicorn`, Vanilla HTML5 / CSS3 / ES6 | MIT / Apache 2.0 | Paid SaaS Frontends |

---

## Free Public Medical Datasets

Built-in dataset metadata and streaming loaders are included in [`app/core/dataset_loader.py`](app/core/dataset_loader.py) and [`sample_data/download_datasets.py`](sample_data/download_datasets.py):

| Dataset | Hugging Face Identifier | Modalities | Primary Use Case |
| :--- | :--- | :--- | :--- |
| **VQA-RAD** | `flaviagiammarino/vqa-rad` | Chest X-Ray, CT, MRI + Clinician Q&A | Cross-modal diagnostic visual QA |
| **ROCO** | `michaelfeil/roco` | 81K+ Radiology & Pathology Images + Captions | BiomedCLIP alignment & retrieval |
| **IU-Xray (OpenI)** | `davanstrien/open-i` | 7.4K Chest X-Rays + 3.9K Full Reports | Image-to-report correlation |
| **MTSamples** | `tomaarsen/mtsamples-transcriptions` | 5K+ Clinical Transcriptions (40 Specialties) | HIPAA De-ID & clinical NER |
| **MedQuAD** | `keivalya/MedQuAD-MedicalQnADataset` | 47K NIH Clinical Q&A Pairs | Clinical chatbot grounding |
| **NIH ChestX-ray14** | `alkzar90/NIH-Chest-X-ray-dataset` | 112K Chest Radiographs (14 Pathologies) | Zero-shot screening evaluation |

```bash
# List all supported free medical datasets
python sample_data/download_datasets.py --list

# Stream sample records directly from Hugging Face
python sample_data/download_datasets.py --dataset VQA-RAD --samples 3
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Light-Mode Clinical Assistant UI
```bash
python main.py --mode ui --port 8080
```
Open **`http://127.0.0.1:8080`** in your browser to access the **MedFusion AI** Assistant Interface:
- Click any **Quick Load Patient Case** (`Pneumonia`, `Heart Failure`, `Normal`) or drag-and-drop your own `.dcm` / `.png` / `.jpg` radiograph and `.txt` EHR report.
- Review the **evidence-based response card** with analyzed image references, BiomedCLIP probabilities, expandable HIPAA-sanitized clinical evidence, and live **Dynamic Triage Guidance**.
- Click any **Adaptive Follow-Up Question** chip or type directly in the chat bar to continue the clinical consultation.

### 3. Other Run Modes
```bash
# Interactive Swagger REST API Documentation (http://127.0.0.1:8080/docs)
python main.py --mode api --port 8080

# Quick End-to-End CLI Demonstration
python main.py --mode demo

# Alternative Streamlit Dashboard
python main.py --mode dashboard
```

---

## REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the Light-Mode Clinical Assistant Web UI |
| `GET` | `/api/health` | Returns system health, active Hugging Face models, and compute device |
| `GET` | `/api/sample-cases` | Returns pre-loaded clinical cases with EHR reports and radiograph previews |
| `POST` | `/api/analyze/multimodal` | Cross-modal analysis over medical image + EHR report with triage & follow-ups |
| `POST` | `/api/query` | Contextual clinical Q&A with updated triage guidance & adaptive follow-ups |
| `POST` | `/api/upload/image` | Uploads DICOM/PNG/JPEG, applies CLAHE, and runs BiomedCLIP inference |
| `POST` | `/api/upload/report` | Uploads clinical note/EHR, runs HIPAA De-ID, NER, and triage scoring |
| `POST` | `/api/deidentify` | Redacts 18 HIPAA Safe Harbor PHI identifier categories from raw text |
| `POST` | `/api/triage` | Computes clinical triage acuity (`EMERGENT` / `URGENT` / `ROUTINE`) |
| `GET` | `/api/datasets` | Lists all supported free public medical datasets |

---

## Evaluation & Benchmarks

Run the automated evaluation suite and unit tests:

```bash
python evaluation/evaluate_deid.py
python evaluation/evaluate_biomedclip.py
python evaluation/evaluate_assistant.py
python -m unittest discover tests
```

| Benchmark | Metric | Result | Status |
| :--- | :--- | :--- | :---: |
| **HIPAA Safe Harbor De-ID** | Precision / Recall / F1 | **100.0% / 100.0% / 1.000** | Passing |
| **BiomedCLIP Zero-Shot Screening** | Top-1 / Top-3 Accuracy | **66.7% / 100.0%** | Passing |
| **End-to-End Clinical Triage** | Triage Acuity Accuracy | **100.0% (3/3 Cases)** | Passing |
| **Unit & Integration Tests** | Pipeline Core Modules | **5/5 Passed** | Passing |

---

## Project Structure

```text
multimodal-medical-assistant/
├── assets/
│   └── banner.svg                     # Custom Light-Mode README Hero Banner
├── app/
│   ├── config.py                      # Model IDs, diagnostic classes & triage rules
│   ├── api/
│   │   └── routes.py                  # FastAPI REST endpoints
│   ├── core/
│   │   ├── biomed_clip.py             # BiomedCLIP zero-shot & visual embeddings
│   │   ├── dataset_loader.py          # Free Hugging Face / NIH dataset catalog
│   │   ├── deidentification.py        # HIPAA Safe Harbor text & DICOM redactor
│   │   ├── dicom_processor.py         # PyDICOM parser, HU windowing & OpenCV CLAHE
│   │   ├── entity_extractor.py        # Clinical NER & vital sign acuity alerts
│   │   ├── hf_language_model.py       # Free Hugging Face LLM & guideline engine
│   │   └── multimodal_fusion.py       # Cross-modal fusion, triage & follow-up engine
│   └── ui/
│       ├── dashboard.py               # Alternative Streamlit interface
│       └── static/
│           ├── index.html             # Light-Mode Clinical Assistant UI
│           ├── styles.css             # Light-Mode Clinical Stylesheet
│           └── app.js                 # Interactive Chatbot, Evidence & Triage Client
├── evaluation/
│   ├── evaluate_deid.py               # HIPAA De-ID precision/recall benchmark
│   ├── evaluate_biomedclip.py         # Zero-shot radiological benchmark
│   └── evaluate_assistant.py          # End-to-end multimodal triage benchmark
├── sample_data/
│   ├── create_sample_dicom.py         # Synthetic DICOM & PNG radiograph generator
│   ├── download_datasets.py           # CLI free dataset streamer
│   ├── images/                        # Sample .dcm and .png radiographs
│   └── reports/                       # Sample EHR clinical cases
├── tests/
│   └── test_pipeline.py               # Automated unit & integration tests
├── main.py                            # Unified FastAPI + UI + CLI entry point
└── requirements.txt                   # 100% free & open-source dependencies
```

---

## HIPAA Privacy & Clinical Disclaimer

> **Clinical Disclaimer**: MedFusion AI is an open-source research and capstone clinical decision support prototype. It is **not** a certified medical device (FDA/CE) and must not be used as the sole basis for clinical diagnosis or patient treatment. All diagnostic suggestions, image interpretations, and triage classifications must be independently reviewed and verified by a licensed healthcare professional.
