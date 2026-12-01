"""
FastAPI REST API Routes for Multimodal Medical Assistant.
Provides endpoints for text de-identification, DICOM processing,
BiomedCLIP zero-shot inference, multimodal fusion, clinical triage,
sample cases, and free dataset catalog access.
"""

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from pathlib import Path
import base64
import io
import shutil
import uuid
import numpy as np
from PIL import Image

from app.config import UPLOAD_DIR, DATA_DIR
from app.core.multimodal_fusion import multimodal_assistant
from app.core.deidentification import deidentifier
from app.core.dicom_processor import image_processor, get_sample_xray
from app.core.biomed_clip import biomed_clip
from app.core.hf_language_model import hf_llm
from app.core.dataset_loader import dataset_catalog

router = APIRouter(prefix="/api", tags=["Medical Assistant"])


def _pil_to_b64(img: Image.Image) -> str:
    """Encodes a PIL Image to a base64 PNG data URI."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _array_to_b64(arr: np.ndarray) -> str:
    """Encodes a NumPy image array to a base64 PNG data URI."""
    return _pil_to_b64(Image.fromarray(arr))


SAMPLE_CASE_SPECS = [
    {
        "id": "pneumonia",
        "title": "Community-Acquired Pneumonia",
        "subtitle": "68M • Fever 39.3°C • SpO2 89% • RLL Crackles",
        "expected_acuity": "EMERGENT",
        "modality": "Chest X-Ray (PA View)",
        "report_file": "pneumonia_case.txt",
        "dicom_file": "pneumonia_chest_xray.dcm",
        "png_file": "pneumonia_chest_xray.png",
        "default_query": "Interpret this chest radiograph and correlate with hypoxemia and febrile cough for triage."
    },
    {
        "id": "cardiomegaly",
        "title": "Acute Decompensated Heart Failure",
        "subtitle": "72F • Orthopnea • SpO2 91% • JVD & S3 Gallop",
        "expected_acuity": "URGENT",
        "modality": "Chest X-Ray (PA View)",
        "report_file": "chf_case.txt",
        "dicom_file": "cardiomegaly_chest_xray.dcm",
        "png_file": "cardiomegaly_chest_xray.png",
        "default_query": "Assess cardiac silhouette enlargement and correlate with volume overload symptoms."
    },
    {
        "id": "normal",
        "title": "Routine Health Screening",
        "subtitle": "36M • Asymptomatic • SpO2 99% • Clear Lungs",
        "expected_acuity": "ROUTINE",
        "modality": "Chest X-Ray (PA View)",
        "report_file": "normal_case.txt",
        "dicom_file": "normal_chest_xray.dcm",
        "png_file": "normal_chest_xray.png",
        "default_query": "Verify baseline cardiopulmonary status for routine pre-employment screening."
    }
]


def _get_sample_case_image_path(case_id: str) -> Optional[Path]:
    for spec in SAMPLE_CASE_SPECS:
        if spec["id"] == case_id:
            dcm_path = DATA_DIR / "images" / spec["dicom_file"]
            if dcm_path.exists():
                return dcm_path
            png_path = DATA_DIR / "images" / spec["png_file"]
            if png_path.exists():
                return png_path
    return None


class TextDeidentifyRequest(BaseModel):
    text: str = Field(..., description="Raw EHR or clinical report text")


class ClinicalQueryRequest(BaseModel):
    query: str = Field(..., description="Clinician question")
    context: Optional[str] = Field(None, description="Optional clinical report context")


class TriageRequest(BaseModel):
    text: str = Field(..., description="Clinical report or triage note")


@router.get("/health")
def health_check():
    """Returns system status, active models, and GPU/CPU device."""
    return {
        "status": "online",
        "tech_stack": "100% Free & Open Source (Hugging Face)",
        "models": {
            "vision": "BiomedCLIP (PubMedBERT + ViT-B/16)",
            "nlp_llm": hf_llm.model_id,
            "embeddings": "PubMedBERT / Sentence-Transformers",
            "dicom_processor": "PyDICOM + OpenCV CLAHE"
        },
        "device": hf_llm.device
    }


@router.get("/sample-cases")
def get_sample_cases():
    """Returns pre-loaded clinical cases with EHR notes and radiograph previews."""
    cases = []
    for spec in SAMPLE_CASE_SPECS:
        report_path = DATA_DIR / "reports" / spec["report_file"]
        report_text = report_path.read_text(encoding="utf-8") if report_path.exists() else ""

        img_path = _get_sample_case_image_path(spec["id"])
        if img_path is not None:
            orig_pil, meta = image_processor.prepare_for_biomedclip(img_path, enhance_clahe=False)
            clahe_pil, _ = image_processor.prepare_for_biomedclip(img_path, enhance_clahe=True)
        else:
            raw_pil = get_sample_xray(spec["id"])
            orig_pil, meta = image_processor.prepare_for_biomedclip(np.array(raw_pil), enhance_clahe=False)
            clahe_pil, _ = image_processor.prepare_for_biomedclip(np.array(raw_pil), enhance_clahe=True)

        cases.append({
            "id": spec["id"],
            "title": spec["title"],
            "subtitle": spec["subtitle"],
            "expected_acuity": spec["expected_acuity"],
            "modality": spec["modality"],
            "default_query": spec["default_query"],
            "report_text": report_text,
            "metadata": meta,
            "original_image_b64": _pil_to_b64(orig_pil),
            "clahe_image_b64": _pil_to_b64(clahe_pil),
        })
    return {"cases": cases}


@router.get("/datasets")
def list_datasets():
    """Returns catalog of 100% free public medical datasets on Hugging Face & NIH."""
    return {"datasets": dataset_catalog.list_available_datasets()}


@router.post("/deidentify")
def deidentify_clinical_text(payload: TextDeidentifyRequest):
    """Sanitizes text by removing 18 HIPAA Safe Harbor identifiers."""
    sanitized, redactions = deidentifier.deidentify_text(payload.text)
    return {
        "original_length": len(payload.text),
        "sanitized_text": sanitized,
        "redactions_count": len(redactions),
        "redactions": redactions
    }


@router.post("/upload/image")
async def upload_and_analyze_image(
    file: UploadFile = File(...),
    enhance_clahe: bool = Form(True)
):
    """
    Uploads DICOM or standard image, applies windowing / CLAHE,
    and runs zero-shot classification with BiomedCLIP.
    """
    file_id = str(uuid.uuid4())[:8]
    save_path = UPLOAD_DIR / "images" / f"{file_id}_{file.filename}"

    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        orig_img, metadata = image_processor.prepare_for_biomedclip(
            save_path, enhance_clahe=False
        )
        proc_img, _ = image_processor.prepare_for_biomedclip(
            save_path, enhance_clahe=enhance_clahe
        )
        predictions = biomed_clip.predict_zero_shot(proc_img)

        return {
            "file_name": file.filename,
            "file_path": str(save_path),
            "metadata": metadata,
            "predictions": predictions,
            "top_finding": predictions[0] if predictions else None,
            "original_image_b64": _pil_to_b64(orig_img),
            "processed_image_b64": _pil_to_b64(proc_img)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image processing failed: {str(e)}")


@router.post("/dicom/inspect")
async def inspect_dicom_or_image(
    file: Optional[UploadFile] = File(None),
    sample_case_id: Optional[str] = Form(None),
    window_preset: str = Form("default")
):
    """
    Inspects DICOM or standard radiograph, returning original, CLAHE-enhanced,
    and optional HU-windowed renders alongside full metadata and BiomedCLIP scores.
    """
    target_path: Optional[Path] = None
    filename = "sample.dcm"

    if file is not None and file.filename:
        file_id = str(uuid.uuid4())[:8]
        filename = file.filename
        target_path = UPLOAD_DIR / "images" / f"{file_id}_{file.filename}"
        with open(target_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    elif sample_case_id:
        target_path = _get_sample_case_image_path(sample_case_id)
        if target_path is not None:
            filename = target_path.name
    else:
        raise HTTPException(status_code=400, detail="Provide either a file upload or a sample_case_id.")

    if target_path is None or not target_path.exists():
        raise HTTPException(status_code=404, detail="Requested image or DICOM sample not found.")

    try:
        is_dcm = image_processor.is_dicom(target_path)
        orig_pil, metadata = image_processor.prepare_for_biomedclip(target_path, enhance_clahe=False)
        clahe_pil, _ = image_processor.prepare_for_biomedclip(target_path, enhance_clahe=True)

        # Optional windowing preview
        windowed_b64 = None
        if window_preset in image_processor.WINDOW_PRESETS:
            preset = image_processor.WINDOW_PRESETS[window_preset]
            raw_gray = np.array(orig_pil.convert("L"), dtype=np.float32)
            # Scale 0-255 to preset visual simulation when not native HU
            if is_dcm:
                norm_arr, _ = image_processor.load_dicom_with_metadata(target_path)
                raw_gray = norm_arr.astype(np.float32)
            w_arr = image_processor.apply_windowing(
                raw_gray,
                window_center=max(20, min(235, 128 + preset["center"] * 0.08)),
                window_width=max(60, min(256, preset["width"] * 0.14))
            )
            windowed_b64 = _array_to_b64(w_arr)

        predictions = biomed_clip.predict_zero_shot(clahe_pil)

        anonymization_audit = None
        if is_dcm:
            anon_path = UPLOAD_DIR / "images" / f"anon_{uuid.uuid4().hex[:8]}_{filename}"
            anonymization_audit = deidentifier.deidentify_dicom(str(target_path), str(anon_path))

        return {
            "file_name": filename,
            "is_dicom": is_dcm,
            "metadata": metadata,
            "window_preset": window_preset,
            "available_presets": list(image_processor.WINDOW_PRESETS.keys()),
            "original_image_b64": _pil_to_b64(orig_pil),
            "clahe_image_b64": _pil_to_b64(clahe_pil),
            "windowed_image_b64": windowed_b64,
            "predictions": predictions,
            "anonymization_audit": anonymization_audit
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DICOM inspection failed: {str(e)}")


@router.post("/upload/report")
async def upload_and_process_report(file: UploadFile = File(...)):
    """Uploads and analyzes clinical note or discharge summary."""
    file_id = str(uuid.uuid4())[:8]
    save_path = UPLOAD_DIR / "reports" / f"{file_id}_{file.filename}"

    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        content = save_path.read_text(encoding="utf-8", errors="ignore")
        result = multimodal_assistant.process_clinical_text(content)
        triage = multimodal_assistant.determine_triage(result["entities"])
        return {
            "file_name": file.filename,
            "raw_text": content,
            "analysis": result,
            "triage": triage
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Report processing failed: {str(e)}")


@router.post("/analyze/multimodal")
async def analyze_multimodal(
    report_text: str = Form(...),
    user_query: str = Form("Interpret this X-ray and correlate with symptoms."),
    enhance_clahe: bool = Form(True),
    sample_case_id: Optional[str] = Form(None),
    image_file: Optional[UploadFile] = File(None)
):
    """
    Performs full cross-modal reasoning over an uploaded medical image (or selected sample case)
    and clinical report.
    """
    target_image: Any = None
    orig_pil: Optional[Image.Image] = None
    proc_pil: Optional[Image.Image] = None

    if image_file is not None and image_file.filename:
        file_id = str(uuid.uuid4())[:8]
        save_path = UPLOAD_DIR / "images" / f"{file_id}_{image_file.filename}"
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(image_file.file, buffer)
        target_image = save_path
        orig_pil, _ = image_processor.prepare_for_biomedclip(save_path, enhance_clahe=False)
        proc_pil, _ = image_processor.prepare_for_biomedclip(save_path, enhance_clahe=enhance_clahe)
    elif sample_case_id:
        sample_path = _get_sample_case_image_path(sample_case_id)
        if sample_path is not None:
            target_image = sample_path
            orig_pil, _ = image_processor.prepare_for_biomedclip(sample_path, enhance_clahe=False)
            proc_pil, _ = image_processor.prepare_for_biomedclip(sample_path, enhance_clahe=enhance_clahe)
        else:
            raw_pil = get_sample_xray(sample_case_id)
            orig_pil, _ = image_processor.prepare_for_biomedclip(np.array(raw_pil), enhance_clahe=False)
            proc_pil, _ = image_processor.prepare_for_biomedclip(np.array(raw_pil), enhance_clahe=enhance_clahe)
            target_image = proc_pil
    else:
        raw_pil = get_sample_xray("pneumonia")
        orig_pil, _ = image_processor.prepare_for_biomedclip(np.array(raw_pil), enhance_clahe=False)
        proc_pil, _ = image_processor.prepare_for_biomedclip(np.array(raw_pil), enhance_clahe=enhance_clahe)
        target_image = proc_pil

    try:
        result = multimodal_assistant.analyze_multimodal(
            report_text=report_text,
            image_input=target_image,
            user_query=user_query,
            enhance_clahe=enhance_clahe
        )
        result["original_image_b64"] = _pil_to_b64(orig_pil)
        result["processed_image_b64"] = _pil_to_b64(proc_pil)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Multimodal analysis failed: {str(e)}")


@router.post("/triage")
def clinical_triage(payload: TriageRequest):
    """Evaluates triage level and urgency from clinical findings."""
    processed = multimodal_assistant.process_clinical_text(payload.text)
    triage = multimodal_assistant.determine_triage(processed["entities"])
    return {
        "triage": triage,
        "extracted_entities": processed["entities"]
    }


@router.post("/query")
def natural_language_query(payload: ClinicalQueryRequest):
    """
    Answers clinical questions using free Hugging Face LLM and returns
    contextual clinical entities, dynamic triage guidance, and adaptive follow-ups.
    """
    combined_text = f"{payload.context or ''}\n{payload.query}".strip()
    text_analysis = multimodal_assistant.process_clinical_text(combined_text)
    triage = multimodal_assistant.determine_triage(text_analysis["entities"])
    follow_ups = multimodal_assistant.generate_follow_up_questions(
        text_analysis["entities"],
        image_predictions=[],
        triage_level=triage["triage_level"]
    )
    answer = hf_llm.generate_clinical_response(
        prompt=payload.query,
        context=payload.context
    )
    return {
        "query": payload.query,
        "response": answer,
        "model": hf_llm.model_id,
        "text_analysis": text_analysis,
        "triage": triage,
        "follow_up_questions": follow_ups
    }
