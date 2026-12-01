"""
Cross-Modal Fusion and LangChain Orchestration Engine.
Integrates text reports, DICOM/image visual embeddings from BiomedCLIP,
and clinical entity extraction to drive multimodal diagnostic reasoning and triage.
"""

from typing import Dict, Any, List, Optional, Union
from pathlib import Path
import json
from PIL import Image

from app.core.deidentification import deidentifier
from app.core.dicom_processor import image_processor
from app.core.entity_extractor import entity_extractor
from app.core.biomed_clip import biomed_clip
from app.core.hf_language_model import hf_llm
from app.config import TRIAGE_LEVELS

# LangChain Prompt Templates
PROMPT_CROSS_MODAL = """You are a board-certified clinical AI assistant specializing in multimodal diagnostic interpretation.
Review the combined textual clinical evidence and radiological image analysis below.

[DE-IDENTIFIED CLINICAL REPORT & FINDINGS]
{clinical_text}

[STRUCTURED CLINICAL ENTITIES & VITALS]
- Symptoms: {symptoms}
- Anatomical Sites: {anatomical_sites}
- Radiological Mentions in Text: {radiological_findings}
- Vital Signs: {vitals}
- Acuity Alerts: {acuity_indicators}

[BIOMEDCLIP RADIOLOGICAL IMAGE ANALYSIS]
- Image Modality & Dimensions: {image_metadata}
- Top Visual Findings (Probabilities):
{image_predictions}

[CLINICAL TASK]
{user_query}

Provide a comprehensive, evidence-based synthesis containing:
1. Cross-Modal Correlation: How do the physical symptoms correlate with the radiological image findings?
2. Primary Diagnostic Hypothesis and Differential Diagnoses.
3. Clinical Triage Acuity Assessment (Emergent, Urgent, or Routine).
4. Recommended Immediate Clinical Next Steps and adaptive follow-up questions.
"""

PROMPT_TEXT_QA = """You are an advanced medical assistant. Answer the clinical question based on the medical report provided.

[CLINICAL REPORT]
{clinical_text}

[EXTRACTED ENTITIES]
{entities}

[QUESTION]
{user_query}

Provide a direct, evidence-based response with citations to the report text.
"""

PROMPT_IMAGE_ANALYSIS = """You are an expert radiologist AI assistant.
Analyze the following radiological findings extracted via BiomedCLIP vision encoding:

[IMAGE METADATA]
{image_metadata}

[TOP VISUAL PREDICTIONS]
{image_predictions}

[CLINICAL QUERY]
{user_query}

Synthesize the radiological findings, explain visual signs (e.g. consolidation, opacity, effusions),
and list potential differential diagnoses with follow-up imaging recommendations.
"""

class MultimodalMedicalAssistant:
    """
    Main orchestrator for multimodal medical analysis, integrating
    DICOM processing, BiomedCLIP, clinical NLP, and Free Hugging Face LLM.
    """

    def __init__(self):
        self.deidentifier = deidentifier
        self.image_processor = image_processor
        self.entity_extractor = entity_extractor
        self.clip = biomed_clip
        self.llm = hf_llm

    def process_clinical_text(self, raw_text: str) -> Dict[str, Any]:
        """
        De-identifies medical text and extracts structured medical entities and vitals.
        """
        sanitized_text, redactions = self.deidentifier.deidentify_text(raw_text)
        entities = self.entity_extractor.extract_entities(sanitized_text)
        return {
            "sanitized_text": sanitized_text,
            "redactions": redactions,
            "entities": entities
        }

    def process_medical_image(
        self,
        image_input: Union[str, Path, Image.Image],
        candidate_classes: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Processes DICOM or standard image with CLAHE and BiomedCLIP zero-shot inference.
        """
        if isinstance(image_input, (str, Path)):
            pil_img, metadata = self.image_processor.prepare_for_biomedclip(image_input)
        else:
            pil_img = image_input
            metadata = {"modality": "Direct PIL Image", "rows": pil_img.height, "columns": pil_img.width}

        predictions = self.clip.predict_zero_shot(pil_img, candidate_classes)
        visual_embedding = self.clip.extract_visual_embedding(pil_img)

        return {
            "pil_image": pil_img,
            "metadata": metadata,
            "predictions": predictions,
            "top_condition": predictions[0]["condition"] if predictions else "Unknown",
            "top_probability": predictions[0]["probability"] if predictions else 0.0,
            "embedding_dim": len(visual_embedding)
        }

    def determine_triage(
        self,
        entities: Dict[str, Any],
        image_predictions: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Dynamic clinical triage classification based on Emergency Severity Index (ESI)
        and radiological acuity indicators.
        """
        acuity_reasons = []
        is_emergent = False
        is_urgent = False

        # 1. Check vital signs and acuity indicators
        for alert in entities.get("acuity_indicators", []):
            if "Severe" in alert:
                is_emergent = True
                acuity_reasons.append(alert)
            else:
                is_urgent = True
                acuity_reasons.append(alert)

        # 2. Check high-risk diagnoses or symptoms
        symptoms_str = " ".join(entities.get("symptoms", [])).lower()
        if "chest pain" in symptoms_str and ("dyspnea" in symptoms_str or "shortness of breath" in symptoms_str):
            is_urgent = True
            acuity_reasons.append("Cardiopulmonary symptoms (Chest Pain + Dyspnea)")

        # 3. Check radiological predictions
        if image_predictions:
            top_pred = image_predictions[0]["condition"].lower()
            top_prob = image_predictions[0]["probability"]
            if ("pneumothorax" in top_pred or "perforation" in top_pred) and top_prob > 25:
                is_emergent = True
                acuity_reasons.append(f"Radiological critical finding: {top_pred} ({top_prob}%)")
            elif ("pneumonia" in top_pred or "effusion" in top_pred or "pulmonary edema" in top_pred) and top_prob > 25:
                is_urgent = True
                acuity_reasons.append(f"Radiological acute finding: {top_pred} ({top_prob}%)")

        if is_emergent:
            level = "EMERGENT"
        elif is_urgent:
            level = "URGENT"
        else:
            level = "ROUTINE"
            acuity_reasons.append("Vital signs and findings within baseline parameters.")

        return {
            "triage_level": level,
            "color": TRIAGE_LEVELS[level]["color"],
            "urgency": TRIAGE_LEVELS[level]["urgency"],
            "description": TRIAGE_LEVELS[level]["description"],
            "justification": acuity_reasons
        }

    def generate_follow_up_questions(
        self,
        entities: Dict[str, Any],
        image_predictions: List[Dict[str, Any]],
        triage_level: str
    ) -> List[str]:
        """
        Generates adaptive clinical follow-up questions based on multimodal findings
        and triage acuity for clinician decision support.
        """
        questions: List[str] = []
        top_cond = (image_predictions[0]["condition"].lower() if image_predictions else "")
        symptoms = " ".join(entities.get("symptoms", [])).lower()

        if "pneumonia" in top_cond or "fever" in symptoms or "cough" in symptoms:
            questions.extend([
                "What is the recommended ATS/IDSA empiric antibiotic regimen for inpatient CAP?",
                "How should CURB-65 severity scoring guide ICU vs. ward admission here?",
                "What follow-up lab panel (procalcitonin, blood cultures) is prioritized?"
            ])
        elif "cardiomegaly" in top_cond or "edema" in top_cond or "orthopnea" in symptoms:
            questions.extend([
                "Outline IV Furosemide diuresis and electrolyte monitoring for ADHF.",
                "What BNP/NT-proBNP and echocardiographic parameters confirm decompensation?",
                "When should non-invasive positive pressure ventilation (BiPAP) be initiated?"
            ])
        elif "pneumothorax" in top_cond:
            questions.extend([
                "What bedside signs confirm tension pneumothorax requiring immediate decompression?",
                "Compare conservative observation vs. tube thoracostomy sizing criteria."
            ])
        else:
            questions.extend([
                "What baseline preventive screenings are recommended for this patient profile?",
                "Which red-flag symptoms warrant urgent repeat chest imaging?",
                "Summarize key clinical findings for the discharge note."
            ])

        if triage_level == "EMERGENT":
            questions.insert(0, "List immediate stabilization steps for this EMERGENT triage case.")

        return questions[:4]

    def analyze_multimodal(
        self,
        report_text: str,
        image_input: Union[str, Path, Image.Image],
        user_query: str = "Interpret this X-ray and correlate with symptoms.",
        enhance_clahe: bool = True
    ) -> Dict[str, Any]:
        """
        Joint cross-modal reasoning over clinical report and radiological image.
        """
        # 1. Text processing & HIPAA de-identification
        text_result = self.process_clinical_text(report_text)
        
        # 2. Image processing & BiomedCLIP analysis
        if isinstance(image_input, (str, Path)):
            pil_img, metadata = self.image_processor.prepare_for_biomedclip(
                image_input, enhance_clahe=enhance_clahe
            )
            image_result = self.process_medical_image(pil_img)
            image_result["metadata"] = metadata
        else:
            image_result = self.process_medical_image(image_input)

        # 3. Dynamic Triage scoring
        triage_result = self.determine_triage(
            text_result["entities"], image_result["predictions"]
        )

        # 4. Adaptive follow-up questions
        follow_ups = self.generate_follow_up_questions(
            text_result["entities"],
            image_result["predictions"],
            triage_result["triage_level"]
        )

        # 5. Format prompt for Free Hugging Face LLM
        formatted_preds = "\n".join([
            f"  - {p['condition']}: {p['probability']}% confidence"
            for p in image_result["predictions"][:4]
        ])

        prompt = PROMPT_CROSS_MODAL.format(
            clinical_text=text_result["sanitized_text"],
            symptoms=", ".join(text_result["entities"]["symptoms"]) or "None explicitly noted",
            anatomical_sites=", ".join(text_result["entities"]["anatomical_sites"]) or "Unspecified",
            radiological_findings=", ".join(text_result["entities"]["radiological_findings"]) or "None",
            vitals=json.dumps(text_result["entities"]["vital_signs"]),
            acuity_indicators=", ".join(text_result["entities"]["acuity_indicators"]) or "None",
            image_metadata=json.dumps(image_result["metadata"]),
            image_predictions=formatted_preds,
            user_query=user_query
        )

        llm_response = self.llm.generate_clinical_response(
            prompt=prompt,
            context=f"Report: {text_result['sanitized_text']}\nImage Top finding: {image_result['top_condition']}"
        )

        return {
            "query": user_query,
            "text_analysis": text_result,
            "image_analysis": {
                "metadata": image_result["metadata"],
                "predictions": image_result["predictions"],
                "top_condition": image_result["top_condition"],
                "top_probability": image_result["top_probability"]
            },
            "triage": triage_result,
            "follow_up_questions": follow_ups,
            "synthesis_report": llm_response
        }

multimodal_assistant = MultimodalMedicalAssistant()
