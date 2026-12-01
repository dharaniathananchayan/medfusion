"""
Clinician Interactive Dashboard & Chatbot.
Modern Streamlit web interface for Multimodal Medical Assistant.
"""

import streamlit as st
import numpy as np
from PIL import Image
import json
from pathlib import Path
import sys

# Ensure root directory is on Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.config import CHEST_XRAY_CLASSES, TRIAGE_LEVELS
from app.core.multimodal_fusion import multimodal_assistant
from app.core.dicom_processor import image_processor, get_sample_xray
from app.core.deidentification import deidentifier
from app.core.hf_language_model import hf_llm

st.set_page_config(
    page_title="Multimodal Medical Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #1e3a8a; margin-bottom: 0.2rem; }
    .sub-header { font-size: 1.05rem; color: #475569; margin-bottom: 1.5rem; }
    .badge-emergent { background-color: #fee2e2; color: #991b1b; padding: 4px 12px; border-radius: 9999px; font-weight: 700; border: 1px solid #f87171; }
    .badge-urgent { background-color: #fef3c7; color: #92400e; padding: 4px 12px; border-radius: 9999px; font-weight: 700; border: 1px solid #fcd34d; }
    .badge-routine { background-color: #dcfce7; color: #166534; padding: 4px 12px; border-radius: 9999px; font-weight: 700; border: 1px solid #86efac; }
    .card { background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-bottom: 12px; }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/caduceus.png", width=64)
    st.title("Medical Assistant")
    st.markdown("**100% Free Open Tech Stack**")
    st.caption("Zero Paid APIs | Hugging Face Free Models")
    
    st.divider()
    st.markdown("### ⚙️ System Components")
    st.markdown(f"- **LLM**: `{hf_llm.model_id}` (HF)")
    st.markdown("- **Vision**: `BiomedCLIP` (PubMedBERT + ViT)")
    st.markdown("- **Parser**: `PyDICOM` & `OpenCV CLAHE`")
    st.markdown("- **Compliance**: `HIPAA Safe Harbor`")
    
    st.divider()
    mode = st.radio("Navigation", [
        "🔬 Multimodal Clinical Suite",
        "💬 Clinical AI Chatbot",
        "🛡️ HIPAA De-identification Demo",
        "📂 DICOM & Image Inspector"
    ])

# ----------------- SAMPLE CASE PRESETS -----------------

SAMPLE_CASES = {
    "Case 1: Community-Acquired Pneumonia": {
        "text": """PATIENT NAME: Johnathan Doe    MRN: 84920194    DOB: 04/12/1965
EXAM DATE: 11/18/2026    PHYSICIAN: Dr. Robert Vance
CLINICAL HISTORY: 61-year-old male presents with 4-day history of worsening shortness of breath, high-grade fever (Temp 39.1 C), and productive cough with purulent sputum.
PHYSICAL EXAM & VITALS:
- BP: 138/84 mmHg | HR: 108 bpm | RR: 24 bpm | SpO2: 91% on room air.
- Auscultation reveals bronchial breath sounds and crackles over the right lower lung base.
IMPRESSION: Suspected bacterial pneumonia vs. acute respiratory tract infection.""",
        "condition": "pneumonia"
    },
    "Case 2: Congestive Heart Failure Exacerbation": {
        "text": """PATIENT NAME: Margaret Gable    MRN: 39104812    DOB: 08/23/1954
EXAM DATE: 11/19/2026    PHYSICIAN: Dr. Sarah Lin
CLINICAL HISTORY: 72-year-old female with known history of cardiomyopathy presents with severe orthopnea, paroxysmal nocturnal dyspnea, and progressive bilateral lower extremity edema.
PHYSICAL EXAM & VITALS:
- BP: 165/95 mmHg | HR: 98 bpm | RR: 22 bpm | SpO2: 92% on room air.
- JVD present at 6 cm. Bilateral basilar crackles.
IMPRESSION: Rule out acute decompensated heart failure with volume overload.""",
        "condition": "cardiomegaly"
    },
    "Case 3: Routine Normal Health Screening": {
        "text": """PATIENT NAME: Alex Rivera    MRN: 10294820    DOB: 02/14/1990
EXAM DATE: 11/20/2026    PHYSICIAN: Dr. Emily Hayes
CLINICAL HISTORY: 36-year-old non-smoker presents for pre-employment executive health screening. Denies chest pain, cough, or dyspnea.
PHYSICAL EXAM & VITALS:
- BP: 118/74 mmHg | HR: 68 bpm | RR: 14 bpm | SpO2: 99% on room air.
- Clear breath sounds bilaterally. Regular rate and rhythm.
IMPRESSION: Routine baseline screening examination.""",
        "condition": "normal"
    }
}

# ----------------- PAGE 1: MULTIMODAL CLINICAL SUITE -----------------
if mode == "🔬 Multimodal Clinical Suite":
    st.markdown('<div class="main-header">🩺 Multimodal Medical Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Cross-Modal Clinical Decision Support, Image Understanding & Triage (Free Hugging Face Tech Stack)</div>', unsafe_allow_html=True)

    # Preset Selection or Custom Upload
    col_preset, col_opt = st.columns([2, 1])
    with col_preset:
        selected_case_key = st.selectbox("Select a Pre-loaded Patient Case or choose Custom:", ["Custom Upload"] + list(SAMPLE_CASES.keys()))
    with col_opt:
        clahe_enabled = st.checkbox("Apply OpenCV CLAHE Enhancement", value=True, help="Contrast Limited Adaptive Histogram Equalization for enhanced pulmonary opacity detection.")

    col_left, col_right = st.columns([1, 1], gap="large")

    # Image Input
    with col_left:
        st.subheader("1. Medical Image / Radiograph")
        uploaded_image = st.file_uploader("Upload DICOM (.dcm) or Radiograph (.png, .jpg)", type=["png", "jpg", "jpeg", "dcm"])
        
        if uploaded_image:
            # Save and display
            img_bytes = uploaded_image.read()
            if uploaded_image.name.lower().endswith(".dcm"):
                temp_p = Path("uploads/temp.dcm")
                temp_p.parent.mkdir(parents=True, exist_ok=True)
                temp_p.write_bytes(img_bytes)
                pil_image, img_meta = image_processor.prepare_for_biomedclip(temp_p, enhance_clahe=clahe_enabled)
            else:
                raw_img = Image.open(uploaded_image)
                pil_image, img_meta = image_processor.prepare_for_biomedclip(np.array(raw_img), enhance_clahe=clahe_enabled)
        elif selected_case_key != "Custom Upload":
            case_data = SAMPLE_CASES[selected_case_key]
            pil_image = get_sample_xray(case_data["condition"])
            if clahe_enabled:
                pil_image, _ = image_processor.prepare_for_biomedclip(np.array(pil_image), enhance_clahe=True)
            img_meta = {"modality": "Chest Radiograph (PA View)", "rows": pil_image.height, "columns": pil_image.width}
        else:
            pil_image = get_sample_xray("pneumonia")
            img_meta = {"modality": "Sample Chest Radiograph", "rows": 256, "columns": 256}

        st.image(pil_image, caption=f"Analyzed Radiograph (CLAHE: {'Active' if clahe_enabled else 'Off'})", use_container_width=True)

    # Text Input
    with col_right:
        st.subheader("2. Clinical EHR / Radiology Report")
        if selected_case_key != "Custom Upload":
            default_text = SAMPLE_CASES[selected_case_key]["text"]
        else:
            default_text = "PATIENT NAME: Jane Doe  MRN: 998877\nHistory: Shortness of breath, SpO2 91%, fever."
            
        clinical_text_input = st.text_area("Patient History & Clinical Notes", value=default_text, height=220)
        query_input = st.text_input("Clinical Query / Instruction", value="Interpret this X-ray and correlate with clinical symptoms for triage.")

        run_analysis = st.button("🚀 Run Multimodal Diagnostic Analysis", type="primary", use_container_width=True)

    # Analysis Results Section
    if run_analysis or selected_case_key != "Custom Upload":
        st.divider()
        st.subheader("📊 Multimodal Diagnostic Results & Evidence Synthesis")

        with st.spinner("Executing BiomedCLIP vision inference, HIPAA de-identification & cross-modal reasoning..."):
            result = multimodal_assistant.analyze_multimodal(
                report_text=clinical_text_input,
                image_input=pil_image,
                user_query=query_input
            )

        triage_info = result["triage"]
        triage_lvl = triage_info["triage_level"]
        badge_class = f"badge-{triage_lvl.lower()}"

        # Top summary banner
        col_triage, col_clip, col_entities = st.columns([1, 1, 1])
        with col_triage:
            st.markdown(f"**Triage Acuity Status:** <span class='{badge_class}'>{triage_lvl}</span>", unsafe_allow_html=True)
            st.caption(f"**Urgency:** {triage_info['urgency']}")
            for reason in triage_info["justification"]:
                st.markdown(f"- ⚠️ {reason}")

        with col_clip:
            st.markdown("**BiomedCLIP Top Visual Finding:**")
            top_p = result["image_analysis"]["predictions"][0]
            st.markdown(f"**{top_p['condition']}**")
            st.progress(min(1.0, top_p["probability"] / 100.0), text=f"Model Confidence: {top_p['probability']}%")

        with col_entities:
            st.markdown("**Extracted Clinical Entities:**")
            ents = result["text_analysis"]["entities"]
            st.markdown(f"**Symptoms:** {', '.join(ents['symptoms']) or 'None'}")
            st.markdown(f"**Vitals:** {json.dumps(ents['vital_signs'])}")

        st.divider()

        # Detailed breakdown tabs
        tab_report, tab_vision, tab_deid = st.tabs(["📝 AI Clinical Consultation Report", "👁️ BiomedCLIP Class Probabilities", "🛡️ HIPAA De-identification Audit"])

        with tab_report:
            st.markdown(result["synthesis_report"])

        with tab_vision:
            st.markdown("#### Candidate Class Probability Distribution")
            for pred in result["image_analysis"]["predictions"][:5]:
                col_c, col_v = st.columns([3, 1])
                with col_c:
                    st.write(f"• {pred['condition']}")
                with col_v:
                    st.write(f"**{pred['probability']}%**")
                st.progress(pred["probability"] / 100.0)

        with tab_deid:
            st.markdown("#### Sanitized Text (Ready for Protected Storage)")
            st.code(result["text_analysis"]["sanitized_text"])
            st.markdown(f"**Total Redacted Identifiers:** {len(result['text_analysis']['redactions'])}")
            if result["text_analysis"]["redactions"]:
                st.json(result["text_analysis"]["redactions"])

# ----------------- PAGE 2: CLINICAL AI CHATBOT -----------------
elif mode == "💬 Clinical AI Chatbot":
    st.markdown('<div class="main-header">💬 Clinical Assistant Chatbot</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Interactive Clinical Q&A Powered by Free Hugging Face Language Models</div>', unsafe_allow_html=True)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {"role": "assistant", "content": "Hello Doctor. I am your Multimodal Medical Assistant. You can ask me to review clinical guidelines, suggest differential diagnoses, or interpret medical findings."}
        ]

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_chat = st.chat_input("Ask a clinical question (e.g. 'What is the guideline empiric antibiotic therapy for inpatient CAP?')...")
    if user_chat:
        st.session_state.chat_history.append({"role": "user", "content": user_chat})
        with st.chat_message("user"):
            st.markdown(user_chat)

        with st.chat_message("assistant"):
            with st.spinner("Synthesizing clinical response using Hugging Face model..."):
                response = hf_llm.generate_clinical_response(prompt=user_chat)
                st.markdown(response)
        st.session_state.chat_history.append({"role": "assistant", "content": response})

# ----------------- PAGE 3: HIPAA DE-IDENTIFICATION DEMO -----------------
elif mode == "🛡️ HIPAA De-identification Demo":
    st.markdown('<div class="main-header">🛡️ HIPAA Safe Harbor De-identification</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Automated Redaction of 18 HIPAA Identifiers (Names, MRNs, Dates, Locations, Physicians)</div>', unsafe_allow_html=True)

    sample_raw = """PATIENT: Charles Darwin
MRN: 72819034
DATE OF BIRTH: 02/12/1945 (Age: 79)
ADMISSION DATE: 11/15/2026
ATTENDING PHYSICIAN: Dr. Gregory House, M.D.
FACILITY: Princeton-Plainsboro Teaching Hospital
PHONE: (555) 234-5678
EMAIL: cdarwin@evolution.org
NOTES: Patient presents with persistent pleuritic chest discomfort and dry cough."""

    input_text = st.text_area("Input Raw Medical Text", value=sample_raw, height=200)
    if st.button("Sanitize & Redact", type="primary"):
        sanitized, redactions = deidentifier.deidentify_text(input_text)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### De-Identified Text")
            st.code(sanitized)
        with col2:
            st.markdown(f"### Detected Identifiers ({len(redactions)})")
            st.dataframe(redactions)

# ----------------- PAGE 4: DICOM & IMAGE INSPECTOR -----------------
elif mode == "📂 DICOM & Image Inspector":
    st.markdown('<div class="main-header">📂 DICOM & Radiological Image Inspector</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">PyDICOM Header Parsing, HU Window Presets & CLAHE Histogram Analysis</div>', unsafe_allow_html=True)

    dcm_file = st.file_uploader("Upload a DICOM file (.dcm)", type=["dcm"])
    if dcm_file:
        t_path = Path("uploads/inspect.dcm")
        t_path.parent.mkdir(parents=True, exist_ok=True)
        t_path.write_bytes(dcm_file.read())

        norm_arr, meta = image_processor.load_dicom_with_metadata(t_path)
        clahe_arr = image_processor.apply_clahe(norm_arr)

        col1, col2 = st.columns(2)
        with col1:
            st.image(norm_arr, caption="Original Normalized DICOM", use_container_width=True)
        with col2:
            st.image(clahe_arr, caption="CLAHE Enhanced Image", use_container_width=True)

        st.markdown("### DICOM Metadata Tags")
        st.json(meta)
    else:
        st.info("Upload a standard `.dcm` DICOM file to inspect headers, photometric interpretation, and windowing parameters.")
