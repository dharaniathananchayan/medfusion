"""
Unified Entry Point for Multimodal Medical Assistant.
Supports CLI demo, FastAPI server, and Streamlit Dashboard launcher.
"""

import argparse
import sys
import os
from pathlib import Path
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from app.api.routes import router as api_router

STATIC_DIR = Path(__file__).resolve().parent / "app" / "ui" / "static"

def create_app() -> FastAPI:
    """Builds and configures the FastAPI application and Clinical Web UI."""
    app = FastAPI(
        title="MedFusion AI — Multimodal Medical Assistant",
        description="Free & Open Source Multimodal Clinical Decision Support System",
        version="1.1.0"
    )
    app.include_router(api_router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_ui():
            return FileResponse(str(STATIC_DIR / "index.html"))

    return app

app = create_app()

def run_cli_demo():
    """Runs an interactive CLI demonstration of multimodal clinical processing."""
    from app.core.multimodal_fusion import multimodal_assistant
    from app.core.dicom_processor import get_sample_xray
    
    print("=" * 70)
    print("   MULTIMODAL MEDICAL ASSISTANT - CLINICAL INFERENCE DEMO")
    print("   Tech Stack: 100% Free Open Source & Hugging Face Models")
    print("=" * 70)

    sample_report = """
    PATIENT: Robert Miller    MRN: 9482104    DOB: 05/14/1958
    DATE: 11/18/2026          PHYSICIAN: Dr. Jonathan Reed
    HISTORY: 68-year-old male presenting with high fever (Temp 39.2 C),
    worsening shortness of breath, and productive cough with green sputum.
    VITALS: BP 135/85 mmHg, HR 112 bpm, SpO2 89% on room air, RR 26 bpm.
    IMPRESSION: Suspected Community-Acquired Pneumonia.
    """

    print("\n[1] Processing Clinical Text & HIPAA De-identification...")
    sample_img = get_sample_xray("pneumonia")
    
    result = multimodal_assistant.analyze_multimodal(
        report_text=sample_report,
        image_input=sample_img,
        user_query="Interpret this chest X-ray and correlate with clinical symptoms for triage."
    )

    print("\n--- SANITIZED REPORT ---")
    print(result["text_analysis"]["sanitized_text"].strip())
    print(f"\n[Redacted Identifiers]: {len(result['text_analysis']['redactions'])}")

    print("\n--- STRUCTURED CLINICAL ENTITIES ---")
    ents = result["text_analysis"]["entities"]
    print(f"Symptoms: {ents['symptoms']}")
    print(f"Vitals: {ents['vital_signs']}")
    print(f"Acuity Alerts: {ents['acuity_indicators']}")

    print("\n--- BIOMEDCLIP ZERO-SHOT RADIOLOGICAL FINDINGS ---")
    for pred in result["image_analysis"]["predictions"][:3]:
        print(f"  • {pred['condition']}: {pred['probability']}%")

    print(f"\n--- DYNAMIC CLINICAL TRIAGE ---")
    triage = result["triage"]
    print(f"Acuity Level: {triage['triage_level']} ({triage['urgency']})")
    print("Justifications:")
    for j in triage["justification"]:
        print(f"  - {j}")

    print("\n--- CLINICAL SYNTHESIS REPORT (FREE HUGGING FACE LLM) ---")
    print(result["synthesis_report"])
    print("=" * 70)

def main():
    parser = argparse.ArgumentParser(description="Multimodal Medical Assistant")
    parser.add_argument(
        "--mode",
        choices=["ui", "api", "dashboard", "demo"],
        default="ui",
        help="Run mode: 'ui' or 'api' for Clinical Web UI + FastAPI, 'dashboard' for Streamlit, 'demo' for CLI demo."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host for Web UI / FastAPI server")
    parser.add_argument("--port", type=int, default=8000, help="Port for Web UI / FastAPI server")

    args = parser.parse_args()

    if args.mode == "demo":
        run_cli_demo()
    elif args.mode in ("ui", "api"):
        print(f"Starting MedFusion AI Clinical Web UI & API on http://{args.host}:{args.port}")
        uvicorn.run("main:app", host=args.host, port=args.port, reload=True)
    elif args.mode == "dashboard":
        print("Launching Streamlit Clinician Dashboard...")
        os.system(f"streamlit run {os.path.join('app', 'ui', 'dashboard.py')}")

if __name__ == "__main__":
    main()
