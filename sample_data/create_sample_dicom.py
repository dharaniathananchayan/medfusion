"""
Generates synthetic DICOM files and PNG medical images for testing and evaluation.
"""

from pathlib import Path
import numpy as np
from PIL import Image
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

def generate_synthetic_dicom(
    output_path: Path,
    patient_name: str = "Test^Patient",
    patient_id: str = "123456",
    study_date: str = "20261120",
    condition: str = "pneumonia"
):
    """Creates a standard compliant synthetic DICOM file."""
    # Create image array
    arr = np.zeros((256, 256), dtype=np.uint16)
    cv2_shape = np.meshgrid(np.linspace(-1, 1, 256), np.linspace(-1, 1, 256))
    dist = np.sqrt(cv2_shape[0]**2 + cv2_shape[1]**2)
    ribs = (np.sin(cv2_shape[1] * 20) * 200).astype(np.uint16)
    lungs = ((1.0 - np.clip(dist, 0, 1.0)) * 1200).astype(np.uint16)
    combined = np.clip(lungs + ribs + 100, 50, 2000).astype(np.uint16)

    if condition == "pneumonia":
        combined[140:210, 40:110] += 600
    elif condition == "cardiomegaly":
        combined[120:220, 90:170] += 700

    # Create DICOM metadata
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1" # CR Image Storage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = file_meta
    ds.is_little_endian = True
    ds.is_implicit_VR = False

    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.PatientName = patient_name
    ds.PatientID = patient_id
    ds.PatientBirthDate = "19650412"
    ds.PatientSex = "M"
    ds.StudyDate = study_date
    ds.Modality = "CR"
    ds.BodyPartExamined = "CHEST"
    ds.StudyDescription = "CHEST PA AND LATERAL"
    ds.InstitutionName = "St. Jude Metropolitan Hospital"
    ds.ReferringPhysicianName = "Dr. Jonathan Reed"

    ds.Rows = 256
    ds.Columns = 256
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.SamplesPerPixel = 1
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleIntercept = "0"
    ds.RescaleSlope = "1"
    ds.PixelData = combined.tobytes()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(output_path), write_like_original=False)
    print(f"Created DICOM: {output_path}")

    # Also save as PNG
    png_path = output_path.with_suffix(".png")
    norm_8bit = ((combined / np.max(combined)) * 255).astype(np.uint8)
    Image.fromarray(norm_8bit).save(png_path)
    print(f"Created PNG: {png_path}")

if __name__ == "__main__":
    img_dir = Path(__file__).resolve().parent / "images"
    generate_synthetic_dicom(img_dir / "pneumonia_chest_xray.dcm", condition="pneumonia")
    generate_synthetic_dicom(img_dir / "cardiomegaly_chest_xray.dcm", condition="cardiomegaly")
    generate_synthetic_dicom(img_dir / "normal_chest_xray.dcm", condition="normal")
