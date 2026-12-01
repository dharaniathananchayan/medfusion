"""
Medical Image & DICOM Processing Engine.
Utilizes PyDICOM, OpenCV, and PIL for windowing, contrast enhancement (CLAHE),
metadata extraction, and multimodal tensor preparation.
"""

from typing import Dict, Any, Optional, Tuple, Union
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut
except ImportError:
    pydicom = None

class MedicalImageProcessor:
    """
    Handles DICOM and standard medical image (PNG/JPEG) reading,
    radiological windowing presets, and CLAHE contrast enhancement.
    """

    # Standard Clinical Hounsfield Unit (HU) Window Presets
    WINDOW_PRESETS = {
        "chest_xray": {"center": 128, "width": 256},
        "lung": {"center": -600, "width": 1500},
        "mediastinum": {"center": 50, "width": 350},
        "bone": {"center": 400, "width": 1800},
        "brain": {"center": 40, "width": 80},
        "abdomen": {"center": 40, "width": 400}
    }

    def is_dicom(self, file_path: Union[str, Path]) -> bool:
        """Check if file is DICOM format."""
        path = Path(file_path)
        if path.suffix.lower() == ".dcm":
            return True
        if pydicom:
            try:
                pydicom.dcmread(str(path), stop_before_pixels=True)
                return True
            except Exception:
                return False
        return False

    def load_dicom_with_metadata(
        self, dcm_path: Union[str, Path]
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reads a DICOM file, extracts clinical metadata, and converts pixels
        to normalized uint8 [0-255] grayscale image.
        """
        if pydicom is None:
            raise ImportError("pydicom is required to parse DICOM files.")

        ds = pydicom.dcmread(str(dcm_path))

        metadata = {
            "modality": getattr(ds, "Modality", "UNKNOWN"),
            "body_part": getattr(ds, "BodyPartExamined", "UNKNOWN"),
            "study_description": getattr(ds, "StudyDescription", "UNKNOWN"),
            "patient_sex": getattr(ds, "PatientSex", "UNKNOWN"),
            "patient_age": getattr(ds, "PatientAge", "UNKNOWN"),
            "rows": getattr(ds, "Rows", 0),
            "columns": getattr(ds, "Columns", 0),
            "photometric_interpretation": getattr(ds, "PhotometricInterpretation", "MONOCHROME2"),
            "rescale_slope": float(getattr(ds, "RescaleSlope", 1.0)),
            "rescale_intercept": float(getattr(ds, "RescaleIntercept", 0.0)),
        }

        # Extract pixel array
        pixel_array = ds.pixel_array.astype(np.float32)

        # Apply VOI LUT (Window Center/Width if present in DICOM tags)
        try:
            pixel_array = apply_voi_lut(ds.pixel_array, ds)
        except Exception:
            # Fallback manual windowing using slope and intercept
            pixel_array = pixel_array * metadata["rescale_slope"] + metadata["rescale_intercept"]

        # Invert MONOCHROME1 (where minimum value is intended to be white)
        if metadata["photometric_interpretation"] == "MONOCHROME1":
            pixel_array = np.max(pixel_array) - pixel_array

        # Normalize to 0-255
        p_min, p_max = np.min(pixel_array), np.max(pixel_array)
        if p_max > p_min:
            normalized = ((pixel_array - p_min) / (p_max - p_min) * 255.0).astype(np.uint8)
        else:
            normalized = np.zeros_like(pixel_array, dtype=np.uint8)

        return normalized, metadata

    def apply_windowing(
        self, image: np.ndarray, window_center: float, window_width: float
    ) -> np.ndarray:
        """Applies explicit radiological windowing (Hounsfield Units)."""
        img_min = window_center - window_width // 2
        img_max = window_center + window_width // 2
        windowed = np.clip(image, img_min, img_max)
        if img_max > img_min:
            windowed = ((windowed - img_min) / (img_max - img_min) * 255.0).astype(np.uint8)
        else:
            windowed = np.zeros_like(image, dtype=np.uint8)
        return windowed

    def apply_clahe(
        self, image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)
    ) -> np.ndarray:
        """
        Applies Contrast Limited Adaptive Histogram Equalization (CLAHE).
        Significantly improves subtle radiographic features (e.g. consolidations, pneumothorax).
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        enhanced = clahe.apply(gray)
        return enhanced

    def prepare_for_biomedclip(
        self,
        image_path_or_array: Union[str, Path, np.ndarray],
        enhance_clahe: bool = True
    ) -> Tuple[Image.Image, Dict[str, Any]]:
        """
        Loads an image (DICOM, PNG, JPEG), applies preprocessing,
        and returns a 3-channel RGB PIL Image ready for BiomedCLIP.
        """
        metadata = {}

        if isinstance(image_path_or_array, (str, Path)):
            path = Path(image_path_or_array)
            if self.is_dicom(path):
                img_array, metadata = self.load_dicom_with_metadata(path)
            else:
                img_bgr = cv2.imread(str(path))
                if img_bgr is None:
                    raise FileNotFoundError(f"Could not load image from: {path}")
                img_array = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                metadata = {
                    "modality": "Standard Radiograph / Image",
                    "format": path.suffix.lower(),
                    "rows": img_array.shape[0],
                    "columns": img_array.shape[1],
                }
        else:
            img_array = image_path_or_array
            if len(img_array.shape) == 3:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            metadata = {
                "modality": "In-memory Array",
                "rows": img_array.shape[0],
                "columns": img_array.shape[1]
            }

        if enhance_clahe:
            processed = self.apply_clahe(img_array)
        else:
            processed = img_array

        # Convert 1-channel grayscale to 3-channel RGB PIL image for BiomedCLIP
        rgb_array = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
        pil_image = Image.fromarray(rgb_array)

        return pil_image, metadata

image_processor = MedicalImageProcessor()

def get_sample_xray(condition: str = "pneumonia") -> Image.Image:
    """Generates synthetic radiological test images for demonstration and testing."""
    arr = np.zeros((256, 256), dtype=np.uint8)
    cv2_shape = np.meshgrid(np.linspace(-1, 1, 256), np.linspace(-1, 1, 256))
    dist = np.sqrt(cv2_shape[0]**2 + cv2_shape[1]**2)
    ribs = (np.sin(cv2_shape[1] * 20) * 20).astype(np.uint8)
    lung_fields = ((1.0 - np.clip(dist, 0, 1.0)) * 140).astype(np.uint8)
    combined = np.clip(lung_fields + ribs, 20, 220).astype(np.uint8)

    if condition == "pneumonia":
        combined[140:210, 40:110] = np.clip(combined[140:210, 40:110] + 75, 0, 255)
    elif condition == "cardiomegaly":
        combined[120:220, 90:170] = np.clip(combined[120:220, 90:170] + 90, 0, 255)

    return Image.fromarray(combined)
