"""
MedBoard — modules/feature_extractor.py
Phase 4: Quantitative Morphological Feature Extraction

Extracts deterministic geometric, shape, and spatial features from a 2D binary
tumor segmentation mask (and optionally the source MRI slice for brain-foreground
normalization).

Design principles:
  - Pure NumPy / OpenCV / SciPy / scikit-image: zero GPU or external API cost.
  - Reports exact pixel and percentage measurements; never fabricates uncalibrated
    physical mm^2 units (2D JPG/PNG slices lack DICOM PixelSpacing metadata).
  - Handles empty masks, tiny artifacts, and multifocal lesions cleanly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import scipy.ndimage as ndi
from PIL import Image
from skimage.measure import regionprops


def to_binary_mask_2d(mask: Any) -> np.ndarray:
    """
    Convert a tensor or array mask into a 2D uint8 binary mask of shape (H, W)
    with values in {0, 1}.
    """
    if mask is None:
        raise ValueError("Cannot convert None to a binary mask.")

    if hasattr(mask, "detach"):
        arr = mask.detach().cpu().numpy()
    elif hasattr(mask, "cpu"):
        arr = mask.cpu().numpy()
    else:
        arr = np.asarray(mask)

    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask after squeeze, got shape {arr.shape}")

    return (arr > 0).astype(np.uint8)


def clean_binary_mask(mask: Any, min_component_px: int = 20) -> np.ndarray:
    """
    Remove isolated connected components smaller than `min_component_px` pixels
    using 8-connectivity. Returns a 2D uint8 array with values in {0, 1}.
    """
    binary = to_binary_mask_2d(mask)
    if min_component_px <= 1 or not np.any(binary):
        return binary

    structure = np.ones((3, 3), dtype=np.int32)
    labeled, num_features = ndi.label(binary, structure=structure)
    if num_features == 0:
        return binary

    sizes = ndi.sum(binary, labeled, range(1, num_features + 1))
    cleaned = np.zeros_like(binary, dtype=np.uint8)
    for comp_id, size in enumerate(sizes, start=1):
        if size >= min_component_px:
            cleaned[labeled == comp_id] = 1

    return cleaned


def estimate_brain_foreground_pixels(
    image_path: str | Path,
    target_shape: tuple[int, int],
    intensity_threshold: int = 12,
) -> Optional[int]:
    """
    Estimate the number of non-background brain/head pixels in the MRI slice
    after resizing to `target_shape` (H, W). Returns None if image cannot be read.
    """
    path = Path(image_path)
    if not path.exists():
        return None

    with Image.open(path) as img:
        gray = np.asarray(img.convert("L"))

    h, w = target_shape
    resized = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
    fg_pixels = int(np.count_nonzero(resized > intensity_threshold))
    return fg_pixels if fg_pixels > 0 else None


def _spatial_zone_label(cx_norm: float, cy_norm: float) -> str:
    """
    Map normalized centroid coordinates [0, 1] x [0, 1] to a plane-agnostic
    2D image spatial zone label (BRISC 2025 includes axial, coronal, and sagittal views).
    """
    if cx_norm < 0.38:
        horiz = "Left"
    elif cx_norm > 0.62:
        horiz = "Right"
    else:
        horiz = "Central"

    if cy_norm < 0.38:
        vert = "Superior/Anterior"
    elif cy_norm > 0.62:
        vert = "Inferior/Posterior"
    else:
        vert = "Mid"

    if horiz == "Central" and vert == "Mid":
        return "Central / Midline"
    if horiz == "Central":
        return f"Midline ({vert})"
    if vert == "Mid":
        return f"{horiz} Mid-Region (Image Frame)"
    return f"{vert} {horiz} (Image Frame)"


def _empty_features(height: int, width: int, has_brain_ref: bool) -> dict[str, Any]:
    """Return a consistent zeroed feature dictionary when no lesion is present."""
    return {
        "has_lesion": False,
        "num_components": 0,
        "multifocal": False,
        "area_px": 0,
        "largest_component_area_px": 0,
        "slice_area_pct": 0.0,
        "brain_area_pct": 0.0 if has_brain_ref else None,
        "perimeter_px": 0.0,
        "circularity": 0.0,
        "solidity": 0.0,
        "major_axis_px": 0.0,
        "minor_axis_px": 0.0,
        "eccentricity": 0.0,
        "bounding_box": None,
        "centroid_px": None,
        "centroid_norm": None,
        "region_label": "None",
        "mask_shape": [int(height), int(width)],
    }


def extract_tumor_features(
    tumor_mask: Any,
    image_path: str | Path | None = None,
    min_component_px: int = 20,
) -> dict[str, Any]:
    """
    Compute morphological and spatial features from a binary tumor mask.

    Shape metrics (circularity, solidity, axes, eccentricity, centroid, bbox)
    are computed on the primary (largest) connected lesion component so multifocal
    lesions do not distort circularity or centroid estimates. Aggregate metrics
    (area_px, slice_area_pct, brain_area_pct, num_components) cover the entire
    cleaned lesion mask.
    """
    cleaned = clean_binary_mask(tumor_mask, min_component_px=min_component_px)
    height, width = cleaned.shape
    total_pixels = height * width

    brain_fg_px = (
        estimate_brain_foreground_pixels(image_path, (height, width))
        if image_path
        else None
    )

    area_px = int(np.count_nonzero(cleaned))
    if area_px == 0:
        return _empty_features(height, width, has_brain_ref=brain_fg_px is not None)

    structure = np.ones((3, 3), dtype=np.int32)
    labeled, num_components = ndi.label(cleaned, structure=structure)
    props_list = regionprops(labeled)

    # Identify largest connected component for primary lesion morphology
    primary = max(props_list, key=lambda p: p.area)
    primary_mask = (labeled == primary.label).astype(np.uint8)

    contours, _ = cv2.findContours(primary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter_px = float(sum(cv2.arcLength(cnt, True) for cnt in contours))

    primary_area = float(primary.area)
    if perimeter_px > 1e-6:
        raw_circ = (4.0 * np.pi * primary_area) / (perimeter_px ** 2)
        circularity = float(min(max(raw_circ, 0.0), 1.0))
    else:
        circularity = 0.0

    solidity = float(primary.solidity) if primary.area_convex > 0 else 0.0

    min_row, min_col, max_row, max_col = primary.bbox
    cy, cx = primary.centroid
    cx_norm = float(cx / width)
    cy_norm = float(cy / height)

    slice_area_pct = round((area_px / total_pixels) * 100.0, 2)
    brain_area_pct = (
        round((area_px / brain_fg_px) * 100.0, 2)
        if brain_fg_px and brain_fg_px > 0
        else None
    )

    return {
        "has_lesion": True,
        "num_components": int(num_components),
        "multifocal": bool(num_components > 1),
        "area_px": area_px,
        "largest_component_area_px": int(primary.area),
        "slice_area_pct": slice_area_pct,
        "brain_area_pct": brain_area_pct,
        "perimeter_px": round(perimeter_px, 2),
        "circularity": round(circularity, 4),
        "solidity": round(solidity, 4),
        "major_axis_px": round(float(primary.axis_major_length), 2),
        "minor_axis_px": round(float(primary.axis_minor_length), 2),
        "eccentricity": round(float(primary.eccentricity), 4),
        "bounding_box": {
            "x": int(min_col),
            "y": int(min_row),
            "width": int(max_col - min_col),
            "height": int(max_row - min_row),
        },
        "centroid_px": {
            "x": round(float(cx), 1),
            "y": round(float(cy), 1),
        },
        "centroid_norm": {
            "x": round(cx_norm, 3),
            "y": round(cy_norm, 3),
        },
        "region_label": _spatial_zone_label(cx_norm, cy_norm),
        "mask_shape": [int(height), int(width)],
    }
