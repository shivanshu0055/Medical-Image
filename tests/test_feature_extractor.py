"""
MedBoard — tests/test_feature_extractor.py
Unit and integration tests for Phase 4 (Morphological Feature Extraction)
and pipeline reconciliation.
"""

from pathlib import Path
import numpy as np
import pytest
import torch

from agents.feature_extraction_agent import FeatureExtractionAgent
from modules.feature_extractor import clean_binary_mask, extract_tumor_features
from pipeline import MedBoardState, reconcile_perception, run_pipeline


def test_clean_binary_mask_removes_small_artifacts():
    mask = np.zeros((128, 128), dtype=np.uint8)
    # 9-pixel noise cluster (<20 px)
    mask[10:13, 10:13] = 1
    # 100-pixel real lesion (>=20 px)
    mask[50:60, 50:60] = 1

    cleaned = clean_binary_mask(torch.from_numpy(mask).unsqueeze(0), min_component_px=20)
    assert cleaned.shape == (128, 128)
    assert cleaned.dtype == np.uint8
    assert int(cleaned.sum()) == 100
    assert int(cleaned[10:13, 10:13].sum()) == 0


def test_extract_features_circular_mask():
    h, w = 256, 256
    yy, xx = np.ogrid[:h, :w]
    circle = (((xx - 128) ** 2 + (yy - 128) ** 2) <= 30 ** 2).astype(np.uint8)

    feats = extract_tumor_features(circle, min_component_px=20)
    assert feats["has_lesion"] is True
    assert feats["num_components"] == 1
    assert feats["multifocal"] is False
    assert 2750 < feats["area_px"] < 2900
    assert feats["circularity"] > 0.85
    assert feats["solidity"] > 0.95
    assert 55.0 < feats["major_axis_px"] < 65.0
    assert feats["region_label"] == "Central / Midline"
    assert feats["bounding_box"] is not None


def test_extract_features_multifocal_and_empty():
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[20:40, 20:40] = 1   # 400 px
    mask[180:190, 180:190] = 1  # 100 px

    feats = extract_tumor_features(mask, min_component_px=20)
    assert feats["has_lesion"] is True
    assert feats["num_components"] == 2
    assert feats["multifocal"] is True
    assert feats["area_px"] == 500
    assert feats["largest_component_area_px"] == 400

    empty_feats = extract_tumor_features(np.zeros((256, 256), dtype=np.uint8))
    assert empty_feats["has_lesion"] is False
    assert empty_feats["area_px"] == 0
    assert empty_feats["num_components"] == 0
    assert empty_feats["bounding_box"] is None


def test_reconcile_perception_rules():
    # Case 1: High-confidence no_tumor suppresses small noisy mask
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[40:50, 40:50] = 1
    state_norm = MedBoardState(
        predicted_class="no_tumor",
        classification_confidence=0.98,
        tumor_mask=mask,
        has_tumor=True,
    )
    reconcile_perception(state_norm)
    assert state_norm.has_tumor is False
    assert int(state_norm.tumor_mask.sum()) == 0
    assert len(state_norm.warnings) >= 1

    # Case 2: Tumor class with empty mask flags warning
    state_empty = MedBoardState(
        predicted_class="glioma",
        classification_confidence=0.91,
        tumor_mask=np.zeros((256, 256), dtype=np.uint8),
        has_tumor=False,
    )
    reconcile_perception(state_empty)
    assert state_empty.has_tumor is False
    assert len(state_empty.warnings) >= 1


def test_feature_extraction_agent_and_pipeline_real_samples():
    seg_w = Path("models/segmentation/unet_plusplus_resnet34_brisc.pth")
    clf_w = Path("models/classification/efficientnet_b0_brisc.pth")
    glioma_img = next(Path("data/raw/classification_task/test/glioma").glob("*.jpg"), None)
    normal_img = next(Path("data/raw/classification_task/test/no_tumor").glob("*.jpg"), None)

    if not (seg_w.exists() and clf_w.exists() and glioma_img and normal_img):
        pytest.skip("Model weights or BRISC test samples not present locally.")

    state_g = run_pipeline(str(glioma_img), seg_weights_path=seg_w)
    assert not state_g.errors, f"Errors: {state_g.errors}"
    assert state_g.predicted_class == "glioma"
    assert state_g.has_tumor is True
    assert state_g.tumor_features.get("has_lesion") is True
    assert state_g.tumor_features.get("area_px", 0) > 0
    assert "feature_extraction" in state_g.stage_timings_ms

    state_n = run_pipeline(str(normal_img), seg_weights_path=seg_w)
    assert not state_n.errors, f"Errors: {state_n.errors}"
    assert state_n.predicted_class == "no_tumor"
    assert state_n.has_tumor is False
    assert state_n.tumor_features.get("has_lesion") is False
    assert state_n.tumor_features.get("area_px") == 0
