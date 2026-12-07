"""
MedBoard — ui/app.py
Clean, High-Impact Brain MRI Diagnosis & Segmentation Interface

Features:
  - Input: Upload MRI or pick from BRISC 2025 Test Benchmark Samples
  - Output: Tumor Type (Classification) + High-Precision Segmentation Result
  - Best Performing Models:
      * Classification: EfficientNet-B0 (95%+ accuracy)
      * Segmentation: Baseline U-Net (87.1% Dice) & GeoSample U-Net Run 2 (86.4% Dice)
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch
import yaml

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import MedBoardState, run_pipeline

# ─────────────────────────────────────────────────────────────────────────────
#  Page Config & Clean Custom CSS
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="MedBoard | Brain MRI Diagnosis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    /* Clean Modern MedTech Typography & Colors */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Main Container Padding */
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
        max-width: 1280px;
    }

    /* Header styling */
    .app-header {
        display: flex;
        align-items: center;
        gap: 14px;
        margin-bottom: 0.25rem;
    }
    .app-title {
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: inherit;
        margin: 0;
    }
    .app-subtitle {
        color: #64748B;
        font-size: 0.98rem;
        margin-bottom: 1.5rem;
    }

    /* Hide the "Limit 200MB per file" sub-line and keep native horizontal alignment */
    [data-testid="stFileUploaderDropzoneInstructions"] > div > :nth-child(2),
    [data-testid="stFileUploaderDropzoneInstructions"] small {
        display: none !important;
    }
    [data-testid="stFileUploaderDropzoneInstructions"] > div > :first-child {
        white-space: nowrap !important;
        font-size: 0.9rem !important;
    }

    /* Hero Diagnosis Banner */
    .diag-banner {
        border-radius: 14px;
        padding: 20px 24px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 1.2rem;
        border: 1px solid rgba(0,0,0,0.06);
    }
    .diag-title-area {
        display: flex;
        flex-direction: column;
    }
    .diag-label-tag {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #64748B;
        margin-bottom: 4px;
    }
    .diag-name {
        font-size: 2rem;
        font-weight: 800;
        line-height: 1.1;
    }
    .diag-status-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.3px;
        margin-top: 6px;
    }

    /* Compact 4-Card KPI Strip (Theme-adaptive, zero truncation) */
    .kpi-strip {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
        margin-top: 8px;
        margin-bottom: 6px;
    }
    .kpi-card {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 10px;
        padding: 12px 14px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-height: 82px;
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: #94A3B8;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: inherit;
        line-height: 1.2;
    }
    .kpi-value-text {
        font-size: 1.02rem;
        font-weight: 700;
        color: inherit;
        line-height: 1.25;
        word-break: break-word;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #94A3B8;
        margin-top: 4px;
    }

    /* Image panels */
    .img-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 10px;
        text-align: center;
    }

    /* Clean Info Box */
    .info-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px;
        color: #475569;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
#  Header
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    """
    <div class="app-header">
        <span style="font-size: 2.2rem;">🧠</span>
        <h1 class="app-title">MedBoard AI</h1>
    </div>
    <div class="app-subtitle">
        Automated Brain MRI Diagnosis & Lesion Localization Console
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("<hr style='margin: 0.2rem 0 1.2rem 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: Overlay Generator
# ─────────────────────────────────────────────────────────────────────────────

def create_clinical_overlay(
    original_pil: Image.Image,
    binary_mask: np.ndarray,
    color_rgb: tuple[int, int, int] = (239, 68, 68),  # Vibrant Coral Red
    alpha: float = 0.40,
) -> np.ndarray:
    """Creates a transparent lesion overlay with clean white contour edges."""
    img_rgb = np.array(original_pil.convert("RGB"))
    h, w = img_rgb.shape[:2]

    # Resize binary mask to original image dimensions with nearest-neighbor
    mask_res = cv2.resize(binary_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

    overlay = img_rgb.copy()
    tumor_indices = mask_res > 0

    if np.any(tumor_indices):
        colored_layer = np.zeros_like(img_rgb)
        colored_layer[tumor_indices] = color_rgb

        # Blend original and colored layer
        cv2.addWeighted(colored_layer, alpha, overlay, 1.0 - alpha, 0, overlay)

        # Draw contour boundary for surgical precision
        contours, _ = cv2.findContours(mask_res, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)

    return overlay


# ─────────────────────────────────────────────────────────────────────────────
#  Best Performing Model Checkpoints (Loaded from configs/config.yaml)
# ─────────────────────────────────────────────────────────────────────────────

def _load_checkpoint_paths() -> tuple[str, str]:
    default_seg = "models/segmentation/unet_plusplus_resnet34_brisc.pth"
    default_clf = "models/classification/efficientnet_b0_brisc.pth"
    cfg_path = PROJECT_ROOT / "configs" / "config.yaml"
    if not cfg_path.exists():
        return default_seg, default_clf
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f) or {}
    seg_w = cfg.get("segmentation", {}).get("weights_path", default_seg)
    clf_w = cfg.get("classification", {}).get("weights_path", default_clf)
    return seg_w, clf_w


BEST_SEG_WEIGHTS, BEST_CLF_WEIGHTS = _load_checkpoint_paths()


# ─────────────────────────────────────────────────────────────────────────────
#  Demo Sample Finder (Test set samples)
# ─────────────────────────────────────────────────────────────────────────────

def find_test_sample(subfolder: str) -> Optional[Path]:
    target = PROJECT_ROOT / "data" / "raw" / "classification_task" / "test" / subfolder
    if target.exists():
        files = sorted(list(target.glob("*.jpg")) + list(target.glob("*.png")))
        if files:
            return files[0]
    return None

DEMO_SAMPLES = {
    "Select a preloaded test case...": None,
    "Glioma Patient Scan (High-grade tumor)": find_test_sample("glioma"),
    "Meningioma Patient Scan (Extra-axial tumor)": find_test_sample("meningioma"),
    "Pituitary Patient Scan (Sellar region)": find_test_sample("pituitary"),
    "Healthy Normal Brain (No tumor control)": find_test_sample("no_tumor"),
}


# ─────────────────────────────────────────────────────────────────────────────
#  Layout: Input Column & Diagnostic Results Column
# ─────────────────────────────────────────────────────────────────────────────

col_input, col_results = st.columns([1.2, 1.8], gap="large")

# ─── LEFT COLUMN: INPUT SCAN ─────────────────────────────────────────────────
with col_input:
    st.markdown("### 1. Select MRI Scan")

    # Initialize session state for analysis persistence
    if "diag_state" not in st.session_state:
        st.session_state.diag_state = None
    if "diag_img_path" not in st.session_state:
        st.session_state.diag_img_path = None

    # Choose input source explicitly so an earlier upload never shadows a newly selected sample
    input_mode = st.radio(
        "Scan Source",
        options=["Sample Cases", "Upload MRI Image"],
        horizontal=True,
        label_visibility="collapsed",
    )

    active_image_path: Optional[str] = None
    active_pil_image: Optional[Image.Image] = None

    if input_mode == "Sample Cases":
        selected_demo_name = st.selectbox(
            "Sample Cases",
            options=list(DEMO_SAMPLES.keys()),
            index=1 if DEMO_SAMPLES.get("Glioma Patient Scan (High-grade tumor)") else 0,
            help="Select a sample MRI scan to preview results."
        )
        demo_path = DEMO_SAMPLES.get(selected_demo_name)
        if demo_path and demo_path.exists():
            active_image_path = str(demo_path)
            active_pil_image = Image.open(active_image_path)
    else:
        uploaded_file = st.file_uploader(
            "Upload MRI Image",
            type=["jpg", "jpeg", "png"],
        )
        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            file_hash = hashlib.sha256(raw_bytes).hexdigest()
            suffix = Path(uploaded_file.name).suffix or ".jpg"
            cached_upload = st.session_state.get("uploaded_cache")
            if (
                not cached_upload
                or cached_upload.get("hash") != file_hash
                or not Path(cached_upload.get("path", "")).exists()
            ):
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                tfile.write(raw_bytes)
                tfile.close()
                st.session_state.uploaded_cache = {"hash": file_hash, "path": tfile.name}
            active_image_path = st.session_state.uploaded_cache["path"]
            active_pil_image = Image.open(active_image_path)

    # Image Preview & Trigger
    if active_pil_image is not None:
        st.image(
            active_pil_image,
            caption=f"Scan: {Path(active_image_path).name} ({active_pil_image.width} × {active_pil_image.height})",
            width="stretch",
        )
        btn_diagnose = st.button("⚡ Analyze MRI Scan", type="primary", width="stretch")
    else:
        st.info("👆 Select a sample scan or upload a brain MRI image to begin.")
        btn_diagnose = False

    # Execute pipeline when button clicked
    if btn_diagnose and active_image_path:
        with st.spinner("Analyzing MRI scan and preparing clinical summary..."):
            res_state: MedBoardState = run_pipeline(
                image_path=active_image_path,
                seg_weights_path=BEST_SEG_WEIGHTS,
            )
            st.session_state.diag_state = res_state
            st.session_state.diag_img_path = active_image_path


# ─── RIGHT COLUMN: DIAGNOSTIC RESULTS ─────────────────────────────────────────
with col_results:
    st.markdown("### 2. Diagnostic Output")

    # Check if we have active results matching current image
    has_results = (
        st.session_state.diag_state is not None
        and st.session_state.diag_img_path == active_image_path
    )

    if not active_image_path or not has_results:
        # Clean Placeholder State
        st.markdown(
            """
            <div style="background: #F8FAFC; border: 1px dashed #CBD5E1; border-radius: 14px; padding: 48px 24px; text-align: center;">
                <div style="font-size: 2.8rem; margin-bottom: 12px;">🔬</div>
                <h3 style="color: #334155; margin: 0 0 8px 0; font-size: 1.25rem;">Awaiting MRI Scan Input</h3>
                <p style="color: #64748B; max-width: 480px; margin: 0 auto; font-size: 0.92rem; line-height: 1.5;">
                    Select a sample scan or upload an MRI slice on the left, then click <b>Analyze MRI Scan</b> 
                    to view lesion localization and the preliminary clinical summary.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        state: MedBoardState = st.session_state.diag_state

        if state.errors:
            st.error("Unable to complete analysis on this image. Please try another MRI slice.")

        # ── Clinical Classification & Tumor Reconciliation ───────────────────
        cls_key = (state.predicted_class or "no_tumor").lower()
        is_normal = (cls_key == "no_tumor")
        has_tumor = (not is_normal) or bool(state.has_tumor)

        color_maps = {
            "glioma": {
                "name": "Glioma",
                "bg": "#FEF2F2",
                "border": "#FCA5A5",
                "text": "#B91C1C",
                "overlay_rgb": (220, 38, 38),
                "summary": "Infiltrative intra-axial parenchymal lesion.",
            },
            "meningioma": {
                "name": "Meningioma",
                "bg": "#FFFBEB",
                "border": "#FCD34D",
                "text": "#B45309",
                "overlay_rgb": (217, 119, 6),
                "summary": "Circumscribed extra-axial dural-based mass.",
            },
            "pituitary": {
                "name": "Pituitary Tumor",
                "bg": "#F5F3FF",
                "border": "#C4B5FD",
                "text": "#6D28D9",
                "overlay_rgb": (124, 58, 237),
                "summary": "Sellar / suprasellar mass near optic chiasm.",
            },
            "no_tumor": {
                "name": "No Tumor (Normal)",
                "bg": "#F0FDF4",
                "border": "#86EFAC",
                "text": "#15803D",
                "overlay_rgb": (34, 197, 94),
                "summary": "No focal space-occupying lesion detected.",
            },
        }

        cfg = color_maps.get(cls_key, color_maps["no_tumor"])
        conf_pct = state.classification_confidence * 100.0
        feats = state.tumor_features or {}

        status_text = "Pathology Detected" if has_tumor else "Normal Control"
        status_bg = "#FEE2E2" if has_tumor else "#DCFCE7"
        status_color = "#991B1B" if has_tumor else "#166534"

        # ── 1. HERO DIAGNOSIS BANNER ─────────────────────────────────────────
        st.markdown(
            f"""
            <div class="diag-banner" style="background: {cfg['bg']}; border-color: {cfg['border']}; padding: 16px 22px;">
                <div class="diag-title-area">
                    <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap;">
                        <span class="diag-name" style="color: {cfg['text']}; font-size: 1.75rem;">{cfg['name']}</span>
                        <span class="diag-status-badge" style="background: {status_bg}; color: {status_color}; margin-top: 0;">
                            {'⚠️ ' if has_tumor else '✅ '} {status_text}
                        </span>
                    </div>
                    <div style="font-size: 0.88rem; color: #475569; margin-top: 6px;">{cfg['summary']}</div>
                </div>
                <div style="text-align: right; min-width: 110px;">
                    <div style="font-size: 0.72rem; font-weight: 700; color: #64748B; text-transform: uppercase;">Confidence</div>
                    <div style="font-size: 2rem; font-weight: 800; color: {cfg['text']}; line-height: 1.1;">{conf_pct:.1f}%</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── 2. VISUAL SEGMENTATION (TOP PRIORITY) ────────────────────────────
        if has_tumor:
            p_orig, p_mask, p_overlay = st.columns(3)
            with p_orig:
                st.image(active_pil_image, caption="Original Scan", width="stretch")
            with p_mask:
                if state.tumor_mask is not None and state.has_tumor:
                    mask_display = (state.tumor_mask * 255).astype(np.uint8)
                    st.image(mask_display, caption="Tumor Mask (256×256)", width="stretch")
                else:
                    st.info("No mask pixels detected.")
            with p_overlay:
                if state.tumor_mask is not None and state.has_tumor:
                    overlay_img = create_clinical_overlay(
                        active_pil_image,
                        state.tumor_mask,
                        color_rgb=cfg["overlay_rgb"],
                    )
                    st.image(overlay_img, caption="Boundary Overlay", width="stretch")
                else:
                    st.info("No overlay available.")

            # ── 3. COMPACT 4-KPI STRIP ───────────────────────────────────────
            zone_text = feats.get("region_label", "N/A").replace(" (Image Frame)", "")
            n_foci = int(feats.get("num_components", 1))
            foci_sub = "Multifocal" if feats.get("multifocal") else "Unifocal"
            st.markdown(
                f"""
                <div class="kpi-strip">
                    <div class="kpi-card">
                        <div class="kpi-label">Lesion Area</div>
                        <div class="kpi-value">{state.segmentation_confidence:.2f}%</div>
                        <div class="kpi-sub">{feats.get('area_px', 0):,} px</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Span</div>
                        <div class="kpi-value">{feats.get('major_axis_px', 0):.0f} × {feats.get('minor_axis_px', 0):.0f} px</div>
                        <div class="kpi-sub">{foci_sub} ({n_foci} {'focus' if n_foci == 1 else 'foci'})</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Circularity</div>
                        <div class="kpi-value">{feats.get('circularity', 0):.2f}</div>
                        <div class="kpi-sub">Solidity {feats.get('solidity', 0):.2f}</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Zone</div>
                        <div class="kpi-value-text">{zone_text}</div>
                        <div class="kpi-sub">2D image frame</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.success("Healthy brain morphology — no focal lesion mask detected across tissue boundaries.")

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        # ── 4. USER-FOCUSED RESULTS TABS ─────────────────────────────────────
        if has_tumor and state.evidence_snippets:
            tab_report, tab_morph, tab_refs = st.tabs(
                ["📋 Clinical Summary", "📊 Measurements & Probabilities", "📚 Clinical References"]
            )
        else:
            tab_report, tab_morph = st.tabs(
                ["📋 Clinical Summary", "📊 Probabilities"]
            )
            tab_refs = None

        with tab_report:
            clinical_notes = [
                w for w in (state.warnings or [])
                if w.startswith("Morphology check:") or "Manual clinician review" in w or "empty mask" in w.lower()
            ]
            for note in clinical_notes:
                st.info(note)

            if state.report:
                with st.container(border=True):
                    st.markdown(state.report)

                report_filename = f"medboard_{Path(active_image_path).stem}_report.md"
                st.download_button(
                    label="⬇️ Download Report (.md)",
                    data=state.report,
                    file_name=report_filename,
                    mime="text/markdown",
                    width="stretch",
                )
            else:
                st.info("Clinical summary is unavailable for this scan.")

        with tab_morph:
            col_probs, col_feats = st.columns([1.0, 1.1], gap="medium")
            with col_probs:
                st.markdown("**Differential Probabilities**")
                if state.class_probabilities:
                    prob_items = [
                        {"Class": k.replace("_", " ").title(), "Probability": round(v * 100, 2)}
                        for k, v in state.class_probabilities.items()
                    ]
                    prob_df = pd.DataFrame(prob_items).sort_values("Probability", ascending=False)
                    for _, row in prob_df.iterrows():
                        c_name = row["Class"]
                        c_prob = row["Probability"]
                        is_top = (c_name.lower().replace(" ", "_") == cls_key)
                        bar_color = cfg["text"] if is_top else "#94A3B8"
                        weight_val = "700" if is_top else "500"
                        st.markdown(
                            f"""
                            <div style="margin-bottom: 10px;">
                                <div style="display: flex; justify-content: space-between; font-size: 0.85rem; font-weight: {weight_val}; color: #334155; margin-bottom: 3px;">
                                    <span>{c_name}</span>
                                    <span>{c_prob:.1f}%</span>
                                </div>
                                <div style="background: #F1F5F9; border-radius: 6px; height: 7px; overflow: hidden;">
                                    <div style="background: {bar_color}; width: {c_prob}%; height: 100%; border-radius: 6px;"></div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
            with col_feats:
                st.markdown("**Lesion Geometry**")
                if feats.get("has_lesion"):
                    brain_cov = feats.get("brain_area_pct")
                    morph_rows = [
                        {"Metric": "Focality", "Value": f"{feats.get('num_components', 1)} ({'Multifocal' if feats.get('multifocal') else 'Unifocal'})"},
                        {"Metric": "Slice Coverage", "Value": f"{feats.get('slice_area_pct', 0.0):.2f}% ({feats.get('area_px', 0):,} px)"},
                        {"Metric": "Brain Tissue Coverage", "Value": f"{brain_cov:.2f}%" if brain_cov is not None else "N/A"},
                        {"Metric": "Span (Major × Minor)", "Value": f"{feats.get('major_axis_px', 0.0):.1f} × {feats.get('minor_axis_px', 0.0):.1f} px"},
                        {"Metric": "Circularity / Solidity", "Value": f"{feats.get('circularity', 0.0):.2f} / {feats.get('solidity', 0.0):.2f}"},
                        {"Metric": "Spatial Zone", "Value": feats.get("region_label", "N/A")},
                    ]
                    st.dataframe(pd.DataFrame(morph_rows), hide_index=True, width="stretch")
                else:
                    st.info("No focal lesion detected.")

        if tab_refs is not None:
            with tab_refs:
                if state.evidence_snippets:
                    for idx, snip in enumerate(state.evidence_snippets, start=1):
                        cat_label = str(snip.get("category", "general")).replace("_", " ").title()
                        pmcid = snip.get("pmcid", "")
                        url = snip.get("url", "")
                        sec = snip.get("section", "")
                        with st.container(border=True):
                            st.markdown(f"**{idx}. {snip.get('title', 'Clinical Reference')}**  · `{cat_label}`")
                            st.write(snip.get("text", ""))
                            cite_bits = [snip.get("source", "Reference")]
                            if sec:
                                cite_bits.append(f"Section: {sec}")
                            if pmcid and url:
                                st.markdown(f"{' • '.join(cite_bits)} • [{pmcid} ↗]({url})")
                            else:
                                st.caption(" • ".join(cite_bits))
                else:
                    st.info("No clinical references available for this scan.")
