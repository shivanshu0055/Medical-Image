"""
MedBoard — agents/synthesis_agent.py
Phase 6: Chief Synthesis Agent (Gemini 3.8 Flash + Offline Clinical Fallback)

Synthesizes a structured preliminary brain MRI analysis report from:
  - Classification predictions (EfficientNet-B0)
  - Reconciled segmentation & morphological biomarkers (ResNet-34 U-Net++ + Phase 4)
  - Grounded neuro-oncology evidence snippets (Phase 5 RAG)

Design guarantees:
  - Uses the current `google-genai` SDK (`client.interactions.create`) with
    `gemini-3.8-flash` and `store=False`.
  - Never crashes when `GOOGLE_API_KEY` is missing, placeholder, rate-limited,
    or offline: automatically falls back to a deterministic clinical template.
"""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
import yaml

from pipeline import MedBoardState


SYSTEM_INSTRUCTION = (
    "You are MedBoard Chief Synthesis Agent, a neuro-oncology clinical decision-support "
    "assistant writing clear, practical, readable preliminary MRI analysis reports.\n"
    "Strict Rules:\n"
    "1. Ground every finding strictly in the observed classification probabilities, morphological "
    "measurements, pipeline warnings, and retrieved PMC/guideline snippets provided. NEVER invent "
    "patient demographics, symptoms, physical mm/mm^2 measurements, or definitive diagnoses.\n"
    "2. Translate raw numbers into practical radiological meaning (what circularity, solidity, "
    "focality, brain coverage %, and spatial zone imply clinically) without dumping raw tables.\n"
    "3. Cite retrieved evidence inline using its ID (e.g., [PMC7904519], [PMC10366012]).\n"
    "4. Aim for ~300–420 words organized cleanly with the exact requested Markdown headings, "
    "scannable bold lead-ins, and actionable next steps.\n"
    "5. End with a brief limitations note and academic prototype disclaimer."
)


def _format_evidence_block(snippets: list[dict[str, Any]], has_tumor: bool = True) -> str:
    if not snippets:
        return (
            "Healthy normal scan — clinical literature retrieval skipped."
            if not has_tumor
            else "No external guideline snippets retrieved."
        )
    lines = []
    for s in snippets:
        sid = s.get("pmcid") or s.get("id", "ref")
        title = s.get("title", "Clinical Reference")
        source = s.get("source", "Reference")
        sec = s.get("section", "")
        sec_str = f" | Section: {sec}" if sec else ""
        text = s.get("text", "")
        lines.append(f"- [{sid}] {title} ({source}{sec_str}): {text}")
    return "\n".join(lines)


def build_synthesis_prompt(state: MedBoardState) -> str:
    """Build a strictly grounded synthesis prompt from MedBoardState."""
    cls_label = (state.predicted_class or "unknown").replace("_", " ").title()
    conf_pct = state.classification_confidence * 100.0
    probs = state.class_probabilities or {}
    prob_str = ", ".join(
        f"{k.replace('_', ' ').title()}: {v * 100:.1f}%"
        for k, v in sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    ) or "N/A"

    feats = state.tumor_features or {}
    if state.has_tumor and feats.get("has_lesion"):
        brain_cov = feats.get("brain_area_pct")
        brain_cov_str = f"{brain_cov:.2f}%" if brain_cov is not None else "N/A"
        bbox = feats.get("bounding_box") or {}
        morph_block = (
            f"- Lesion Detected: Yes\n"
            f"- Connected Foci: {feats.get('num_components', 1)} "
            f"({'Multifocal' if feats.get('multifocal') else 'Unifocal'})\n"
            f"- Spatial Zone (2D Image Frame): {feats.get('region_label', 'N/A')}\n"
            f"- Pixel Area: {feats.get('area_px', 0)} px "
            f"(Slice Coverage: {feats.get('slice_area_pct', 0.0):.2f}%, "
            f"Brain Foreground Coverage: {brain_cov_str})\n"
            f"- Primary Lesion Span: {feats.get('major_axis_px', 0.0):.1f} x "
            f"{feats.get('minor_axis_px', 0.0):.1f} px\n"
            f"- Circularity: {feats.get('circularity', 0.0):.3f} | "
            f"Solidity: {feats.get('solidity', 0.0):.3f} | "
            f"Eccentricity: {feats.get('eccentricity', 0.0):.3f}\n"
            f"- Bounding Box (x, y, w, h): {bbox}"
        )
    else:
        morph_block = (
            "- Lesion Detected: No focal lesion mask present after reconciliation.\n"
            "- Pixel Area: 0 px (0.00% slice coverage)"
        )

    warnings_block = (
        "\n".join(f"- {w}" for w in state.warnings)
        if state.warnings
        else "None"
    )
    evidence_block = _format_evidence_block(state.evidence_snippets, has_tumor=bool(state.has_tumor))

    return (
        f"Write a practical, well-structured, clinician-readable preliminary MRI report (~300–420 words) "
        f"using these exact Markdown headings:\n"
        f"### Clinical Impression\n"
        f"### Morphological & Imaging Interpretation\n"
        f"### Differential Diagnosis & Literature Context\n"
        f"### Practical Next Steps\n"
        f"### Limitations & Disclaimer\n\n"
        f"Guidance per section:\n"
        f"- **Clinical Impression**: Summarize the primary prediction, confidence level (high/moderate/borderline), "
        f"class separation (mention runner-up only if >=10%), lesion location, and any model warnings.\n"
        f"- **Morphological & Imaging Interpretation**: Explain practically what the shape and extent mean "
        f"(e.g., whether circularity/solidity suggest circumscribed vs infiltrative margins, focality, slice/brain "
        f"coverage burden, and whether geometry fits or contradicts the predicted class).\n"
        f"- **Differential Diagnosis & Literature Context**: Synthesize the retrieved PMC/guideline evidence with "
        f"inline `[ID]` citations, highlighting key mimics and distinguishing features on multiparametric MRI.\n"
        f"- **Practical Next Steps**: Provide 3–4 concrete, actionable clinician bullet points (specific MRI sequences, "
        f"specialist consults, lab/visual workup if relevant, and 3D DICOM verification).\n"
        f"- **Limitations & Disclaimer**: Briefly note 2D uncalibrated pixel & single-sequence T1 limits, plus the "
        f"academic prototype disclaimer.\n\n"
        f"--- OBSERVED PIPELINE DATA ---\n"
        f"Scan: {Path(state.image_path).name if state.image_path else 'N/A'}\n"
        f"Class: {cls_label} ({conf_pct:.1f}% confidence) | Probs: {prob_str}\n"
        f"Morphology:\n{morph_block}\n"
        f"Warnings:\n{warnings_block}\n"
        f"Evidence (RAG):\n{evidence_block}\n"
    )


def build_offline_report(state: MedBoardState) -> str:
    """
    Deterministic clinical-template report used when Gemini API is disabled,
    unconfigured, or unavailable offline.
    """
    cls_key = (state.predicted_class or "no_tumor").lower()
    cls_label = cls_key.replace("_", " ").title()
    conf_pct = state.classification_confidence * 100.0
    scan_name = Path(state.image_path).name if state.image_path else "Unknown Scan"

    conf_tier = (
        "high" if conf_pct >= 90.0 else ("moderate" if conf_pct >= 75.0 else "borderline")
    )
    probs = state.class_probabilities or {}
    sorted_probs = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    runner_up_note = ""
    if len(sorted_probs) > 1 and sorted_probs[1][1] >= 0.10:
        ru_name = sorted_probs[1][0].replace("_", " ").title()
        runner_up_note = f" Runner-up probability is **{ru_name}** (`{sorted_probs[1][1] * 100:.1f}%`), warranting differential correlation."

    feats = state.tumor_features or {}
    if state.has_tumor and feats.get("has_lesion"):
        circ = float(feats.get("circularity", 0.0))
        solidity = float(feats.get("solidity", 0.0))
        area_px = int(feats.get("area_px", 0))
        slice_pct = float(feats.get("slice_area_pct", 0.0))
        brain_cov = feats.get("brain_area_pct")
        region = feats.get("region_label", "N/A")
        focality = "multifocal" if feats.get("multifocal") else "unifocal"
        n_comp = int(feats.get("num_components", 1))

        if circ >= 0.72 and solidity >= 0.90:
            margin_interp = (
                f"High circularity (`{circ:.2f}`) and solidity (`{solidity:.2f}`) indicate a **compact, "
                f"well-circumscribed** lesion boundary rather than diffuse infiltration."
            )
        elif circ >= 0.55:
            margin_interp = (
                f"Moderate circularity (`{circ:.2f}`) and solidity (`{solidity:.2f}`) reflect **partially "
                f"lobulated or irregular** margins, commonly seen with parenchymal interfaces or perilesional distortion."
            )
        else:
            margin_interp = (
                f"Low circularity (`{circ:.2f}`) and solidity (`{solidity:.2f}`) indicate **irregular, "
                f"infiltrative or complex margins**, typical of diffuse neoplasms or irregular lesion cores."
            )

        cov_str = (
            f"`{brain_cov:.2f}%` of brain tissue foreground (`{slice_pct:.2f}%` of 256×256 frame)"
            if brain_cov is not None
            else f"`{slice_pct:.2f}%` of the 256×256 slice"
        )
        impression_section = (
            f"Automated analysis of `{scan_name}` indicates **{cls_label}** with **{conf_tier} confidence** "
            f"(`{conf_pct:.1f}%`).{runner_up_note} Segmentation localized a {focality} lesion centered in the "
            f"**{region}** occupying `{area_px:,} px` ({cov_str})."
        )
        morph_section = (
            f"- **Spatial Distribution & Burden**: {n_comp} connected component(s) ({focality}) spanning "
            f"`{feats.get('major_axis_px', 0.0):.1f} × {feats.get('minor_axis_px', 0.0):.1f} px` in the {region}.\n"
            f"- **Contour Geometry**: {margin_interp}\n"
            f"- **Clinical Relevance**: "
            + (
                "Multiple disconnected components warrant full-volume review to distinguish true multifocal disease from an irregular single mass."
                if feats.get("multifocal")
                else "Unifocal geometry supports targeted multi-planar evaluation of adjacent eloquent structures."
            )
        )
    else:
        impression_section = (
            f"Automated analysis of `{scan_name}` classifies the slice as **{cls_label}** with **{conf_tier} "
            f"confidence** (`{conf_pct:.1f}%`).{runner_up_note} No focal lesion mask (`0 px`) was retained after reconciliation."
        )
        morph_section = (
            "- **Parenchymal Integrity**: No hyperintense mass or focal space-occupying contour segmented on this 2D slice.\n"
            "- **Note**: Negative 2D mask output does not exclude subtle or out-of-plane pathology."
        )

    if state.warnings:
        morph_section += "\n- **Pipeline Alerts**: " + " | ".join(state.warnings)

    if state.evidence_snippets:
        ev_lines = []
        for s in state.evidence_snippets[:3]:
            cite_id = s.get("pmcid") or s.get("id", "ref")
            sec = s.get("section") or str(s.get("category", "reference")).replace("_", " ").title()
            txt = str(s.get("text", "")).strip()
            sentences = [part.strip() for part in txt.split(". ") if part.strip()]
            excerpt = ". ".join(sentences[:2]).rstrip(".") + "." if sentences else txt
            ev_lines.append(f"- **[{cite_id} · {sec}]** {excerpt}")
        diff_section = "\n".join(ev_lines)
    else:
        diff_section = (
            "- Normal scan control — tumor differential retrieval skipped."
            if not state.has_tumor
            else "- No external guideline snippets retrieved."
        )

    next_steps_map = {
        "glioma": (
            "- **Multiparametric MRI**: Obtain full-volume pre/post-contrast T1, T2-weighted, T2-FLAIR, DWI/ADC, and MR perfusion to separate enhancing tumor core from edema and exclude abscess or metastasis.\n"
            "- **Specialist Review**: Refer to a multidisciplinary neuro-oncology board to assess safe biopsy or maximal safe resection.\n"
            "- **Molecular Workup**: Pair tissue histopathology with WHO CNS5 molecular profiling (IDH1/2, 1p/19q codeletion, MGMT, ATRX/TERT).\n"
            "- **3D Calibration**: Verify true lesion volume (`mm³`) from source DICOM metadata prior to surgical or RANO tracking."
        ),
        "meningioma": (
            "- **Contrast MRI & Venography**: Obtain gadolinium-enhanced brain MRI (and MRV if near dural venous sinuses) to verify dural tail, CSF cleft, and sinus patency.\n"
            "- **Differential Check**: Correlate margin regularity and bone changes to rule out dural metastasis or solitary fibrous tumor.\n"
            "- **Neurosurgical Triage**: Determine active serial MRI surveillance (small asymptomatic lesions) vs surgical resection or stereotactic radiosurgery.\n"
            "- **3D Calibration**: Confirm physical dimensions (`mm`/`mm²`) from source DICOM spacing."
        ),
        "pituitary": (
            "- **Dedicated Pituitary MRI**: Order thin-slice dynamic contrast-enhanced coronal and sagittal pituitary MRI to evaluate optic chiasm elevation and cavernous sinus invasion.\n"
            "- **Ophthalmologic Exam**: Perform formal automated visual field perimetry if suprasellar extension approaches the optic chiasm.\n"
            "- **Endocrine Panel**: Obtain baseline anterior pituitary hormone labs (prolactin, IGF-1, ACTH/cortisol, TSH/free T4, LH/FSH) with endocrinology review.\n"
            "- **Differential Check**: Distinguish PitNET from craniopharyngioma, Rathke cleft cyst, or tuberculum sellae meningioma."
        ),
        "no_tumor": (
            "- **Clinical Correlation**: If focal neurological deficits, headaches, or visual symptoms persist, obtain a full 3D multiparametric MRI (including T2-FLAIR and DWI).\n"
            "- **Adjacent-Slice Review**: Confirm neighboring slices across the full DICOM series to ensure no small or out-of-plane lesion is missed.\n"
            "- **Routine Documentation**: Record automated negative triage alongside standard clinical radiologist sign-off."
        ),
    }
    next_steps = next_steps_map.get(cls_key, next_steps_map["no_tumor"])

    return (
        f"### Clinical Impression\n"
        f"{impression_section}\n\n"
        f"### Morphological & Imaging Interpretation\n"
        f"{morph_section}\n\n"
        f"### Differential Diagnosis & Literature Context\n"
        f"{diff_section}\n\n"
        f"### Practical Next Steps\n"
        f"{next_steps}\n\n"
        f"### Limitations & Disclaimer\n"
        f"- **Technical Scope**: Evaluated on a single 2D T1-weighted image without DICOM `PixelSpacing`; pixel/percentage metrics do not equate to calibrated 3D volumetry.\n"
        f"> *MedBoard is an academic research prototype for decision-support research only — not a clinical diagnostic tool.*"
    )


def save_report_markdown(
    state: MedBoardState,
    output_dir: str | Path = "outputs/reports",
) -> Path:
    """Save `state.report` as a timestamped Markdown report in `outputs/reports/`."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stem = Path(state.image_path).stem if state.image_path else "medboard_scan"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = out_path / f"{stem}_{timestamp}.md"
    header = (
        f"# MedBoard Preliminary MRI Report\n\n"
        f"- **Generated**: {datetime.now().isoformat(timespec='seconds')}\n"
        f"- **Report Source**: `{state.report_source or 'offline_template'}`\n\n"
        f"---\n\n"
    )
    file_path.write_text(header + (state.report or build_offline_report(state)), encoding="utf-8")
    return file_path


class SynthesisAgent:
    """
    Phase 6 Chief Synthesis Agent wrapping `google-genai` (`gemini-3.8-flash`)
    with automatic offline template fallback.
    """

    def __init__(self, config_path: str = "configs/config.yaml"):
        load_dotenv()
        self.model_name = "gemini-3.5-flash-lite"
        self.fallback_model = "gemini-3.1-flash-lite"
        self.max_output_tokens = 2048
        self.timeout_seconds = 15.0

        cfg_path = Path(config_path)
        if not cfg_path.exists():
            cfg_path = Path(__file__).resolve().parent.parent / "configs" / "config.yaml"
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            llm_cfg = cfg.get("llm", {})
            configured_model = str(llm_cfg.get("model", self.model_name))
            # Upgrade legacy Gemini 2.0/1.5 strings automatically
            if configured_model.startswith(("gemini-2.0", "gemini-1.5")):
                configured_model = "gemini-3.5-flash-lite"
            self.model_name = configured_model
            self.fallback_model = str(llm_cfg.get("fallback_model", self.fallback_model))
            self.max_output_tokens = int(llm_cfg.get("max_output_tokens", 2048))
            self.timeout_seconds = float(llm_cfg.get("timeout_seconds", 15.0))

    def _get_valid_api_key(self) -> Optional[str]:
        key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
        if not key or key == "your_gemini_api_key_here":
            return None
        return key

    def _call_gemini(self, api_key: str, model_name: str, prompt: str) -> str:
        from google import genai
        from google.genai import types

        timeout_ms = int(self.timeout_seconds * 1000)
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        gen_cfg: dict[str, Any] = {"max_output_tokens": self.max_output_tokens}
        if "flash-lite" in model_name:
            gen_cfg["thinking_level"] = "minimal"
        elif "gemini-4" in model_name or "flash" in model_name:
            gen_cfg["thinking_level"] = "low"

        interaction = client.interactions.create(
            model=model_name,
            input=prompt,
            system_instruction=SYSTEM_INSTRUCTION,
            generation_config=gen_cfg,
            store=False,
            timeout=self.timeout_seconds,
        )
        text = (interaction.output_text or "").strip()
        if not text:
            raise RuntimeError("Empty response received from Gemini Interactions API.")
        return text

    def run(self, state: MedBoardState) -> MedBoardState:
        """Generate `state.report` using Gemini if enabled & configured, else offline fallback."""
        if not getattr(state, "include_synthesis", True):
            state.report = ""
            state.report_source = "skipped"
            return state

        api_key = self._get_valid_api_key() if getattr(state, "use_llm", True) else None
        if not api_key:
            state.report = build_offline_report(state)
            state.report_source = "offline_template"
            if getattr(state, "use_llm", True):
                state.warnings.append(
                    "GOOGLE_API_KEY not configured; generated report using deterministic offline clinical template."
                )
            return state

        prompt = build_synthesis_prompt(state)
        candidate_models = [self.model_name]
        if self.fallback_model and self.fallback_model not in candidate_models:
            candidate_models.append(self.fallback_model)

        last_err: Optional[Exception] = None
        for model_name in candidate_models:
            try:
                state.report = self._call_gemini(api_key, model_name, prompt)
                state.report_source = f"gemini:{model_name}"
                return state
            except Exception as e:
                last_err = e

        state.warnings.append(
            f"Gemini synthesis unavailable ({str(last_err)}); fell back to offline clinical template."
        )
        state.report = build_offline_report(state)
        state.report_source = "offline_template"
        return state


_agent_instance: Optional[SynthesisAgent] = None


def synthesis_node(state: MedBoardState) -> MedBoardState:
    """Standard LangGraph-compatible node function for final report synthesis."""
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = SynthesisAgent()
    return _agent_instance.run(state)
