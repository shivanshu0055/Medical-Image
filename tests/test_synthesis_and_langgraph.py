"""
MedBoard — tests/test_synthesis_and_langgraph.py
Unit and integration tests for Phase 6 (SynthesisAgent + offline fallback)
and LangGraph StateGraph conditional orchestration.
"""

from pathlib import Path
from types import SimpleNamespace
import pytest

from agents.synthesis_agent import (
    SynthesisAgent,
    build_offline_report,
    build_synthesis_prompt,
    save_report_markdown,
)
from pipeline import MedBoardState, run_pipeline


def _sample_glioma_state() -> MedBoardState:
    return MedBoardState(
        image_path="data/samples/test_glioma.jpg",
        predicted_class="glioma",
        classification_confidence=0.97,
        class_probabilities={
            "glioma": 0.97,
            "meningioma": 0.02,
            "pituitary": 0.005,
            "no_tumor": 0.005,
        },
        has_tumor=True,
        tumor_features={
            "has_lesion": True,
            "num_components": 1,
            "multifocal": False,
            "area_px": 2400,
            "slice_area_pct": 3.66,
            "brain_area_pct": 6.42,
            "major_axis_px": 62.4,
            "minor_axis_px": 49.1,
            "circularity": 0.64,
            "solidity": 0.89,
            "eccentricity": 0.61,
            "region_label": "Left Mid-Region (Image Frame)",
            "bounding_box": {"x": 50, "y": 90, "width": 60, "height": 50},
        },
        evidence_snippets=[
            {
                "id": "glioma_who_cns5",
                "title": "WHO CNS5 Diffuse Glioma Classification",
                "source": "WHO CNS5 (2021)",
                "text": "Gliomas are primary intra-axial brain neoplasms.",
            }
        ],
    )


def test_offline_report_and_prompt_structure():
    state = _sample_glioma_state()
    prompt = build_synthesis_prompt(state)
    assert "Glioma" in prompt
    assert "glioma_who_cns5" in prompt
    assert "2400 px" in prompt

    report = build_offline_report(state)
    for heading in (
        "### Clinical Impression",
        "### Morphological & Imaging Interpretation",
        "### Differential Diagnosis & Literature Context",
        "### Practical Next Steps",
        "### Limitations & Disclaimer",
    ):
        assert heading in report
    assert "glioma_who_cns5" in report


def test_synthesis_agent_offline_and_skip_modes(monkeypatch):
    agent = SynthesisAgent()
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    state = _sample_glioma_state()
    state.use_llm = True
    out = agent.run(state)
    assert out.report_source == "offline_template"
    assert "### Clinical Impression" in out.report
    assert any("GOOGLE_API_KEY" in w for w in out.warnings)

    state_skip = _sample_glioma_state()
    state_skip.include_synthesis = False
    out_skip = agent.run(state_skip)
    assert out_skip.report == ""
    assert out_skip.report_source == "skipped"


def test_synthesis_agent_with_mocked_genai(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-valid-key-123")

    captured = {}

    class FakeInteractions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(output_text="### 1. Scan Overview\nMock Gemini Report")

    class FakeClient:
        def __init__(self, api_key=None, **kwargs):
            captured["api_key"] = api_key
            self.interactions = FakeInteractions()

    import google.genai as real_genai
    monkeypatch.setattr(real_genai, "Client", FakeClient)

    agent = SynthesisAgent()
    out = agent.run(_sample_glioma_state())
    assert out.report_source == "gemini:gemini-3.5-flash-lite"
    assert "Mock Gemini Report" in out.report
    assert captured["model"] == "gemini-3.5-flash-lite"
    assert captured["store"] is False


def test_save_report_markdown(tmp_path):
    state = _sample_glioma_state()
    state.report = build_offline_report(state)
    state.report_source = "offline_template"

    saved = save_report_markdown(state, output_dir=tmp_path)
    assert saved.exists()
    content = saved.read_text(encoding="utf-8")
    assert "MedBoard Preliminary MRI Report" in content
    assert "offline_template" in content


def test_langgraph_pipeline_conditional_routing_real_samples():
    seg_w = Path("models/segmentation/unet_plusplus_resnet34_brisc.pth")
    clf_w = Path("models/classification/efficientnet_b0_brisc.pth")
    meningioma_img = next(Path("data/raw/classification_task/test/meningioma").glob("*.jpg"), None)
    normal_img = next(Path("data/raw/classification_task/test/no_tumor").glob("*.jpg"), None)

    if not (seg_w.exists() and clf_w.exists() and meningioma_img and normal_img):
        pytest.skip("Model weights or BRISC test samples not present locally.")

    # Tumor path: feature_extraction node MUST execute
    state_m = run_pipeline(str(meningioma_img), seg_weights_path=seg_w, use_llm=False)
    assert not state_m.errors, f"Errors: {state_m.errors}"
    assert state_m.predicted_class == "meningioma"
    assert state_m.has_tumor is True
    assert "feature_extraction" in state_m.stage_timings_ms
    assert "evidence_rag" in state_m.stage_timings_ms
    assert "synthesis" in state_m.stage_timings_ms
    assert state_m.report_source == "offline_template"
    assert "Meningioma" in state_m.report

    # Normal path: conditional LangGraph edge skips both feature_extraction and evidence_rag
    state_n = run_pipeline(str(normal_img), seg_weights_path=seg_w, use_llm=False)
    assert not state_n.errors, f"Errors: {state_n.errors}"
    assert state_n.predicted_class == "no_tumor"
    assert state_n.has_tumor is False
    assert "feature_extraction" not in state_n.stage_timings_ms
    assert "evidence_rag" not in state_n.stage_timings_ms
    assert state_n.evidence_snippets == []
    assert state_n.tumor_features.get("has_lesion") is False
    assert state_n.report_source == "offline_template"
