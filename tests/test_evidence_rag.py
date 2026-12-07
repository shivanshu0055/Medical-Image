"""
MedBoard — tests/test_evidence_rag.py
Unit and integration tests for Phase 5 (RAG Knowledge Base, Embedder, EvidenceAgent).
"""

from pathlib import Path
import pytest

from agents.evidence_agent import (
    EvidenceAgent,
    assess_morphology_consistency,
    build_evidence_query,
)
from pipeline import MedBoardState, run_pipeline
from rag.embedder import KnowledgeBaseIndex, load_knowledge_base


def test_knowledge_base_loads_all_classes():
    entries = load_knowledge_base("rag/knowledge_base")
    assert len(entries) >= 100
    types = {e["tumor_type"] for e in entries}
    assert {"glioma", "meningioma", "pituitary", "no_tumor", "general"}.issubset(types)
    assert all("keywords" in e and "guideline_org" in e for e in entries)
    pmc_entries = [e for e in entries if e.get("pmcid")]
    assert len(pmc_entries) >= 100
    assert all(e["url"].startswith("https://pmc.ncbi.nlm.nih.gov/articles/PMC") for e in pmc_entries)


def test_keyword_fallback_retrieval():
    index = KnowledgeBaseIndex()
    results = index._keyword_fallback_query(
        query_text="sellar optic chiasm pituitary adenoma workup",
        tumor_type="pituitary",
        top_k=3,
    )
    assert len(results) == 3
    assert all(r["tumor_type"] in {"pituitary", "general"} for r in results)
    assert any(r["tumor_type"] == "pituitary" for r in results)


def test_chromadb_index_query_filtering():
    index = KnowledgeBaseIndex()
    for t_type in ("glioma", "meningioma", "pituitary", "no_tumor"):
        results = index.query(
            query_text=f"{t_type} brain MRI diagnostic morphology workup differential",
            tumor_type=t_type,
            top_k=3,
        )
        assert len(results) == 3
        assert all(r["tumor_type"] in {t_type, "general"} for r in results)
        assert all(0.0 <= r["score"] <= 1.0 for r in results)
        # Category diversity ensures distinct clinical facets are surfaced
        expected_min_cats = 2 if t_type == "no_tumor" else 3
        assert len({r["category"] for r in results}) >= expected_min_cats


def test_borderline_confidence_query_surfaces_differential():
    agent = EvidenceAgent()
    borderline_state = MedBoardState(
        predicted_class="pituitary",
        classification_confidence=0.68,
        class_probabilities={
            "pituitary": 0.68,
            "meningioma": 0.25,
            "glioma": 0.05,
            "no_tumor": 0.02,
        },
        has_tumor=True,
        tumor_features={"has_lesion": True, "circularity": 0.78, "region_label": "Central / Midline"},
    )
    q = build_evidence_query(borderline_state)
    assert "differential" in q and "meningioma" in q
    out = agent.run(borderline_state)
    assert len(out.evidence_snippets) == 3
    categories = {s["category"] for s in out.evidence_snippets}
    assert "differential_diagnosis" in categories or "clinical_caveat" in categories


def test_morphology_consistency_critic():
    # Irregular meningioma triggers atypical morphology warning & differential query boost
    atypical_meningioma = MedBoardState(
        predicted_class="meningioma",
        classification_confidence=0.92,
        has_tumor=True,
        tumor_features={
            "has_lesion": True,
            "area_px": 1800,
            "circularity": 0.42,
            "solidity": 0.78,
            "multifocal": True,
            "centroid_norm": {"x": 0.35, "y": 0.45},
        },
    )
    boosts = assess_morphology_consistency(atypical_meningioma)
    assert len(boosts) >= 1
    assert any("irregular contour" in w for w in atypical_meningioma.warnings)
    assert any("multifocal" in w for w in atypical_meningioma.warnings)

    # Normal pituitary central sellar lesion produces no anomaly warning
    typical_pituitary = MedBoardState(
        predicted_class="pituitary",
        classification_confidence=0.96,
        has_tumor=True,
        tumor_features={
            "has_lesion": True,
            "area_px": 900,
            "circularity": 0.85,
            "solidity": 0.95,
            "multifocal": False,
            "centroid_norm": {"x": 0.50, "y": 0.52},
        },
    )
    assert assess_morphology_consistency(typical_pituitary) == []
    assert typical_pituitary.warnings == []


def test_evidence_agent_on_mock_states():
    agent = EvidenceAgent()

    glioma_state = MedBoardState(
        predicted_class="glioma",
        classification_confidence=0.96,
        has_tumor=True,
        tumor_features={
            "has_lesion": True,
            "circularity": 0.45,
            "multifocal": True,
            "region_label": "Left Mid-Region (Image Frame)",
            "slice_area_pct": 9.5,
        },
    )
    q = build_evidence_query(glioma_state)
    assert "glioma" in q and "multifocal" in q
    out = agent.run(glioma_state)
    assert not out.errors
    assert len(out.evidence_snippets) == 3
    assert all(s["tumor_type"] in {"glioma", "general"} for s in out.evidence_snippets)

    normal_state = MedBoardState(
        predicted_class="no_tumor",
        classification_confidence=0.99,
        has_tumor=False,
        tumor_features={"has_lesion": False},
    )
    out_norm = agent.run(normal_state)
    assert not out_norm.errors
    assert len(out_norm.evidence_snippets) == 3
    assert all(s["tumor_type"] in {"no_tumor", "general"} for s in out_norm.evidence_snippets)


def test_pipeline_end_to_end_with_rag():
    seg_w = Path("models/segmentation/unet_plusplus_resnet34_brisc.pth")
    clf_w = Path("models/classification/efficientnet_b0_brisc.pth")
    pituitary_img = next(Path("data/raw/classification_task/test/pituitary").glob("*.jpg"), None)

    if not (seg_w.exists() and clf_w.exists() and pituitary_img):
        pytest.skip("Model weights or BRISC test samples not present locally.")

    state = run_pipeline(str(pituitary_img), seg_weights_path=seg_w)
    assert not state.errors, f"Errors: {state.errors}"
    assert state.predicted_class == "pituitary"
    assert len(state.evidence_snippets) == 3
    assert "evidence_rag" in state.stage_timings_ms
