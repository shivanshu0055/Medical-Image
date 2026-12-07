"""
MedBoard — pipeline.py
End-to-end LangGraph pipeline orchestrator for MedBoard agents.

Executes the full diagnostic graph on a single MRI image:
  1. Segmentation Agent (ResNet-34 U-Net++ / U-Net lesion mask localization)
  2. Classification Agent (EfficientNet-B0 4-class tumor typing)
  3. Perception Reconciliation & Artifact Cleanup
  4. Conditional Morphological Feature Extraction (when lesion is present)
  5. Clinical Evidence Retrieval (ChromaDB + CPU-pinned MiniLM RAG)
  6. Chief Synthesis Agent (Gemini 3.8 Flash with offline clinical fallback)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import time
from typing import Any, Optional, TypedDict
import numpy as np

from langgraph.graph import END, StateGraph

from modules.feature_extractor import _empty_features, clean_binary_mask, to_binary_mask_2d


# ─── Shared State Schema ──────────────────────────────────────
@dataclass
class MedBoardState:
    """
    Shared state passed between all LangGraph agents.
    Implements dict-like item access (__getitem__, __setitem__, get)
    for seamless compatibility across LangGraph and custom agents.
    """

    # Input
    image_path: str = ""

    # Phase 1 — Preprocessing output
    preprocessed_image: Optional[np.ndarray] = None   # (C, H, W) float32

    # Phase 2 — Segmentation output
    tumor_mask: Optional[np.ndarray] = None            # (H, W) or (1, H, W) binary
    has_tumor: bool = False
    segmentation_confidence: float = 0.0
    seg_error: Optional[str] = None

    # Phase 3 — Classification output
    predicted_class: str = ""
    classification_confidence: float = 0.0
    class_probabilities: dict[str, float] = field(default_factory=dict)
    clf_error: Optional[str] = None

    # Phase 4 — Feature extraction output
    tumor_features: dict[str, Any] = field(default_factory=dict)

    # Phase 5 — Evidence / RAG output
    evidence_snippets: list[dict[str, Any]] = field(default_factory=list)

    # Phase 6 — Chief synthesis output
    report: str = ""
    report_source: str = ""

    # Runtime options
    include_synthesis: bool = True
    use_llm: bool = True

    # Pipeline metadata
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stage_timings_ms: dict[str, float] = field(default_factory=dict)

    # Dict-like interface for LangGraph compatibility
    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


class MedBoardGraphState(TypedDict, total=False):
    """TypedDict state schema used by LangGraph's StateGraph."""
    image_path: str
    preprocessed_image: Optional[np.ndarray]
    tumor_mask: Optional[np.ndarray]
    has_tumor: bool
    segmentation_confidence: float
    seg_error: Optional[str]
    predicted_class: str
    classification_confidence: float
    class_probabilities: dict[str, float]
    clf_error: Optional[str]
    tumor_features: dict[str, Any]
    evidence_snippets: list[dict[str, Any]]
    report: str
    report_source: str
    include_synthesis: bool
    use_llm: bool
    errors: list[str]
    warnings: list[str]
    stage_timings_ms: dict[str, float]
    _config_path: str
    _seg_weights_path: Optional[str]


# Agent cache to keep inference fast
_seg_agents: dict[str, Any] = {}
_clf_agent = None
_feat_agent = None
_evidence_agent = None
_synthesis_agent = None
_compiled_graph = None


def get_segmentation_agent(weights_path: str | Path | None = None, config_path: str = "configs/config.yaml"):
    global _seg_agents
    cache_key = str(weights_path) if weights_path else "default"
    if cache_key not in _seg_agents:
        from agents.segmentation_agent import SegmentationAgent
        _seg_agents[cache_key] = SegmentationAgent(config_path=config_path, weights_path=weights_path)
    return _seg_agents[cache_key]


def get_classification_agent(config_path: str = "configs/config.yaml"):
    global _clf_agent
    if _clf_agent is None:
        from agents.classification_agent import ClassificationAgent
        _clf_agent = ClassificationAgent(config_path=config_path)
    return _clf_agent


def get_feature_extraction_agent(config_path: str = "configs/config.yaml"):
    global _feat_agent
    if _feat_agent is None:
        from agents.feature_extraction_agent import FeatureExtractionAgent
        _feat_agent = FeatureExtractionAgent(config_path=config_path)
    return _feat_agent


def get_evidence_agent(config_path: str = "configs/config.yaml"):
    global _evidence_agent
    if _evidence_agent is None:
        from agents.evidence_agent import EvidenceAgent
        _evidence_agent = EvidenceAgent(config_path=config_path)
    return _evidence_agent


def get_synthesis_agent(config_path: str = "configs/config.yaml"):
    global _synthesis_agent
    if _synthesis_agent is None:
        from agents.synthesis_agent import SynthesisAgent
        _synthesis_agent = SynthesisAgent(config_path=config_path)
    return _synthesis_agent


def reconcile_perception(
    state: MedBoardState,
    min_component_px: int = 20,
    no_tumor_override_conf: float = 0.70,
) -> MedBoardState:
    """
    Clean isolated segmentation speckles and reconcile classifier vs segmenter
    disagreements so downstream feature extraction, RAG, and reporting stay consistent.
    """
    if state.tumor_mask is not None:
        raw_mask = to_binary_mask_2d(state.tumor_mask)
        cleaned_mask = clean_binary_mask(raw_mask, min_component_px=min_component_px)
        removed_px = int(np.count_nonzero(raw_mask) - np.count_nonzero(cleaned_mask))
        if removed_px > 0:
            state.warnings.append(
                f"Removed {removed_px} isolated segmentation artifact pixel(s) (<{min_component_px} px)."
            )
        state.tumor_mask = cleaned_mask
        mask_pixels = int(np.count_nonzero(cleaned_mask))
        total_pixels = cleaned_mask.size
    else:
        mask_pixels = 0
        total_pixels = 256 * 256

    cls_key = (state.predicted_class or "").lower()

    if cls_key == "no_tumor":
        if mask_pixels > 0 and state.classification_confidence >= no_tumor_override_conf:
            state.warnings.append(
                f"Classifier predicted 'no_tumor' ({state.classification_confidence:.1%} confidence); "
                f"suppressed {mask_pixels} residual mask pixel(s) for downstream analysis."
            )
            state.tumor_mask = np.zeros_like(state.tumor_mask, dtype=np.uint8)
            state.has_tumor = False
            state.segmentation_confidence = 0.0
        elif mask_pixels > 0:
            state.warnings.append(
                f"Classifier predicted 'no_tumor' with moderate confidence "
                f"({state.classification_confidence:.1%}), while segmentation detected {mask_pixels} lesion pixel(s). "
                "Manual clinician review recommended."
            )
            state.has_tumor = True
            state.segmentation_confidence = round((mask_pixels / total_pixels) * 100.0, 2)
        else:
            state.has_tumor = False
            state.segmentation_confidence = 0.0
    else:
        if mask_pixels > 0:
            state.has_tumor = True
            state.segmentation_confidence = round((mask_pixels / total_pixels) * 100.0, 2)
        else:
            state.has_tumor = False
            state.segmentation_confidence = 0.0
            if cls_key:
                state.warnings.append(
                    f"Classifier predicted '{state.predicted_class}' ({state.classification_confidence:.1%}), "
                    "but segmentation produced an empty mask after cleanup; morphological metrics are unavailable."
                )

    if not state.has_tumor:
        state.tumor_features = _empty_features(
            height=state.tumor_mask.shape[0] if state.tumor_mask is not None else 256,
            width=state.tumor_mask.shape[1] if state.tumor_mask is not None else 256,
            has_brain_ref=bool(state.image_path),
        )
        state.evidence_snippets = []

    return state


def _dict_to_state(data: MedBoardGraphState) -> MedBoardState:
    valid_fields = MedBoardState.__dataclass_fields__.keys()
    kwargs = {k: data[k] for k in valid_fields if k in data}
    return MedBoardState(**kwargs)


def _state_to_updates(state: MedBoardState) -> dict[str, Any]:
    return asdict(state)


def _node_segmentation(graph_state: MedBoardGraphState) -> dict[str, Any]:
    state = _dict_to_state(graph_state)
    cfg_path = graph_state.get("_config_path", "configs/config.yaml")
    seg_w = graph_state.get("_seg_weights_path")
    t0 = time.perf_counter()
    try:
        state = get_segmentation_agent(weights_path=seg_w, config_path=cfg_path).run(state)
    except Exception as e:
        state.errors.append(f"[Segmentation] Error: {str(e)}")
    state.stage_timings_ms["segmentation"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return _state_to_updates(state)


def _node_classification(graph_state: MedBoardGraphState) -> dict[str, Any]:
    state = _dict_to_state(graph_state)
    cfg_path = graph_state.get("_config_path", "configs/config.yaml")
    t0 = time.perf_counter()
    try:
        state = get_classification_agent(config_path=cfg_path).run(state)
    except Exception as e:
        state.errors.append(f"[Classification] Error: {str(e)}")
    state.stage_timings_ms["classification"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return _state_to_updates(state)


def _node_reconcile(graph_state: MedBoardGraphState) -> dict[str, Any]:
    state = _dict_to_state(graph_state)
    t0 = time.perf_counter()
    state = reconcile_perception(state)
    state.stage_timings_ms["reconciliation"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return _state_to_updates(state)


def _route_after_reconcile(graph_state: MedBoardGraphState) -> str:
    if graph_state.get("has_tumor"):
        return "feature_extraction"
    return "synthesis" if graph_state.get("include_synthesis", True) else END


def _node_feature_extraction(graph_state: MedBoardGraphState) -> dict[str, Any]:
    state = _dict_to_state(graph_state)
    cfg_path = graph_state.get("_config_path", "configs/config.yaml")
    t0 = time.perf_counter()
    try:
        state = get_feature_extraction_agent(config_path=cfg_path).run(state)
    except Exception as e:
        state.errors.append(f"[FeatureExtraction] Error: {str(e)}")
    state.stage_timings_ms["feature_extraction"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return _state_to_updates(state)


def _node_evidence_rag(graph_state: MedBoardGraphState) -> dict[str, Any]:
    state = _dict_to_state(graph_state)
    cfg_path = graph_state.get("_config_path", "configs/config.yaml")
    t0 = time.perf_counter()
    try:
        state = get_evidence_agent(config_path=cfg_path).run(state)
    except Exception as e:
        state.errors.append(f"[EvidenceRAG] Error: {str(e)}")
    state.stage_timings_ms["evidence_rag"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return _state_to_updates(state)


def _route_after_rag(graph_state: MedBoardGraphState) -> str:
    return "synthesis" if graph_state.get("include_synthesis", True) else END


def _node_synthesis(graph_state: MedBoardGraphState) -> dict[str, Any]:
    state = _dict_to_state(graph_state)
    cfg_path = graph_state.get("_config_path", "configs/config.yaml")
    t0 = time.perf_counter()
    try:
        state = get_synthesis_agent(config_path=cfg_path).run(state)
    except Exception as e:
        state.errors.append(f"[Synthesis] Error: {str(e)}")
    state.stage_timings_ms["synthesis"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return _state_to_updates(state)


def build_medboard_graph():
    """Compile and cache the LangGraph StateGraph for MedBoard."""
    global _compiled_graph
    if _compiled_graph is not None:
        return _compiled_graph

    graph = StateGraph(MedBoardGraphState)
    graph.add_node("segmentation", _node_segmentation)
    graph.add_node("classification", _node_classification)
    graph.add_node("reconcile", _node_reconcile)
    graph.add_node("feature_extraction", _node_feature_extraction)
    graph.add_node("evidence_rag", _node_evidence_rag)
    graph.add_node("synthesis", _node_synthesis)

    graph.set_entry_point("segmentation")
    graph.add_edge("segmentation", "classification")
    graph.add_edge("classification", "reconcile")
    graph.add_conditional_edges(
        "reconcile",
        _route_after_reconcile,
        {
            "feature_extraction": "feature_extraction",
            "synthesis": "synthesis",
            END: END,
        },
    )
    graph.add_edge("feature_extraction", "evidence_rag")
    graph.add_conditional_edges(
        "evidence_rag",
        _route_after_rag,
        {
            "synthesis": "synthesis",
            END: END,
        },
    )
    graph.add_edge("synthesis", END)

    _compiled_graph = graph.compile()
    return _compiled_graph


def run_pipeline(
    image_path: str,
    seg_weights_path: str | Path | None = None,
    config_path: str = "configs/config.yaml",
    include_synthesis: bool = True,
    use_llm: bool = True,
) -> MedBoardState:
    """
    Run the full MedBoard LangGraph diagnostic pipeline on an input MRI image.

    Args:
        image_path: Path to the input MRI image (.jpg or .png).
        seg_weights_path: Optional path to custom segmentation weights checkpoint.
        config_path: Path to config.yaml.
        include_synthesis: Whether to generate the preliminary report (Phase 6).
        use_llm: Whether to call Gemini when GOOGLE_API_KEY is set (else offline template).

    Returns:
        MedBoardState populated with segmentation, classification, morphological
        features, RAG evidence, and preliminary report outputs.
    """
    initial_state = MedBoardState(
        image_path=str(image_path),
        include_synthesis=include_synthesis,
        use_llm=use_llm,
    )

    if not Path(image_path).exists():
        initial_state.errors.append(f"Image not found at path: {image_path}")
        return initial_state

    graph = build_medboard_graph()
    graph_input: MedBoardGraphState = {
        **asdict(initial_state),
        "_config_path": config_path,
        "_seg_weights_path": str(seg_weights_path) if seg_weights_path else None,
    }
    final_dict = graph.invoke(graph_input)
    return _dict_to_state(final_dict)


if __name__ == "__main__":
    print("MedBoard pipeline loaded.")
    print("State fields:", list(MedBoardState.__dataclass_fields__.keys()))
