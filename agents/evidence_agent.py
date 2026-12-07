"""
MedBoard — agents/evidence_agent.py
Phase 5: Clinical Evidence Retrieval Agent (RAG / LangGraph Node)

Queries the curated neuro-oncology ChromaDB index using the predicted tumor
category and quantitative morphological descriptors from `MedBoardState` to
populate `state.evidence_snippets`.
"""

from __future__ import annotations

from typing import Any, Optional

from pipeline import MedBoardState
from rag.embedder import KnowledgeBaseIndex


def assess_morphology_consistency(state: MedBoardState) -> list[str]:
    """
    Cross-check Phase 4 morphological geometry against expected traits of the
    predicted tumor class ("RAG Critic"). Appends non-duplicating warnings to
    `state.warnings` for atypical presentations and returns targeted query terms.
    """
    cls_key = (state.predicted_class or "").lower()
    feats: dict[str, Any] = state.tumor_features or {}
    if not state.has_tumor or not feats.get("has_lesion"):
        return []

    notes: list[str] = []
    query_boosts: list[str] = []

    circ = float(feats.get("circularity", 0.0))
    solidity = float(feats.get("solidity", 0.0))
    area_px = int(feats.get("area_px", 0))
    multifocal = bool(feats.get("multifocal", False))
    centroid_norm = feats.get("centroid_norm") or {}
    cx_norm = float(centroid_norm.get("x", 0.5))

    if cls_key == "meningioma":
        if area_px >= 100 and circ > 0.0 and circ < 0.55:
            notes.append(
                f"Morphology check: irregular contour (circularity {circ:.2f}) is atypical for "
                "classic benign meningioma; review higher WHO grade / brain invasion or mimics."
            )
            query_boosts.append("atypical grade 2 brain invasion irregular meningioma differential")
        if multifocal:
            notes.append(
                "Morphology check: multifocal extra-axial components detected; "
                "consider multiple meningiomas vs dural metastases."
            )
            query_boosts.append("multifocal dural metastasis differential")

    elif cls_key == "pituitary":
        if cx_norm < 0.28 or cx_norm > 0.72:
            notes.append(
                f"Morphology check: off-midline centroid (x={cx_norm:.2f}) for predicted pituitary tumor; "
                "verify cavernous/parasellar extension or non-sellar mimic."
            )
            query_boosts.append("parasellar cavernous sinus differential craniopharyngioma meningioma")

    elif cls_key == "glioma":
        if area_px >= 100 and circ >= 0.82 and solidity >= 0.94:
            notes.append(
                f"Morphology check: unusually well-circumscribed contour (circularity {circ:.2f}) "
                "for diffuse glioma; consider circumscribed subtype, metastasis, or abscess."
            )
            query_boosts.append("well-circumscribed metastasis abscess differential DWI")

    for note in notes:
        if note not in state.warnings:
            state.warnings.append(note)

    return query_boosts


def build_evidence_query(
    state: MedBoardState,
    critic_boosts: Optional[list[str]] = None,
) -> str:
    """
    Construct a targeted clinical retrieval query from classification confidence,
    runner-up differentials, morphological descriptors, critic anomalies, and warnings.
    """
    cls_key = (state.predicted_class or "").lower()
    cls_name = (cls_key or "brain MRI").replace("_", " ")
    feats: dict[str, Any] = state.tumor_features or {}
    conf = float(state.classification_confidence or 0.0)
    warnings_text = " ".join(state.warnings or []).lower()

    if cls_name == "no tumor" and not state.has_tumor:
        parts = [
            "normal brain MRI morphology ventricles sulci",
            "single-slice screening limitations non-contrast T1",
        ]
        if conf > 0 and conf < 0.85:
            parts.append("borderline confidence subtle lesion differential")
        if "suppressed" in warnings_text or "disagreement" in warnings_text:
            parts.append("reconciliation borderline review")
        return " ".join(parts)

    parts = [f"{cls_name} brain tumor WHO CNS5 MRI appearance diagnostic workup"]

    if critic_boosts:
        parts.extend(critic_boosts)

    # Borderline confidence or strong runner-up triggers differential diagnosis retrieval
    probs = state.class_probabilities or {}
    sorted_probs = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    if (conf > 0 and conf < 0.80) or (len(sorted_probs) > 1 and sorted_probs[1][1] >= 0.15):
        runner_up = sorted_probs[1][0].replace("_", " ") if len(sorted_probs) > 1 else ""
        parts.append(f"differential diagnosis borderline confidence {runner_up}".strip())

    if "empty mask" in warnings_text or (not state.has_tumor and cls_key != "no_tumor"):
        parts.append("empty mask false negative small lesion low contrast")

    if feats.get("has_lesion"):
        circ = float(feats.get("circularity", 0.0))
        if circ >= 0.72:
            parts.append("well-circumscribed smooth borders high circularity")
        elif circ > 0.0:
            parts.append("irregular infiltrative margins low circularity")

        if feats.get("multifocal"):
            parts.append("multifocal lesions multiple components differential metastasis")

        region = feats.get("region_label")
        if region and region != "None":
            parts.append(f"spatial region {region}")

        area_pct = feats.get("slice_area_pct", 0.0)
        if area_pct >= 8.0:
            parts.append("large lesion mass effect midline shift")

    return " ".join(parts)


class EvidenceAgent:
    """
    Pipeline node that retrieves top-k grounded medical evidence snippets
    from the local ChromaDB knowledge base (running embeddings on CPU).
    """

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.config_path = config_path
        self._index: Optional[KnowledgeBaseIndex] = None

    def _get_index(self) -> KnowledgeBaseIndex:
        if self._index is None:
            self._index = KnowledgeBaseIndex(config_path=self.config_path)
        return self._index

    def run(self, state: MedBoardState) -> MedBoardState:
        """Populate `state.evidence_snippets` using RAG over the curated KB."""
        try:
            index = self._get_index()
            critic_boosts = assess_morphology_consistency(state)
            query_text = build_evidence_query(state, critic_boosts=critic_boosts)
            tumor_type = (state.predicted_class or "").lower() or None
            state.evidence_snippets = index.query(
                query_text=query_text,
                tumor_type=tumor_type,
            )
        except Exception as e:
            state.errors.append(f"[EvidenceAgent] Retrieval error: {str(e)}")
            state.evidence_snippets = []

        return state


_agent_instance: Optional[EvidenceAgent] = None


def evidence_node(state: MedBoardState) -> MedBoardState:
    """Standard LangGraph-compatible node function for clinical RAG retrieval."""
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = EvidenceAgent()
    return _agent_instance.run(state)
