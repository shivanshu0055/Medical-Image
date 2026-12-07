"""
MedBoard — agents/feature_extraction_agent.py
Phase 4: Morphological Feature Extraction Agent (LangGraph Node)

Wraps modules/feature_extractor.py as a pipeline / LangGraph node that
populates `state.tumor_features` from `state.tumor_mask` and `state.image_path`.
"""

from __future__ import annotations

from typing import Optional
import yaml

from modules.feature_extractor import _empty_features, extract_tumor_features
from pipeline import MedBoardState


class FeatureExtractionAgent:
    """
    Pipeline node that extracts quantitative morphological and spatial features
    from the predicted tumor segmentation mask.
    """

    def __init__(
        self,
        config_path: str = "configs/config.yaml",
        min_component_px: int = 20,
    ):
        self.min_component_px = min_component_px
        self.image_size_seg = 256
        try:
            with open(config_path, "r") as f:
                cfg = yaml.safe_load(f) or {}
            self.image_size_seg = int(
                cfg.get("preprocessing", {}).get("image_size_seg", 256)
            )
        except FileNotFoundError:
            pass

    def run(self, state: MedBoardState) -> MedBoardState:
        """
        Compute morphological features when a tumor mask is present, or populate
        a consistent zeroed feature dictionary when no lesion is present.
        """
        try:
            if state.tumor_mask is None or not state.has_tumor:
                state.tumor_features = _empty_features(
                    height=self.image_size_seg,
                    width=self.image_size_seg,
                    has_brain_ref=bool(state.image_path),
                )
                return state

            state.tumor_features = extract_tumor_features(
                tumor_mask=state.tumor_mask,
                image_path=state.image_path or None,
                min_component_px=self.min_component_px,
            )
        except Exception as e:
            state.errors.append(f"[FeatureExtractionAgent] Error: {str(e)}")
            state.tumor_features = _empty_features(
                height=self.image_size_seg,
                width=self.image_size_seg,
                has_brain_ref=False,
            )

        return state


_agent_instance: Optional[FeatureExtractionAgent] = None


def feature_extraction_node(state: MedBoardState) -> MedBoardState:
    """Standard LangGraph-compatible node function for morphological extraction."""
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = FeatureExtractionAgent()
    return _agent_instance.run(state)
