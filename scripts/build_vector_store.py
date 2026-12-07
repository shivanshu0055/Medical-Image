"""
MedBoard — scripts/build_vector_store.py
Offline helper to build (or rebuild) the ChromaDB vector store in `rag/vector_store/`
from `rag/knowledge_base/*.json`.

Run once after editing the knowledge base:
    python scripts/build_vector_store.py --rebuild
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.embedder import KnowledgeBaseIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MedBoard ChromaDB vector store.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Drop existing collection and rebuild from JSON knowledge base.",
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to central config.yaml.",
    )
    args = parser.parse_args()

    index = KnowledgeBaseIndex(config_path=args.config)
    count = index.build_index(force_rebuild=args.rebuild)
    print(
        f"[build_vector_store] Indexed {count} entries into '{index.vector_store_path}' "
        f"(collection='{index.collection_name}', model='{index.embedding_model_name}', device='cpu')."
    )


if __name__ == "__main__":
    main()
