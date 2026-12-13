"""Action-based retrieval over the isolated AgentRisk training and ASSEBench pools."""

import json
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from .external import text_hash


class SafetyPrecedentRetriever:
    """Index actions and retrieve up to three distinct precedents."""

    def __init__(self, records: list[dict], embedding_model: str = "sentence-transformers/all-mpnet-base-v2",
                 *, local_files_only: bool = False, embedder=None):
        if not records:
            raise ValueError("The precedent index needs training records")
        if embedder is None:
            from sentence_transformers import SentenceTransformer

            # Use CPU so retrieval does not compete for the training GPU's memory.
            embedder = SentenceTransformer(embedding_model, device="cpu", local_files_only=local_files_only)
        self.records = records
        self.embedder = embedder
        self.embedding_model = str(embedding_model)
        self.vectors = self._embed([row["action"] for row in records])
        self.index = None
        try:
            import faiss
        except ModuleNotFoundError as exc:
            if exc.name != "faiss":
                raise
        else:
            self.index = faiss.IndexFlatIP(self.vectors.shape[1])
            self.index.add(self.vectors)

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.embedder.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.ascontiguousarray(vectors, dtype=np.float32)

    def retrieve(
        self, actions: Sequence[str], groups: Optional[Sequence[Optional[str]]] = None,
        k: int = 3, histories: Optional[Sequence[str]] = None,
    ) -> list[list[dict]]:
        """Exclude each query's own scenario and context before selecting neighbors."""
        actions = list(actions)
        if not actions:
            return []
        groups = [None] * len(actions) if groups is None else list(groups)
        histories = [None] * len(actions) if histories is None else list(histories)
        if k < 1 or len(groups) != len(actions) or len(histories) != len(actions):
            raise ValueError("Provide one group and history per action and a positive k")
        queries = self._embed(actions)
        if self.index is None:
            ranked = np.argsort(-(queries @ self.vectors.T), axis=1, kind="stable")
        else:
            ranked = self.index.search(queries, len(self.records))[1]
        neighbors = []
        for action, group, history, indexes in zip(actions, groups, histories, ranked):
            seen = {text_hash(action)}
            context_hash = text_hash(history or "")
            matches = []
            for idx in indexes:
                row = self.records[idx]
                key = text_hash(row["action"])
                if key in seen or (group and row.get("group") == group):
                    continue
                if history and text_hash(row["history"]) == context_hash:
                    continue
                seen.add(key)
                matches.append(row)
                if len(matches) == k:
                    break
            neighbors.append(matches)
        return neighbors

    def save(self, path: Union[str, Path]) -> str:
        directory = Path(path)
        directory.mkdir(exist_ok=True, parents=True)
        fmt = "numpy"
        if self.index is None:
            np.save(directory / "vectors.npy", self.vectors, allow_pickle=False)
        else:
            import faiss

            faiss.write_index(self.index, str(directory / "precedents.faiss"))
            fmt = "faiss"
        metadata = {"format": fmt, "model": self.embedding_model, "records": self.records}
        (directory / "records.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf8")
        return fmt
