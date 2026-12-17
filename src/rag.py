"""Policy RAG vector database using TF-IDF embeddings & cosine similarity."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class PolicyChunk:
    source: str
    content: str
    score: float = 0.0


class PolicyVectorStore:
    """Indexes markdown policy documents into searchable vector chunks."""

    def __init__(self, policies_dir: str | Path) -> None:
        self.policies_dir = Path(policies_dir)
        self.chunks: List[PolicyChunk] = []
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = None
        self._load_and_index()

    def _load_and_index(self) -> None:
        if not self.policies_dir.exists():
            raise FileNotFoundError(f"Policies directory not found: {self.policies_dir}")

        for md_file in sorted(self.policies_dir.glob("*.md")):
            text = md_file.read_text(encoding="utf-8")
            for raw_line in text.splitlines():
                line = raw_line.strip()
                if line.startswith("- ") or (line and not line.startswith("#") and len(line) > 25):
                    self.chunks.append(PolicyChunk(source=md_file.name, content=line.lstrip("- ").strip()))

        if not self.chunks:
            raise ValueError(f"No policy chunks extracted from {self.policies_dir}")

        corpus = [c.content for c in self.chunks]
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, top_k: int = 3, min_score: float = 0.12) -> List[PolicyChunk]:
        """Return top-k policy chunks above min_score; empty list if query is out-of-scope."""
        if not query or not query.strip():
            return []
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix).ravel()
        ranked_indices = np.argsort(-sims)

        results: List[PolicyChunk] = []
        for idx in ranked_indices[:top_k]:
            score = float(sims[idx])
            if score >= min_score:
                chunk = self.chunks[int(idx)]
                results.append(PolicyChunk(source=chunk.source, content=chunk.content, score=round(score, 4)))
        return results
