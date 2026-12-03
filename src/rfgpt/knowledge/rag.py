"""Minimal retrieval-augmented knowledge base.

Paper Section III-C: the LLM is grounded by "retrieved passages from an RF
threat-signal knowledge base exposed through query_rf_knowledge," reusing a RAG
index of RF technical literature.

This is a dependency-light TF-IDF retriever over markdown/text files so the tool
works out of the box. Swap in a vector store (e.g. Chroma + sentence embeddings)
for production; the `query` interface stays the same.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

_WORD = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _split_passages(text: str, max_words: int = 120) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    passages = []
    for p in paras:
        words = p.split()
        if len(words) <= max_words:
            passages.append(p)
        else:
            for i in range(0, len(words), max_words):
                passages.append(" ".join(words[i : i + max_words]))
    return passages


class KnowledgeBase:
    def __init__(self, passages: list[tuple[str, str]]):
        # passages: list of (source, text)
        self.sources = [s for s, _ in passages]
        self.texts = [t for _, t in passages]
        self._docs = [Counter(_tokenize(t)) for t in self.texts]
        self._df = Counter()
        for d in self._docs:
            self._df.update(d.keys())
        self._n = max(1, len(self._docs))

    @classmethod
    def from_directory(cls, directory: str, patterns=("*.md", "*.txt")) -> "KnowledgeBase":
        passages: list[tuple[str, str]] = []
        root = Path(directory)
        if root.exists():
            for pat in patterns:
                for path in sorted(root.rglob(pat)):
                    text = path.read_text(encoding="utf-8", errors="ignore")
                    for passage in _split_passages(text):
                        passages.append((str(path.name), passage))
        if not passages:
            passages = [("empty", "The knowledge base is empty. Add markdown files "
                                   "to the docs/ directory to populate it.")]
        return cls(passages)

    def _idf(self, term: str) -> float:
        return math.log((self._n + 1) / (self._df.get(term, 0) + 1)) + 1.0

    def query(self, question: str, top_k: int = 3) -> dict:
        q_terms = _tokenize(question)
        scores = []
        for i, doc in enumerate(self._docs):
            length = sum(doc.values()) or 1
            score = 0.0
            for term in q_terms:
                tf = doc.get(term, 0) / length
                score += tf * self._idf(term)
            scores.append(score)

        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits = [i for i in order[:top_k] if scores[i] > 0]
        if not hits:
            return {"answer": "No relevant passage found in the knowledge base.",
                    "citations": []}

        citations = [{"source": self.sources[i], "passage": self.texts[i],
                      "score": round(scores[i], 4)} for i in hits]
        answer = ("Most relevant passage: " + self.texts[hits[0]][:400])
        return {"answer": answer, "citations": citations}
