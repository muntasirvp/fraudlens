"""Retrieve the policy sections relevant to an alert (the "R" in RAG).

TF-IDF is deliberate: with six short sections it is fast, offline and easy to
inspect. Swap in embeddings if the playbook grows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib.resources import files

from sklearn.feature_extraction.text import TfidfVectorizer

from .explain import Fact


@dataclass(frozen=True)
class Policy:
    id: str
    title: str
    actions: tuple[str, ...]
    text: str


def load_playbook() -> list[Policy]:
    raw = files("fraudlens").joinpath("playbook.md").read_text(encoding="utf-8")
    pattern = r"^## (P\d+) (.+)\nActions: (.+)\n(.+)$"
    return [
        Policy(pid, title, tuple(a.strip() for a in actions.split(",")), text)
        for pid, title, actions, text in re.findall(pattern, raw, flags=re.M)
    ]


class PolicyRetriever:
    def __init__(self) -> None:
        self.policies = load_playbook()
        self._tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self._matrix = self._tfidf.fit_transform(f"{p.title}. {p.text}" for p in self.policies)

    def search(self, facts: list[Fact], k: int = 3) -> list[Policy]:
        """Rank policies by similarity to each risk-raising fact, weighted by its influence."""
        raising = [f for f in facts if f.contribution > 0] or facts
        similarity = self._tfidf.transform(f.text for f in raising) @ self._matrix.T
        weights = [abs(f.contribution) for f in raising]
        scores = similarity.T @ weights
        ranked = sorted(range(len(self.policies)), key=lambda i: -scores[i])
        return [self.policies[i] for i in ranked[:k]]
