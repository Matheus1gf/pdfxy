#!/usr/bin/env python3
"""Classificador semântico baseado na ontologia de variáveis."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from variables import VariablesRepository


class SemanticClassifier:
    """Mapeia textos/labels para variáveis válidas usando TF-IDF."""

    def __init__(self, variables_repo: Optional[VariablesRepository] = None):
        self.repo = variables_repo or VariablesRepository()
        self.repo.load()
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._matrix = None
        self._variable_list: List[str] = []
        self._fit()

    def classify(self, text: str = "", field_hint: str = "") -> Optional[str]:
        if not self._vectorizer or not self._variable_list:
            return None
        combined = " ".join(filter(None, [text or "", field_hint or ""])).strip()
        if not combined:
            return None
        normalized = self._normalize(combined)
        vector = self._vectorizer.transform([normalized])
        scores = cosine_similarity(vector, self._matrix)[0]
        if scores.size == 0:
            return None
        best_idx = scores.argmax()
        if scores[best_idx] < 0.05:
            return None
        return self._variable_list[best_idx]

    # ------------------------------------------------------------------
    def _fit(self):
        variables = sorted(self.repo.variables)
        if not variables:
            return
        corpus = [self._expand_variable(var) for var in variables]
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self._matrix = self._vectorizer.fit_transform(corpus)
        self._variable_list = variables

    def _expand_variable(self, variable: str) -> str:
        clean = variable.replace('.', ' ').replace('_', ' ')
        return f"{variable} {clean}"

    def _normalize(self, text: str) -> str:
        return re.sub(r"[^\w\s]", " ", text.lower())


__all__ = ["SemanticClassifier"]
