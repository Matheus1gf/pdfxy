#!/usr/bin/env python3
"""Carregamento dos artefatos produzidos pelo PatternLearner."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Optional


class PatternRepository:
    """Exponde regras de mapeamento aprendidas a partir dos exemplos."""

    DEFAULT_PATH = Path("data/learned_patterns/learned_patterns.json")

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else self.DEFAULT_PATH
        self.patterns: Dict = {}
        self.rules: Dict = {}
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        if not self.path.exists():
            # Tentar fallback para summary simples
            summary = self.path.parent / "patterns_summary.json"
            if summary.exists():
                self.patterns = json.loads(summary.read_text(encoding="utf-8"))
            return
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.patterns = data.get("patterns", {})
        self.rules = data.get("rules", {})
        self._loaded = True

    # ------------------------------------------------------------------
    def map_context(self, context: str = "", field_type: str = "") -> Optional[str]:
        self.load()
        context = (context or "").lower()
        normalized_context = re.sub(r"[^\w\s]", " ", context).strip()

        # Regras diretas (context -> chave)
        for raw_context, key in self.rules.get("context_to_key", {}).items():
            if raw_context in normalized_context:
                return key

        # Padrões comuns (ex.: "titular" -> prefixo "tit.")
        for token, prefix in self.rules.get("common_patterns", {}).items():
            if token in normalized_context:
                return prefix if prefix.endswith(".") else f"{prefix}"

        # Fallback por tipo de campo inferido
        clean_field = (field_type or "").lower()
        clean_field = clean_field.replace("field_", "").replace("field", "").strip()
        if clean_field:
            mapping = self.rules.get("field_type_mapping", {})
            for candidate, key in mapping.items():
                if candidate in clean_field:
                    return key

        return None


__all__ = ["PatternRepository"]
