#!/usr/bin/env python3
"""Utilitários para carregar/validar as variáveis de estatísticas."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set


@dataclass
class VariableEntry:
    name: str
    category: Optional[str] = None
    occurrences: Optional[int] = None


class VariablesRepository:
    """Carrega as variáveis a partir do JSON gerado de estatísticas."""

    DEFAULT_JSON = Path("todas_variaveis.json")
    DEFAULT_TXT = Path("estatisticas_variaveis.txt")

    def __init__(self, json_path: Optional[Path] = None, txt_path: Optional[Path] = None):
        self.json_path = Path(json_path) if json_path else None
        self.txt_path = Path(txt_path) if txt_path else None
        self._variables: Set[str] = set()
        self._by_category: Dict[str, List[str]] = {}
        self._top_occurrences: Dict[str, int] = {}

    # --- public API -----------------------------------------------------
    def load(self) -> Set[str]:
        if self.json_path and self.json_path.exists():
            self._load_from_json(self.json_path)
        elif self.DEFAULT_JSON.exists():
            self._load_from_json(self.DEFAULT_JSON)
        else:
            self._fallback_parse_txt(self.txt_path or self.DEFAULT_TXT)
        return self._variables

    @property
    def variables(self) -> Set[str]:
        return self._variables

    def is_valid(self, variable: str) -> bool:
        return variable in self._variables

    def by_category(self, category: str) -> List[str]:
        return self._by_category.get(category.lower(), [])

    def search(self, text: str, limit: int = 10) -> List[VariableEntry]:
        if not text:
            return []
        text_words = self._normalize_text(text)
        matches: List[VariableEntry] = []
        for var in self._variables:
            parts = set(re.findall(r"[\w]+", var.lower()))
            if text_words & parts:
                matches.append(VariableEntry(name=var))
        matches.sort(key=lambda v: (-self._score(v.name, text_words)))
        return matches[:limit]

    # --- internal helpers -----------------------------------------------
    def _load_from_json(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        details = data.get("details", {})
        for category, variables in details.items():
            normalized_category = category.lower()
            self._by_category.setdefault(normalized_category, [])
            for var in variables:
                self._variables.add(var)
                self._by_category[normalized_category].append(var)
        for entry in data.get("top_variables", []):
            self._top_occurrences[entry["variable"]] = entry.get("occurrences", 0)

    def _fallback_parse_txt(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Não foi possível localizar {path}")
        lines = path.read_text(encoding="utf-8").splitlines()
        in_details = False
        current_category = None
        for raw in lines:
            line = raw.strip()
            if not line:
                continue
            if "DETALHES POR CATEGORIA" in line:
                in_details = True
                continue
            if not in_details:
                continue
            if line.endswith(":") and not line.startswith("-"):
                current_category = line.rstrip(":").rstrip(".").lower()
                self._by_category.setdefault(current_category, [])
                continue
            if line.startswith("- "):
                variable = line[2:].strip()
                self._variables.add(variable)
                if current_category:
                    self._by_category[current_category].append(variable)

    def _score(self, variable: str, text_words: Set[str]) -> float:
        var_words = set(re.findall(r"[\w]+", variable.lower()))
        overlap = len(text_words & var_words)
        base = overlap / max(len(var_words), 1)
        if variable in self._top_occurrences:
            base += 0.1
        return base

    def _normalize_text(self, text: str) -> Set[str]:
        tokens = set(re.findall(r"[\w]+", text.lower()))
        normalized = set(tokens)
        replacements = {
            "titular": "tit",
            "titulares": "tit",
            "empresa": "empresa",
            "dependente": "dep",
            "dependentes": "dep",
        }
        for token, alias in replacements.items():
            if token in tokens:
                normalized.add(alias)
        return normalized


__all__ = ["VariablesRepository", "VariableEntry"]
