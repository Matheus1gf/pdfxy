#!/usr/bin/env python3
"""Executa o PatternLearner nos exemplos e gera artefatos reutilizáveis."""

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.append(str(ROOT / "microservices" / "ai-service" / "data"))
from pattern_learner import PatternLearner  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("pattern-artifacts")


def main():
    examples_dir = ROOT / "exemplos"
    output_dir = ROOT / "data" / "learned_patterns"
    output_dir.mkdir(parents=True, exist_ok=True)

    learner = PatternLearner(str(examples_dir))
    patterns = learner.analyze_examples()
    rules = learner.generate_key_mapping_rules()

    summary_path = output_dir / "patterns_summary.json"
    summary_path.write_text(json.dumps(patterns, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("✅ patterns_summary salvo em %s", summary_path)

    combined_path = output_dir / "learned_patterns.json"
    combined_path.write_text(json.dumps({"patterns": patterns, "rules": rules}, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("✅ learned_patterns salvo em %s", combined_path)


if __name__ == "__main__":
    main()
