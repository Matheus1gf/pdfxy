#!/usr/bin/env python3
"""Converte estatisticas_variaveis.txt em todas_variaveis.json."""

from pathlib import Path
import json

def parse_stats(lines):
    result = {"metadata": {}, "top_variables": [], "categories": [], "details": {}}
    state = None
    current_category = None
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("Total de variáveis únicas"):
            result["metadata"]["total_variables"] = int(line.split(":", 1)[1])
        elif line.startswith("Total de ocorrências"):
            result["metadata"]["total_occurrences"] = int(line.split(":", 1)[1])
        elif line.startswith("Média de ocorrências"):
            result["metadata"]["average_occurrences"] = line.split(":", 1)[1].strip()
        elif "VARIÁVEIS MAIS COMUNS" in line:
            state = "top"
        elif "DISTRIBUIÇÃO POR CATEGORIA" in line:
            state = "categories"
        elif "DETALHES POR CATEGORIA" in line:
            state = "details"
        elif state == "top" and line[:1].isdigit():
            rank_part, rest = line.split('.', 1)
            label_part, freq_part = rest.split('|')
            result["top_variables"].append({
                "rank": int(rank_part.strip()),
                "variable": label_part.strip(),
                "occurrences": int(''.join(filter(str.isdigit, freq_part)))
            })
        elif state == "categories" and '|' in line:
            category, count = line.split('|')
            digits = ''.join(filter(str.isdigit, count))
            if digits:
                result["categories"].append({
                    "category": category.strip(),
                    "variables": int(digits)
                })
        elif state == "details" and line.endswith(':') and not line.startswith('-'):
            current_category = line.rstrip(':').rstrip('.').lower()
            result["details"][current_category] = []
        elif state == "details" and line.startswith('- ') and current_category:
            result["details"][current_category].append(line[2:].strip())
    return result


def main():
    stats_path = Path('estatisticas_variaveis.txt')
    if not stats_path.exists():
        raise SystemExit("estatisticas_variaveis.txt não encontrado")
    lines = stats_path.read_text(encoding='utf-8').splitlines()
    data = parse_stats(lines)
    output_path = Path('todas_variaveis.json')
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"✅ todas_variaveis.json gerado com {len(data.get('details', {}))} categorias")


if __name__ == '__main__':
    main()
