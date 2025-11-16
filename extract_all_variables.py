#!/usr/bin/env python3
"""
Extrator de Todas as Variáveis dos JSONs
Extrai TODAS as variáveis únicas de todos os arquivos JSON da pasta exemplos/
"""

import json
import os
from pathlib import Path
from collections import OrderedDict
import logging

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def extract_all_variables():
    """Extrai todas as variáveis únicas de todos os JSONs"""
    
    examples_dir = Path("exemplos")
    all_variables = OrderedDict()  # Usar OrderedDict para manter ordem
    processed_files = 0
    error_files = 0
    
    logger.info("🔍 Iniciando extração de todas as variáveis...")
    
    # Buscar todos os arquivos JSON
    json_files = list(examples_dir.glob("*.json"))
    logger.info(f"📚 Encontrados {len(json_files)} arquivos JSON")
    
    for json_file in json_files:
        try:
            logger.info(f"📄 Processando {json_file.name}...")
            
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Extrair variáveis de cada página
            pages = data.get('pages', [])
            for page in pages:
                elements = page.get('elements', [])
                for element in elements:
                    key = element.get('key', '')
                    if key and key not in all_variables:
                        all_variables[key] = {
                            'count': 1,
                            'first_seen_in': json_file.name,
                            'format': element.get('format', ''),
                            'has_fit': 'fit' in element,
                            'has_color': 'color' in element
                        }
                    elif key:
                        all_variables[key]['count'] += 1
            
            processed_files += 1
            
        except Exception as e:
            logger.error(f"❌ Erro ao processar {json_file.name}: {e}")
            error_files += 1
    
    logger.info(f"✅ Processamento concluído: {processed_files} arquivos processados, {error_files} erros")
    logger.info(f"📊 Total de variáveis únicas encontradas: {len(all_variables)}")
    
    return all_variables

def save_variables_to_file(variables, output_file="todas_variaveis.txt"):
    """Salva todas as variáveis em arquivo de texto"""
    
    logger.info(f"💾 Salvando variáveis em {output_file}...")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("TODAS AS VARIÁVEIS ENCONTRADAS NOS JSONs DA PASTA EXEMPLOS/\n")
        f.write("="*80 + "\n\n")
        f.write(f"Total de variáveis únicas: {len(variables)}\n")
        f.write(f"Arquivo gerado automaticamente\n\n")
        
        f.write("="*80 + "\n")
        f.write("LISTA COMPLETA DE VARIÁVEIS (SEM REPETIÇÕES)\n")
        f.write("="*80 + "\n\n")
        
        # Salvar apenas os nomes das variáveis
        for i, variable in enumerate(variables.keys(), 1):
            f.write(f"{i:4d}. {variable}\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("DETALHES DAS VARIÁVEIS\n")
        f.write("="*80 + "\n\n")
        
        # Salvar detalhes de cada variável
        for variable, details in variables.items():
            f.write(f"VARIÁVEL: {variable}\n")
            f.write(f"  - Ocorrências: {details['count']}\n")
            f.write(f"  - Primeiro arquivo: {details['first_seen_in']}\n")
            f.write(f"  - Formato: {details['format']}\n")
            f.write(f"  - Tem campo 'fit': {details['has_fit']}\n")
            f.write(f"  - Tem campo 'color': {details['has_color']}\n")
            f.write("\n")
    
    logger.info(f"✅ Arquivo {output_file} salvo com sucesso!")

def save_variables_json(variables, output_file="todas_variaveis.json"):
    """Salva todas as variáveis em arquivo JSON para análise posterior"""
    
    logger.info(f"💾 Salvando variáveis em {output_file}...")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(variables, f, indent=2, ensure_ascii=False)
    
    logger.info(f"✅ Arquivo {output_file} salvo com sucesso!")

def generate_statistics(variables):
    """Gera estatísticas das variáveis"""
    
    logger.info("📊 Gerando estatísticas...")
    
    # Estatísticas básicas
    total_variables = len(variables)
    total_occurrences = sum(details['count'] for details in variables.values())
    
    # Variáveis mais comuns
    most_common = sorted(variables.items(), key=lambda x: x[1]['count'], reverse=True)[:20]
    
    # Variáveis por categoria
    categories = {
        'tit.': [],
        'empresa.': [],
        'dep1.': [],
        'dep2.': [],
        'dep3.': [],
        'dep4.': [],
        'dep5.': [],
        'respf.': [],
        'corretor.': [],
        'signature': [],
        'proposal': [],
        'today': [],
        'local': [],
        'data': [],
        'assinatura': [],
        'outros': []
    }
    
    for variable in variables.keys():
        categorized = False
        for category in categories.keys():
            if variable.startswith(category):
                categories[category].append(variable)
                categorized = True
                break
        
        if not categorized:
            categories['outros'].append(variable)
    
    # Salvar estatísticas
    with open("estatisticas_variaveis.txt", 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("ESTATÍSTICAS DAS VARIÁVEIS\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Total de variáveis únicas: {total_variables}\n")
        f.write(f"Total de ocorrências: {total_occurrences}\n")
        f.write(f"Média de ocorrências por variável: {total_occurrences/total_variables:.2f}\n\n")
        
        f.write("="*80 + "\n")
        f.write("VARIÁVEIS MAIS COMUNS (TOP 20)\n")
        f.write("="*80 + "\n\n")
        
        for i, (variable, details) in enumerate(most_common, 1):
            f.write(f"{i:2d}. {variable:40} | {details['count']:4d} ocorrências\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("DISTRIBUIÇÃO POR CATEGORIA\n")
        f.write("="*80 + "\n\n")
        
        for category, vars_list in categories.items():
            if vars_list:
                f.write(f"{category:15} | {len(vars_list):3d} variáveis\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("DETALHES POR CATEGORIA\n")
        f.write("="*80 + "\n\n")
        
        for category, vars_list in categories.items():
            if vars_list:
                f.write(f"\n{category.upper()}:\n")
                f.write("-" * 40 + "\n")
                for var in sorted(vars_list):
                    f.write(f"  - {var}\n")
    
    logger.info("✅ Estatísticas salvas em estatisticas_variaveis.txt")

if __name__ == "__main__":
    # Extrair todas as variáveis
    all_variables = extract_all_variables()
    
    # Salvar em arquivo de texto
    save_variables_to_file(all_variables)
    
    # Salvar em JSON
    save_variables_json(all_variables)
    
    # Gerar estatísticas
    generate_statistics(all_variables)
    
    print(f"\n🎉 PROCESSAMENTO CONCLUÍDO!")
    print(f"📊 Total de variáveis únicas: {len(all_variables)}")
    print(f"📁 Arquivos gerados:")
    print(f"   - todas_variaveis.txt")
    print(f"   - todas_variaveis.json")
    print(f"   - estatisticas_variaveis.txt")
