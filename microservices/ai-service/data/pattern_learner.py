#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sistema para aprender padrões de mapeamento dos exemplos JSON
Analisa os JSONs de exemplo para extrair padrões de chaves e estruturas
"""

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple
from collections import defaultdict, Counter
import logging

logger = logging.getLogger(__name__)

class PatternLearner:
    """Classe para aprender padrões de mapeamento dos exemplos"""
    
    def __init__(self, examples_dir: str = "exemplos"):
        self.examples_dir = Path(examples_dir)
        self.patterns = {
            'key_patterns': defaultdict(list),
            'field_types': defaultdict(list),
            'common_keys': Counter(),
            'key_structures': defaultdict(int),
            'coordinate_patterns': defaultdict(list)
        }
        
    def analyze_examples(self) -> Dict:
        """Analisa todos os exemplos JSON para extrair padrões"""
        logger.info("🔍 Analisando exemplos JSON para extrair padrões...")
        
        json_files = list(self.examples_dir.glob("*.json"))
        logger.info(f"📁 Encontrados {len(json_files)} arquivos JSON")
        
        for json_file in json_files:
            try:
                self._analyze_json_file(json_file)
            except Exception as e:
                logger.error(f"❌ Erro ao analisar {json_file}: {e}")
        
        return self._summarize_patterns()
    
    def _analyze_json_file(self, json_file: Path):
        """Analisa um arquivo JSON específico"""
        logger.info(f"📄 Analisando: {json_file.name}")
        
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Analisar estrutura
        self._analyze_structure(data)
        
        # Analisar chaves
        self._analyze_keys(data)
        
        # Analisar coordenadas
        self._analyze_coordinates(data)
    
    def _analyze_structure(self, data: Dict):
        """Analisa a estrutura geral do JSON"""
        if 'pages' in data:
            for page in data['pages']:
                if 'elements' in page:
                    for element in page['elements']:
                        # Contar tipos de campos
                        if 'key' in element:
                            key = element['key']
                            field_type = self._classify_field_type(key)
                            self.patterns['field_types'][field_type].append(key)
    
    def _analyze_keys(self, data: Dict):
        """Analisa padrões de chaves"""
        if 'pages' in data:
            for page in data['pages']:
                if 'elements' in page:
                    for element in page['elements']:
                        if 'key' in element:
                            key = element['key']
                            
                            # Contar frequência de chaves
                            self.patterns['common_keys'][key] += 1
                            
                            # Analisar estrutura da chave
                            structure = self._extract_key_structure(key)
                            self.patterns['key_structures'][structure] += 1
                            
                            # Extrair padrões
                            patterns = self._extract_key_patterns(key)
                            for pattern in patterns:
                                self.patterns['key_patterns'][pattern].append(key)
    
    def _analyze_coordinates(self, data: Dict):
        """Analisa padrões de coordenadas"""
        if 'pages' in data:
            for page in data['pages']:
                if 'elements' in page:
                    for element in page['elements']:
                        if 'point' in element:
                            point = element['point']
                            key = element.get('key', 'unknown')
                            
                            # Agrupar coordenadas por tipo de campo
                            field_type = self._classify_field_type(key)
                            self.patterns['coordinate_patterns'][field_type].append({
                                'key': key,
                                'x': point['X'],
                                'y': point['Y']
                            })
    
    def _classify_field_type(self, key: str) -> str:
        """Classifica o tipo de campo baseado na chave"""
        key_lower = key.lower()
        
        # Padrões específicos baseados nos exemplos
        if 'tit.' in key_lower:
            return 'titular'
        elif 'dep' in key_lower and '.' in key_lower:
            return 'dependente'
        elif 'plano' in key_lower:
            return 'plano'
        elif 'proposal' in key_lower:
            return 'proposta'
        elif 'signature' in key_lower:
            return 'assinatura'
        elif 'cpf' in key_lower:
            return 'cpf'
        elif 'nome' in key_lower:
            return 'nome'
        elif 'data' in key_lower or 'nasc' in key_lower:
            return 'data'
        elif 'telefone' in key_lower or 'tel' in key_lower:
            return 'telefone'
        elif 'email' in key_lower:
            return 'email'
        elif 'endereco' in key_lower or 'logradouro' in key_lower:
            return 'endereco'
        elif 'sexo' in key_lower:
            return 'sexo'
        elif 'estado_civil' in key_lower:
            return 'estado_civil'
        elif 'mensalidade' in key_lower or 'valor' in key_lower:
            return 'valor'
        elif 'idade' in key_lower:
            return 'idade'
        elif 'carencia' in key_lower:
            return 'carencia'
        elif 'vigencia' in key_lower:
            return 'vigencia'
        elif 'limite' in key_lower:
            return 'limite'
        elif 'checkbox' in key_lower or 'check' in key_lower:
            return 'checkbox'
        else:
            return 'outro'
    
    def _extract_key_structure(self, key: str) -> str:
        """Extrai a estrutura da chave (ex: tit.campo, dep1.campo)"""
        if '.' in key:
            parts = key.split('.')
            if len(parts) >= 2:
                return f"{parts[0]}.{parts[1]}"
        return key
    
    def _extract_key_patterns(self, key: str) -> List[str]:
        """Extrai padrões da chave"""
        patterns = []
        
        # Padrão de prefixo (tit, dep, plano, etc.)
        if '.' in key:
            prefix = key.split('.')[0]
            patterns.append(f"prefix:{prefix}")
        
        # Padrão de campo específico
        if 'nome' in key.lower():
            patterns.append("field:nome")
        elif 'cpf' in key.lower():
            patterns.append("field:cpf")
        elif 'data' in key.lower() or 'nasc' in key.lower():
            patterns.append("field:data")
        elif 'telefone' in key.lower() or 'tel' in key.lower():
            patterns.append("field:telefone")
        elif 'email' in key.lower():
            patterns.append("field:email")
        elif 'endereco' in key.lower():
            patterns.append("field:endereco")
        elif 'sexo' in key.lower():
            patterns.append("field:sexo")
        elif 'estado_civil' in key.lower():
            patterns.append("field:estado_civil")
        elif 'mensalidade' in key.lower() or 'valor' in key.lower():
            patterns.append("field:valor")
        elif 'idade' in key.lower():
            patterns.append("field:idade")
        elif 'carencia' in key.lower():
            patterns.append("field:carencia")
        elif 'vigencia' in key.lower():
            patterns.append("field:vigencia")
        elif 'limite' in key.lower():
            patterns.append("field:limite")
        
        return patterns
    
    def _summarize_patterns(self) -> Dict:
        """Resume os padrões encontrados"""
        summary = {
            'total_keys': len(self.patterns['common_keys']),
            'field_types': dict(self.patterns['field_types']),
            'most_common_keys': self.patterns['common_keys'].most_common(20),
            'key_structures': dict(self.patterns['key_structures']),
            'patterns': dict(self.patterns['key_patterns'])
        }
        
        logger.info(f"📊 Padrões encontrados:")
        logger.info(f"   - Total de chaves únicas: {summary['total_keys']}")
        logger.info(f"   - Tipos de campo: {len(summary['field_types'])}")
        logger.info(f"   - Estruturas de chave: {len(summary['key_structures'])}")
        
        return summary
    
    def generate_key_mapping_rules(self) -> Dict:
        """Gera regras para mapeamento de chaves baseadas nos padrões"""
        rules = {
            'context_to_key': {},
            'field_type_mapping': {},
            'common_patterns': {}
        }
        
        # Mapear contextos para chaves baseado nos exemplos
        context_mappings = {
            'nome do titular': 'tit.nome',
            'nome titular': 'tit.nome',
            'cpf titular': 'tit.cpf',
            'cpf do titular': 'tit.cpf',
            'data nascimento': 'tit.nascimento',
            'data de nascimento': 'tit.nascimento',
            'telefone titular': 'tit.telefone',
            'telefone do titular': 'tit.telefone',
            'email titular': 'tit.email',
            'email do titular': 'tit.email',
            'sexo titular': 'tit.sexo',
            'sexo do titular': 'tit.sexo',
            'estado civil titular': 'tit.estado_civil',
            'estado civil do titular': 'tit.estado_civil',
            'endereco titular': 'tit.endereco',
            'endereco do titular': 'tit.endereco',
            'assinatura titular': 'tit.signature',
            'assinatura do titular': 'tit.signature',
            'idade titular': 'tit.idade',
            'idade do titular': 'tit.idade',
            'mensalidade titular': 'tit.mensalidade',
            'mensalidade do titular': 'tit.mensalidade',
            'valor titular': 'tit.valor',
            'valor do titular': 'tit.valor',
            'carencia titular': 'tit.carencia',
            'carencia do titular': 'tit.carencia',
            'vigencia': 'vigencia',
            'vigencia do plano': 'vigencia',
            'proposta': 'proposal',
            'numero da proposta': 'proposal',
            'plano ans': 'plano_ans',
            'codigo ans': 'plano_ans',
            'nome do plano': 'plano_nome',
            'total mensalidade': 'total_mensalidade',
            'valor total': 'valor_total',
            'taxa inscricao': 'taxa_inscricao',
            'limite exames basicos': 'limite_exames_basicos',
            'limite exames especiais': 'limite_exames_especiais',
            'limite internacoes': 'limite_internacoes',
            'limite parto': 'limite_parto',
            'urgencia emergencia': 'urgencia_emergencia',
            'consulta': 'consulta',
            'exames basicos': 'exames_basicos',
            'exames especiais': 'exames_especiais',
            'internacoes clinica': 'internacoes_clinica',
            'internacoes cirurgica': 'internacoes_cirurgica',
            'internacoes psiquiatrica': 'internacoes_psiquiatrica',
            'parto': 'parto'
        }
        
        rules['context_to_key'] = context_mappings
        
        # Mapear tipos de campo para chaves padrão
        field_type_mapping = {
            'nome': 'tit.nome',
            'cpf': 'tit.cpf',
            'data': 'tit.nascimento',
            'telefone': 'tit.telefone',
            'email': 'tit.email',
            'sexo': 'tit.sexo',
            'estado_civil': 'tit.estado_civil',
            'endereco': 'tit.endereco',
            'assinatura': 'tit.signature',
            'idade': 'tit.idade',
            'mensalidade': 'tit.mensalidade',
            'valor': 'tit.valor',
            'carencia': 'tit.carencia',
            'vigencia': 'vigencia',
            'proposta': 'proposal',
            'plano': 'plano_nome',
            'ans': 'plano_ans',
            'total': 'valor_total',
            'taxa': 'taxa_inscricao',
            'limite': 'limite',
            'urgencia': 'urgencia_emergencia',
            'consulta': 'consulta',
            'exames': 'exames_basicos',
            'internacoes': 'internacoes_clinica',
            'parto': 'parto'
        }
        
        rules['field_type_mapping'] = field_type_mapping
        
        # Padrões comuns encontrados nos exemplos
        common_patterns = {
            'titular': 'tit.',
            'dependente': 'dep',
            'plano': 'plano_',
            'proposta': 'proposal',
            'assinatura': 'signature',
            'mensalidade': 'mensalidade',
            'valor': 'valor',
            'carencia': 'carencia',
            'vigencia': 'vigencia',
            'limite': 'limite',
            'urgencia': 'urgencia',
            'consulta': 'consulta',
            'exames': 'exames',
            'internacoes': 'internacoes',
            'parto': 'parto'
        }
        
        rules['common_patterns'] = common_patterns
        
        return rules

def main():
    """Função principal para executar a análise de padrões"""
    logging.basicConfig(level=logging.INFO)
    
    # Verificar se a pasta de exemplos existe
    examples_dir = Path("../exemplos")
    if not examples_dir.exists():
        logger.error("❌ Pasta 'exemplos' não encontrada!")
        return
    
    # Criar analisador de padrões
    learner = PatternLearner(str(examples_dir))
    
    # Analisar exemplos
    patterns = learner.analyze_examples()
    
    # Gerar regras de mapeamento
    rules = learner.generate_key_mapping_rules()
    
    # Salvar resultados
    output_file = "learned_patterns.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'patterns': patterns,
            'rules': rules
        }, f, indent=4, ensure_ascii=False)
    
    logger.info(f"✅ Padrões salvos em: {output_file}")
    
    # Mostrar resumo
    print("\n📊 RESUMO DOS PADRÕES ENCONTRADOS:")
    print(f"Total de chaves únicas: {patterns['total_keys']}")
    print(f"Tipos de campo: {len(patterns['field_types'])}")
    print(f"Estruturas de chave: {len(patterns['key_structures'])}")
    
    print("\n🔑 CHAVES MAIS COMUNS:")
    for key, count in patterns['most_common_keys'][:10]:
        print(f"  {key}: {count} ocorrências")
    
    print("\n📋 TIPOS DE CAMPO:")
    for field_type, keys in patterns['field_types'].items():
        print(f"  {field_type}: {len(keys)} chaves")
    
    print("\n🏗️ ESTRUTURAS DE CHAVE:")
    for structure, count in patterns['key_structures'].items():
        print(f"  {structure}: {count} ocorrências")

if __name__ == "__main__":
    main()
