"""
Sistema de Ontologia Padronizada para PDFXY V2
Cria ontologia completa baseada nas 17.072 variáveis únicas
"""

import logging
import json
import re
from typing import Dict, List, Any, Optional, Set
from collections import defaultdict, Counter
from pathlib import Path

logger = logging.getLogger(__name__)

class OntologyBuilder:
    """Construtor de ontologia padronizada"""
    
    def __init__(self, variables_file: str = "../../todas_variaveis.json", 
                 stats_file: str = "../../estatisticas_variaveis.txt"):
        self.variables_file = variables_file
        self.stats_file = stats_file
        self.variables = {}
        self.ontology = {}
        self.hierarchies = defaultdict(set)
        
    def load_variables(self) -> Dict[str, Any]:
        """Carrega todas as variáveis"""
        try:
            if Path(self.variables_file).exists():
                with open(self.variables_file, "r", encoding="utf-8") as f:
                    self.variables = json.load(f)
                logger.info(f"✅ Carregadas {len(self.variables)} variáveis")
            else:
                logger.warning(f"⚠️ Arquivo {self.variables_file} não encontrado")
                self.variables = {}
            return self.variables
        except Exception as e:
            logger.error(f"❌ Erro ao carregar variáveis: {e}")
            return {}
    
    def parse_statistics(self) -> Dict[str, Any]:
        """Parse do arquivo de estatísticas"""
        stats = {
            "total_variables": 0,
            "total_occurrences": 0,
            "categories": {},
            "top_variables": []
        }
        
        try:
            if not Path(self.stats_file).exists():
                logger.warning(f"⚠️ Arquivo {self.stats_file} não encontrado")
                return stats
            
            with open(self.stats_file, "r", encoding="utf-8") as f:
                lines = f.readlines()
            
            # Parse total
            for line in lines:
                if "Total de variáveis únicas:" in line:
                    stats["total_variables"] = int(re.search(r'\d+', line).group())
                elif "Total de ocorrências:" in line:
                    stats["total_occurrences"] = int(re.search(r'\d+', line).group())
            
            # Parse categorias
            in_category_section = False
            current_category = None
            
            for line in lines:
                line = line.strip()
                
                if "DISTRIBUIÇÃO POR CATEGORIA" in line:
                    in_category_section = True
                    continue
                
                if in_category_section and "|" in line and "variáveis" in line:
                    parts = line.split("|")
                    if len(parts) == 2:
                        category = parts[0].strip().rstrip(".")
                        count = int(re.search(r'\d+', parts[1]).group())
                        stats["categories"][category] = count
                
                if "DETALHES POR CATEGORIA" in line:
                    break
            
            logger.info(f"✅ Parse de estatísticas concluído: {len(stats['categories'])} categorias")
            return stats
            
        except Exception as e:
            logger.error(f"❌ Erro ao fazer parse de estatísticas: {e}")
            return stats
    
    def build_ontology(self) -> Dict[str, Any]:
        """Constrói ontologia completa"""
        try:
            logger.info("🏗️ Construindo ontologia padronizada...")
            
            # Carregar variáveis
            variables = self.load_variables()
            
            # Parse estatísticas
            stats = self.parse_statistics()
            
            # Estrutura base da ontologia
            ontology = {
                "metadata": {
                    "total_variables": stats.get("total_variables", len(variables)),
                    "total_occurrences": stats.get("total_occurrences", 0),
                    "version": "2.0.0",
                    "created_at": "2024-11-05"
                },
                "categories": {},
                "variable_mappings": {},
                "synonyms": {},
                "validation_rules": {}
            }
            
            # Construir hierarquia por categoria
            category_variables = defaultdict(list)
            
            for var_name in variables.keys():
                # Determinar categoria
                category = self._extract_category(var_name)
                category_variables[category].append(var_name)
                
                # Extrair subcategoria
                subcategory = self._extract_subcategory(var_name, category)
                
                # Adicionar à ontologia
                if category not in ontology["categories"]:
                    ontology["categories"][category] = {
                        "description": self._get_category_description(category),
                        "priority": self._get_category_priority(category),
                        "subcategories": {},
                        "variable_count": 0,
                        "common_variables": []
                    }
                
                if subcategory not in ontology["categories"][category]["subcategories"]:
                    ontology["categories"][category]["subcategories"][subcategory] = {
                        "variables": [],
                        "count": 0,
                        "patterns": self._generate_patterns(subcategory)
                    }
                
                ontology["categories"][category]["subcategories"][subcategory]["variables"].append(var_name)
                ontology["categories"][category]["subcategories"][subcategory]["count"] += 1
                ontology["categories"][category]["variable_count"] += 1
            
            # Adicionar variáveis comuns por categoria
            for category, vars_list in category_variables.items():
                if category in ontology["categories"]:
                    # Ordenar por frequência (se disponível)
                    var_counts = Counter(vars_list)
                    common_vars = [var for var, count in var_counts.most_common(10)]
                    ontology["categories"][category]["common_variables"] = common_vars
            
            # Criar mapeamento de variáveis
            for var_name in variables.keys():
                category = self._extract_category(var_name)
                subcategory = self._extract_subcategory(var_name, category)
                
                ontology["variable_mappings"][var_name] = {
                    "category": category,
                    "subcategory": subcategory,
                    "canonical_name": self._get_canonical_name(var_name, category, subcategory),
                    "patterns": self._generate_patterns(subcategory),
                    "validation_type": self._get_validation_type(var_name),
                    "data_type": self._get_data_type(var_name)
                }
            
            # Criar sinônimos
            ontology["synonyms"] = self._build_synonyms(variables)
            
            # Criar regras de validação
            ontology["validation_rules"] = self._build_validation_rules()
            
            self.ontology = ontology
            logger.info(f"✅ Ontologia construída: {len(ontology['categories'])} categorias, {len(ontology['variable_mappings'])} variáveis")
            
            return ontology
            
        except Exception as e:
            logger.error(f"❌ Erro ao construir ontologia: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {}
    
    def _extract_category(self, var_name: str) -> str:
        """Extrai categoria principal da variável"""
        # Categorias principais
        if var_name.startswith("tit."):
            return "tit"
        elif var_name.startswith("empresa."):
            return "empresa"
        elif var_name.startswith("dep1."):
            return "dep1"
        elif var_name.startswith("dep2."):
            return "dep2"
        elif var_name.startswith("dep3."):
            return "dep3"
        elif var_name.startswith("dep4."):
            return "dep4"
        elif var_name.startswith("dep5."):
            return "dep5"
        elif var_name.startswith("respf."):
            return "respf"
        elif var_name.startswith("corretor."):
            return "corretor"
        elif "signature" in var_name.lower() or "assinatura" in var_name.lower():
            return "signature"
        elif "today" in var_name.lower() or "data" in var_name.lower():
            return "temporal"
        elif "local" in var_name.lower():
            return "local"
        elif "proposal" in var_name.lower():
            return "proposal"
        else:
            return "others"
    
    def _extract_subcategory(self, var_name: str, category: str) -> str:
        """Extrai subcategoria da variável"""
        # Remover prefixo da categoria
        base_name = var_name.replace(f"{category}.", "").replace(f"{category}_", "")
        
        # Determinar subcategoria baseado em padrões comuns
        if "nome" in base_name.lower():
            return "nome"
        elif "cpf" in base_name.lower():
            return "cpf"
        elif "cnpj" in base_name.lower():
            return "cnpj"
        elif "rg" in base_name.lower() or "identidade" in base_name.lower():
            return "rg"
        elif "nascimento" in base_name.lower() or "nasc" in base_name.lower():
            return "nascimento"
        elif "sexo" in base_name.lower() or "genero" in base_name.lower():
            return "sexo"
        elif "estado_civil" in base_name.lower() or "civil" in base_name.lower():
            return "estado_civil"
        elif "endereco" in base_name.lower() or "logradouro" in base_name.lower() or "rua" in base_name.lower():
            return "endereco"
        elif "numero" in base_name.lower() and "endereco" in var_name.lower():
            return "numero"
        elif "bairro" in base_name.lower():
            return "bairro"
        elif "cep" in base_name.lower():
            return "cep"
        elif "cidade" in base_name.lower() or "municipio" in base_name.lower():
            return "cidade"
        elif "estado" in base_name.lower() or "uf" in base_name.lower():
            return "estado"
        elif "email" in base_name.lower() or "e-mail" in base_name.lower():
            return "email"
        elif "telefone" in base_name.lower() or "tel" in base_name.lower() or "celular" in base_name.lower():
            return "telefone"
        elif "razaosocial" in base_name.lower() or "razao_social" in base_name.lower():
            return "razaosocial"
        elif "parentesco" in base_name.lower():
            return "parentesco"
        elif "codigo" in base_name.lower() or "cod" in base_name.lower():
            return "codigo"
        elif "plano" in base_name.lower():
            return "plano"
        elif "carencia" in base_name.lower():
            return "carencia"
        elif "acomodacao" in base_name.lower():
            return "acomodacao"
        elif "valor" in base_name.lower() or "preco" in base_name.lower():
            return "valor"
        elif "data" in base_name.lower() or "dia" in base_name.lower() or "mes" in base_name.lower() or "ano" in base_name.lower():
            return "data"
        else:
            return "outros"
    
    def _get_category_description(self, category: str) -> str:
        """Retorna descrição da categoria"""
        descriptions = {
            "tit": "Dados do Titular/Principal",
            "empresa": "Dados da Empresa",
            "dep1": "Dados do Dependente 1",
            "dep2": "Dados do Dependente 2",
            "dep3": "Dados do Dependente 3",
            "dep4": "Dados do Dependente 4",
            "dep5": "Dados do Dependente 5",
            "respf": "Dados do Responsável Financeiro",
            "corretor": "Dados do Corretor",
            "signature": "Assinaturas",
            "temporal": "Dados Temporais (datas)",
            "local": "Localização",
            "proposal": "Proposta",
            "others": "Outros"
        }
        return descriptions.get(category, "Categoria não especificada")
    
    def _get_category_priority(self, category: str) -> int:
        """Retorna prioridade da categoria"""
        priorities = {
            "tit": 1,
            "empresa": 2,
            "dep1": 3,
            "dep2": 4,
            "dep3": 5,
            "dep4": 6,
            "dep5": 7,
            "respf": 8,
            "corretor": 9,
            "signature": 10,
            "temporal": 11,
            "local": 12,
            "proposal": 13,
            "others": 999
        }
        return priorities.get(category, 999)
    
    def _generate_patterns(self, subcategory: str) -> List[str]:
        """Gera padrões de texto para subcategoria"""
        patterns_map = {
            "nome": ["nome", "nome completo", "nome do titular", "nome do beneficiário", "nome do segurado"],
            "cpf": ["cpf", "cpf do titular", "cpf titular", "cpf do beneficiário"],
            "cnpj": ["cnpj", "cnpj da empresa", "cnpj empresa", "cadastro nacional"],
            "rg": ["rg", "rg do titular", "identidade", "rg do beneficiário"],
            "nascimento": ["nascimento", "data de nascimento", "nascimento do titular"],
            "email": ["email", "e-mail", "email do titular", "correio eletrônico"],
            "telefone": ["telefone", "celular", "telefone do titular", "contato"],
            "cep": ["cep", "cep do titular", "código postal"],
            "endereco": ["endereço", "logradouro", "rua", "avenida"],
            "razaosocial": ["razão social", "nome da empresa", "nome empresarial"],
            "parentesco": ["parentesco", "relação", "grau de parentesco"]
        }
        return patterns_map.get(subcategory, [])
    
    def _get_canonical_name(self, var_name: str, category: str, subcategory: str) -> str:
        """Retorna nome canônico da variável"""
        # Padronizar nome removendo variações
        canonical_map = {
            "razaosocial": "razaosocial",
            "razao_social": "razaosocial",
            "tel_celular": "telefone",
            "celular": "telefone",
            "rg_numero": "rg",
            "nascimento": "data_nascimento"
        }
        
        base = subcategory if subcategory != "outros" else var_name.replace(f"{category}.", "")
        return canonical_map.get(base, base)
    
    def _get_validation_type(self, var_name: str) -> Optional[str]:
        """Determina tipo de validação necessário"""
        var_lower = var_name.lower()
        
        if "cpf" in var_lower:
            return "cpf"
        elif "cnpj" in var_lower:
            return "cnpj"
        elif "cep" in var_lower:
            return "cep"
        elif "telefone" in var_lower or "tel" in var_lower:
            return "telefone"
        elif "email" in var_lower:
            return "email"
        elif "nascimento" in var_lower or "data" in var_lower:
            return "data"
        else:
            return None
    
    def _get_data_type(self, var_name: str) -> str:
        """Determina tipo de dado"""
        var_lower = var_name.lower()
        
        if "valor" in var_lower or "preco" in var_lower:
            return "monetary"
        elif "data" in var_lower or "nascimento" in var_lower:
            return "date"
        elif "email" in var_lower:
            return "email"
        elif "telefone" in var_lower or "tel" in var_lower:
            return "phone"
        elif "cpf" in var_lower or "cnpj" in var_lower or "cep" in var_lower:
            return "document"
        elif "codigo" in var_lower or "cod" in var_lower:
            return "code"
        else:
            return "text"
    
    def _build_synonyms(self, variables: Dict) -> Dict[str, List[str]]:
        """Constrói dicionário de sinônimos"""
        synonyms = defaultdict(list)
        
        # Agrupar variáveis similares
        for var_name in variables.keys():
            base_name = var_name.split(".")[-1] if "." in var_name else var_name
            
            # Normalizar variações
            normalized = self._normalize_name(base_name)
            
            if normalized != base_name:
                synonyms[normalized].append(var_name)
        
        return dict(synonyms)
    
    def _normalize_name(self, name: str) -> str:
        """Normaliza nome removendo variações"""
        name = name.lower()
        
        # Substituições comuns
        replacements = {
            "razao_social": "razaosocial",
            "tel_celular": "telefone",
            "celular": "telefone",
            "rg_numero": "rg",
            "nascimento": "data_nascimento"
        }
        
        for old, new in replacements.items():
            if old in name:
                name = name.replace(old, new)
        
        return name
    
    def _build_validation_rules(self) -> Dict[str, Any]:
        """Constrói regras de validação"""
        return {
            "cpf": {
                "pattern": r"^\d{3}\.?\d{3}\.?\d{3}-?\d{2}$",
                "description": "CPF deve ter formato XXX.XXX.XXX-XX",
                "length": 11
            },
            "cnpj": {
                "pattern": r"^\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}$",
                "description": "CNPJ deve ter formato XX.XXX.XXX/XXXX-XX",
                "length": 14
            },
            "cep": {
                "pattern": r"^\d{5}-?\d{3}$",
                "description": "CEP deve ter formato XXXXX-XXX",
                "length": 8
            },
            "telefone": {
                "pattern": r"^\(\d{2}\)\s?\d{4,5}-?\d{4}$",
                "description": "Telefone deve ter formato (XX) XXXX-XXXX ou (XX) XXXXX-XXXX",
                "length": [10, 11]
            },
            "email": {
                "pattern": r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$",
                "description": "Email deve ter formato válido"
            },
            "data": {
                "pattern": r"^\d{2}/\d{2}/\d{4}$",
                "description": "Data deve ter formato DD/MM/AAAA"
            }
        }
    
    def save_ontology(self, output_file: str = "ontology.json") -> bool:
        """Salva ontologia em arquivo JSON"""
        try:
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(self.ontology, f, indent=2, ensure_ascii=False)
            
            logger.info(f"✅ Ontologia salva em {output_file}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Erro ao salvar ontologia: {e}")
            return False
    
    def get_variable_by_pattern(self, text: str) -> List[Dict[str, Any]]:
        """Encontra variáveis que correspondem a um padrão de texto"""
        matches = []
        text_lower = text.lower()
        
        for var_name, mapping in self.ontology.get("variable_mappings", {}).items():
            patterns = mapping.get("patterns", [])
            
            for pattern in patterns:
                if pattern.lower() in text_lower:
                    matches.append({
                        "variable": var_name,
                        "category": mapping["category"],
                        "subcategory": mapping["subcategory"],
                        "confidence": len(pattern) / len(text) if text else 0.0,
                        "matched_pattern": pattern
                    })
                    break
        
        # Ordenar por confiança
        matches.sort(key=lambda x: x["confidence"], reverse=True)
        return matches

if __name__ == "__main__":
    # Teste básico
    print("🔍 Construindo ontologia padronizada...")
    
    builder = OntologyBuilder()
    ontology = builder.build_ontology()
    
    if ontology:
        print(f"✅ Ontologia construída com sucesso!")
        print(f"   Categorias: {len(ontology.get('categories', {}))}")
        print(f"   Variáveis mapeadas: {len(ontology.get('variable_mappings', {}))}")
        
        # Salvar ontologia
        builder.save_ontology("microservices-v2/module-3-semantic-mapping/ontology.json")
        
        # Testar busca
        matches = builder.get_variable_by_pattern("nome do titular")
        print(f"   Busca por 'nome do titular': {len(matches)} matches")
    else:
        print("❌ Erro ao construir ontologia")
