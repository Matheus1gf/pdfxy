"""
Sistema de Few-Shot Learning para PDFXY V2
Permite aprender novos layouts com poucos exemplos
"""

import logging
import json
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict, Counter
from pathlib import Path
import pickle
import re

logger = logging.getLogger(__name__)

# Importar carregador de variáveis
try:
    from variables_loader import VariablesLoader
    VARIABLES_LOADER_AVAILABLE = True
except ImportError:
    VARIABLES_LOADER_AVAILABLE = False
    VariablesLoader = None
    logger.warning("⚠️ VariablesLoader não disponível")

class FewShotLearner:
    """Sistema de Few-Shot Learning para novos layouts"""
    
    def __init__(self, examples_dir: str = "../../exemplos"):
        # Resolver caminho absoluto para exemplos
        base_path = Path(__file__).parent.parent.parent
        examples_path = base_path / "exemplos"
        if not examples_path.exists():
            # Tentar caminho relativo
            examples_path = Path(examples_dir)
            if not examples_path.is_absolute():
                examples_path = base_path / examples_dir
        
        self.examples_dir = examples_path
        self.learned_patterns = {}
        self.field_mappings = {}
        self.position_patterns = {}
        self.context_patterns = {}
        
        # Carregar variáveis válidas do arquivo estatisticas_variaveis.txt
        if VARIABLES_LOADER_AVAILABLE:
            try:
                self.variables_loader = VariablesLoader()
                self.valid_variables = self.variables_loader.load_all_variables()
                logger.info(f"✅ Carregadas {len(self.valid_variables)} variáveis válidas")
            except Exception as e:
                logger.warning(f"⚠️ Erro ao carregar variáveis: {e}")
                self.variables_loader = None
                self.valid_variables = set()
        else:
            self.variables_loader = None
            self.valid_variables = set()
        
        self.load_existing_patterns()
        
        # Carregar exemplos automaticamente se a pasta existir
        if self.examples_dir.exists():
            logger.info(f"📚 Carregando exemplos de: {self.examples_dir}")
            self._load_examples_automatically()
    
    def load_existing_patterns(self):
        """Carrega padrões já aprendidos"""
        try:
            patterns_file = Path(__file__).parent / "learned_patterns.pkl"
            if patterns_file.exists():
                with open(patterns_file, "rb") as f:
                    data = pickle.load(f)
                    self.learned_patterns = data.get("patterns", {})
                    self.field_mappings = data.get("mappings", {})
                    self.position_patterns = data.get("positions", {})
                    logger.info(f"✅ Padrões aprendidos carregados: {len(self.learned_patterns)} padrões")
        except Exception as e:
            logger.warning(f"⚠️ Erro ao carregar padrões: {e}")
    
    def save_patterns(self):
        """Salva padrões aprendidos"""
        try:
            patterns_file = Path(__file__).parent / "learned_patterns.pkl"
            data = {
                "patterns": self.learned_patterns,
                "mappings": self.field_mappings,
                "positions": self.position_patterns
            }
            with open(patterns_file, "wb") as f:
                pickle.dump(data, f)
            logger.info("✅ Padrões salvos")
        except Exception as e:
            logger.error(f"❌ Erro ao salvar padrões: {e}")
    
    def learn_from_example(self, example_json: Dict[str, Any], 
                          pdf_coordinates: Optional[Dict[str, List[int]]] = None) -> Dict[str, Any]:
        """Aprende padrões de um exemplo JSON"""
        try:
            logger.debug("📚 Aprendendo de exemplo...")
            
            learned_fields = {}
            
            for variable, value in example_json.items():
                if not variable:
                    continue
                # Aceitar mesmo sem valor (apenas para aprender padrões de posição)
                
                # Extrair categoria e subcategoria
                category = self._extract_category(variable)
                subcategory = self._extract_subcategory(variable)
                
                # Aprender padrões de texto
                text_patterns = self._extract_text_patterns(variable, value)
                
                # Aprender padrões de posição se coordenadas disponíveis
                position_pattern = None
                if pdf_coordinates and variable in pdf_coordinates:
                    position_pattern = self._extract_position_pattern(
                        pdf_coordinates[variable], variable
                    )
                
                learned_fields[variable] = {
                    "category": category,
                    "subcategory": subcategory,
                    "text_patterns": text_patterns,
                    "position_pattern": position_pattern,
                    "example_value": str(value)[:50]  # Primeiros 50 caracteres
                }
            
            # Atualizar padrões aprendidos
            self._update_learned_patterns(learned_fields)
            
            logger.info(f"✅ Aprendido {len(learned_fields)} campos do exemplo")
            return {
                "success": True,
                "learned_fields": len(learned_fields),
                "patterns": learned_fields
            }
            
        except Exception as e:
            logger.error(f"❌ Erro ao aprender de exemplo: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def learn_from_multiple_examples(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aprende de múltiplos exemplos"""
        try:
            logger.info(f"📚 Aprendendo de {len(examples)} exemplos...")
            
            all_patterns = defaultdict(list)
            all_positions = defaultdict(list)
            
            for example in examples:
                example_json = example.get("json_data", example)
                coordinates = example.get("coordinates", {})
                
                for variable, value in example_json.items():
                    if not variable or not value:
                        continue
                    
                    # Extrair padrões de texto
                    text_patterns = self._extract_text_patterns(variable, value)
                    all_patterns[variable].extend(text_patterns)
                    
                    # Extrair padrões de posição
                    if coordinates and variable in coordinates:
                        position = self._extract_position_pattern(coordinates[variable], variable)
                        if position:
                            all_positions[variable].append(position)
            
            # Consolidar padrões
            consolidated_patterns = {}
            for variable, patterns in all_patterns.items():
                # Contar frequência de padrões
                pattern_counts = Counter(patterns)
                most_common = pattern_counts.most_common(5)
                
                consolidated_patterns[variable] = {
                    "patterns": [p[0] for p in most_common],
                    "frequencies": dict(most_common),
                    "total_examples": len(examples)
                }
            
            # Consolidar posições
            consolidated_positions = {}
            for variable, positions in all_positions.items():
                if positions:
                    # Calcular estatísticas de posição
                    x_coords = [p["x"] for p in positions if "x" in p]
                    y_coords = [p["y"] for p in positions if "y" in p]
                    
                    if x_coords and y_coords:
                        consolidated_positions[variable] = {
                            "avg_x": np.mean(x_coords),
                            "avg_y": np.mean(y_coords),
                            "std_x": np.std(x_coords),
                            "std_y": np.std(y_coords),
                            "total_examples": len(positions)
                        }
            
            # Atualizar padrões aprendidos
            self.learned_patterns.update(consolidated_patterns)
            self.position_patterns.update(consolidated_positions)
            
            logger.info(f"✅ Consolidados {len(consolidated_patterns)} padrões de {len(examples)} exemplos")
            return {
                "success": True,
                "learned_patterns": len(consolidated_patterns),
                "learned_positions": len(consolidated_positions),
                "total_examples": len(examples)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro ao aprender de múltiplos exemplos: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def predict_field_for_new_layout(self, field_text: str, field_position: Optional[List[int]] = None,
                                     context: Optional[Dict] = None) -> Dict[str, Any]:
        """Prediz variável para campo em novo layout usando padrões aprendidos"""
        try:
            predictions = []
            
            # 1. Buscar por padrões de texto (mais importante)
            text_matches = self._match_text_patterns(field_text)
            
            # 2. Buscar por padrões de posição (se disponível)
            position_matches = []
            if field_position:
                position_matches = self._match_position_patterns(field_position)
            
            # 3. Combinar predições
            combined_scores = defaultdict(float)
            
            # Se temos matches de texto, usar eles (peso maior)
            if text_matches:
                for match in text_matches:
                    variable = match["variable"]
                    score = match["confidence"]
                    combined_scores[variable] += score * 0.8  # Texto tem muito mais peso
            
            # Adicionar matches de posição (peso menor)
            if position_matches:
                for match in position_matches:
                    variable = match["variable"]
                    score = match["confidence"]
                    combined_scores[variable] += score * 0.2  # Posição tem menos peso
            
            # 4. Se ainda não temos matches, usar variáveis válidas do arquivo
            if not combined_scores and self.variables_loader and field_text:
                # Buscar variáveis que correspondem ao texto
                variable_matches = self.variables_loader.find_variables_by_text(field_text, limit=10)
                for match in variable_matches:
                    var = match["variable"]
                    score = match["score"] * 0.4  # Score médio para matching por variáveis válidas
                    if var not in combined_scores or score > combined_scores[var]:
                        combined_scores[var] = score
            
            # 5. Se ainda não temos matches, usar matching mais agressivo com learned_patterns
            if not combined_scores and self.learned_patterns and field_text:
                field_lower = field_text.lower().strip()
                for variable in self.learned_patterns.keys():
                    # Só usar variáveis válidas se o loader estiver disponível
                    if self.variables_loader and not self.variables_loader.is_valid_variable(variable):
                        continue
                    
                    var_lower = variable.lower()
                    var_key = var_lower.split(".")[-1] if "." in var_lower else var_lower
                    
                    # Matching muito permissivo - se qualquer palavra significativa da variável está no texto
                    var_words = set(var_key.replace("_", " ").split())
                    field_words = set(field_lower.split())
                    
                    # Calcular sobreposição
                    overlap = len(var_words & field_words)
                    if overlap > 0:
                        score = (overlap / max(len(var_words), 1)) * 0.3  # Score baixo mas aceitável
                        combined_scores[variable] = score
            
            # Ordenar por score
            sorted_predictions = sorted(
                combined_scores.items(),
                key=lambda x: x[1],
                reverse=True
            )
            
            # Filtrar apenas variáveis válidas
            valid_predictions = []
            for var, score in sorted_predictions:
                # Verificar se é variável válida
                if self.variables_loader:
                    if self.variables_loader.is_valid_variable(var):
                        valid_predictions.append((var, score))
                elif "." in var and not var.startswith("field_"):
                    valid_predictions.append((var, score))
            
            # Usar a melhor predição válida
            best_prediction = valid_predictions[0] if valid_predictions else None
            
            # Se não temos predição válida mas temos learned_patterns, tentar usar a primeira válida
            if not best_prediction and sorted_predictions:
                for var, score in sorted_predictions:
                    if self.variables_loader and self.variables_loader.is_valid_variable(var):
                        best_prediction = (var, score)
                        break
            
            return {
                "success": best_prediction is not None,
                "field_text": field_text,
                "predicted_variable": best_prediction[0] if best_prediction else None,
                "confidence": best_prediction[1] if best_prediction else 0.0,
                "all_predictions": [
                    {"variable": var, "confidence": score}
                    for var, score in (valid_predictions[:5] if valid_predictions else sorted_predictions[:5])
                ],
                "method": "few_shot_learning"
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na predição: {e}")
            return {
                "success": False,
                "field_text": field_text,
                "predicted_variable": None,
                "confidence": 0.0,
                "error": str(e)
            }
    
    def _extract_category(self, variable: str) -> str:
        """Extrai categoria da variável"""
        if "." in variable:
            return variable.split(".")[0]
        return "unknown"
    
    def _extract_subcategory(self, variable: str) -> str:
        """Extrai subcategoria da variável"""
        if "." in variable:
            parts = variable.split(".")
            if len(parts) > 1:
                base = ".".join(parts[1:])
                # Remover sufixos numéricos
                base = re.sub(r'_\d+$', '', base)
                return base
        return variable
    
    def _extract_text_patterns(self, variable: str, value: Any) -> List[str]:
        """Extrai padrões de texto da variável"""
        patterns = []
        
        # Padrão baseado no nome da variável
        var_lower = variable.lower()
        
        # Remover prefixos comuns
        base_name = var_lower
        for prefix in ["tit.", "empresa.", "dep1.", "dep2.", "dep3.", "dep4.", "dep5.", "respf.", "corretor."]:
            if base_name.startswith(prefix):
                base_name = base_name[len(prefix):]
                break
        
        # Gerar variações de padrões
        patterns.append(base_name)
        patterns.append(base_name.replace("_", " "))
        
        # Padrões comuns
        if "nome" in base_name:
            patterns.extend(["nome", "nome completo", "nome do titular"])
        if "cpf" in base_name:
            patterns.extend(["cpf", "cpf do titular"])
        if "cnpj" in base_name:
            patterns.extend(["cnpj", "cnpj da empresa"])
        
        return list(set(patterns))
    
    def _extract_position_pattern(self, coordinates: List[int], variable: str) -> Optional[Dict]:
        """Extrai padrão de posição"""
        if len(coordinates) >= 2:
            return {
                "x": coordinates[0],
                "y": coordinates[1],
                "variable": variable
            }
        return None
    
    def _update_learned_patterns(self, learned_fields: Dict):
        """Atualiza padrões aprendidos"""
        for variable, data in learned_fields.items():
            if variable not in self.learned_patterns:
                self.learned_patterns[variable] = {
                    "patterns": [],
                    "frequencies": {},
                    "total_examples": 0
                }
            
            # Adicionar novos padrões
            for pattern in data.get("text_patterns", []):
                if pattern not in self.learned_patterns[variable]["patterns"]:
                    self.learned_patterns[variable]["patterns"].append(pattern)
                self.learned_patterns[variable]["frequencies"][pattern] = \
                    self.learned_patterns[variable]["frequencies"].get(pattern, 0) + 1
            
            self.learned_patterns[variable]["total_examples"] += 1
    
    def _match_text_patterns(self, field_text: str) -> List[Dict[str, Any]]:
        """Encontra matches de padrões de texto"""
        matches = []
        if not field_text or not field_text.strip():
            return matches
        
        field_lower = field_text.lower().strip()
        
        # Estratégia 1: Matching direto por padrões aprendidos
        for variable, pattern_data in self.learned_patterns.items():
            patterns = pattern_data.get("patterns", [])
            frequencies = pattern_data.get("frequencies", {})
            
            for pattern in patterns:
                pattern_lower = pattern.lower().strip()
                if pattern_lower and pattern_lower in field_lower:
                    # Calcular confiança baseada na frequência
                    frequency = frequencies.get(pattern, 1)
                    total_examples = pattern_data.get("total_examples", 1)
                    confidence = min(frequency / total_examples, 1.0)
                    
                    matches.append({
                        "variable": variable,
                        "pattern": pattern,
                        "confidence": confidence,
                        "frequency": frequency,
                        "method": "direct_pattern"
                    })
        
        # Estratégia 2: Matching por palavras-chave da variável
        # Se não encontrou matches diretos, tentar matching por palavras da variável
        if not matches:
            field_words = set(field_lower.split())
            for variable in self.learned_patterns.keys():
                # Extrair palavras da variável (ex: "empresa.razaosocial" -> ["empresa", "razaosocial", "razão", "social"])
                var_parts = variable.replace(".", " ").replace("_", " ").lower().split()
                # Adicionar variações comuns
                var_words = set(var_parts)
                for part in var_parts:
                    if "nome" in part:
                        var_words.add("nome")
                        var_words.add("name")
                    if "cpf" in part:
                        var_words.add("cpf")
                    if "cnpj" in part:
                        var_words.add("cnpj")
                    if "email" in part:
                        var_words.add("email")
                        var_words.add("e-mail")
                    if "telefone" in part or "tel" in part:
                        var_words.add("telefone")
                        var_words.add("tel")
                        var_words.add("celular")
                
                # Calcular sobreposição
                overlap = len(field_words & var_words)
                if overlap > 0:
                    confidence = overlap / max(len(var_words), 1) * 0.6  # Score menor para matching indireto
                    matches.append({
                        "variable": variable,
                        "pattern": "keyword_match",
                        "confidence": confidence,
                        "frequency": 1,
                        "method": "keyword_match"
                    })
        
        # Estratégia 3: Matching direto por nome da variável (se o texto contém partes da variável)
        if not matches:
            for variable in self.learned_patterns.keys():
                var_lower = variable.lower()
                # Se o texto contém partes significativas da variável
                var_key_parts = var_lower.split(".")[-1].replace("_", " ")  # Última parte da variável
                if var_key_parts in field_lower or any(part in field_lower for part in var_key_parts.split() if len(part) > 3):
                    matches.append({
                        "variable": variable,
                        "pattern": "variable_name_match",
                        "confidence": 0.4,  # Confiança média para matching por nome
                        "frequency": 1,
                        "method": "variable_name_match"
                    })
        
        # Ordenar por confiança
        matches.sort(key=lambda x: x["confidence"], reverse=True)
        return matches
    
    def _match_position_patterns(self, position: List[int]) -> List[Dict[str, Any]]:
        """Encontra matches de padrões de posição"""
        matches = []
        
        if len(position) < 2:
            return matches
        
        x, y = position[0], position[1]
        
        for variable, pos_data in self.position_patterns.items():
            avg_x = pos_data.get("avg_x", 0)
            avg_y = pos_data.get("avg_y", 0)
            std_x = pos_data.get("std_x", 1)
            std_y = pos_data.get("std_y", 1)
            
            # Calcular distância normalizada
            dist_x = abs(x - avg_x) / max(std_x, 1)
            dist_y = abs(y - avg_y) / max(std_y, 1)
            
            # Score baseado na proximidade (menor distância = maior score)
            score = 1.0 / (1.0 + dist_x + dist_y)
            
            if score > 0.3:  # Threshold mínimo
                matches.append({
                    "variable": variable,
                    "confidence": score,
                    "distance": (dist_x + dist_y) / 2
                })
        
        # Ordenar por confiança
        matches.sort(key=lambda x: x["confidence"], reverse=True)
        return matches
    
    def get_similar_examples(self, field_text: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Encontra exemplos similares"""
        matches = self._match_text_patterns(field_text)
        return matches[:limit]
    
    def _load_examples_automatically(self):
        """Carrega automaticamente exemplos JSON da pasta exemplos"""
        try:
            if not self.examples_dir.exists():
                logger.warning(f"⚠️ Pasta de exemplos não encontrada: {self.examples_dir}")
                return
            
            json_files = list(self.examples_dir.glob("*.json"))
            logger.info(f"📁 Encontrados {len(json_files)} arquivos JSON de exemplo")
            
            if len(json_files) == 0:
                logger.warning("⚠️ Nenhum arquivo JSON encontrado na pasta exemplos")
                return
            
            # Limitar a 50 exemplos para não sobrecarregar na inicialização
            json_files = json_files[:50]
            
            examples_loaded = 0
            for json_file in json_files:
                try:
                    with open(json_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    # Extrair campos do formato padrão (pages -> elements)
                    extracted_fields = {}
                    coordinates = {}
                    
                    if isinstance(data, dict):
                        pages = data.get("pages", [])
                        for page in pages:
                            elements = page.get("elements", [])
                            for element in elements:
                                key = element.get("key", "")
                                if key:
                                    # Nos exemplos JSON, geralmente só temos a key (variável) e coordenadas
                                    # Não temos o valor do campo, então usamos a própria key como "valor" para aprendizado
                                    # O importante é aprender os padrões de posição e estrutura
                                    extracted_fields[key] = key  # Usar a key como valor para aprendizado de padrões
                                    
                                    # Extrair coordenadas
                                    point = element.get("point", {})
                                    if point:
                                        x = point.get("X") or point.get("x", 0)
                                        y = point.get("Y") or point.get("y", 0)
                                        if x > 0 or y > 0:
                                            coordinates[key] = [x, y]
                    
                    # Aprender do exemplo se tiver campos (mesmo sem valores, aprendemos padrões de posição)
                    if extracted_fields:
                        self.learn_from_example(extracted_fields, coordinates)
                        examples_loaded += 1
                        
                except Exception as e:
                    logger.debug(f"⚠️ Erro ao carregar {json_file.name}: {e}")
                    continue
            
            # Salvar padrões aprendidos
            if examples_loaded > 0:
                self.save_patterns()
                logger.info(f"✅ Carregados {examples_loaded} exemplos e aprendidos padrões")
            
        except Exception as e:
            logger.error(f"❌ Erro ao carregar exemplos automaticamente: {e}")

# Flag de disponibilidade
FEW_SHOT_LEARNING_AVAILABLE = True

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando Few-Shot Learning...")
    
    learner = FewShotLearner()
    
    # Exemplo de aprendizado
    example = {
        "tit.nome": "João Silva",
        "tit.cpf": "123.456.789-00",
        "tit.email": "joao@email.com"
    }
    
    result = learner.learn_from_example(example)
    print(f"✅ Aprendizado: {result['success']}, Campos aprendidos: {result.get('learned_fields', 0)}")
    
    # Teste de predição
    prediction = learner.predict_field_for_new_layout("nome do titular")
    print(f"✅ Predição: {prediction['predicted_variable']}, Confiança: {prediction['confidence']:.2f}")
