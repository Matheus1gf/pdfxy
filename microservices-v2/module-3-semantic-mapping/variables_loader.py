"""
Carregador de Variáveis do arquivo estatisticas_variaveis.txt
Extrai todas as 17.072 variáveis para uso no mapeamento semântico
"""

import logging
import re
from pathlib import Path
from typing import Set, List, Dict, Any
from collections import defaultdict

logger = logging.getLogger(__name__)

class VariablesLoader:
    """Carrega todas as variáveis do arquivo estatisticas_variaveis.txt"""
    
    def __init__(self, stats_file: str = "../../estatisticas_variaveis.txt"):
        # Resolver caminho absoluto
        base_path = Path(__file__).parent.parent.parent
        stats_path = base_path / "estatisticas_variaveis.txt"
        if not stats_path.exists():
            stats_path = Path(stats_file)
            if not stats_path.is_absolute():
                stats_path = base_path / stats_file
        
        self.stats_file = stats_path
        self.variables: Set[str] = set()
        self.variables_by_category: Dict[str, List[str]] = defaultdict(list)
        self.variables_by_keyword: Dict[str, List[str]] = defaultdict(list)
        
    def load_all_variables(self) -> Set[str]:
        """Carrega todas as variáveis do arquivo"""
        try:
            if not self.stats_file.exists():
                logger.warning(f"⚠️ Arquivo não encontrado: {self.stats_file}")
                return set()
            
            logger.info(f"📚 Carregando variáveis de: {self.stats_file}")
            
            with open(self.stats_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            in_details = False
            current_category = None
            
            for line in lines:
                line = line.strip()
                
                # Detectar início da seção de detalhes
                if "DETALHES POR CATEGORIA" in line:
                    in_details = True
                    continue
                
                # Detectar categoria (ex: "TIT.:")
                if in_details and line.endswith(":") and not line.startswith("-"):
                    current_category = line.rstrip(":").rstrip(".").lower()
                    continue
                
                # Extrair variáveis (linhas que começam com "- ")
                if in_details and line.startswith("- "):
                    var = line[2:].strip()
                    if var and ("." in var or var in ["proposal", "signature", "local", "data"]):
                        self.variables.add(var)
                        if current_category:
                            self.variables_by_category[current_category].append(var)
                        
                        # Indexar por palavras-chave
                        var_lower = var.lower()
                        var_parts = var.replace(".", " ").replace("_", " ").split()
                        for part in var_parts:
                            if len(part) > 2:  # Ignorar palavras muito curtas
                                self.variables_by_keyword[part].append(var)
            
            logger.info(f"✅ Carregadas {len(self.variables)} variáveis de {len(self.variables_by_category)} categorias")
            return self.variables
            
        except Exception as e:
            logger.error(f"❌ Erro ao carregar variáveis: {e}")
            return set()
    
    def find_variables_by_text(self, text: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Encontra variáveis que correspondem ao texto"""
        if not text or not text.strip():
            return []
        
        text_lower = text.lower().strip()
        text_words = set(text_lower.split())
        
        matches = []
        
        # Priorizar variáveis comuns (tit., empresa., dep1., etc.)
        common_prefixes = ["tit.", "empresa.", "dep1.", "dep2.", "dep3.", "dep4.", "dep5.", "respf.", "corretor."]
        
        # Variáveis mais comuns (do arquivo de estatísticas)
        top_variables = {
            "tit.nome": 1.0,
            "tit.cpf": 1.0,
            "empresa.cnpj": 1.0,
            "empresa.razaosocial": 1.0,
            "tit.email": 0.9,
            "tit.tel_celular": 0.9,
            "tit.rg_numero": 0.9,
            "tit.nascimento": 0.9,
            "corretor.nome": 0.8,
            "respf.nome": 0.8
        }
        
        # Buscar por palavras-chave
        for word in text_words:
            if len(word) > 2 and word in self.variables_by_keyword:
                for var in self.variables_by_keyword[word]:
                    # Calcular score de correspondência
                    var_parts = set(var.replace(".", " ").replace("_", " ").lower().split())
                    overlap = len(text_words & var_parts)
                    base_score = overlap / max(len(var_parts), 1)
                    
                    # Bonus para variáveis com prefixos comuns
                    bonus = 0.0
                    for prefix in common_prefixes:
                        if var.startswith(prefix):
                            bonus = 0.3
                            break
                    
                    # Bonus extra para variáveis top
                    if var in top_variables:
                        bonus += top_variables[var] * 0.2
                    
                    # Penalizar variáveis muito específicas (com números longos)
                    penalty = 0.0
                    if re.search(r'\d{6,}', var):  # Números com 6+ dígitos
                        penalty = 0.2
                    
                    score = base_score + bonus - penalty
                    
                    matches.append({
                        "variable": var,
                        "score": score,
                        "matched_words": list(text_words & var_parts),
                        "method": "keyword_match"
                    })
        
        # Buscar também por correspondência direta no texto completo
        for var in self.variables:
            var_lower = var.lower()
            var_key = var_lower.split(".")[-1] if "." in var_lower else var_lower
            
            # Se a chave da variável está no texto
            if var_key in text_lower or any(part in text_lower for part in var_key.split("_") if len(part) > 3):
                var_parts = set(var.replace(".", " ").replace("_", " ").lower().split())
                overlap = len(text_words & var_parts)
                if overlap > 0:
                    base_score = overlap / max(len(var_parts), 1)
                    
                    # Bonus para prefixos comuns
                    bonus = 0.0
                    for prefix in common_prefixes:
                        if var.startswith(prefix):
                            bonus = 0.4
                            break
                    
                    # Bonus extra para variáveis top
                    if var in top_variables:
                        bonus += top_variables[var] * 0.3
                    
                    score = base_score + bonus
                    
                    # Verificar se já não está na lista
                    existing = next((m for m in matches if m["variable"] == var), None)
                    if not existing or score > existing["score"]:
                        if existing:
                            matches.remove(existing)
                        matches.append({
                            "variable": var,
                            "score": score,
                            "matched_words": list(text_words & var_parts),
                            "method": "direct_match"
                        })
        
        # Remover duplicatas e ordenar por score
        seen = set()
        unique_matches = []
        for match in matches:
            if match["variable"] not in seen:
                seen.add(match["variable"])
                unique_matches.append(match)
        
        unique_matches.sort(key=lambda x: x["score"], reverse=True)
        return unique_matches[:limit]
    
    def get_variables_by_category(self, category: str) -> List[str]:
        """Retorna todas as variáveis de uma categoria"""
        return self.variables_by_category.get(category.lower(), [])
    
    def is_valid_variable(self, variable: str) -> bool:
        """Verifica se uma variável é válida (existe no arquivo)"""
        return variable in self.variables

if __name__ == "__main__":
    loader = VariablesLoader()
    variables = loader.load_all_variables()
    print(f"✅ Carregadas {len(variables)} variáveis")
    print(f"Exemplos: {list(sorted(variables))[:10]}")
    
    # Testar busca
    matches = loader.find_variables_by_text("nome do titular")
    print(f"\nBusca por 'nome do titular': {len(matches)} matches")
    for match in matches[:5]:
        print(f"  - {match['variable']} (score: {match['score']:.2f})")

