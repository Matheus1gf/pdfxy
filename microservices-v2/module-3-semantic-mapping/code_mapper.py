"""
Mapeamento de Códigos para PDFXY V2
Mapeia códigos ANS, produtos, faixas etárias e outros códigos padronizados
"""

import logging
import re
import json
from typing import Dict, List, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

class CodeMapper:
    """Mapeador de códigos padronizados (ANS, produtos, faixas etárias)"""
    
    def __init__(self):
        self.ans_codes = self._load_ans_codes()
        self.product_codes = self._load_product_codes()
        self.age_ranges = self._load_age_ranges()
        self.uf_codes = self._load_uf_codes()
        self.cbo_codes = self._load_cbo_codes()
    
    def _load_ans_codes(self) -> Dict[str, Dict[str, Any]]:
        """Carrega códigos ANS (Agência Nacional de Saúde)"""
        # Códigos ANS mais comuns
        return {
            "322938": {"name": "Unimed", "type": "operadora"},
            "322939": {"name": "Unimed", "type": "operadora"},
            "322940": {"name": "Unimed", "type": "operadora"},
            "490686211": {"name": "Unimed", "type": "operadora"},
            "490688218": {"name": "Unimed", "type": "operadora"},
            "490692216": {"name": "Unimed", "type": "operadora"},
            "490870218": {"name": "Unimed", "type": "operadora"}
        }
    
    def _load_product_codes(self) -> Dict[str, Dict[str, Any]]:
        """Carrega códigos de produtos"""
        return {
            "essencial": {"name": "Plano Essencial", "category": "odonto"},
            "essencial_plus": {"name": "Plano Essencial Plus", "category": "odonto"},
            "essencial_plus_doc": {"name": "Plano Essencial Plus Doc", "category": "odonto"},
            "pleno": {"name": "Plano Pleno", "category": "odonto"},
            "combo_mais_saude": {"name": "Combo Mais Saúde", "category": "combo"},
            "aeromedico": {"name": "Aeromédico", "category": "acessorio"},
            "sos": {"name": "SOS", "category": "acessorio"}
        }
    
    def _load_age_ranges(self) -> Dict[str, Dict[str, Any]]:
        """Carrega faixas etárias"""
        return {
            "0-18": {"min": 0, "max": 18, "description": "Criança/Adolescente"},
            "19-29": {"min": 19, "max": 29, "description": "Jovem Adulto"},
            "30-39": {"min": 30, "max": 39, "description": "Adulto Jovem"},
            "40-49": {"min": 40, "max": 49, "description": "Adulto"},
            "50-59": {"min": 50, "max": 59, "description": "Meia Idade"},
            "60-69": {"min": 60, "max": 69, "description": "Idoso"},
            "70+": {"min": 70, "max": 999, "description": "Idoso Avançado"}
        }
    
    def _load_uf_codes(self) -> Dict[str, str]:
        """Carrega códigos de UF (Unidades Federativas)"""
        return {
            "AC": "Acre", "AL": "Alagoas", "AP": "Amapá", "AM": "Amazonas",
            "BA": "Bahia", "CE": "Ceará", "DF": "Distrito Federal", "ES": "Espírito Santo",
            "GO": "Goiás", "MA": "Maranhão", "MT": "Mato Grosso", "MS": "Mato Grosso do Sul",
            "MG": "Minas Gerais", "PA": "Pará", "PB": "Paraíba", "PR": "Paraná",
            "PE": "Pernambuco", "PI": "Piauí", "RJ": "Rio de Janeiro", "RN": "Rio Grande do Norte",
            "RS": "Rio Grande do Sul", "RO": "Rondônia", "RR": "Roraima", "SC": "Santa Catarina",
            "SP": "São Paulo", "SE": "Sergipe", "TO": "Tocantins"
        }
    
    def _load_cbo_codes(self) -> Dict[str, Dict[str, Any]]:
        """Carrega códigos CBO (Classificação Brasileira de Ocupações)"""
        # Códigos CBO mais comuns
        return {
            "225105": {"name": "Médico", "category": "saude"},
            "225110": {"name": "Médico de Família e Comunidade", "category": "saude"},
            "225120": {"name": "Médico Pediatra", "category": "saude"},
            "225130": {"name": "Médico Clínico", "category": "saude"},
            "225140": {"name": "Médico Especialista", "category": "saude"},
            "225150": {"name": "Médico Veterinário", "category": "saude"},
            "322105": {"name": "Técnico de Enfermagem", "category": "saude"},
            "322110": {"name": "Auxiliar de Enfermagem", "category": "saude"},
            "322115": {"name": "Enfermeiro", "category": "saude"}
        }
    
    def map_ans_code(self, code: str) -> Dict[str, Any]:
        """Mapeia código ANS"""
        code_clean = str(code).strip()
        
        # Buscar código exato
        if code_clean in self.ans_codes:
            return {
                "success": True,
                "code": code_clean,
                "mapped_data": self.ans_codes[code_clean],
                "type": "ans_code"
            }
        
        # Buscar código parcial (últimos dígitos)
        for ans_code, data in self.ans_codes.items():
            if ans_code.endswith(code_clean) or code_clean.endswith(ans_code):
                return {
                    "success": True,
                    "code": code_clean,
                    "mapped_data": data,
                    "type": "ans_code",
                    "partial_match": True
                }
        
        return {
            "success": False,
            "code": code_clean,
            "mapped_data": None,
            "type": "ans_code"
        }
    
    def map_product_code(self, code: str) -> Dict[str, Any]:
        """Mapeia código de produto"""
        code_lower = code.lower().strip()
        
        # Buscar código exato
        if code_lower in self.product_codes:
            return {
                "success": True,
                "code": code,
                "mapped_data": self.product_codes[code_lower],
                "type": "product_code"
            }
        
        # Buscar por palavras-chave
        for prod_code, data in self.product_codes.items():
            if prod_code in code_lower or any(keyword in code_lower for keyword in prod_code.split("_")):
                return {
                    "success": True,
                    "code": code,
                    "mapped_data": data,
                    "type": "product_code",
                    "partial_match": True
                }
        
        return {
            "success": False,
            "code": code,
            "mapped_data": None,
            "type": "product_code"
        }
    
    def map_age_range(self, age: int) -> Dict[str, Any]:
        """Mapeia faixa etária baseado na idade"""
        try:
            age_int = int(age)
            
            for range_key, range_data in self.age_ranges.items():
                if range_data["min"] <= age_int <= range_data["max"]:
                    return {
                        "success": True,
                        "age": age_int,
                        "range": range_key,
                        "mapped_data": range_data,
                        "type": "age_range"
                    }
            
            return {
                "success": False,
                "age": age_int,
                "range": None,
                "mapped_data": None,
                "type": "age_range"
            }
            
        except (ValueError, TypeError):
            return {
                "success": False,
                "age": age,
                "range": None,
                "mapped_data": None,
                "type": "age_range",
                "error": "Idade inválida"
            }
    
    def map_uf_code(self, code: str) -> Dict[str, Any]:
        """Mapeia código de UF"""
        code_upper = code.upper().strip()
        
        if code_upper in self.uf_codes:
            return {
                "success": True,
                "code": code_upper,
                "mapped_data": {"name": self.uf_codes[code_upper]},
                "type": "uf_code"
            }
        
        # Buscar por nome do estado
        for uf_code, state_name in self.uf_codes.items():
            if state_name.upper() == code_upper or state_name.upper().startswith(code_upper):
                return {
                    "success": True,
                    "code": uf_code,
                    "mapped_data": {"name": state_name},
                    "type": "uf_code",
                    "matched_by_name": True
                }
        
        return {
            "success": False,
            "code": code_upper,
            "mapped_data": None,
            "type": "uf_code"
        }
    
    def map_cbo_code(self, code: str) -> Dict[str, Any]:
        """Mapeia código CBO"""
        code_clean = str(code).strip()
        
        if code_clean in self.cbo_codes:
            return {
                "success": True,
                "code": code_clean,
                "mapped_data": self.cbo_codes[code_clean],
                "type": "cbo_code"
            }
        
        return {
            "success": False,
            "code": code_clean,
            "mapped_data": None,
            "type": "cbo_code"
        }
    
    def map_code(self, code: str, code_type: Optional[str] = None) -> Dict[str, Any]:
        """Mapeia código automaticamente detectando o tipo"""
        if code_type:
            # Mapear por tipo específico
            mappers = {
                "ans": self.map_ans_code,
                "product": self.map_product_code,
                "uf": self.map_uf_code,
                "cbo": self.map_cbo_code
            }
            
            if code_type.lower() in mappers:
                return mappers[code_type.lower()](code)
        
        # Tentar detectar tipo automaticamente
        code_str = str(code).strip()
        
        # Tentar ANS (código numérico longo)
        if code_str.isdigit() and len(code_str) >= 6:
            ans_result = self.map_ans_code(code_str)
            if ans_result["success"]:
                return ans_result
        
        # Tentar UF (2 letras)
        if len(code_str) == 2 and code_str.isalpha():
            uf_result = self.map_uf_code(code_str)
            if uf_result["success"]:
                return uf_result
        
        # Tentar CBO (6 dígitos)
        if code_str.isdigit() and len(code_str) == 6:
            cbo_result = self.map_cbo_code(code_str)
            if cbo_result["success"]:
                return cbo_result
        
        # Tentar produto (texto)
        if not code_str.isdigit():
            prod_result = self.map_product_code(code_str)
            if prod_result["success"]:
                return prod_result
        
        return {
            "success": False,
            "code": code_str,
            "mapped_data": None,
            "type": "unknown"
        }
    
    def map_multiple_codes(self, codes: List[str], code_types: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Mapeia múltiplos códigos"""
        results = []
        
        for i, code in enumerate(codes):
            code_type = code_types[i] if code_types and i < len(code_types) else None
            result = self.map_code(code, code_type)
            results.append(result)
        
        return results

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando mapeamento de códigos...")
    
    mapper = CodeMapper()
    
    # Testar ANS
    ans_result = mapper.map_ans_code("322938")
    print(f"✅ ANS: {ans_result['success']}, {ans_result.get('mapped_data', {})}")
    
    # Testar produto
    prod_result = mapper.map_product_code("essencial")
    print(f"✅ Produto: {prod_result['success']}, {prod_result.get('mapped_data', {})}")
    
    # Testar faixa etária
    age_result = mapper.map_age_range(35)
    print(f"✅ Faixa etária: {age_result['success']}, {age_result.get('range', 'N/A')}")
    
    # Testar UF
    uf_result = mapper.map_uf_code("SP")
    print(f"✅ UF: {uf_result['success']}, {uf_result.get('mapped_data', {})}")
    
    # Testar auto-detecção
    auto_result = mapper.map_code("322938")
    print(f"✅ Auto-detecção: {auto_result['success']}, Tipo: {auto_result.get('type', 'N/A')}")
