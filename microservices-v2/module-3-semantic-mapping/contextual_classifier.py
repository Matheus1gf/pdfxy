"""
Classificação Contextual para PDFXY V2
Usa título, cabeçalhos e contexto do documento para melhorar classificação
"""

import logging
import re
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict, Counter

logger = logging.getLogger(__name__)

class ContextualClassifier:
    """Classificador que usa contexto do documento (títulos, cabeçalhos)"""
    
    def __init__(self):
        self.section_keywords = {
            "titular": ["titular", "dados do titular", "informações do titular", "beneficiário"],
            "empresa": ["empresa", "dados da empresa", "informações da empresa", "contratante"],
            "dependente": ["dependente", "dependentes", "filhos"],
            "responsavel": ["responsável", "responsável financeiro", "pagador"],
            "corretor": ["corretor", "agente", "vendedor"],
            "endereco": ["endereço", "localização", "residência"],
            "contato": ["contato", "telefone", "email", "comunicação"],
            "assinatura": ["assinatura", "assinado", "assinado por"]
        }
        
        self.context_patterns = {
            "tit.nome": {
                "sections": ["titular"],
                "near_keywords": ["nome", "nome completo"],
                "avoid_sections": ["dependente", "empresa"]
            },
            "tit.cpf": {
                "sections": ["titular"],
                "near_keywords": ["cpf"],
                "avoid_sections": ["dependente", "empresa"]
            },
            "empresa.cnpj": {
                "sections": ["empresa"],
                "near_keywords": ["cnpj"],
                "avoid_sections": ["titular", "dependente"]
            },
            "respf.nome": {
                "sections": ["responsavel"],
                "near_keywords": ["nome", "responsável"],
                "avoid_sections": ["titular", "dependente"]
            }
        }
    
    def extract_document_structure(self, text_blocks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Extrai estrutura do documento (títulos, cabeçalhos, seções)"""
        try:
            structure = {
                "title": None,
                "headers": [],
                "sections": [],
                "all_text": ""
            }
            
            # Ordenar blocos por posição Y (de cima para baixo)
            sorted_blocks = sorted(
                text_blocks,
                key=lambda b: b.get("bbox", [0, 0, 0, 0])[1] if isinstance(b.get("bbox"), list) else 0
            )
            
            for block in sorted_blocks:
                text = block.get("text", "").strip()
                if not text:
                    continue
                
                bbox = block.get("bbox", [])
                if isinstance(bbox, list) and len(bbox) >= 4:
                    height = bbox[3] - bbox[1]
                    width = bbox[2] - bbox[0]
                    
                    # Identificar título (geralmente maior, no topo)
                    if not structure["title"] and height > 20:
                        structure["title"] = {
                            "text": text,
                            "bbox": bbox
                        }
                    
                    # Identificar cabeçalhos (texto em maiúsculas ou com formatação especial)
                    if self._is_header(text, block):
                        structure["headers"].append({
                            "text": text,
                            "bbox": bbox,
                            "section": self._identify_section(text)
                        })
            
            # Identificar seções baseado em cabeçalhos
            structure["sections"] = self._identify_sections(structure["headers"], sorted_blocks)
            
            # Combinar todo o texto
            structure["all_text"] = " ".join([b.get("text", "") for b in sorted_blocks])
            
            return structure
            
        except Exception as e:
            logger.error(f"❌ Erro ao extrair estrutura: {e}")
            return {
                "title": None,
                "headers": [],
                "sections": [],
                "all_text": ""
            }
    
    def classify_with_context(self, field_text: str, field_bbox: List[int],
                            document_structure: Dict[str, Any],
                            nearby_text: Optional[str] = None) -> Dict[str, Any]:
        """Classifica campo usando contexto do documento"""
        try:
            # 1. Identificar seção onde o campo está localizado
            section = self._find_field_section(field_bbox, document_structure)
            
            # 2. Buscar palavras-chave próximas
            nearby_context = self._extract_nearby_context(
                field_text, field_bbox, document_structure, nearby_text
            )
            
            # 3. Combinar contexto para classificação
            context_score = self._calculate_context_score(
                field_text, section, nearby_context, document_structure
            )
            
            # 4. Aplicar padrões contextuais
            best_match = None
            best_score = 0.0
            
            for variable, pattern in self.context_patterns.items():
                score = self._match_contextual_pattern(
                    field_text, section, nearby_context, pattern, document_structure
                )
                
                if score > best_score:
                    best_score = score
                    best_match = variable
            
            return {
                "success": best_match is not None,
                "field_text": field_text,
                "predicted_variable": best_match,
                "confidence": best_score,
                "section": section,
                "nearby_context": nearby_context,
                "context_score": context_score,
                "method": "contextual"
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na classificação contextual: {e}")
            return {
                "success": False,
                "field_text": field_text,
                "predicted_variable": None,
                "confidence": 0.0,
                "method": "contextual",
                "error": str(e)
            }
    
    def _is_header(self, text: str, block: Dict[str, Any]) -> bool:
        """Identifica se um texto é um cabeçalho"""
        # Verificar se está em maiúsculas
        if text.isupper() and len(text) > 3:
            return True
        
        # Verificar tamanho da fonte (se disponível)
        font_size = block.get("font_size", 0)
        if font_size > 12:
            return True
        
        # Verificar palavras-chave de seção
        text_lower = text.lower()
        for section, keywords in self.section_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                return True
        
        return False
    
    def _identify_section(self, text: str) -> Optional[str]:
        """Identifica seção baseado no texto"""
        text_lower = text.lower()
        
        for section, keywords in self.section_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                return section
        
        return None
    
    def _identify_sections(self, headers: List[Dict], text_blocks: List[Dict]) -> List[Dict[str, Any]]:
        """Identifica seções do documento"""
        sections = []
        
        current_section = None
        current_section_start = 0
        
        for i, block in enumerate(text_blocks):
            block_y = block.get("bbox", [0, 0, 0, 0])[1] if isinstance(block.get("bbox"), list) else 0
            
            # Verificar se há cabeçalho antes deste bloco
            for header in headers:
                header_y = header.get("bbox", [0, 0, 0, 0])[1] if isinstance(header.get("bbox"), list) else 0
                
                if header_y < block_y and header_y > current_section_start:
                    section_name = header.get("section")
                    if section_name:
                        # Finalizar seção anterior
                        if current_section:
                            sections.append({
                                "name": current_section,
                                "start": current_section_start,
                                "end": header_y
                            })
                        
                        # Iniciar nova seção
                        current_section = section_name
                        current_section_start = header_y
        
        # Adicionar última seção
        if current_section:
            sections.append({
                "name": current_section,
                "start": current_section_start,
                "end": float('inf')
            })
        
        return sections
    
    def _find_field_section(self, field_bbox: List[int], structure: Dict) -> Optional[str]:
        """Encontra seção onde o campo está localizado"""
        if not field_bbox or len(field_bbox) < 2:
            return None
        
        field_y = field_bbox[1]
        
        for section in structure.get("sections", []):
            start = section.get("start", 0)
            end = section.get("end", float('inf'))
            
            if start <= field_y <= end:
                return section.get("name")
        
        return None
    
    def _extract_nearby_context(self, field_text: str, field_bbox: List[int],
                               structure: Dict, nearby_text: Optional[str]) -> Dict[str, Any]:
        """Extrai contexto próximo ao campo"""
        context = {
            "left_text": "",
            "right_text": "",
            "above_text": "",
            "below_text": "",
            "section_header": None
        }
        
        # Se houver texto próximo fornecido
        if nearby_text:
            context["nearby_text"] = nearby_text
        
        # Buscar cabeçalho da seção
        field_y = field_bbox[1] if len(field_bbox) >= 2 else 0
        
        for header in structure.get("headers", []):
            header_y = header.get("bbox", [0, 0, 0, 0])[1] if isinstance(header.get("bbox"), list) else 0
            
            if header_y < field_y and header_y > field_y - 200:  # Dentro de 200px acima
                context["section_header"] = header.get("text")
                break
        
        return context
    
    def _calculate_context_score(self, field_text: str, section: Optional[str],
                                nearby_context: Dict, structure: Dict) -> float:
        """Calcula score de contexto"""
        score = 0.5  # Base
        
        # Aumentar score se há seção identificada
        if section:
            score += 0.2
        
        # Aumentar score se há cabeçalho de seção próximo
        if nearby_context.get("section_header"):
            score += 0.2
        
        # Aumentar score se há texto próximo
        if nearby_context.get("nearby_text"):
            score += 0.1
        
        return min(score, 1.0)
    
    def _match_contextual_pattern(self, field_text: str, section: Optional[str],
                                  nearby_context: Dict, pattern: Dict,
                                  structure: Dict) -> float:
        """Combina padrão contextual"""
        score = 0.0
        
        # Verificar seção
        pattern_sections = pattern.get("sections", [])
        if section and section in pattern_sections:
            score += 0.4
        
        # Verificar palavras-chave próximas
        nearby_text = nearby_context.get("nearby_text", "")
        near_keywords = pattern.get("near_keywords", [])
        
        for keyword in near_keywords:
            if keyword.lower() in field_text.lower() or keyword.lower() in nearby_text.lower():
                score += 0.3
                break
        
        # Verificar cabeçalho da seção
        section_header = nearby_context.get("section_header", "")
        if section_header:
            for keyword in near_keywords:
                if keyword.lower() in section_header.lower():
                    score += 0.2
                    break
        
        # Penalizar seções a evitar
        avoid_sections = pattern.get("avoid_sections", [])
        if section and section in avoid_sections:
            score *= 0.5
        
        return min(score, 1.0)
    
    def enhance_classification_with_context(self, base_classification: Dict[str, Any],
                                          document_structure: Dict,
                                          field_bbox: Optional[List[int]] = None) -> Dict[str, Any]:
        """Aprimora classificação base usando contexto"""
        try:
            field_text = base_classification.get("field_text", "")
            
            if not field_bbox:
                field_bbox = [0, 0, 0, 0]
            
            # Classificação contextual
            contextual_result = self.classify_with_context(
                field_text, field_bbox, document_structure
            )
            
            # Combinar resultados
            base_confidence = base_classification.get("confidence", 0.0)
            contextual_confidence = contextual_result.get("confidence", 0.0)
            
            # Média ponderada (contexto tem peso 0.4)
            combined_confidence = (base_confidence * 0.6) + (contextual_confidence * 0.4)
            
            # Usar variável contextual se confiança maior
            if contextual_confidence > base_confidence:
                predicted_variable = contextual_result.get("predicted_variable")
            else:
                predicted_variable = base_classification.get("predicted_variable")
            
            return {
                **base_classification,
                "predicted_variable": predicted_variable,
                "confidence": combined_confidence,
                "contextual_enhancement": {
                    "original_confidence": base_confidence,
                    "contextual_confidence": contextual_confidence,
                    "section": contextual_result.get("section"),
                    "enhanced": contextual_confidence > base_confidence
                },
                "method": "enhanced_with_context"
            }
            
        except Exception as e:
            logger.error(f"❌ Erro no aprimoramento contextual: {e}")
            return base_classification

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando classificação contextual...")
    
    classifier = ContextualClassifier()
    
    # Estrutura de exemplo
    structure = {
        "headers": [
            {"text": "DADOS DO TITULAR", "bbox": [0, 0, 100, 20], "section": "titular"}
        ],
        "sections": [
            {"name": "titular", "start": 0, "end": 500}
        ]
    }
    
    result = classifier.classify_with_context(
        "nome completo",
        [10, 30, 200, 50],
        structure
    )
    
    print(f"✅ Classificação contextual: {result['predicted_variable']}, Confiança: {result['confidence']:.2f}")
