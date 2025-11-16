"""
Classificação Semântica com Modelos Transformer para PDFXY V2
Usa modelos Transformer para classificação de campos baseada em contexto
"""

import logging
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import re
from collections import defaultdict
import json

logger = logging.getLogger(__name__)

# Tentar importar bibliotecas necessárias
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("⚠️ PyTorch não disponível")

try:
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        AutoModel,
        pipeline,
        TextClassificationPipeline
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("⚠️ Transformers não disponível")

class TransformerClassifier:
    """Classificador semântico usando modelos Transformer"""
    
    def __init__(self, model_name: str = "distilbert-base-multilingual-cased", use_gpu: bool = True):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = None
        self.use_gpu = use_gpu and TORCH_AVAILABLE
        self.initialized = False
        self.classification_pipeline = None
        
        if not TRANSFORMERS_AVAILABLE:
            logger.warning("⚠️ Transformers não disponível para classificação")
            return
        
        if not TORCH_AVAILABLE:
            logger.warning("⚠️ PyTorch não disponível para classificação")
            return
        
        try:
            self._initialize_model()
        except Exception as e:
            logger.warning(f"⚠️ Classificador Transformer não pôde ser inicializado: {e}")
    
    def _initialize_model(self):
        """Inicializa o modelo Transformer"""
        try:
            logger.info(f"🧠 Inicializando classificador Transformer: {self.model_name}")
            
            # Determinar device
            if self.use_gpu and torch.cuda.is_available():
                self.device = torch.device("cuda")
                logger.info("🚀 Usando GPU")
            else:
                self.device = torch.device("cpu")
                logger.info("💻 Usando CPU")
            
            # Carregar tokenizer e modelo
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.model = AutoModel.from_pretrained(self.model_name)
                self.model.to(self.device)
                self.model.eval()
                
                # Criar pipeline de classificação zero-shot
                self.classification_pipeline = pipeline(
                    "zero-shot-classification",
                    model=self.model_name,
                    device=0 if self.use_gpu and torch.cuda.is_available() else -1
                )
                
                self.initialized = True
                logger.info(f"✅ Classificador Transformer inicializado: {self.model_name}")
                
            except Exception as e:
                logger.warning(f"⚠️ Erro ao carregar modelo específico, usando fallback: {e}")
                # Fallback: usar modelo mais simples
                self.classification_pipeline = pipeline(
                    "zero-shot-classification",
                    device=-1  # CPU
                )
                self.initialized = True
                logger.info("✅ Classificador Transformer inicializado com fallback")
            
        except Exception as e:
            logger.error(f"❌ Erro ao inicializar classificador: {e}")
            import traceback
            logger.error(traceback.format_exc())
            self.initialized = False
    
    def classify_field(self, field_text: str, context: str = "", 
                      candidate_labels: Optional[List[str]] = None) -> Dict[str, Any]:
        """Classifica campo usando Transformer"""
        if not self.initialized:
            return self._fallback_classification(field_text, context)
        
        try:
            # Preparar texto para classificação
            input_text = f"{field_text}. {context}".strip() if context else field_text
            
            # Se não houver labels candidatos, usar padrões básicos
            if not candidate_labels:
                candidate_labels = [
                    "nome",
                    "cpf",
                    "cnpj",
                    "rg",
                    "data_nascimento",
                    "email",
                    "telefone",
                    "endereco",
                    "cep",
                    "cidade",
                    "estado",
                    "valor",
                    "codigo",
                    "assinatura",
                    "data"
                ]
            
            # Classificar usando zero-shot
            if self.classification_pipeline:
                result = self.classification_pipeline(input_text, candidate_labels)
                
                return {
                    "success": True,
                    "field_text": field_text,
                    "context": context,
                    "predicted_label": result["labels"][0] if result["labels"] else None,
                    "confidence": result["scores"][0] if result["scores"] else 0.0,
                    "all_scores": dict(zip(result["labels"], result["scores"])),
                    "model": self.model_name
                }
            else:
                return self._fallback_classification(field_text, context)
                
        except Exception as e:
            logger.error(f"❌ Erro na classificação Transformer: {e}")
            return self._fallback_classification(field_text, context)
    
    def classify_with_ontology(self, field_text: str, context: str = "",
                               ontology: Optional[Dict] = None) -> Dict[str, Any]:
        """Classifica campo usando ontologia como labels candidatos"""
        if not self.initialized:
            return self._fallback_classification(field_text, context)
        
        try:
            # Extrair labels candidatos da ontologia
            candidate_labels = []
            if ontology:
                for category, data in ontology.items():
                    if isinstance(data, dict) and "subcategories" in data:
                        for subcat in data["subcategories"].keys():
                            if subcat not in candidate_labels:
                                candidate_labels.append(subcat)
            
            # Se não houver labels da ontologia, usar padrões básicos
            if not candidate_labels:
                candidate_labels = [
                    "nome", "cpf", "cnpj", "rg", "data_nascimento",
                    "email", "telefone", "endereco", "cep", "cidade",
                    "estado", "valor", "codigo", "assinatura", "data"
                ]
            
            return self.classify_field(field_text, context, candidate_labels)
            
        except Exception as e:
            logger.error(f"❌ Erro na classificação com ontologia: {e}")
            return self._fallback_classification(field_text, context)
    
    def classify_multiple_fields(self, fields: List[Dict[str, Any]],
                                ontology: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """Classifica múltiplos campos"""
        results = []
        
        for field in fields:
            field_text = field.get("label_text", field.get("text", ""))
            context = field.get("contextual_text", field.get("context", ""))
            
            classification = self.classify_with_ontology(field_text, context, ontology)
            
            result = field.copy()
            result.update({
                "classification": classification,
                "predicted_label": classification.get("predicted_label"),
                "confidence": classification.get("confidence", 0.0)
            })
            
            results.append(result)
        
        return results
    
    def _fallback_classification(self, field_text: str, context: str) -> Dict[str, Any]:
        """Classificação fallback usando padrões"""
        try:
            text_lower = f"{field_text} {context}".lower()
            
            # Padrões básicos
            patterns = {
                "nome": ["nome", "name"],
                "cpf": ["cpf"],
                "cnpj": ["cnpj"],
                "rg": ["rg", "identidade"],
                "data_nascimento": ["nascimento", "data de nascimento"],
                "email": ["email", "e-mail"],
                "telefone": ["telefone", "tel", "celular"],
                "endereco": ["endereço", "logradouro", "rua"],
                "cep": ["cep"],
                "cidade": ["cidade", "município"],
                "estado": ["estado", "uf"],
                "valor": ["valor", "preço"],
                "codigo": ["código", "cod"],
                "assinatura": ["assinatura", "signature"],
                "data": ["data", "date"]
            }
            
            best_match = None
            best_score = 0.0
            
            for label, pattern_list in patterns.items():
                for pattern in pattern_list:
                    if pattern in text_lower:
                        score = len(pattern) / len(text_lower) if text_lower else 0.0
                        if score > best_score:
                            best_score = score
                            best_match = label
            
            return {
                "success": best_match is not None,
                "field_text": field_text,
                "context": context,
                "predicted_label": best_match,
                "confidence": best_score,
                "model": "fallback_patterns"
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na classificação fallback: {e}")
            return {
                "success": False,
                "field_text": field_text,
                "context": context,
                "predicted_label": None,
                "confidence": 0.0,
                "model": "fallback_patterns",
                "error": str(e)
            }

class SemanticClassifier:
    """Classificador semântico completo combinando Transformer e regras"""
    
    def __init__(self, model_name: str = "distilbert-base-multilingual-cased"):
        self.transformer_classifier = TransformerClassifier(model_name)
        self.ontology = None
    
    def set_ontology(self, ontology: Dict[str, Any]):
        """Define ontologia para uso na classificação"""
        self.ontology = ontology
    
    def classify_field_semantic(self, field_text: str, context: str = "",
                               field_type: Optional[str] = None) -> Dict[str, Any]:
        """Classifica campo semanticamente usando múltiplas abordagens"""
        try:
            # 1. Classificação com Transformer
            transformer_result = self.transformer_classifier.classify_with_ontology(
                field_text, context, self.ontology
            )
            
            # 2. Classificação com padrões (fallback)
            pattern_result = self.transformer_classifier._fallback_classification(field_text, context)
            
            # 3. Combinar resultados
            combined_result = self._combine_results(transformer_result, pattern_result, field_type)
            
            return combined_result
            
        except Exception as e:
            logger.error(f"❌ Erro na classificação semântica: {e}")
            return {
                "success": False,
                "field_text": field_text,
                "context": context,
                "predicted_label": None,
                "confidence": 0.0,
                "error": str(e)
            }
    
    def _combine_results(self, transformer_result: Dict, pattern_result: Dict,
                        field_type: Optional[str] = None) -> Dict[str, Any]:
        """Combina resultados de diferentes classificadores"""
        try:
            # Usar resultado do Transformer se confiança > 0.5
            if transformer_result.get("confidence", 0.0) > 0.5:
                primary_result = transformer_result
                secondary_result = pattern_result
            else:
                primary_result = pattern_result
                secondary_result = transformer_result
            
            # Ajustar baseado no tipo de campo se disponível
            predicted_label = primary_result.get("predicted_label")
            if field_type:
                # Ajustar label baseado no tipo de campo
                if field_type == "checkbox" and predicted_label not in ["sim", "não", "sim_nao"]:
                    predicted_label = "sim_nao"
                elif field_type == "signature_field" and predicted_label != "assinatura":
                    predicted_label = "assinatura"
            
            # Calcular confiança combinada
            transformer_conf = transformer_result.get("confidence", 0.0)
            pattern_conf = pattern_result.get("confidence", 0.0)
            
            # Média ponderada (Transformer tem mais peso)
            combined_confidence = (transformer_conf * 0.7) + (pattern_conf * 0.3)
            
            return {
                "success": predicted_label is not None,
                "field_text": primary_result.get("field_text", ""),
                "context": primary_result.get("context", ""),
                "predicted_label": predicted_label,
                "confidence": combined_confidence,
                "transformer_result": transformer_result,
                "pattern_result": pattern_result,
                "field_type": field_type,
                "method": "combined"
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na combinação de resultados: {e}")
            return transformer_result

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando classificador Transformer...")
    
    classifier = TransformerClassifier()
    print(f"✅ Classificador inicializado: {classifier.initialized}")
    
    if classifier.initialized:
        result = classifier.classify_field("nome do titular", "Este campo contém o nome completo")
        print(f"✅ Classificação: {result['predicted_label']} (confiança: {result['confidence']:.2f})")
    else:
        result = classifier._fallback_classification("nome do titular", "")
        print(f"✅ Fallback: {result['predicted_label']} (confiança: {result['confidence']:.2f})")
