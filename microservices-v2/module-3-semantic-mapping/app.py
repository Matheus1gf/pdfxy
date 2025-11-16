"""
Módulo III: Mapeamento Semântico (PLN)
Responsabilidade: Classificação do significado do campo (rótulo → Variável de Negócio)
Tecnologia: Classificação de Texto (Modelos Transformer), Few-Shot Learning, Lógica de Negócio
Funcionalidades: Desambiguação semântica, validação sintática, mapeamento contextual
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import logging
from pathlib import Path
import asyncio
from typing import Dict, Any, List, Optional, Tuple
import json
from datetime import datetime
import re
import numpy as np
from collections import defaultdict, Counter
import pickle
import os

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="PDFXY - Módulo III: Mapeamento Semântico (PLN)",
    description="Classificação do significado do campo (rótulo → Variável de Negócio)",
    version="2.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Importar variáveis de disponibilidade dos módulos
try:
    from transformer_classifier import TRANSFORMER_CLASSIFIER_AVAILABLE
except ImportError:
    TRANSFORMER_CLASSIFIER_AVAILABLE = False

try:
    from few_shot_learner import FewShotLearner, FEW_SHOT_LEARNING_AVAILABLE
except ImportError:
    FEW_SHOT_LEARNING_AVAILABLE = False
    FewShotLearner = None

try:
    from contextual_classifier import CONTEXTUAL_CLASSIFIER_AVAILABLE
except ImportError:
    CONTEXTUAL_CLASSIFIER_AVAILABLE = False

try:
    from code_mapper import CODE_MAPPER_AVAILABLE
except ImportError:
    CODE_MAPPER_AVAILABLE = False

try:
    from model_fine_tuner import MODEL_OPTIMIZATION_AVAILABLE
except ImportError:
    MODEL_OPTIMIZATION_AVAILABLE = False

class SemanticMappingService:
    """Serviço de mapeamento semântico"""
    
    def __init__(self):
        self.ontology = self._load_ontology()
        self.field_patterns = self._load_field_patterns()
        self.validation_rules = self._load_validation_rules()
        
        # Inicializar classificador Transformer se disponível
        if TRANSFORMER_CLASSIFIER_AVAILABLE:
            try:
                self.transformer_classifier = TransformerClassifier()
                self.semantic_classifier = SemanticClassifier()
                self.semantic_classifier.set_ontology(self.ontology)
                logger.info("✅ Classificador Transformer inicializado")
            except Exception as e:
                logger.warning(f"⚠️ Erro ao inicializar classificador Transformer: {e}")
                self.transformer_classifier = None
                self.semantic_classifier = None
        else:
            self.transformer_classifier = None
            self.semantic_classifier = None
        
        # Inicializar Few-Shot Learner se disponível
        if FEW_SHOT_LEARNING_AVAILABLE:
            try:
                self.few_shot_learner = FewShotLearner()
                logger.info("✅ Few-Shot Learner inicializado")
            except Exception as e:
                logger.warning(f"⚠️ Erro ao inicializar Few-Shot Learner: {e}")
                self.few_shot_learner = None
        else:
            self.few_shot_learner = None
        
        # Inicializar Classificador Contextual se disponível
        if CONTEXTUAL_CLASSIFIER_AVAILABLE:
            try:
                self.contextual_classifier = ContextualClassifier()
                logger.info("✅ Classificador Contextual inicializado")
            except Exception as e:
                logger.warning(f"⚠️ Erro ao inicializar Classificador Contextual: {e}")
                self.contextual_classifier = None
        else:
            self.contextual_classifier = None
        
        # Inicializar Mapeador de Códigos se disponível
        if CODE_MAPPER_AVAILABLE:
            try:
                self.code_mapper = CodeMapper()
                logger.info("✅ Mapeador de Códigos inicializado")
            except Exception as e:
                logger.warning(f"⚠️ Erro ao inicializar Mapeador de Códigos: {e}")
                self.code_mapper = None
        else:
            self.code_mapper = None
        
        # Inicializar otimizadores de modelos se disponíveis
        if MODEL_OPTIMIZATION_AVAILABLE:
            try:
                self.fine_tuner = ModelFineTuner()
                self.model_optimizer = ModelOptimizer()
                self.model_ensemble = ModelEnsemble()
                logger.info("✅ Otimizadores de modelos inicializados")
            except Exception as e:
                logger.warning(f"⚠️ Erro ao inicializar otimizadores: {e}")
                self.fine_tuner = None
                self.model_optimizer = None
                self.model_ensemble = None
        else:
            self.fine_tuner = None
            self.model_optimizer = None
            self.model_ensemble = None
        
        logger.info("🧠 Serviço de Mapeamento Semântico inicializado")
    
    def _load_ontology(self) -> Dict[str, Any]:
        """Carrega ontologia padronizada baseada nas 17.072 variáveis"""
        try:
            # Tentar carregar ontologia pré-construída
            ontology_file = Path(__file__).parent / "ontology.json"
            if ontology_file.exists():
                with open(ontology_file, "r", encoding="utf-8") as f:
                    ontology_data = json.load(f)
                    logger.info("✅ Ontologia carregada do arquivo")
                    return ontology_data.get("categories", {})
            
            # Fallback: construir ontologia básica
            logger.info("⚠️ Arquivo de ontologia não encontrado, usando estrutura básica")
            ontology = {
                "tit": {
                    "description": "Dados do Titular",
                    "subcategories": ["nome", "cpf", "rg", "nascimento", "sexo", "estado_civil", "endereco", "contato"],
                    "priority": 1
                },
                "empresa": {
                    "description": "Dados da Empresa",
                    "subcategories": ["razaosocial", "cnpj", "sede", "email", "resp"],
                    "priority": 2
                },
                "dep1": {
                    "description": "Dependente 1",
                    "subcategories": ["nome", "cpf", "rg", "nascimento", "sexo", "parentesco"],
                    "priority": 3
                },
                "dep2": {
                    "description": "Dependente 2",
                    "subcategories": ["nome", "cpf", "rg", "nascimento", "sexo", "parentesco"],
                    "priority": 4
                },
                "dep3": {
                    "description": "Dependente 3",
                    "subcategories": ["nome", "cpf", "rg", "nascimento", "sexo", "parentesco"],
                    "priority": 5
                },
                "dep4": {
                    "description": "Dependente 4",
                    "subcategories": ["nome", "cpf", "rg", "nascimento", "sexo", "parentesco"],
                    "priority": 6
                },
                "dep5": {
                    "description": "Dependente 5",
                    "subcategories": ["nome", "cpf", "rg", "nascimento", "sexo", "parentesco"],
                    "priority": 7
                },
                "respf": {
                    "description": "Responsável Financeiro",
                    "subcategories": ["nome", "cpf", "rg", "contato"],
                    "priority": 8
                },
                "corretor": {
                    "description": "Corretor",
                    "subcategories": ["nome", "codigo", "contato"],
                    "priority": 9
                },
                "signature": {
                    "description": "Assinaturas",
                    "subcategories": ["assinatura", "data", "local"],
                    "priority": 10
                }
            }
            
            return ontology
            
        except Exception as e:
            logger.error(f"❌ Erro ao carregar ontologia: {e}")
            return {}
    
    def _load_field_patterns(self) -> Dict[str, List[str]]:
        """Carrega padrões de campos para classificação"""
        patterns = {
            "tit.nome": [
                "nome", "nome completo", "nome do titular", "titular", "nome titular",
                "nome do beneficiário", "beneficiário", "nome do segurado"
            ],
            "tit.cpf": [
                "cpf", "cpf do titular", "cpf titular", "cpf do beneficiário",
                "cpf beneficiário", "cpf do segurado", "cpf segurado"
            ],
            "tit.rg_numero": [
                "rg", "rg do titular", "rg titular", "rg do beneficiário",
                "rg beneficiário", "rg do segurado", "rg segurado", "identidade"
            ],
            "tit.nascimento": [
                "nascimento", "data de nascimento", "nascimento do titular",
                "nascimento titular", "nascimento do beneficiário", "nascimento beneficiário"
            ],
            "tit.sexo": [
                "sexo", "sexo do titular", "sexo titular", "sexo do beneficiário",
                "sexo beneficiário", "masculino", "feminino"
            ],
            "tit.estado_civil": [
                "estado civil", "estado civil do titular", "estado civil titular",
                "estado civil do beneficiário", "estado civil beneficiário", "civil"
            ],
            "tit.logradouro": [
                "endereço", "logradouro", "rua", "avenida", "endereço do titular",
                "endereço titular", "endereço do beneficiário", "endereço beneficiário"
            ],
            "tit.numero": [
                "número", "número do endereço", "número da casa", "número da residência"
            ],
            "tit.bairro": [
                "bairro", "bairro do titular", "bairro titular", "bairro do beneficiário",
                "bairro beneficiário"
            ],
            "tit.cep": [
                "cep", "cep do titular", "cep titular", "cep do beneficiário",
                "cep beneficiário", "código postal"
            ],
            "tit.email": [
                "email", "e-mail", "email do titular", "email titular",
                "email do beneficiário", "email beneficiário", "correio eletrônico"
            ],
            "tit.tel_celular": [
                "telefone", "celular", "telefone do titular", "telefone titular",
                "telefone do beneficiário", "telefone beneficiário", "contato"
            ],
            "empresa.razaosocial": [
                "razão social", "nome da empresa", "empresa", "nome empresarial",
                "denominação social", "razão social da empresa"
            ],
            "empresa.cnpj": [
                "cnpj", "cnpj da empresa", "cnpj empresa", "cadastro nacional",
                "cadastro nacional da pessoa jurídica"
            ],
            "empresa.sede": [
                "sede", "sede da empresa", "sede empresa", "endereço da empresa",
                "endereço empresa", "localização da empresa"
            ],
            "empresa.email": [
                "email da empresa", "email empresa", "e-mail da empresa",
                "correio eletrônico da empresa"
            ],
            "respf.nome": [
                "nome do responsável", "responsável financeiro", "responsável",
                "nome do responsável financeiro", "responsável pelo pagamento"
            ],
            "respf.cpf": [
                "cpf do responsável", "cpf responsável", "cpf do responsável financeiro",
                "cpf responsável financeiro"
            ],
            "corretor.nome": [
                "nome do corretor", "corretor", "nome corretor", "nome do agente",
                "agente", "nome do vendedor", "vendedor"
            ],
            "corretor.codigo": [
                "código do corretor", "código corretor", "código do agente",
                "código agente", "código do vendedor", "código vendedor"
            ]
        }
        
        return patterns
    
    def _load_validation_rules(self) -> Dict[str, Dict[str, Any]]:
        """Carrega regras de validação sintática"""
        rules = {
            "cpf": {
                "pattern": r"^\d{3}\.?\d{3}\.?\d{3}-?\d{2}$",
                "description": "CPF deve ter formato XXX.XXX.XXX-XX",
                "validator": self._validate_cpf
            },
            "cnpj": {
                "pattern": r"^\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}$",
                "description": "CNPJ deve ter formato XX.XXX.XXX/XXXX-XX",
                "validator": self._validate_cnpj
            },
            "cep": {
                "pattern": r"^\d{5}-?\d{3}$",
                "description": "CEP deve ter formato XXXXX-XXX",
                "validator": self._validate_cep
            },
            "telefone": {
                "pattern": r"^\(\d{2}\)\s?\d{4,5}-?\d{4}$",
                "description": "Telefone deve ter formato (XX) XXXX-XXXX ou (XX) XXXXX-XXXX",
                "validator": self._validate_telefone
            },
            "email": {
                "pattern": r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$",
                "description": "Email deve ter formato válido",
                "validator": self._validate_email
            },
            "data": {
                "pattern": r"^\d{2}/\d{2}/\d{4}$",
                "description": "Data deve ter formato DD/MM/AAAA",
                "validator": self._validate_data
            }
        }
        
        return rules
    
    def _validate_cpf(self, cpf: str) -> bool:
        """Valida CPF"""
        try:
            # Remove caracteres não numéricos
            cpf = re.sub(r'\D', '', cpf)
            
            # Verifica se tem 11 dígitos
            if len(cpf) != 11:
                return False
            
            # Verifica se todos os dígitos são iguais
            if cpf == cpf[0] * 11:
                return False
            
            # Calcula primeiro dígito verificador
            soma = sum(int(cpf[i]) * (10 - i) for i in range(9))
            resto = soma % 11
            dv1 = 0 if resto < 2 else 11 - resto
            
            # Calcula segundo dígito verificador
            soma = sum(int(cpf[i]) * (11 - i) for i in range(10))
            resto = soma % 11
            dv2 = 0 if resto < 2 else 11 - resto
            
            # Verifica se os dígitos verificadores estão corretos
            return cpf[9] == str(dv1) and cpf[10] == str(dv2)
            
        except:
            return False
    
    def _validate_cnpj(self, cnpj: str) -> bool:
        """Valida CNPJ"""
        try:
            # Remove caracteres não numéricos
            cnpj = re.sub(r'\D', '', cnpj)
            
            # Verifica se tem 14 dígitos
            if len(cnpj) != 14:
                return False
            
            # Verifica se todos os dígitos são iguais
            if cnpj == cnpj[0] * 14:
                return False
            
            # Calcula primeiro dígito verificador
            pesos1 = [5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]
            soma = sum(int(cnpj[i]) * pesos1[i] for i in range(12))
            resto = soma % 11
            dv1 = 0 if resto < 2 else 11 - resto
            
            # Calcula segundo dígito verificador
            pesos2 = [6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]
            soma = sum(int(cnpj[i]) * pesos2[i] for i in range(13))
            resto = soma % 11
            dv2 = 0 if resto < 2 else 11 - resto
            
            # Verifica se os dígitos verificadores estão corretos
            return cnpj[12] == str(dv1) and cnpj[13] == str(dv2)
            
        except:
            return False
    
    def _validate_cep(self, cep: str) -> bool:
        """Valida CEP"""
        try:
            cep = re.sub(r'\D', '', cep)
            return len(cep) == 8 and cep.isdigit()
        except:
            return False
    
    def _validate_telefone(self, telefone: str) -> bool:
        """Valida telefone"""
        try:
            telefone = re.sub(r'\D', '', telefone)
            return len(telefone) in [10, 11] and telefone.isdigit()
        except:
            return False
    
    def _validate_email(self, email: str) -> bool:
        """Valida email"""
        try:
            pattern = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
            return bool(re.match(pattern, email))
        except:
            return False
    
    def _validate_data(self, data: str) -> bool:
        """Valida data"""
        try:
            pattern = r"^\d{2}/\d{2}/\d{4}$"
            if not re.match(pattern, data):
                return False
            
            dia, mes, ano = map(int, data.split('/'))
            if mes < 1 or mes > 12:
                return False
            if dia < 1 or dia > 31:
                return False
            
            return True
        except:
            return False
    
    async def classify_field_semantic(self, field_text: str, contextual_text: str = "",
                                     field_bbox: Optional[List[int]] = None,
                                     document_structure: Optional[Dict] = None) -> Dict[str, Any]:
        """Classifica campo semanticamente"""
        try:
            logger.debug(f"🔍 Classificando campo: {field_text[:50]}...")
            
            # Converter bbox para lista de posição se necessário
            field_position = None
            if field_bbox:
                if isinstance(field_bbox, list) and len(field_bbox) >= 2:
                    field_position = [field_bbox[0], field_bbox[1]]
                elif isinstance(field_bbox, dict):
                    field_position = [field_bbox.get("x", 0), field_bbox.get("y", 0)]
            
            # 1. Classificação base (Few-Shot -> Transformer -> padrões)
            base_result = await self._classify_base(field_text, contextual_text, field_position)
            
            # 2. Aprimorar com contexto se disponível
            if self.contextual_classifier and document_structure:
                try:
                    enhanced_result = self.contextual_classifier.enhance_classification_with_context(
                        base_result, document_structure, field_bbox
                    )
                    return enhanced_result
                except Exception as e:
                    logger.warning(f"⚠️ Erro no aprimoramento contextual, usando resultado base: {e}")
            
            return base_result
            
        except Exception as e:
            logger.error(f"❌ Erro na classificação semântica: {e}")
            return {
                "field_text": field_text,
                "contextual_text": contextual_text,
                "predicted_variable": None,
                "confidence": 0.0,
                "matched_pattern": None,
                "success": False,
                "error": str(e)
            }
    
    async def _classify_base(self, field_text: str, contextual_text: str, 
                             field_position: Optional[List[int]] = None) -> Dict[str, Any]:
        """Classificação base (Few-Shot Learning -> Transformer -> padrões)"""
        
        # 1. Tentar Few-Shot Learning primeiro (mais preciso se tiver exemplos)
        if self.few_shot_learner:
            try:
                few_shot_result = self.few_shot_learner.predict_field_for_new_layout(
                    field_text, field_position, {"contextual_text": contextual_text}
                )
                # Reduzir threshold para aceitar mais matches (0.1 ao invés de 0.2)
                predicted_var = few_shot_result.get("predicted_variable")
                confidence = few_shot_result.get("confidence", 0.0)
                
                # Verificar se a variável é válida
                is_valid = False
                if predicted_var and self.few_shot_learner and hasattr(self.few_shot_learner, 'variables_loader') and self.few_shot_learner.variables_loader:
                    is_valid = self.few_shot_learner.variables_loader.is_valid_variable(predicted_var)
                elif predicted_var and "." in predicted_var and not predicted_var.startswith("field_"):
                    is_valid = True
                
                if is_valid and confidence > 0.1:
                    logger.info(f"✅ Few-Shot match: '{field_text[:50]}' -> {predicted_var} (conf: {confidence:.2f})")
                    return {
                        "field_text": field_text,
                        "contextual_text": contextual_text,
                        "predicted_variable": predicted_var,
                        "confidence": confidence,
                        "matched_pattern": "few_shot_learning",
                        "method": "few_shot_learning",
                        "success": True
                    }
                else:
                    logger.debug(f"⚠️ Few-Shot: '{field_text[:50]}' - variável inválida ou confiança baixa: {predicted_var} (conf: {confidence:.2f})")
            except Exception as e:
                logger.debug(f"⚠️ Few-Shot Learning erro: {e}")
        
        # 2. Tentar usar Transformer se disponível
        if self.semantic_classifier:
            try:
                result = self.semantic_classifier.classify_field_semantic(field_text, contextual_text)
                if result.get("success") and result.get("confidence", 0.0) > 0.3:
                    return {
                        "field_text": field_text,
                        "contextual_text": contextual_text,
                        "predicted_variable": self._map_label_to_variable(result.get("predicted_label")),
                        "confidence": result.get("confidence", 0.0),
                        "matched_pattern": result.get("predicted_label"),
                        "method": "transformer",
                        "success": True
                    }
            except Exception as e:
                logger.warning(f"⚠️ Erro no classificador Transformer, usando fallback: {e}")
        
        # 3. Fallback para método de padrões
        return await self._classify_with_patterns(field_text, contextual_text)
    
    def _map_label_to_variable(self, label: str) -> Optional[str]:
        """Mapeia label para variável da ontologia"""
        if not label:
            return None
        
        # Mapeamento direto de labels comuns
        label_mapping = {
            "nome": "tit.nome",
            "cpf": "tit.cpf",
            "cnpj": "empresa.cnpj",
            "rg": "tit.rg_numero",
            "data_nascimento": "tit.nascimento",
            "email": "tit.email",
            "telefone": "tit.tel_celular",
            "endereco": "tit.logradouro",
            "cep": "tit.cep",
            "cidade": "tit.cidade",
            "estado": "tit.estado",
            "valor": "valor",
            "codigo": "codigo",
            "assinatura": "signature",
            "data": "data"
        }
        
        return label_mapping.get(label.lower())
    
    async def _classify_with_patterns(self, field_text: str, contextual_text: str) -> Dict[str, Any]:
        """Classificação usando padrões (método original)"""
        try:
            # Combinar texto do campo e contexto
            combined_text = f"{field_text} {contextual_text}".lower().strip()
            
            # Buscar correspondências nos padrões
            best_match = None
            best_score = 0
            best_variable = None
            
            for variable, patterns in self.field_patterns.items():
                for pattern in patterns:
                    pattern_lower = pattern.lower()
                    
                    # Calcular score de correspondência
                    if pattern_lower in combined_text:
                        score = len(pattern_lower) / len(combined_text)
                        if score > best_score:
                            best_score = score
                            best_match = pattern
                            best_variable = variable
            
            # Se não encontrou correspondência exata, usar correspondência parcial
            if best_score == 0:
                for variable, patterns in self.field_patterns.items():
                    for pattern in patterns:
                        pattern_lower = pattern.lower()
                        
                        # Verificar palavras-chave
                        pattern_words = pattern_lower.split()
                        text_words = combined_text.split()
                        
                        matches = sum(1 for word in pattern_words if word in text_words)
                        if matches > 0:
                            score = matches / len(pattern_words)
                            if score > best_score:
                                best_score = score
                                best_match = pattern
                                best_variable = variable
            
            return {
                "field_text": field_text,
                "contextual_text": contextual_text,
                "predicted_variable": best_variable,
                "confidence": best_score,
                "matched_pattern": best_match,
                "method": "patterns",
                "success": best_score > 0.3
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na classificação por padrões: {e}")
            return {
                "field_text": field_text,
                "contextual_text": contextual_text,
                "predicted_variable": None,
                "confidence": 0.0,
                "matched_pattern": None,
                "method": "patterns",
                "success": False,
                "error": str(e)
            }
    
    async def validate_field_value(self, variable: str, value: str) -> Dict[str, Any]:
        """Valida valor do campo"""
        try:
            logger.info(f"✅ Validando valor: {variable} = {value}")
            
            # Determinar tipo de validação baseado na variável
            validation_type = None
            if "cpf" in variable.lower():
                validation_type = "cpf"
            elif "cnpj" in variable.lower():
                validation_type = "cnpj"
            elif "cep" in variable.lower():
                validation_type = "cep"
            elif "telefone" in variable.lower() or "tel" in variable.lower():
                validation_type = "telefone"
            elif "email" in variable.lower():
                validation_type = "email"
            elif "nascimento" in variable.lower() or "data" in variable.lower():
                validation_type = "data"
            
            if validation_type and validation_type in self.validation_rules:
                rule = self.validation_rules[validation_type]
                is_valid = rule["validator"](value)
                
                return {
                    "variable": variable,
                    "value": value,
                    "validation_type": validation_type,
                    "is_valid": is_valid,
                    "rule_description": rule["description"],
                    "success": True
                }
            else:
                return {
                    "variable": variable,
                    "value": value,
                    "validation_type": "none",
                    "is_valid": True,
                    "rule_description": "Sem validação específica",
                    "success": True
                }
                
        except Exception as e:
            logger.error(f"❌ Erro na validação: {e}")
            return {
                "variable": variable,
                "value": value,
                "validation_type": "error",
                "is_valid": False,
                "success": False,
                "error": str(e)
            }
    
    async def disambiguate_semantic(self, fields: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Desambigua campos semanticamente"""
        try:
            logger.info(f"🔍 Desambiguando {len(fields)} campos")
            
            # Agrupar campos por tipo similar
            field_groups = defaultdict(list)
            for field in fields:
                if 'predicted_variable' in field and field['predicted_variable']:
                    base_type = field['predicted_variable'].split('.')[0]
                    field_groups[base_type].append(field)
            
            # Desambiguar cada grupo
            disambiguated_fields = []
            for group_type, group_fields in field_groups.items():
                if len(group_fields) > 1:
                    # Usar contexto para desambiguar
                    for i, field in enumerate(group_fields):
                        # Adicionar sufixo baseado na posição ou contexto
                        if group_type == "tit":
                            field['predicted_variable'] = f"tit.{field['predicted_variable'].split('.')[1]}"
                        elif group_type.startswith("dep"):
                            field['predicted_variable'] = f"dep{i+1}.{field['predicted_variable'].split('.')[1]}"
                        else:
                            field['predicted_variable'] = field['predicted_variable']
                        
                        disambiguated_fields.append(field)
                else:
                    disambiguated_fields.extend(group_fields)
            
            return disambiguated_fields
            
        except Exception as e:
            logger.error(f"❌ Erro na desambiguação: {e}")
            return fields

# Instanciar serviço
semantic_service = SemanticMappingService()

@app.get("/health")
async def health_check():
    """Health check do módulo"""
    return {
        "status": "healthy",
        "module": "semantic_mapping",
        "version": "2.0.0",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/ontology")
async def get_ontology():
    """Retorna ontologia padronizada"""
    # Tentar carregar ontologia completa se disponível
    ontology_data = {}
    ontology_file = Path(__file__).parent / "ontology.json"
    if ontology_file.exists():
        try:
            with open(ontology_file, "r", encoding="utf-8") as f:
                ontology_data = json.load(f)
        except:
            pass
    
    return JSONResponse({
        "ontology": semantic_service.ontology if not ontology_data else ontology_data.get("categories", semantic_service.ontology),
        "full_ontology": ontology_data if ontology_data else None,
        "field_patterns": semantic_service.field_patterns,
        "validation_rules": list(semantic_service.validation_rules.keys()),
        "metadata": ontology_data.get("metadata", {}) if ontology_data else {},
        "transformer_available": TRANSFORMER_CLASSIFIER_AVAILABLE and semantic_service.transformer_classifier is not None
    })

@app.post("/classify-field")
async def classify_field(field_data: Dict[str, Any]):
    """Classifica campo semanticamente"""
    try:
        field_text = field_data.get("field_text", "")
        contextual_text = field_data.get("contextual_text", "")
        field_type = field_data.get("field_type", None)
        
        # Usar método aprimorado que inclui Transformer
        result = await semantic_service.classify_field_semantic(field_text, contextual_text)
        
        # Adicionar tipo de campo se disponível
        if field_type:
            result["field_type"] = field_type
        
        return JSONResponse(result)
        
    except Exception as e:
        logger.error(f"❌ Erro na classificação: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/classify-batch")
async def classify_batch(fields_data: Dict[str, Any]):
    """Classifica múltiplos campos usando Transformer"""
    try:
        fields = fields_data.get("fields", [])
        
        if not TRANSFORMER_CLASSIFIER_AVAILABLE or semantic_service.transformer_classifier is None:
            raise HTTPException(status_code=503, detail="Classificador Transformer não está disponível")
        
        # Classificar usando Transformer
        results = semantic_service.transformer_classifier.classify_multiple_fields(
            fields, semantic_service.ontology
        )
        
        return JSONResponse({
            "success": True,
            "fields": results,
            "total_fields": len(results),
            "model": "transformer"
        })
        
    except Exception as e:
        logger.error(f"❌ Erro na classificação em lote: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/extract-document-structure")
async def extract_document_structure(structure_data: Dict[str, Any]):
    """Extrai estrutura do documento (títulos, cabeçalhos, seções)"""
    try:
        if not CONTEXTUAL_CLASSIFIER_AVAILABLE or semantic_service.contextual_classifier is None:
            raise HTTPException(status_code=503, detail="Classificador Contextual não está disponível")
        
        text_blocks = structure_data.get("text_blocks", [])
        
        structure = semantic_service.contextual_classifier.extract_document_structure(text_blocks)
        
        return JSONResponse({
            "success": True,
            "structure": structure
        })
        
    except Exception as e:
        logger.error(f"❌ Erro na extração de estrutura: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/validate-value")
async def validate_value(validation_data: Dict[str, Any]):
    """Valida valor do campo"""
    try:
        variable = validation_data.get("variable", "")
        value = validation_data.get("value", "")
        
        result = await semantic_service.validate_field_value(variable, value)
        return result
        
    except Exception as e:
        logger.error(f"❌ Erro na validação: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/disambiguate")
async def disambiguate_fields(fields_data: Dict[str, Any]):
    """Desambigua campos semanticamente"""
    try:
        fields = fields_data.get("fields", [])
        
        result = await semantic_service.disambiguate_semantic(fields)
        return {
            "fields": result,
            "count": len(result),
            "success": True
        }
        
    except Exception as e:
        logger.error(f"❌ Erro na desambiguação: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/map-complete")
async def map_complete(fields_data: Dict[str, Any]):
    """Pipeline completo de mapeamento semântico"""
    try:
        logger.info("🚀 Iniciando mapeamento semântico completo")
        
        fields = fields_data.get("fields", [])
        
        # 1. Classificar cada campo
        classified_fields = []
        logger.info(f"🔍 Classificando {len(fields)} campos...")
        
        for i, field in enumerate(fields):
            # Extrair texto do campo (priorizar contextual_text, depois text, depois value)
            field_text = field.get("contextual_text", "") or field.get("text", "") or field.get("value", "") or field.get("key", "")
            contextual_text = field.get("contextual_text", "") or field.get("text", "")
            
            # Se não temos texto, pular este campo
            if not field_text or not field_text.strip():
                logger.debug(f"⚠️ Campo {i} sem texto, pulando...")
                continue
            
            # Extrair coordenadas/posição
            field_bbox = None
            if "point" in field:
                point = field["point"]
                if isinstance(point, dict):
                    field_bbox = [point.get("X", point.get("x", 0)), point.get("Y", point.get("y", 0))]
                elif isinstance(point, list) and len(point) >= 2:
                    field_bbox = point
            elif "bbox" in field:
                field_bbox = field["bbox"]
            elif "field_bbox" in field:
                field_bbox = field["field_bbox"]
            
            # Tentar usar a key diretamente se já existir E for uma variável válida
            if field.get("key") and "." in field.get("key", "") and not field.get("key", "").startswith("field_"):
                # Se a key já é uma variável conhecida, usar diretamente
                predicted_var = field.get("key")
                # Verificar se é variável válida usando o variables_loader se disponível
                is_valid = False
                if semantic_service.few_shot_learner and hasattr(semantic_service.few_shot_learner, 'variables_loader') and semantic_service.few_shot_learner.variables_loader:
                    is_valid = semantic_service.few_shot_learner.variables_loader.is_valid_variable(predicted_var)
                elif predicted_var in semantic_service.field_patterns or (semantic_service.few_shot_learner and predicted_var in semantic_service.few_shot_learner.learned_patterns):
                    is_valid = True
                
                if is_valid:
                    logger.debug(f"✅ Usando key existente válida: {predicted_var}")
                    enhanced_field = field.copy()
                    enhanced_field.update({
                        "predicted_variable": predicted_var,
                        "key": predicted_var,  # Garantir que key está correta
                        "confidence": 0.9,
                        "method": "existing_key",
                        "success": True
                    })
                    classified_fields.append(enhanced_field)
                    continue
            
            classification = await semantic_service.classify_field_semantic(
                field_text, contextual_text, field_bbox
            )
            
            enhanced_field = field.copy()
            enhanced_field.update(classification)
            
            # Garantir que temos uma key (variável mapeada) - SEMPRE usar predicted_variable
            if enhanced_field.get("predicted_variable"):
                # Usar predicted_variable como key (é a variável válida mapeada)
                enhanced_field["key"] = enhanced_field["predicted_variable"]
                logger.info(f"✅ Campo {i}: '{field_text[:50]}' -> {enhanced_field.get('predicted_variable')} (conf: {enhanced_field.get('confidence', 0.0):.2f})")
            else:
                # Se não temos mapeamento, tentar buscar variável válida usando o texto
                predicted_var = None
                if semantic_service.few_shot_learner and hasattr(semantic_service.few_shot_learner, 'variables_loader') and semantic_service.few_shot_learner.variables_loader:
                    # Tentar com o texto completo
                    variable_matches = semantic_service.few_shot_learner.variables_loader.find_variables_by_text(field_text, limit=5)
                    if variable_matches:
                        # Aceitar mesmo com score baixo (0.2) para garantir que sempre mapeia algo
                        best_match = variable_matches[0]
                        if best_match["score"] > 0.2:
                            predicted_var = best_match["variable"]
                            enhanced_field["predicted_variable"] = predicted_var
                            enhanced_field["key"] = predicted_var
                            enhanced_field["confidence"] = best_match["score"]
                            enhanced_field["method"] = "variables_loader_fallback"
                            logger.info(f"✅ Campo {i} (fallback): '{field_text[:50]}' -> {predicted_var} (score: {best_match['score']:.2f})")
                    
                    # Se ainda não encontrou, tentar com contextual_text também
                    if not predicted_var and contextual_text and contextual_text != field_text:
                        variable_matches = semantic_service.few_shot_learner.variables_loader.find_variables_by_text(contextual_text, limit=5)
                        if variable_matches and variable_matches[0]["score"] > 0.2:
                            predicted_var = variable_matches[0]["variable"]
                            enhanced_field["predicted_variable"] = predicted_var
                            enhanced_field["key"] = predicted_var
                            enhanced_field["confidence"] = variable_matches[0]["score"]
                            enhanced_field["method"] = "variables_loader_fallback_context"
                            logger.info(f"✅ Campo {i} (fallback contexto): '{contextual_text[:50]}' -> {predicted_var}")
                
                if not predicted_var:
                    logger.warning(f"⚠️ Campo {i}: '{field_text[:50]}' -> SEM MAPEAMENTO (nenhuma variável válida encontrada)")
                    # NÃO usar field_id como key - deixar vazio
                    enhanced_field["key"] = ""
                    enhanced_field["predicted_variable"] = None
            
            # REMOVER field_id se existir (não é uma variável válida)
            if "field_id" in enhanced_field:
                del enhanced_field["field_id"]
            
            classified_fields.append(enhanced_field)
        
        # 2. Desambiguar campos
        disambiguated_fields = await semantic_service.disambiguate_semantic(classified_fields)
        
        # 3. Validar valores
        validated_fields = []
        for field in disambiguated_fields:
            if field.get("predicted_variable") and field.get("value"):
                validation = await semantic_service.validate_field_value(
                    field["predicted_variable"], 
                    field["value"]
                )
                field["validation"] = validation
            
            validated_fields.append(field)
        
        # Garantir que todos os campos têm key válida (predicted_variable)
        final_fields = []
        for field in validated_fields:
            # Sempre usar predicted_variable como key
            key = field.get("predicted_variable") or field.get("key") or ""
            
            # NÃO permitir field_XXX como key
            if key and not key.startswith("field_") and "." in key:
                field["key"] = key
                field["predicted_variable"] = key  # Garantir consistência
                final_fields.append(field)
            elif field.get("text") or field.get("value"):
                # Se não temos variável válida mas temos conteúdo, manter mas sem key
                logger.warning(f"⚠️ Campo sem variável válida mapeada: {field.get('text', '')[:50]}")
                field["key"] = ""
                field["predicted_variable"] = None
                # Ainda assim incluir o campo (pode ser útil para debug)
                final_fields.append(field)
        
        # Resultado completo
        result = {
            "fields": final_fields,
            "field_count": len(final_fields),
            "valid_fields_count": len([f for f in final_fields if f.get("key")]),
            "ontology": semantic_service.ontology,
            "processing_time": datetime.now().isoformat(),
            "success": True
        }
        
        logger.info(f"✅ Mapeamento semântico concluído: {len(final_fields)} campos ({len([f for f in final_fields if f.get('key')])} com variáveis válidas)")
        return result
        
    except Exception as e:
        logger.error(f"❌ Erro no mapeamento completo: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/learn-from-example")
async def learn_from_example(example_data: Dict[str, Any]):
    """Aprende padrões de um exemplo JSON"""
    try:
        if not FEW_SHOT_LEARNING_AVAILABLE or semantic_service.few_shot_learner is None:
            raise HTTPException(status_code=503, detail="Few-Shot Learning não está disponível")
        
        example_json = example_data.get("json_data", example_data)
        coordinates = example_data.get("coordinates", {})
        
        result = semantic_service.few_shot_learner.learn_from_example(example_json, coordinates)
        
        # Salvar padrões aprendidos
        semantic_service.few_shot_learner.save_patterns()
        
        return JSONResponse(result)
        
    except Exception as e:
        logger.error(f"❌ Erro no aprendizado: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/map-code")
async def map_code(code_data: Dict[str, Any]):
    """Mapeia código (ANS, produto, faixa etária, UF, CBO)"""
    try:
        if not CODE_MAPPER_AVAILABLE or semantic_service.code_mapper is None:
            raise HTTPException(status_code=503, detail="Mapeador de Códigos não está disponível")
        
        code = code_data.get("code", "")
        code_type = code_data.get("code_type", None)
        
        result = semantic_service.code_mapper.map_code(code, code_type)
        
        return JSONResponse(result)
        
    except Exception as e:
        logger.error(f"❌ Erro no mapeamento de código: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/map-multiple-codes")
async def map_multiple_codes(codes_data: Dict[str, Any]):
    """Mapeia múltiplos códigos"""
    try:
        if not CODE_MAPPER_AVAILABLE or semantic_service.code_mapper is None:
            raise HTTPException(status_code=503, detail="Mapeador de Códigos não está disponível")
        
        codes = codes_data.get("codes", [])
        code_types = codes_data.get("code_types", None)
        
        results = semantic_service.code_mapper.map_multiple_codes(codes, code_types)
        
        return JSONResponse({
            "success": True,
            "results": results,
            "total_codes": len(results),
            "successful_mappings": sum(1 for r in results if r["success"])
        })
        
    except Exception as e:
        logger.error(f"❌ Erro no mapeamento de múltiplos códigos: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict-new-layout")
async def predict_new_layout(field_data: Dict[str, Any]):
    """Prediz variável para campo em novo layout"""
    try:
        if not FEW_SHOT_LEARNING_AVAILABLE or semantic_service.few_shot_learner is None:
            raise HTTPException(status_code=503, detail="Few-Shot Learning não está disponível")
        
        field_text = field_data.get("field_text", "")
        field_position = field_data.get("position", None)
        context = field_data.get("context", None)
        
        result = semantic_service.few_shot_learner.predict_field_for_new_layout(
            field_text, field_position, context
        )
        
        return JSONResponse(result)
        
    except Exception as e:
        logger.error(f"❌ Erro na predição: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/fine-tune-model")
async def fine_tune_model(training_data: Dict[str, Any]):
    """Fine-tuning de modelo com dados específicos"""
    try:
        if not MODEL_OPTIMIZATION_AVAILABLE or semantic_service.fine_tuner is None:
            raise HTTPException(status_code=503, detail="Fine-tuning não está disponível")
        
        samples = training_data.get("samples", [])
        output_dir = training_data.get("output_dir", "./fine_tuned_models")
        num_epochs = training_data.get("num_epochs", 3)
        batch_size = training_data.get("batch_size", 16)
        learning_rate = training_data.get("learning_rate", 2e-5)
        
        # Preparar dataset
        dataset = semantic_service.fine_tuner.prepare_training_data(samples)
        
        if not dataset:
            raise HTTPException(status_code=400, detail="Não foi possível preparar dataset")
        
        # Fine-tuning
        result = semantic_service.fine_tuner.fine_tune(
            dataset, output_dir, num_epochs, batch_size, learning_rate
        )
        
        return JSONResponse(result)
        
    except Exception as e:
        logger.error(f"❌ Erro no fine-tuning: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/optimize-model")
async def optimize_model(optimization_data: Dict[str, Any]):
    """Otimiza modelo (poda, quantização)"""
    try:
        if not MODEL_OPTIMIZATION_AVAILABLE or semantic_service.model_optimizer is None:
            raise HTTPException(status_code=503, detail="Otimização de modelos não está disponível")
        
        model_path = optimization_data.get("model_path", "")
        methods = optimization_data.get("methods", ["quantization"])
        output_path = optimization_data.get("output_path", None)
        
        result = semantic_service.model_optimizer.optimize_model(
            model_path, methods, output_path
        )
        
        return JSONResponse(result)
        
    except Exception as e:
        logger.error(f"❌ Erro na otimização: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ensemble-predict")
async def ensemble_predict(prediction_data: Dict[str, Any]):
    """Predição usando ensemble de modelos"""
    try:
        if not MODEL_OPTIMIZATION_AVAILABLE or semantic_service.model_ensemble is None:
            raise HTTPException(status_code=503, detail="Ensemble não está disponível")
        
        input_data = prediction_data.get("input_data", "")
        strategy = prediction_data.get("strategy", None)
        
        result = semantic_service.model_ensemble.predict(input_data, strategy)
        
        return JSONResponse(result)
        
    except Exception as e:
        logger.error(f"❌ Erro no ensemble: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import os
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8003,
        reload=True,
        log_level="info"
    )
