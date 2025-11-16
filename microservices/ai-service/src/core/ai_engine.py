#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Motor de IA para Mapeamento Automático de Coordenadas em PDFs
Microsserviço especializado em processamento de IA
"""

from __future__ import annotations

import os
import json
import logging
import sys
import numpy as np
import cv2
import fitz  # PyMuPDF
from PIL import Image
import re
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import transformers
from transformers import AutoTokenizer, AutoModel
import warnings
warnings.filterwarnings('ignore')


def _configure_shared_libs():
    """Garante acesso a shared-libs em execuções locais ou containerizadas."""
    shared_env = os.getenv("SHARED_LIBS_PATH")
    candidate_paths = []
    if shared_env:
        candidate_paths.append(Path(shared_env))
    candidate_paths.append(Path("/app/shared-libs"))

    current_file = Path(__file__).resolve()
    for parent in current_file.parents:
        candidate_paths.append(parent / "shared-libs")

    for candidate in candidate_paths:
        if not candidate:
            continue
        try:
            if candidate.exists():
                path_str = str(candidate)
                if path_str not in sys.path:
                    sys.path.append(path_str)
                break
        except OSError:
            continue


_configure_shared_libs()
from src.models import PDFMapping, PDFPage, FieldElement, Point, ProcessingStats
from src.utils import get_logger
from variables import VariablesRepository
from semantic import SemanticClassifier
from patterns import PatternRepository
from .advanced_pipeline import AdvancedExtractionManager

@dataclass
class FieldMapping:
    """Estrutura para armazenar informações de mapeamento de campos"""
    key: str
    x: float
    y: float
    page_number: int = 1
    width: float = 0
    height: float = 0
    confidence: float = 0.0
    field_type: str = "text"
    label_text: str = ""
    context: str = ""

@dataclass
class FieldInfo:
    """Informações detalhadas de um campo detectado"""
    field_type: str
    bounding_box: Tuple[float, float, float, float]
    confidence: float
    context: str
    label_text: str = ""
    page_number: int = 0

class ImprovedFieldDetector:
    """Detector avançado de campos usando Computer Vision e NLP"""
    
    def __init__(self):
        self.logger = get_logger("ai-service.field-detector")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger.info(f"Usando dispositivo: {self.device}")
        
        # Carregar modelos NLP
        try:
            self.tokenizer = AutoTokenizer.from_pretrained('neuralmind/bert-base-portuguese-cased')
            self.bert_model = AutoModel.from_pretrained('neuralmind/bert-base-portuguese-cased')
            self.bert_model.to(self.device)
            self.logger.info("Modelos NLP carregados com sucesso")
        except Exception as e:
            self.logger.error(f"Erro ao carregar modelos NLP: {e}")
            self.tokenizer = None
            self.bert_model = None
    
    def detect_fields_in_pdf(self, pdf_path: str) -> List[List[FieldInfo]]:
        """Detecta campos em todas as páginas do PDF"""
        fields_per_page = []
        
        try:
            doc = fitz.open(pdf_path)
            self.logger.info(f"Processando PDF com {len(doc)} páginas")
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                fields = self._detect_fields_in_page(page, page_num)
                fields_per_page.append(fields)
                self.logger.info(f"Detectados {len(fields)} campos na página {page_num + 1}")
            
            doc.close()
            return fields_per_page
            
        except Exception as e:
            self.logger.error(f"Erro ao detectar campos: {e}")
            return []
    
    def _detect_fields_in_page(self, page, page_num: int) -> List[FieldInfo]:
        """Detecta campos em uma página específica"""
        fields = []
        
        try:
            # Converter página para imagem
            mat = fitz.Matrix(2.0, 2.0)  # Zoom 2x para melhor qualidade
            pix = page.get_pixmap(matrix=mat)
            img_data = pix.tobytes("png")
            
            # Converter para OpenCV
            nparr = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            # Detectar campos nativos do PDF
            native_fields = self._detect_native_fields(page)
            fields.extend(native_fields)
            
            # Detectar campos visuais
            visual_fields = self._detect_visual_fields(img, page_num)
            fields.extend(visual_fields)
            
            return fields
            
        except Exception as e:
            self.logger.error(f"Erro ao processar página {page_num}: {e}")
            return []
    
    def _detect_native_fields(self, page) -> List[FieldInfo]:
        """Detecta campos nativos do PDF"""
        fields = []
        
        try:
            # Campos de formulário nativos
            for widget in page.widgets():
                rect = widget.rect
                field_type = self._classify_field_type(widget)
                
                field = FieldInfo(
                    field_type=field_type,
                    bounding_box=(rect.x0, rect.y0, rect.x1, rect.y1),
                    confidence=0.9,  # Campos nativos têm alta confiança
                    context=self._extract_context_near_field(page, rect),
                    label_text=widget.field_name or "",
                    page_number=page.number
                )
                fields.append(field)
                
        except Exception as e:
            self.logger.error(f"Erro ao detectar campos nativos: {e}")
        
        return fields
    
    def _detect_visual_fields(self, img: np.ndarray, page_num: int) -> List[FieldInfo]:
        """Detecta campos visuais usando Computer Vision"""
        fields = []
        
        try:
            # Converter para escala de cinza
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Detectar retângulos (campos de texto)
            rectangles = self._detect_rectangles(gray)
            
            # Detectar checkboxes
            checkboxes = self._detect_checkboxes(gray)
            
            # Converter coordenadas para coordenadas PDF
            for rect in rectangles:
                field = FieldInfo(
                    field_type="text",
                    bounding_box=rect,
                    confidence=0.7,
                    context="",
                    page_number=page_num
                )
                fields.append(field)
            
            for checkbox in checkboxes:
                field = FieldInfo(
                    field_type="checkbox",
                    bounding_box=checkbox,
                    confidence=0.8,
                    context="",
                    page_number=page_num
                )
                fields.append(field)
                
        except Exception as e:
            self.logger.error(f"Erro ao detectar campos visuais: {e}")
        
        return fields
    
    def _detect_rectangles(self, gray: np.ndarray) -> List[Tuple[float, float, float, float]]:
        """Detecta retângulos na imagem"""
        rectangles = []
        
        try:
            # Aplicar threshold
            _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
            
            # Encontrar contornos
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                # Aproximar contorno
                epsilon = 0.02 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                
                # Se tem 4 vértices, é um retângulo
                if len(approx) == 4:
                    x, y, w, h = cv2.boundingRect(contour)
                    # Filtrar por tamanho mínimo
                    if w > 20 and h > 10:
                        rectangles.append((x, y, x + w, y + h))
                        
        except Exception as e:
            self.logger.error(f"Erro ao detectar retângulos: {e}")
        
        return rectangles
    
    def _detect_checkboxes(self, gray: np.ndarray) -> List[Tuple[float, float, float, float]]:
        """Detecta checkboxes na imagem"""
        checkboxes = []
        
        try:
            # Template matching para checkboxes
            # Implementação simplificada - em produção usar templates específicos
            _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
            
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                # Checkboxes são geralmente quadrados pequenos
                if abs(w - h) < 5 and 10 < w < 30 and 10 < h < 30:
                    checkboxes.append((x, y, x + w, y + h))
                    
        except Exception as e:
            self.logger.error(f"Erro ao detectar checkboxes: {e}")
        
        return checkboxes
    
    def _classify_field_type(self, widget) -> str:
        """Classifica o tipo de campo baseado no widget"""
        field_type = widget.field_type_string.lower()
        
        if 'text' in field_type:
            return 'text'
        elif 'checkbox' in field_type:
            return 'checkbox'
        elif 'button' in field_type:
            return 'button'
        else:
            return 'text'
    
    def _extract_context_near_field(self, page, rect) -> str:
        """Extrai contexto próximo ao campo"""
        try:
            # Expandir área para capturar texto próximo
            expanded_rect = fitz.Rect(
                rect.x0 - 50, rect.y0 - 20,
                rect.x1 + 50, rect.y1 + 20
            )
            
            # Extrair texto da área expandida
            text = page.get_textbox(expanded_rect)
            return text.strip()
            
        except Exception as e:
            self.logger.error(f"Erro ao extrair contexto: {e}")
            return ""

class FieldDetector:
    """Detector de campos principal"""
    
    def __init__(self, label_matcher: 'LabelMatcher'):
        self.logger = get_logger("ai-service.field-detector")
        self.improved_detector = ImprovedFieldDetector()
        self.label_matcher = label_matcher
        self.variables_repo = VariablesRepository()
        self.variables_repo.load()
        self.pattern_repo = PatternRepository()
        self.pattern_repo.load()
        self.semantic_classifier = SemanticClassifier(self.variables_repo)
        profile = os.getenv("GPU_PROFILE", "")
        use_gpu_mode = os.getenv("USE_GPU_MODE")
        self.advanced_manager = AdvancedExtractionManager(
            use_yolo=self._should_use("USE_YOLO_DETECTOR", profile, use_gpu_mode),
            use_layoutlm=self._should_use("USE_LAYOUTLM", profile, use_gpu_mode),
            use_donut=self._should_use("USE_DONUT", profile, use_gpu_mode)
        )

    def detect_fields_improved(self, pdf_path: str) -> List[FieldMapping]:
        """Detecta campos usando o detector melhorado"""
        try:
            fields_per_page = self.improved_detector.detect_fields_in_pdf(pdf_path)
            field_mappings = []

            all_field_infos: List[FieldInfo] = []
            for page_idx, page_fields in enumerate(fields_per_page):
                for field_info in page_fields:
                    if field_info.page_number is None:
                        field_info.page_number = page_idx
                all_field_infos.extend(page_fields)

            if self.advanced_manager:
                extra_dicts = self.advanced_manager.extract_additional_fields(pdf_path)
                for info in self._convert_extra_results(extra_dicts):
                    all_field_infos.append(info)

            for field_info in all_field_infos:
                    derived_label = self.label_matcher.match_label(field_info.context, field_info.field_type)
                    label_text = field_info.label_text or derived_label
                    key = self._generate_field_key(field_info.context, field_info.field_type, label_text)
                    if not self.variables_repo.is_valid(key):
                        candidates = self.variables_repo.search(" ".join(filter(None, [field_info.context, label_text])), limit=1)
                        if candidates:
                            key = candidates[0].name
                    page_number = (field_info.page_number or 0) + 1
                    mapping = FieldMapping(
                        key=key,
                        x=field_info.bounding_box[0],
                        y=field_info.bounding_box[1],
                        page_number=page_number,
                        width=field_info.bounding_box[2] - field_info.bounding_box[0],
                        height=field_info.bounding_box[3] - field_info.bounding_box[1],
                        confidence=field_info.confidence,
                        field_type=field_info.field_type,
                        label_text=label_text,
                        context=field_info.context
                    )
                    field_mappings.append(mapping)
            
            return field_mappings
            
        except Exception as e:
            self.logger.error(f"Erro na detecção melhorada: {e}")
            return []

    def _convert_extra_results(self, extra_results: List[Dict]) -> List[FieldInfo]:
        converted = []
        for result in extra_results:
            bbox = result.get("bounding_box", (0, 0, 0, 0))
            converted.append(FieldInfo(
                field_type=result.get("field_type", "advanced_field"),
                bounding_box=tuple(bbox),
                confidence=result.get("confidence", 0.5),
                context=result.get("context", ""),
                label_text=result.get("label_text", ""),
                page_number=result.get("page_number", 1) - 1
            ))
        return converted

    def _should_use(self, flag_name: str, profile: str, gpu_override: Optional[str]) -> bool:
        direct_flag = os.getenv(flag_name)
        if direct_flag is not None:
            return direct_flag == "1"
        if gpu_override == "1":
            return True
        if profile.lower() == "gpu":
            return True
        return False
    
    def _generate_field_key(self, context: str, field_type: str, label_text: str = "") -> str:
        """Gera chave única para o campo baseada no contexto e tipo usando padrões aprendidos"""
        key_from_patterns = self.pattern_repo.map_context(context, field_type)
        if key_from_patterns and self.variables_repo.is_valid(key_from_patterns):
            return key_from_patterns
        
        semantic_text = " ".join(filter(None, [context or "", label_text or ""])).strip()
        semantic_key = self.semantic_classifier.classify(semantic_text, field_type)
        if semantic_key and self.variables_repo.is_valid(semantic_key):
            return semantic_key
        
        clean_context = re.sub(r'[^\w\s]', '', (context or '').lower()).strip()
        
        # Gerar chave baseada no contexto e tipo
        words = clean_context.split()[:3]
        
        # Padrões específicos baseados nos exemplos
        if 'titular' in clean_context or 'tit' in clean_context:
            if 'nome' in clean_context:
                return 'tit.nome'
            elif 'cpf' in clean_context:
                return 'tit.cpf'
            elif 'data' in clean_context or 'nascimento' in clean_context:
                return 'tit.nascimento'
            elif 'telefone' in clean_context:
                return 'tit.telefone'
            elif 'email' in clean_context:
                return 'tit.email'
            elif 'sexo' in clean_context:
                return 'tit.sexo'
            elif 'estado civil' in clean_context:
                return 'tit.estado_civil'
            elif 'endereco' in clean_context:
                return 'tit.endereco'
            elif 'assinatura' in clean_context:
                return 'tit.signature'
            elif 'idade' in clean_context:
                return 'tit.idade'
            elif 'mensalidade' in clean_context:
                return 'tit.mensalidade'
            elif 'valor' in clean_context:
                return 'tit.valor'
            elif 'carencia' in clean_context:
                return 'tit.carencia'
        
        elif 'dependente' in clean_context or 'dep' in clean_context:
            # Detectar número do dependente
            dep_num = 1
            for word in words:
                if word.isdigit():
                    dep_num = int(word)
                    break
            
            if 'nome' in clean_context:
                return f'dep{dep_num}.nome'
            elif 'cpf' in clean_context:
                return f'dep{dep_num}.cpf'
            elif 'data' in clean_context or 'nascimento' in clean_context:
                return f'dep{dep_num}.nascimento'
            elif 'telefone' in clean_context:
                return f'dep{dep_num}.telefone'
            elif 'email' in clean_context:
                return f'dep{dep_num}.email'
            elif 'sexo' in clean_context:
                return f'dep{dep_num}.sexo'
            elif 'estado civil' in clean_context:
                return f'dep{dep_num}.estado_civil'
            elif 'endereco' in clean_context:
                return f'dep{dep_num}.endereco'
            elif 'idade' in clean_context:
                return f'dep{dep_num}.idade'
            elif 'mensalidade' in clean_context:
                return f'dep{dep_num}.mensalidade'
            elif 'valor' in clean_context:
                return f'dep{dep_num}.valor'
            elif 'carencia' in clean_context:
                return f'dep{dep_num}.carencia'
        
        elif 'plano' in clean_context:
            if 'ans' in clean_context:
                return 'plano_ans'
            elif 'nome' in clean_context:
                return 'plano_nome'
            else:
                return 'plano_nome'
        
        elif 'proposta' in clean_context:
            return 'proposal'
        
        elif 'assinatura' in clean_context:
            return 'signature'
        
        elif 'vigencia' in clean_context:
            return 'vigencia'
        
        elif 'limite' in clean_context:
            if 'exames' in clean_context:
                if 'basicos' in clean_context:
                    return 'limite_exames_basicos'
                elif 'especiais' in clean_context:
                    return 'limite_exames_especiais'
            elif 'internacoes' in clean_context:
                return 'limite_internacoes'
            elif 'parto' in clean_context:
                return 'limite_parto'
            else:
                return 'limite'
        
        elif 'urgencia' in clean_context or 'emergencia' in clean_context:
            return 'urgencia_emergencia'
        
        elif 'consulta' in clean_context:
            return 'consulta'
        
        elif 'exames' in clean_context:
            if 'basicos' in clean_context:
                return 'exames_basicos'
            elif 'especiais' in clean_context:
                return 'exames_especiais'
            else:
                return 'exames_basicos'
        
        elif 'internacoes' in clean_context:
            if 'clinica' in clean_context:
                return 'internacoes_clinica'
            elif 'cirurgica' in clean_context:
                return 'internacoes_cirurgica'
            elif 'psiquiatrica' in clean_context:
                return 'internacoes_psiquiatrica'
            else:
                return 'internacoes_clinica'
        
        elif 'parto' in clean_context:
            return 'parto'
        
        elif 'total' in clean_context:
            if 'mensalidade' in clean_context:
                return 'total_mensalidade'
            elif 'valor' in clean_context:
                return 'valor_total'
            else:
                return 'total'
        
        elif 'taxa' in clean_context:
            if 'inscricao' in clean_context:
                return 'taxa_inscricao'
            else:
                return 'taxa'
        
        # Gerar chave genérica baseada no contexto e tipo
        key_parts = []
        if words:
            key_parts.extend(words[:2])
        else:
            key_parts.append(field_type)
        
        return '_'.join(key_parts)

class LabelMatcher:
    """Matcher de labels usando NLP"""
    
    def __init__(self):
        self.logger = get_logger("ai-service.label-matcher")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained('neuralmind/bert-base-portuguese-cased')
            self.bert_model = AutoModel.from_pretrained('neuralmind/bert-base-portuguese-cased')
            self.bert_model.to(self.device)
            self.logger.info("Modelos NLP carregados para LabelMatcher")
        except Exception as e:
            self.logger.error(f"Erro ao carregar modelos NLP: {e}")
            self.tokenizer = None
            self.bert_model = None
    
    def match_label(self, text: str, field_type: str) -> str:
        """Combina texto com label apropriado"""
        if not self.tokenizer or not self.bert_model:
            return self._simple_match(text, field_type)
        
        try:
            # Implementação simplificada - em produção usar embeddings
            return self._simple_match(text, field_type)
        except Exception as e:
            self.logger.error(f"Erro no matching de label: {e}")
            return self._simple_match(text, field_type)
    
    def _simple_match(self, text: str, field_type: str) -> str:
        """Matching simples baseado em palavras-chave"""
        text_lower = text.lower()
        
        # Mapeamento de palavras-chave para labels
        keyword_mapping = {
            'nome': 'Nome Completo',
            'cpf': 'CPF',
            'data': 'Data de Nascimento',
            'telefone': 'Telefone',
            'email': 'E-mail',
            'endereco': 'Endereço',
            'sexo': 'Sexo',
            'idade': 'Idade',
            'plano': 'Plano de Saúde',
            'proposta': 'Número da Proposta',
            'assinatura': 'Assinatura'
        }
        
        for keyword, label in keyword_mapping.items():
            if keyword in text_lower:
                return label
        
        return text.strip() or f"Campo {field_type}"

class JSONGenerator:
    """Gerador de JSON de mapeamento"""
    
    def __init__(self):
        self.logger = get_logger("ai-service.json-generator")
    
    def generate_mapping(self, field_mappings: List[FieldMapping], num_pages: int) -> Dict[str, Any]:
        """Gera JSON de mapeamento a partir dos campos detectados"""
        try:
            # Agrupar campos por página
            pages_data = {}
            for mapping in field_mappings:
                page_num = mapping.page_number or 1
                if page_num not in pages_data:
                    pages_data[page_num] = []
                
                element = {
                    "key": mapping.key,
                    "point": {"X": mapping.x, "Y": mapping.y}
                }
                
                if mapping.width > 0:
                    element["width"] = mapping.width
                if mapping.height > 0:
                    element["height"] = mapping.height
                if mapping.confidence > 0:
                    element["confidence"] = mapping.confidence
                if mapping.field_type:
                    element["field_type"] = mapping.field_type
                if mapping.label_text:
                    element["label_text"] = mapping.label_text
                if mapping.context:
                    element["context"] = mapping.context
                
                pages_data[page_num].append(element)
            
            # Criar estrutura final
            pages = []
            for page_num in range(1, num_pages + 1):
                page_data = {
                    "page": page_num,
                    "elements": pages_data.get(page_num, [])
                }
                pages.append(page_data)
            
            mapping_data = {
                "numpages": num_pages,
                "pages": pages
            }
            
            return mapping_data
            
        except Exception as e:
            self.logger.error(f"Erro ao gerar mapeamento: {e}")
            return {"numpages": 0, "pages": []}

class AIPDFMapper:
    """Mapeador principal de IA"""
    
    def __init__(self):
        self.logger = get_logger("ai-service.mapper")
        self.label_matcher = LabelMatcher()
        self.field_detector = FieldDetector(self.label_matcher)
        self.json_generator = JSONGenerator()
        self.logger.info("Sistema inicializado com sucesso!")
    
    def process_pdf(self, pdf_path: str, output_path: str = None) -> Dict[str, Any]:
        """Processa PDF e gera mapeamento"""
        try:
            self.logger.info(f"Iniciando processamento do PDF: {pdf_path}")
            
            # Abrir PDF para obter número de páginas
            doc = fitz.open(pdf_path)
            num_pages = len(doc)
            doc.close()
            
            self.logger.info(f"Processando PDF com {num_pages} páginas")
            
            # Detectar campos usando detector melhorado
            field_mappings = self.field_detector.detect_fields_improved(pdf_path)
            
            # Gerar mapeamento JSON
            mapping_data = self.json_generator.generate_mapping(field_mappings, num_pages)
            
            # Salvar resultado se especificado
            if output_path:
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(mapping_data, f, indent=4, ensure_ascii=False)
                self.logger.info(f"JSON salvo em: {output_path}")
            
            self.logger.info("Processamento concluído com sucesso")
            return mapping_data
            
        except Exception as e:
            self.logger.error(f"Erro no processamento: {e}")
            return {"numpages": 0, "pages": [], "error": str(e)}
