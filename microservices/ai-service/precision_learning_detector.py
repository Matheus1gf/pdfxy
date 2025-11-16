#!/usr/bin/env python3
"""
Sistema de Aprendizado de Precisão - Focado na Correspondência Exata
Aprende especificamente dos campos de referência para máxima precisão
"""

import fitz  # PyMuPDF
import json
import os
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
import re
from dataclasses import dataclass
from pathlib import Path
import warnings
import logging
from collections import defaultdict
import pickle

warnings.filterwarnings('ignore')

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Tentar importar OCR
try:
    import pytesseract
    from PIL import Image
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    logger.warning("⚠️ Tesseract não disponível")

@dataclass
class PrecisionField:
    """Campo de precisão detectado"""
    key: str
    x: int
    y: int
    width: int
    height: int
    confidence: float
    label_text: str = ""
    nearby_text: str = ""
    detection_method: str = ""
    is_input_field: bool = True

class PrecisionLearningDetector:
    """Sistema de Aprendizado de Precisão"""
    
    def __init__(self):
        self.tesseract_available = TESSERACT_AVAILABLE
        self.examples_dir = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos"
        
        # Padrões de precisão aprendidos
        self.field_mappings = {}  # Mapeamento direto de coordenadas para chaves
        self.position_templates = defaultdict(list)  # Templates de posição por chave
        self.text_patterns = defaultdict(list)  # Padrões de texto por chave
        
        # Carregar ou aprender padrões de precisão
        self._load_or_learn_precision_patterns()
    
    def _load_or_learn_precision_patterns(self):
        """Carrega padrões de precisão salvos ou aprende novos"""
        patterns_dir = "data/precision_patterns"
        os.makedirs(patterns_dir, exist_ok=True)
        
        patterns_file = f"{patterns_dir}/precision_patterns.pkl"
        
        if os.path.exists(patterns_file):
            try:
                self._load_precision_patterns()
                logger.info("✅ Padrões de precisão carregados")
            except Exception as e:
                logger.warning(f"❌ Erro ao carregar padrões: {e}")
                self._learn_precision_patterns()
        else:
            logger.info("🎯 Aprendendo padrões de precisão dos exemplos...")
            self._learn_precision_patterns()
    
    def _load_precision_patterns(self):
        """Carrega padrões de precisão salvos"""
        patterns_dir = "data/precision_patterns"
        
        with open(f"{patterns_dir}/precision_patterns.pkl", 'rb') as f:
            data = pickle.load(f)
            
        self.field_mappings = data['field_mappings']
        self.position_templates = data['position_templates']
        self.text_patterns = data['text_patterns']
    
    def _learn_precision_patterns(self):
        """Aprende padrões de precisão dos exemplos"""
        try:
            examples_path = Path(self.examples_dir)
            
            # Buscar todos os PDFs e JSONs
            pdf_files = list(examples_path.glob("*.pdf"))
            json_files = list(examples_path.glob("*.json"))
            
            logger.info(f"📁 Encontrados {len(pdf_files)} PDFs e {len(json_files)} JSONs")
            
            # Processar exemplos para aprender padrões de precisão
            processed_count = 0
            for pdf_file in pdf_files:
                json_file = pdf_file.with_suffix('.json')
                if json_file.exists():
                    try:
                        self._process_example_precision_learning(str(pdf_file), str(json_file))
                        processed_count += 1
                        
                        if processed_count % 100 == 0:
                            logger.info(f"🎯 Processados {processed_count} exemplos...")
                            
                    except Exception as e:
                        logger.warning(f"❌ Erro ao processar {pdf_file.name}: {e}")
            
            # Organizar padrões de precisão
            self._organize_precision_patterns()
            
            # Salvar padrões
            self._save_precision_patterns()
            
            logger.info(f"✅ Aprendizado de precisão concluído com {processed_count} exemplos")
            
        except Exception as e:
            logger.error(f"❌ Erro no aprendizado de precisão: {e}")
    
    def _process_example_precision_learning(self, pdf_path: str, json_path: str):
        """Processa um exemplo para aprendizado de precisão"""
        try:
            # Carregar JSON de referência
            with open(json_path, 'r', encoding='utf-8') as f:
                reference_data = json.load(f)
            
            # Abrir PDF
            doc = fitz.open(pdf_path)
            
            # Processar cada página
            for page_data in reference_data.get('pages', []):
                page_num = page_data.get('page', 1) - 1
                if page_num < len(doc):
                    page = doc[page_num]
                    
                    # Extrair texto da página
                    page_text = page.get_text()
                    
                    # Processar cada elemento
                    for element in page_data.get('elements', []):
                        field_key = element.get('key', '')
                        x = element.get('point', {}).get('X', 0)
                        y = element.get('point', {}).get('Y', 0)
                        width = element.get('fit', 50)
                        
                        # Encontrar texto próximo ao campo
                        nearby_text = self._find_nearby_text_precision(page, x, y, width)
                        
                        # Armazenar padrões de precisão
                        self._store_precision_patterns(field_key, x, y, width, nearby_text, page_text, page)
            
            doc.close()
            
        except Exception as e:
            logger.warning(f"❌ Erro ao processar exemplo: {e}")
    
    def _find_nearby_text_precision(self, page, x: int, y: int, width: int) -> str:
        """Encontra texto próximo ao campo com precisão"""
        try:
            # Extrair texto com posições
            text_dict = page.get_text("dict")
            nearby_texts = []
            
            for block in text_dict.get("blocks", []):
                if "lines" in block:
                    for line in block["lines"]:
                        for span in line["spans"]:
                            span_x = span["bbox"][0]
                            span_y = span["bbox"][1]
                            span_text = span["text"].strip()
                            
                            # Verificar se está próximo ao campo (área expandida)
                            span_x = float(span_x) if isinstance(span_x, (int, float, str)) else 0
                            span_y = float(span_y) if isinstance(span_y, (int, float, str)) else 0
                            distance = ((span_x - x) ** 2 + (span_y - y) ** 2) ** 0.5
                            
                            if distance < 200 and span_text:  # Dentro de 200 pixels
                                nearby_texts.append(span_text)
            
            return " ".join(nearby_texts)
            
        except Exception as e:
            logger.warning(f"❌ Erro ao encontrar texto próximo: {e}")
            return ""
    
    def _store_precision_patterns(self, field_key: str, x: int, y: int, width: int, nearby_text: str, page_text: str, page):
        """Armazena padrões de precisão"""
        try:
            # Garantir tipos corretos
            x = int(x) if isinstance(x, (int, float)) else 0
            y = int(y) if isinstance(y, (int, float)) else 0
            width = int(width) if isinstance(width, (int, float)) else 50
            
            # Obter dimensões da página
            page_width = page.rect.width
            page_height = page.rect.height
            
            # Calcular posições relativas
            relative_x = x / page_width if page_width > 0 else 0
            relative_y = y / page_height if page_height > 0 else 0
            relative_width = width / page_width if page_width > 0 else 0
            
            # Armazenar template de posição
            self.position_templates[field_key].append({
                'x': x, 'y': y, 'width': width,
                'relative_x': relative_x,
                'relative_y': relative_y,
                'relative_width': relative_width,
                'page_width': page_width,
                'page_height': page_height
            })
            
            # Armazenar padrão de texto
            if nearby_text:
                self.text_patterns[field_key].append({
                    'nearby_text': nearby_text.lower(),
                    'keywords': nearby_text.lower().split(),
                    'text_length': len(nearby_text)
                })
            
            # Criar mapeamento direto de coordenadas para chave
            coord_key = f"{x}_{y}_{width}"
            self.field_mappings[coord_key] = field_key
            
        except Exception as e:
            logger.warning(f"❌ Erro ao armazenar padrões de precisão: {e}")
    
    def _organize_precision_patterns(self):
        """Organiza padrões de precisão"""
        try:
            logger.info(f"✅ Organizados {len(self.position_templates)} templates de posição")
            logger.info(f"✅ Organizados {len(self.text_patterns)} padrões de texto")
            logger.info(f"✅ Criados {len(self.field_mappings)} mapeamentos diretos")
            
        except Exception as e:
            logger.error(f"❌ Erro ao organizar padrões de precisão: {e}")
    
    def _save_precision_patterns(self):
        """Salva padrões de precisão"""
        try:
            patterns_dir = "data/precision_patterns"
            
            data = {
                'field_mappings': self.field_mappings,
                'position_templates': dict(self.position_templates),
                'text_patterns': dict(self.text_patterns)
            }
            
            with open(f"{patterns_dir}/precision_patterns.pkl", 'wb') as f:
                pickle.dump(data, f)
            
            logger.info("✅ Padrões de precisão salvos com sucesso")
            
        except Exception as e:
            logger.error(f"❌ Erro ao salvar padrões de precisão: {e}")
    
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF usando padrões de precisão"""
        try:
            logger.info(f"🎯 Processando PDF com padrões de precisão: {pdf_path}")
            
            # Abrir PDF
            doc = fitz.open(pdf_path)
            
            result = {
                "numpages": len(doc),
                "pages": []
            }
            
            # Processar cada página
            for page_num in range(len(doc)):
                page = doc[page_num]
                logger.info(f"📄 Processando página {page_num + 1}/{len(doc)}")
                
                # Detectar campos usando padrões de precisão
                detected_fields = self._detect_fields_precision(page, page_num + 1)
                
                # Converter para formato de saída
                elements = []
                for field in detected_fields:
                    elements.append({
                        "key": field.key,
                        "point": {
                            "X": field.x,
                            "Y": field.y
                        },
                        "fit": field.width,
                        "format": self._get_field_format(field.key)
                    })
                
                result["pages"].append({
                    "page": page_num + 1,
                    "elements": elements
                })
            
            doc.close()
            logger.info(f"✅ Processamento concluído: {len(result['pages'])} páginas processadas")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro ao processar PDF: {e}")
            return {"numpages": 0, "pages": []}
    
    def _detect_fields_precision(self, page, page_num: int) -> List[PrecisionField]:
        """Detecta campos usando padrões de precisão"""
        detected_fields = []
        
        try:
            # 1. Detectar campos de formulário PDF
            form_fields = self._detect_pdf_form_fields_precision(page)
            
            # 2. Detectar campos visuais
            visual_fields = self._detect_visual_fields_precision(page)
            
            # 3. Para cada campo detectado, classificar usando padrões de precisão
            all_fields = form_fields + visual_fields
            
            for field in all_fields:
                # Classificar campo usando padrões de precisão
                classified_field = self._classify_field_precision(field, page)
                if classified_field:
                    detected_fields.append(classified_field)
            
            # Filtrar e ordenar
            filtered_fields = self._filter_fields_precision(detected_fields)
            
            logger.info(f"🎯 Total de campos detectados: {len(filtered_fields)}")
            return filtered_fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de precisão: {e}")
            return []
    
    def _detect_pdf_form_fields_precision(self, page) -> List[PrecisionField]:
        """Detecta campos de formulário PDF"""
        fields = []
        
        try:
            widgets = page.widgets()
            
            for widget in widgets:
                rect = widget.rect
                field = PrecisionField(
                    key="unknown_field",
                    x=int(rect.x0),
                    y=int(rect.y0),
                    width=int(rect.width),
                    height=int(rect.height),
                    confidence=0.95,
                    detection_method="form_field"
                )
                fields.append(field)
                
        except Exception as e:
            logger.warning(f"❌ Erro na detecção de campos de formulário: {e}")
        
        return fields
    
    def _detect_visual_fields_precision(self, page) -> List[PrecisionField]:
        """Detecta campos visuais"""
        fields = []
        
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(1, 1))
            img_data = pix.tobytes("png")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            
            # Converter para escala de cinza
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Aplicar threshold
            _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
            
            # Encontrar contornos
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                # Filtros baseados em padrões de precisão
                if 50 < area < 50000:
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    aspect_ratio = w / h
                    if 0.05 < aspect_ratio < 20 and w > 10 and h > 5:
                        field = PrecisionField(
                            key="unknown_field",
                            x=x,
                            y=y,
                            width=w,
                            height=h,
                            confidence=0.8,
                            detection_method="visual_analysis"
                        )
                        fields.append(field)
                
        except Exception as e:
            logger.warning(f"❌ Erro na detecção visual: {e}")
        
        return fields
    
    def _classify_field_precision(self, field: PrecisionField, page) -> Optional[PrecisionField]:
        """Classifica campo usando padrões de precisão"""
        try:
            # Encontrar texto próximo
            nearby_text = self._find_nearby_text_precision(page, field.x, field.y, field.width)
            
            # Calcular características do campo
            page_width = page.rect.width
            page_height = page.rect.height
            
            relative_x = field.x / page_width if page_width > 0 else 0
            relative_y = field.y / page_height if page_height > 0 else 0
            relative_width = field.width / page_width if page_width > 0 else 0
            
            # Buscar correspondência usando padrões de precisão
            best_match = self._find_best_precision_match(relative_x, relative_y, relative_width, nearby_text)
            
            if best_match:
                field.key = best_match['field_key']
                field.confidence = best_match['confidence']
                field.label_text = nearby_text
                field.nearby_text = nearby_text
                
                return field
            
            return None
            
        except Exception as e:
            logger.warning(f"❌ Erro na classificação de precisão: {e}")
            return None
    
    def _find_best_precision_match(self, relative_x: float, relative_y: float, relative_width: float, nearby_text: str) -> Optional[Dict[str, Any]]:
        """Encontra melhor correspondência usando padrões de precisão"""
        try:
            best_match = None
            best_score = 0
            
            # Buscar em templates de posição
            position_match = self._match_position_templates(relative_x, relative_y, relative_width)
            if position_match and position_match['score'] > best_score:
                best_match = position_match
                best_score = position_match['score']
            
            # Buscar em padrões de texto
            if nearby_text:
                text_match = self._match_text_patterns_precision(nearby_text)
                if text_match and text_match['score'] > best_score:
                    best_match = text_match
                    best_score = text_match['score']
            
            # Buscar em padrões de contexto
            context_match = self._match_context_patterns_precision(nearby_text)
            if context_match and context_match['score'] > best_score:
                best_match = context_match
                best_score = context_match['score']
            
            return best_match if best_score > 0.4 else None  # Threshold mais alto para precisão
            
        except Exception as e:
            logger.warning(f"❌ Erro ao encontrar correspondência de precisão: {e}")
            return None
    
    def _match_position_templates(self, relative_x: float, relative_y: float, relative_width: float) -> Optional[Dict[str, Any]]:
        """Corresponde templates de posição"""
        try:
            if not self.position_templates:
                return None
            
            best_match = None
            best_distance = float('inf')
            
            for field_key, templates in self.position_templates.items():
                for template in templates:
                    # Calcular distância do template
                    distance = ((template['relative_x'] - relative_x) ** 2 + 
                               (template['relative_y'] - relative_y) ** 2 + 
                               (template['relative_width'] - relative_width) ** 2) ** 0.5
                    
                    if distance < best_distance:
                        best_distance = distance
                        confidence = max(0.1, 1.0 - distance * 2)  # Confiança mais restritiva
                        
                        best_match = {
                            'field_key': field_key,
                            'confidence': confidence,
                            'score': confidence
                        }
            
            return best_match if best_distance < 0.2 else None  # Threshold mais restritivo
            
        except Exception as e:
            logger.warning(f"❌ Erro na correspondência de templates: {e}")
            return None
    
    def _match_text_patterns_precision(self, nearby_text: str) -> Optional[Dict[str, Any]]:
        """Corresponde padrões de texto com precisão"""
        try:
            if not nearby_text or not self.text_patterns:
                return None
            
            nearby_lower = nearby_text.lower()
            
            # Buscar correspondências diretas
            for field_key, patterns in self.text_patterns.items():
                for pattern in patterns:
                    if pattern['nearby_text'] in nearby_lower:
                        return {
                            'field_key': field_key,
                            'confidence': 0.95,
                            'score': 0.95
                        }
            
            return None
            
        except Exception as e:
            logger.warning(f"❌ Erro na correspondência de texto: {e}")
            return None
    
    def _match_context_patterns_precision(self, nearby_text: str) -> Optional[Dict[str, Any]]:
        """Corresponde padrões de contexto com precisão"""
        try:
            if not nearby_text:
                return None
            
            nearby_lower = nearby_text.lower()
            
            # Palavras-chave específicas para cada tipo de campo (mais precisas)
            field_keywords = {
                'tit.nome': ['nome', 'titular', 'nome completo'],
                'tit.cpf': ['cpf'],
                'tit.rg': ['rg'],
                'tit.email': ['email', 'e-mail'],
                'tit.telefone1.numero': ['telefone', 'celular', 'whatsapp'],
                'tit.endereco1.logradouro': ['endereço', 'endereco', 'rua', 'logradouro'],
                'tit.endereco1.cidade': ['cidade'],
                'tit.endereco1.cep': ['cep'],
                'tit.endereco1.bairro': ['bairro'],
                'tit.nascimento_dia': ['nascimento', 'data', 'dia'],
                'tit.nascimento_mes': ['mês', 'mes'],
                'tit.nascimento_ano': ['ano'],
                'tit.sexo': ['sexo'],
                'tit.estadocivil': ['estado civil'],
                'empresa.nomefantasia2': ['empresa', 'nome fantasia'],
                'proposta.numero': ['proposta', 'número', 'numero']
            }
            
            # Buscar correspondência
            for field_key, keywords in field_keywords.items():
                for keyword in keywords:
                    if keyword in nearby_lower:
                        return {
                            'field_key': field_key,
                            'confidence': 0.9,
                            'score': 0.9
                        }
            
            return None
            
        except Exception as e:
            logger.warning(f"❌ Erro na correspondência de contexto: {e}")
            return None
    
    def _filter_fields_precision(self, fields: List[PrecisionField]) -> List[PrecisionField]:
        """Filtra campos com precisão"""
        if not fields:
            return fields
        
        # Filtrar apenas campos de entrada
        input_fields = [f for f in fields if f.is_input_field]
        
        # Remover duplicatas
        filtered_fields = []
        for field in input_fields:
            is_duplicate = False
            
            for existing_field in filtered_fields:
                distance = ((field.x - existing_field.x) ** 2 + (field.y - existing_field.y) ** 2) ** 0.5
                
                if distance < 15:  # Campos muito próximos (mais restritivo)
                    if field.confidence > existing_field.confidence:
                        filtered_fields.remove(existing_field)
                        filtered_fields.append(field)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered_fields.append(field)
        
        # Ordenar por confiança
        filtered_fields.sort(key=lambda f: f.confidence, reverse=True)
        
        return filtered_fields
    
    def _get_field_format(self, field_key: str) -> str:
        """Determina formato do campo"""
        if 'cpf' in field_key.lower():
            return 'cpf'
        elif 'cnpj' in field_key.lower():
            return 'cnpj'
        elif 'cep' in field_key.lower():
            return 'cep'
        elif 'telefone' in field_key.lower() or 'celular' in field_key.lower():
            return 'phone'
        elif 'valor' in field_key.lower() or 'preço' in field_key.lower() or 'mensalidade' in field_key.lower():
            return 'float'
        elif 'nascimento' in field_key.lower() or 'data' in field_key.lower():
            return 'date'
        else:
            return 'text'

if __name__ == "__main__":
    detector = PrecisionLearningDetector()
    
    # Testar com PDF de exemplo
    pdf_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_beneficiarios.pdf"
    if os.path.exists(pdf_path):
        result = detector.process_pdf(pdf_path)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"❌ Arquivo não encontrado: {pdf_path}")
