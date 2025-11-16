#!/usr/bin/env python3
"""
Detector Híbrido Baseado em Análise Real dos Exemplos
Criado com base na análise completa de todos os exemplos da pasta exemplos/
"""

import logging
import fitz  # PyMuPDF
import cv2
import numpy as np
import pdfplumber
import json
import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import re
import math
from collections import defaultdict, Counter

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class AnalyzedField:
    """Campo baseado em análise real"""
    key: str
    x: float
    y: float
    width: float
    height: float
    field_type: str
    confidence: float
    format_type: str
    label_text: str
    label_x: float
    label_y: float

@dataclass
class TextElement:
    """Elemento de texto com posição"""
    text: str
    x: float
    y: float
    width: float
    height: float
    font_size: float
    font: str

class HybridAnalyzedDetector:
    """Detector híbrido baseado em análise real dos exemplos"""
    
    def __init__(self):
        # Configurações baseadas na análise real
        self.min_field_width = 50
        self.max_field_width = 500
        self.min_field_height = 8
        self.max_field_height = 40
        self.label_search_radius = 120
        
        # Padrões aprendidos da análise real
        self.field_patterns = self._load_analyzed_patterns()
        self.position_ranges = self._load_position_ranges()
        self.format_mapping = self._load_format_mapping()
        
        logger.info(f"📚 Detector híbrido inicializado com {len(self.field_patterns)} padrões")

    def _load_analyzed_patterns(self) -> Dict[str, List[str]]:
        """Carrega padrões baseados na análise real"""
        return {
            # Campos mais comuns (baseado na análise)
            'proposal': ['proposta', 'proposal', 'número da proposta', 'num proposta'],
            'signature': ['assinatura', 'signature', 'assinado', 'assinado por'],
            'todayday': ['dia', 'day', 'data', 'hoje'],
            'todayyear': ['ano', 'year', 'data', 'hoje'],
            'todaymonthstr': ['mês', 'month', 'data', 'hoje'],
            'tit.nome': ['nome', 'titular', 'beneficiário', 'beneficiario', 'nome completo'],
            'empresa.cnpj': ['cnpj', 'empresa', 'pessoa jurídica', 'pj'],
            'empresa.razaosocial': ['razão social', 'razao social', 'nome da empresa', 'empresa'],
            'tit.cpf': ['cpf', 'documento', 'cpf do titular'],
            'tit.email': ['email', 'e-mail', 'correio eletrônico'],
            'tit.tel_celular': ['celular', 'telefone celular', 'móvel', 'whatsapp'],
            'tit.rg_numero': ['rg', 'registro geral', 'identidade'],
            'tit.nascimento': ['nascimento', 'data nascimento', 'data de nascimento'],
            'corretor.nome': ['corretor', 'agente', 'representante'],
            'local': ['local', 'cidade', 'município'],
            'local_data': ['local e data', 'cidade e data'],
            'respf.nome': ['responsável', 'responsavel', 'representante legal'],
            'tit.endereco1.logradouro': ['endereço', 'endereco', 'logradouro', 'rua'],
            'tit.endereco1.numero': ['número', 'numero', 'nº', 'n°'],
            'tit.endereco1.complemento': ['complemento', 'apto', 'casa'],
            'tit.endereco1.bairro': ['bairro', 'distrito'],
            'tit.endereco1.cidade': ['cidade', 'município', 'municipio'],
            'tit.endereco1.cep': ['cep', 'código postal'],
            'tit.endereco1.estadoStr': ['estado', 'uf', 'unidade federativa'],
            'tit.sexo': ['sexo', 'gênero', 'genero'],
            'tit.estadocivil': ['estado civil', 'estadocivil', 'civil'],
            'tit.acomodacaoColetiva': ['enfermaria', 'coletiva', 'acomodação coletiva'],
            'tit.acomodacaoIndividual': ['apartamento', 'individual', 'acomodação individual'],
            'valor_total': ['valor total', 'total', 'valor'],
            'dep1.nome': ['dependente', 'nome dependente'],
            'dep1.cpf': ['cpf dependente'],
            'dep1.parentesco': ['parentesco', 'grau de parentesco']
        }

    def _load_position_ranges(self) -> Dict[str, Dict[str, Tuple[int, int]]]:
        """Carrega faixas de posição baseadas na análise real"""
        return {
            'empresa.razaosocial': {'x': (10, 416), 'y': (80, 754)},
            'empresa.cnpj': {'x': (10, 484), 'y': (36, 770)},
            'empresa.sede': {'x': (87, 112), 'y': (563, 660)},
            'empresa.email': {'x': (31, 386), 'y': (64, 636)},
            'empresa.resp.nome': {'x': (18, 369), 'y': (113, 749)},
            'empresa.resp.cpf': {'x': (30, 430), 'y': (30, 750)},
            'tit.nome': {'x': (10, 430), 'y': (30, 750)},
            'tit.cpf': {'x': (10, 430), 'y': (30, 750)},
            'tit.email': {'x': (10, 430), 'y': (30, 750)},
            'tit.tel_celular': {'x': (10, 430), 'y': (30, 750)},
            'signature': {'x': (58, 474), 'y': (72, 770)},
            'proposal': {'x': (20, 495), 'y': (122, 814)},
            'local_data': {'x': (58, 474), 'y': (72, 770)}
        }

    def _load_format_mapping(self) -> Dict[str, str]:
        """Carrega mapeamento de formatos baseado na análise real"""
        return {
            'cpf': 'cpf',
            'cnpj': 'cnpj', 
            'phone': 'phone',
            'celular': 'phone',
            'telefone': 'phone',
            'cep': 'cep',
            'email': 'email',
            'valor': 'float',
            'total': 'float',
            'mensalidade': 'float',
            'nascimento': 'date',
            'data': 'date',
            'cns': 'cns'
        }

    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF com detector híbrido baseado em análise real"""
        try:
            logger.info(f"🔍 Iniciando detecção híbrida baseada em análise real: {pdf_path}")
            
            # Abrir PDF
            doc = fitz.open(pdf_path)
            num_pages = len(doc)
            pages_data = []
            
            try:
                for page_num in range(num_pages):
                    logger.info(f"📄 Analisando página {page_num + 1}/{num_pages}")
                    
                    page = doc[page_num]
                    page_data = self._analyze_page_hybrid(page, page_num + 1)
                    pages_data.append(page_data)
            finally:
                doc.close()
            
            result = {
                "numpages": num_pages,
                "pages": pages_data
            }
            
            logger.info(f"✅ Detecção híbrida baseada em análise real concluída")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção híbrida: {e}")
            return {"error": str(e)}

    def _analyze_page_hybrid(self, page: fitz.Page, page_num: int) -> Dict[str, Any]:
        """Analisa página com abordagem híbrida"""
        try:
            # 1. Extrair texto com posições precisas
            text_elements = self._extract_text_precise(page)
            logger.info(f"📝 Elementos de texto extraídos: {len(text_elements)}")
            
            # 2. Detectar campos visuais
            visual_fields = self._detect_visual_fields_hybrid(page)
            logger.info(f"👁️ Campos visuais detectados: {len(visual_fields)}")
            
            # 3. Extrair campos de formulário nativos
            form_fields = self._extract_form_fields(page)
            logger.info(f"📋 Campos de formulário nativos: {len(form_fields)}")
            
            # 4. Correlacionar com padrões analisados
            correlated_fields = self._correlate_with_analyzed_patterns(
                visual_fields + form_fields, text_elements
            )
            logger.info(f"🔗 Campos correlacionados: {len(correlated_fields)}")
            
            # 5. Validar e filtrar campos
            validated_fields = self._validate_fields_hybrid(correlated_fields)
            logger.info(f"✅ Campos validados: {len(validated_fields)}")
            
            # 6. Converter para formato de saída
            output_fields = []
            for field in validated_fields:
                output_fields.append({
                    "key": field.key,
                    "point": {
                        "X": int(field.x),
                        "Y": int(field.y)
                    },
                    "fit": int(field.confidence * 100),
                    "format": field.format_type
                })
            
            return {
                "page": page_num,
                "elements": output_fields
            }
            
        except Exception as e:
            logger.error(f"❌ Erro ao analisar página {page_num}: {e}")
            return {"page": page_num, "elements": []}

    def _extract_text_precise(self, page: fitz.Page) -> List[TextElement]:
        """Extrai texto com posições precisas"""
        text_elements = []
        
        try:
            text_dict = page.get_text("dict")
            
            for block in text_dict["blocks"]:
                if "lines" in block:
                    for line in block["lines"]:
                        for span in line["spans"]:
                            text = span["text"].strip()
                            if text:
                                bbox = span["bbox"]
                                text_elements.append(TextElement(
                                    text=text,
                                    x=bbox[0],
                                    y=bbox[1],
                                    width=bbox[2] - bbox[0],
                                    height=bbox[3] - bbox[1],
                                    font_size=span["size"],
                                    font=span["font"]
                                ))
            
            return text_elements
            
        except Exception as e:
            logger.error(f"❌ Erro ao extrair texto: {e}")
            return []

    def _detect_visual_fields_hybrid(self, page: fitz.Page) -> List[Dict[str, Any]]:
        """Detecta campos visuais com abordagem híbrida"""
        fields = []
        
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_data = pix.tobytes("png")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            
            # Detectar linhas horizontais (campos de texto)
            text_fields = self._detect_text_fields_hybrid(img)
            fields.extend(text_fields)
            
            # Detectar retângulos pequenos (checkboxes)
            checkbox_fields = self._detect_checkboxes_hybrid(img)
            fields.extend(checkbox_fields)
            
            # Detectar retângulos médios (campos de assinatura)
            signature_fields = self._detect_signature_fields(img)
            fields.extend(signature_fields)
            
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção visual híbrida: {e}")
            return []

    def _detect_text_fields_hybrid(self, img: np.ndarray) -> List[Dict[str, Any]]:
        """Detecta campos de texto com abordagem híbrida"""
        fields = []
        
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Detectar linhas horizontais
            _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
            lines = cv2.HoughLinesP(thresh, 1, np.pi/180, threshold=50, 
                                   minLineLength=50, maxLineGap=10)
            
            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    
                    if abs(y2 - y1) < 5:  # Linha horizontal
                        x = min(x1, x2)
                        y = min(y1, y2)
                        w = abs(x2 - x1)
                        h = 15
                        
                        if (self.min_field_width < w < self.max_field_width and 
                            self.min_field_height < h < self.max_field_height):
                            
                            fields.append({
                                'x': float(x),
                                'y': float(y),
                                'width': float(w),
                                'height': float(h),
                                'type': 'text_field',
                                'confidence': 0.8
                            })
            
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de campos de texto: {e}")
            return []

    def _detect_checkboxes_hybrid(self, img: np.ndarray) -> List[Dict[str, Any]]:
        """Detecta checkboxes com abordagem híbrida"""
        fields = []
        
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Detectar retângulos pequenos
            _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                if 30 < area < 400:
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / h if h > 0 else 0
                    
                    if 0.8 < aspect_ratio < 1.2 and 6 < w < 20 and 6 < h < 20:
                        fields.append({
                            'x': float(x),
                            'y': float(y),
                            'width': float(w),
                            'height': float(h),
                            'type': 'checkbox',
                            'confidence': 0.7
                        })
            
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de checkboxes: {e}")
            return []

    def _detect_signature_fields(self, img: np.ndarray) -> List[Dict[str, Any]]:
        """Detecta campos de assinatura"""
        fields = []
        
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Detectar retângulos médios (campos de assinatura)
            _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                if 400 < area < 2000:
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / h if h > 0 else 0
                    
                    if 2.0 < aspect_ratio < 5.0 and 50 < w < 200 and 20 < h < 50:
                        fields.append({
                            'x': float(x),
                            'y': float(y),
                            'width': float(w),
                            'height': float(h),
                            'type': 'signature_field',
                            'confidence': 0.9
                        })
            
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de campos de assinatura: {e}")
            return []

    def _extract_form_fields(self, page: fitz.Page) -> List[Dict[str, Any]]:
        """Extrai campos de formulário nativos"""
        fields = []
        
        try:
            widgets = page.widgets()
            
            for widget in widgets:
                rect = widget.rect
                fields.append({
                    'x': float(rect.x0),
                    'y': float(rect.y0),
                    'width': float(rect.width),
                    'height': float(rect.height),
                    'type': 'form_field',
                    'confidence': 0.95,
                    'field_name': widget.field_name if hasattr(widget, 'field_name') else ''
                })
            
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro ao extrair campos de formulário: {e}")
            return []

    def _correlate_with_analyzed_patterns(self, visual_fields: List[Dict[str, Any]], 
                                        text_elements: List[TextElement]) -> List[AnalyzedField]:
        """Correlaciona campos com padrões analisados"""
        correlated_fields = []
        
        try:
            for field in visual_fields:
                # Encontrar label mais próximo
                nearest_label = self._find_nearest_label_hybrid(field, text_elements)
                
                if nearest_label:
                    # Determinar chave do campo baseado em padrões analisados
                    field_key = self._determine_field_key_from_analyzed_patterns(
                        nearest_label.text, field
                    )
                    
                    if field_key:
                        # Determinar formato baseado na análise
                        format_type = self._get_format_from_analyzed_patterns(field_key, nearest_label.text)
                        
                        correlated_fields.append(AnalyzedField(
                            key=field_key,
                            x=field['x'],
                            y=field['y'],
                            width=field['width'],
                            height=field['height'],
                            field_type=field['type'],
                            confidence=field['confidence'],
                            format_type=format_type,
                            label_text=nearest_label.text,
                            label_x=nearest_label.x,
                            label_y=nearest_label.y
                        ))
            
            return correlated_fields
            
        except Exception as e:
            logger.error(f"❌ Erro na correlação com padrões analisados: {e}")
            return []

    def _find_nearest_label_hybrid(self, field: Dict[str, Any], text_elements: List[TextElement]) -> Optional[TextElement]:
        """Encontra o label mais próximo ao campo"""
        nearest_label = None
        min_distance = float('inf')
        
        field_center_x = field['x'] + field['width'] / 2
        field_center_y = field['y'] + field['height'] / 2
        
        for text_elem in text_elements:
            text_center_x = text_elem.x + text_elem.width / 2
            text_center_y = text_elem.y + text_elem.height / 2
            
            # Calcular distância
            distance = math.sqrt(
                (text_center_x - field_center_x)**2 + 
                (text_center_y - field_center_y)**2
            )
            
            # Verificar se está dentro do raio de busca
            if distance < self.label_search_radius and distance < min_distance:
                min_distance = distance
                nearest_label = text_elem
        
        return nearest_label

    def _determine_field_key_from_analyzed_patterns(self, label_text: str, field: Dict[str, Any]) -> str:
        """Determina a chave do campo baseado em padrões analisados"""
        label_lower = label_text.lower()
        best_key = ""
        best_score = 0.0
        
        for field_key, patterns in self.field_patterns.items():
            score = 0.0
            
            for pattern in patterns:
                if pattern in label_lower:
                    score += 1.0
                elif any(word in pattern for word in label_lower.split()):
                    score += 0.5
            
            # Ajustar score baseado em faixas de posição analisadas
            if field_key in self.position_ranges:
                position_score = self._calculate_position_score_analyzed(field, field_key)
                score += position_score * 0.4
            
            if score > best_score:
                best_score = score
                best_key = field_key
        
        return best_key if best_score > 0.5 else ""

    def _calculate_position_score_analyzed(self, field: Dict[str, Any], field_key: str) -> float:
        """Calcula score baseado nas faixas de posição analisadas"""
        if field_key not in self.position_ranges:
            return 0.0
        
        field_center_x = field['x'] + field['width'] / 2
        field_center_y = field['y'] + field['height'] / 2
        
        x_range = self.position_ranges[field_key]['x']
        y_range = self.position_ranges[field_key]['y']
        
        # Verificar se está dentro da faixa analisada
        if (x_range[0] <= field_center_x <= x_range[1] and 
            y_range[0] <= field_center_y <= y_range[1]):
            return 1.0
        else:
            # Calcular distância da faixa
            x_distance = min(abs(field_center_x - x_range[0]), abs(field_center_x - x_range[1]))
            y_distance = min(abs(field_center_y - y_range[0]), abs(field_center_y - y_range[1]))
            
            total_distance = math.sqrt(x_distance**2 + y_distance**2)
            
            if total_distance < 100:
                return 0.8
            elif total_distance < 200:
                return 0.5
            else:
                return 0.0

    def _get_format_from_analyzed_patterns(self, field_key: str, label_text: str) -> str:
        """Determina formato baseado em padrões analisados"""
        label_lower = label_text.lower()
        
        # Verificar mapeamento direto
        for keyword, format_type in self.format_mapping.items():
            if keyword in field_key.lower() or keyword in label_lower:
                return format_type
        
        # Verificar padrões específicos
        if 'cpf' in field_key.lower() or 'cpf' in label_lower:
            return 'cpf'
        elif 'cnpj' in field_key.lower() or 'cnpj' in label_lower:
            return 'cnpj'
        elif 'telefone' in label_lower or 'celular' in label_lower or 'phone' in label_lower:
            return 'phone'
        elif 'email' in label_lower or 'e-mail' in label_lower:
            return 'email'
        elif 'cep' in label_lower:
            return 'cep'
        elif 'valor' in label_lower or 'total' in label_lower or 'mensalidade' in label_lower:
            return 'float'
        elif 'nascimento' in label_lower or 'data' in label_lower:
            return 'date'
        elif 'cns' in label_lower:
            return 'cns'
        else:
            return 'text'

    def _validate_fields_hybrid(self, fields: List[AnalyzedField]) -> List[AnalyzedField]:
        """Valida e filtra campos com abordagem híbrida"""
        validated_fields = []
        
        for field in fields:
            # Verificar se o campo tem chave válida
            if not field.key:
                continue
            
            # Verificar se as coordenadas são válidas
            if field.x < 0 or field.y < 0 or field.width <= 0 or field.height <= 0:
                continue
            
            # Verificar se a confiança é suficiente
            if field.confidence < 0.5:
                continue
            
            validated_fields.append(field)
        
        # Remover duplicatas
        unique_fields = self._remove_duplicates_hybrid(validated_fields)
        
        return unique_fields

    def _remove_duplicates_hybrid(self, fields: List[AnalyzedField]) -> List[AnalyzedField]:
        """Remove duplicatas com abordagem híbrida"""
        unique_fields = []
        
        for field in fields:
            is_duplicate = False
            
            for existing_field in unique_fields:
                # Calcular distância
                distance = math.sqrt(
                    (field.x - existing_field.x)**2 + 
                    (field.y - existing_field.y)**2
                )
                
                # Se estão próximos e têm a mesma chave, é duplicata
                if distance < 25 and field.key == existing_field.key:
                    # Manter o campo com maior confiança
                    if field.confidence > existing_field.confidence:
                        unique_fields.remove(existing_field)
                        unique_fields.append(field)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_fields.append(field)
        
        return unique_fields

if __name__ == "__main__":
    detector = HybridAnalyzedDetector()
    result = detector.process_pdf("../../exemplos/dados_beneficiarios.pdf")
    print(json.dumps(result, indent=2, ensure_ascii=False))
