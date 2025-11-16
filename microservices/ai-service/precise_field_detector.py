#!/usr/bin/env python3
"""
Detector Preciso de Campos
Analisa o PDF real e identifica apenas campos de preenchimento baseado na estrutura visual
"""

import logging
import fitz  # PyMuPDF
import cv2
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class FieldInfo:
    """Informação de um campo de preenchimento"""
    key: str
    x: float
    y: float
    width: float
    height: float
    field_type: str
    confidence: float
    context_text: str

class PreciseFieldDetector:
    """Detector preciso de campos baseado na análise visual real"""
    
    def __init__(self):
        # Mapeamento de campos específicos baseado no JSON de referência
        self.field_mapping = {
            # Dados pessoais
            'nome': 'tit.nome',
            'nome do titular': 'tit.nome',
            'nome do pai': 'tit.nome_pai',
            'nome da mãe': 'tit.nome_mae',
            'nome da mae': 'tit.nome_mae',
            'cpf': 'tit.cpf',
            'rg': 'tit.rg_numero',
            'sexo': 'tit.sexo',
            'estado civil': 'tit.estadocivil',
            'estadocivil': 'tit.estadocivil',
            'nascimento': 'tit.nascimento',
            'data de nascimento': 'tit.nascimento',
            'naturalidade': 'tit.naturalidade',
            'email': 'tit.email',
            'e-mail': 'tit.email',
            
            # Endereço
            'endereço': 'tit.endereco1.logradouro',
            'endereco': 'tit.endereco1.logradouro',
            'número': 'tit.endereco1.numero',
            'numero': 'tit.endereco1.numero',
            'complemento': 'tit.endereco1.complemento',
            'bairro': 'tit.endereco1.bairro',
            'cidade': 'tit.endereco1.cidade',
            'cep': 'tit.endereco1.cep',
            
            # Telefones
            'telefone': 'tit.tel_fixo',
            'telefone fixo': 'tit.tel_fixo',
            'celular': 'tit.tel_celular',
            'telefone celular': 'tit.tel_celular',
            'whatsapp': 'tit.tel_celular',
            
            # Plano e acomodação
            'acomodação coletiva': 'tit.acomodacaoColetiva',
            'acomodacao coletiva': 'tit.acomodacaoColetiva',
            'acomodação individual': 'tit.acomodacaoIndividual',
            'acomodacao individual': 'tit.acomodacaoIndividual',
            'data base': 'data_base_reajuste',
            'data base reajuste': 'data_base_reajuste',
            
            # Empresa
            'empresa': 'empresa.nomefantasia2',
            'nome fantasia': 'empresa.nomefantasia2',
            
            # Vencimento
            'vencimento': 'tit.vencimento',
            'vencimento da fatura': 'tit.vencimento'
        }
        
        # Padrões de texto que indicam campos
        self.field_indicators = [
            'nome', 'cpf', 'rg', 'endereço', 'endereco', 'telefone', 'celular',
            'email', 'e-mail', 'nascimento', 'sexo', 'estado civil', 'bairro',
            'cidade', 'cep', 'complemento', 'número', 'numero', 'acomodação',
            'acomodacao', 'vencimento', 'empresa', 'naturalidade'
        ]

    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF com detecção precisa de campos"""
        try:
            logger.info(f"🎯 Iniciando detecção precisa: {pdf_path}")
            
            # Abrir PDF
            doc = fitz.open(pdf_path)
            num_pages = len(doc)
            pages_data = []
            
            try:
                for page_num in range(num_pages):
                    logger.info(f"📄 Processando página {page_num + 1}/{num_pages}")
                    
                    page = doc[page_num]
                    page_data = self._process_page_precise(page, page_num + 1)
                    pages_data.append(page_data)
            finally:
                doc.close()
            
            result = {
                "numpages": num_pages,
                "pages": pages_data
            }
            
            logger.info(f"✅ Detecção precisa concluída: {len(pages_data)} páginas processadas")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção precisa: {e}")
            return {"error": str(e)}

    def _process_page_precise(self, page: fitz.Page, page_num: int) -> Dict[str, Any]:
        """Processa página com detecção precisa"""
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_data = pix.tobytes("png")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            
            # Detectar campos visuais (linhas, retângulos)
            visual_fields = self._detect_visual_fields_precise(img)
            
            # Extrair texto com posições
            text_elements = self._extract_text_with_positions(page)
            
            # Combinar análise visual e textual
            precise_fields = self._combine_analysis_precise(visual_fields, text_elements)
            
            return {
                "page": page_num,
                "elements": precise_fields
            }
            
        except Exception as e:
            logger.error(f"❌ Erro ao processar página {page_num}: {e}")
            return {"page": page_num, "elements": []}

    def _detect_visual_fields_precise(self, img: np.ndarray) -> List[Dict[str, Any]]:
        """Detecta campos visuais com precisão"""
        fields = []
        
        try:
            # Converter para escala de cinza
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Detectar linhas horizontais (campos de texto)
            lines = self._detect_horizontal_lines(gray)
            
            # Detectar retângulos pequenos (checkboxes)
            rectangles = self._detect_small_rectangles(gray)
            
            fields.extend(lines)
            fields.extend(rectangles)
            
            logger.info(f"🔍 Detectados {len(fields)} campos visuais")
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção visual: {e}")
            return []

    def _detect_horizontal_lines(self, gray: np.ndarray) -> List[Dict[str, Any]]:
        """Detecta linhas horizontais que representam campos de texto"""
        fields = []
        
        try:
            # Aplicar threshold para destacar linhas
            _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
            
            # Detectar linhas usando HoughLinesP
            lines = cv2.HoughLinesP(thresh, 1, np.pi/180, threshold=50, 
                                   minLineLength=50, maxLineGap=10)
            
            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    
                    # Verificar se é uma linha horizontal
                    if abs(y2 - y1) < 5:
                        x = min(x1, x2)
                        y = min(y1, y2)
                        w = abs(x2 - x1)
                        h = 15  # Altura padrão para campo de texto
                        
                        # Filtrar por tamanho (campos muito pequenos ou muito grandes)
                        if 50 < w < 250 and 8 < h < 25:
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
            logger.error(f"❌ Erro na detecção de linhas: {e}")
            return []

    def _detect_small_rectangles(self, gray: np.ndarray) -> List[Dict[str, Any]]:
        """Detecta retângulos pequenos (checkboxes)"""
        fields = []
        
        try:
            # Aplicar threshold
            _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
            
            # Encontrar contornos
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                # Calcular área
                area = cv2.contourArea(contour)
                
                # Filtrar por área (checkboxes são pequenos)
                if 50 < area < 500:
                    # Obter retângulo delimitador
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # Verificar proporção (checkboxes são aproximadamente quadrados)
                    aspect_ratio = w / h if h > 0 else 0
                    
                    if 0.7 < aspect_ratio < 1.3 and 8 < w < 25 and 8 < h < 25:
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
            logger.error(f"❌ Erro na detecção de retângulos: {e}")
            return []

    def _extract_text_with_positions(self, page: fitz.Page) -> List[Dict[str, Any]]:
        """Extrai texto com posições precisas"""
        text_elements = []
        
        try:
            # Obter texto com informações detalhadas
            text_dict = page.get_text("dict")
            
            for block in text_dict["blocks"]:
                if "lines" in block:
                    for line in block["lines"]:
                        for span in line["spans"]:
                            text = span["text"].strip()
                            if text:
                                bbox = span["bbox"]
                                text_elements.append({
                                    'text': text,
                                    'x': bbox[0],
                                    'y': bbox[1],
                                    'width': bbox[2] - bbox[0],
                                    'height': bbox[3] - bbox[1],
                                    'font_size': span["size"]
                                })
            
            return text_elements
            
        except Exception as e:
            logger.error(f"❌ Erro ao extrair texto: {e}")
            return []

    def _combine_analysis_precise(self, visual_fields: List[Dict[str, Any]], 
                                 text_elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Combina análise visual e textual para criar campos precisos"""
        precise_fields = []
        
        try:
            # Para cada campo visual, encontrar texto associado
            for field in visual_fields:
                # Procurar texto próximo ao campo
                associated_text = self._find_associated_text_precise(field, text_elements)
                
                if associated_text:
                    # Determinar chave do campo
                    field_key = self._determine_field_key_precise(associated_text)
                    
                    if field_key:
                        # Calcular confiança
                        confidence = self._calculate_confidence_precise(field, associated_text)
                        
                        if confidence > 0.6:  # Threshold mais alto para precisão
                            precise_field = {
                                "key": field_key,
                                "point": {
                                    "X": int(field['x']),
                                    "Y": int(field['y'])
                                },
                                "fit": int(confidence * 100),
                                "format": self._get_field_format(field_key)
                            }
                            precise_fields.append(precise_field)
            
            # Remover duplicatas baseado na proximidade
            precise_fields = self._remove_duplicates_precise(precise_fields)
            
            logger.info(f"🎯 Criados {len(precise_fields)} campos precisos")
            return precise_fields
            
        except Exception as e:
            logger.error(f"❌ Erro na combinação precisa: {e}")
            return []

    def _find_associated_text_precise(self, field: Dict[str, Any], 
                                    text_elements: List[Dict[str, Any]]) -> str:
        """Encontra texto associado a um campo visual com precisão"""
        best_text = ""
        min_distance = float('inf')
        
        for text_elem in text_elements:
            text = text_elem['text'].lower().strip()
            
            # Verificar se o texto indica um campo
            if not self._is_field_indicator(text):
                continue
            
            # Calcular distância
            text_center_x = text_elem['x'] + text_elem['width'] / 2
            text_center_y = text_elem['y'] + text_elem['height'] / 2
            
            field_center_x = field['x'] + field['width'] / 2
            field_center_y = field['y'] + field['height'] / 2
            
            distance = np.sqrt((text_center_x - field_center_x)**2 + (text_center_y - field_center_y)**2)
            
            # Verificar posição relativa (texto deve estar à esquerda ou acima)
            is_left = text_center_x < field_center_x
            is_above = text_center_y < field_center_y
            is_right_below = text_center_x > field_center_x and text_center_y > field_center_y
            
            if (is_left or is_above) and not is_right_below and distance < min_distance and distance < 100:
                min_distance = distance
                best_text = text_elem['text']
        
        return best_text

    def _is_field_indicator(self, text: str) -> bool:
        """Verifica se o texto indica um campo"""
        text_lower = text.lower().strip()
        
        for indicator in self.field_indicators:
            if indicator in text_lower:
                return True
        
        return False

    def _determine_field_key_precise(self, text: str) -> str:
        """Determina a chave do campo baseado no texto"""
        text_lower = text.lower().strip()
        
        # Procurar correspondência exata no mapeamento
        for keyword, key in self.field_mapping.items():
            if keyword in text_lower:
                return key
        
        return ""

    def _calculate_confidence_precise(self, field: Dict[str, Any], text: str) -> float:
        """Calcula confiança baseada na proximidade e contexto"""
        confidence = 0.5  # Base
        
        # Aumentar confiança se o texto é um indicador conhecido
        if self._is_field_indicator(text):
            confidence += 0.3
        
        # Aumentar confiança baseado no tipo de campo
        if field['type'] == 'text_field':
            confidence += 0.2
        elif field['type'] == 'checkbox':
            confidence += 0.1
        
        return min(confidence, 1.0)

    def _get_field_format(self, field_key: str) -> str:
        """Determina o formato do campo baseado na chave"""
        format_mapping = {
            'tit.cpf': 'cpf',
            'tit.endereco1.cep': 'cep',
            'tit.tel_fixo': 'phone',
            'tit.tel_celular': 'phone',
            'tit.email': 'email',
            'tit.nascimento': 'date'
        }
        
        return format_mapping.get(field_key, 'text')

    def _remove_duplicates_precise(self, fields: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove campos duplicados baseado na proximidade"""
        unique_fields = []
        
        for field in fields:
            is_duplicate = False
            
            for existing_field in unique_fields:
                # Calcular distância
                distance = np.sqrt(
                    (field['point']['X'] - existing_field['point']['X'])**2 + 
                    (field['point']['Y'] - existing_field['point']['Y'])**2
                )
                
                # Se estão muito próximos e têm a mesma chave, é duplicata
                if distance < 30 and field['key'] == existing_field['key']:
                    # Manter o campo com maior confiança
                    if field['fit'] > existing_field['fit']:
                        unique_fields.remove(existing_field)
                        unique_fields.append(field)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_fields.append(field)
        
        return unique_fields

if __name__ == "__main__":
    detector = PreciseFieldDetector()
    result = detector.process_pdf("exemplos/dados_beneficiarios.pdf")
    print(json.dumps(result, indent=2, ensure_ascii=False))
