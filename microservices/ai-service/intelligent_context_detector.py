#!/usr/bin/env python3
"""
Detector Inteligente Baseado em Contexto Textual
Identifica campos de preenchimento baseado no texto ao redor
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
class TextElement:
    """Elemento de texto extraído do PDF"""
    text: str
    x: float
    y: float
    width: float
    height: float
    font_size: float
    is_bold: bool = False
    is_field_label: bool = False

@dataclass
class FieldCandidate:
    """Candidato a campo de preenchimento"""
    x: float
    y: float
    width: float
    height: float
    field_type: str  # 'text', 'checkbox', 'rectangle'
    confidence: float
    associated_text: str
    context: str

class IntelligentContextDetector:
    """Detector inteligente baseado em contexto textual"""
    
    def __init__(self):
        self.field_labels = [
            'nome', 'cpf', 'rg', 'endereço', 'endereco', 'cep', 'telefone', 'celular',
            'email', 'nascimento', 'idade', 'sexo', 'estado civil', 'profissão', 'profissao',
            'empresa', 'cnpj', 'plano', 'categoria', 'parentesco', 'dependente',
            'assinatura', 'data', 'local', 'bairro', 'cidade', 'estado', 'complemento',
            'número', 'numero', 'apto', 'apartamento', 'bloco', 'andar', 'sala',
            'telefone comercial', 'telefone residencial', 'telefone celular',
            'nome da mãe', 'nome da mae', 'nome do pai', 'naturalidade',
            'renda', 'salário', 'salario', 'ocupação', 'ocupacao'
        ]
        
        self.field_patterns = {
            'cpf': r'\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b',
            'cnpj': r'\b\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}\b',
            'cep': r'\b\d{5}-?\d{3}\b',
            'phone': r'\b\(\d{2}\)\s?\d{4,5}-?\d{4}\b',
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'date': r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b'
        }
        
        self.field_types = {
            'text': ['nome', 'endereço', 'endereco', 'bairro', 'cidade', 'complemento'],
            'cpf': ['cpf'],
            'cnpj': ['cnpj'],
            'cep': ['cep'],
            'phone': ['telefone', 'celular'],
            'date': ['nascimento', 'data'],
            'checkbox': ['sexo', 'estado civil', 'categoria'],
            'rectangle': ['assinatura']
        }

    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF com detecção inteligente baseada em contexto"""
        try:
            logger.info(f"🎯 Iniciando detecção inteligente: {pdf_path}")
            
            # Abrir PDF
            doc = fitz.open(pdf_path)
            num_pages = len(doc)
            pages_data = []
            
            try:
                for page_num in range(num_pages):
                    logger.info(f"📄 Processando página {page_num + 1}/{num_pages}")
                    
                    page = doc[page_num]
                    page_data = self._process_page_intelligent(page, page_num + 1)
                    pages_data.append(page_data)
            finally:
                doc.close()
            
            result = {
                "numpages": num_pages,
                "pages": pages_data
            }
            
            logger.info(f"✅ Detecção inteligente concluída: {len(pages_data)} páginas processadas")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção inteligente: {e}")
            return {"error": str(e)}

    def _process_page_intelligent(self, page: fitz.Page, page_num: int) -> Dict[str, Any]:
        """Processa página com detecção inteligente"""
        try:
            # Extrair todos os textos com posições
            text_elements = self._extract_text_elements(page)
            
            # Converter página para imagem para análise visual
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom para melhor qualidade
            img_data = pix.tobytes("png")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            
            # Detectar campos visuais
            visual_fields = self._detect_visual_fields(img)
            
            # Combinar texto e campos visuais
            intelligent_fields = self._combine_text_and_visual(text_elements, visual_fields, page)
            
            return {
                "page": page_num,
                "elements": intelligent_fields
            }
            
        except Exception as e:
            logger.error(f"❌ Erro ao processar página {page_num}: {e}")
            return {"page": page_num, "elements": []}

    def _extract_text_elements(self, page: fitz.Page) -> List[TextElement]:
        """Extrai elementos de texto com posições detalhadas"""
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
                                # Obter informações da fonte
                                font_size = span["size"]
                                is_bold = "bold" in span["font"].lower()
                                
                                # Calcular posição
                                bbox = span["bbox"]
                                x, y = bbox[0], bbox[1]
                                width = bbox[2] - bbox[0]
                                height = bbox[3] - bbox[1]
                                
                                # Determinar se é um label de campo
                                is_field_label = self._is_field_label(text)
                                
                                element = TextElement(
                                    text=text,
                                    x=x, y=y, width=width, height=height,
                                    font_size=font_size,
                                    is_bold=is_bold,
                                    is_field_label=is_field_label
                                )
                                text_elements.append(element)
            
            logger.info(f"📝 Extraídos {len(text_elements)} elementos de texto")
            return text_elements
            
        except Exception as e:
            logger.error(f"❌ Erro ao extrair elementos de texto: {e}")
            return []

    def _is_field_label(self, text: str) -> bool:
        """Determina se o texto é um label de campo"""
        text_lower = text.lower().strip()
        
        # Verificar se contém palavras-chave de campo
        for label in self.field_labels:
            if label in text_lower:
                return True
        
        # Verificar padrões específicos
        patterns = [
            r'.*nome.*',
            r'.*cpf.*',
            r'.*rg.*',
            r'.*endereço.*',
            r'.*telefone.*',
            r'.*data.*',
            r'.*assinatura.*'
        ]
        
        for pattern in patterns:
            if re.search(pattern, text_lower):
                return True
        
        return False

    def _detect_visual_fields(self, img: np.ndarray) -> List[FieldCandidate]:
        """Detecta campos visuais usando OpenCV"""
        fields = []
        
        try:
            # Converter para escala de cinza
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Detectar retângulos (campos de texto)
            rectangles = self._detect_rectangles(gray)
            
            # Detectar checkboxes
            checkboxes = self._detect_checkboxes(gray)
            
            # Detectar linhas (campos de assinatura)
            lines = self._detect_signature_lines(gray)
            
            fields.extend(rectangles)
            fields.extend(checkboxes)
            fields.extend(lines)
            
            logger.info(f"🔍 Detectados {len(fields)} campos visuais")
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção visual: {e}")
            return []

    def _detect_rectangles(self, gray: np.ndarray) -> List[FieldCandidate]:
        """Detecta retângulos (campos de texto)"""
        fields = []
        
        try:
            # Aplicar threshold
            _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
            
            # Encontrar contornos
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                # Calcular área e proporção
                area = cv2.contourArea(contour)
                if area < 100:  # Muito pequeno
                    continue
                
                # Obter retângulo delimitador
                x, y, w, h = cv2.boundingRect(contour)
                
                # Verificar se é um campo de texto (retângulo vazio)
                aspect_ratio = w / h if h > 0 else 0
                
                # Filtros para campos de texto
                if (0.5 <= aspect_ratio <= 10 and  # Proporção adequada
                    w > 20 and h > 10 and  # Tamanho mínimo
                    w < 300 and h < 50):  # Tamanho máximo
                    
                    # Verificar se é um campo vazio (pouco conteúdo)
                    roi = gray[y:y+h, x:x+w]
                    non_zero = cv2.countNonZero(roi)
                    density = non_zero / (w * h)
                    
                    if density < 0.1:  # Campo vazio
                        field = FieldCandidate(
                            x=float(x), y=float(y),
                            width=float(w), height=float(h),
                            field_type='text',
                            confidence=0.8,
                            associated_text='',
                            context=''
                        )
                        fields.append(field)
            
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de retângulos: {e}")
            return []

    def _detect_checkboxes(self, gray: np.ndarray) -> List[FieldCandidate]:
        """Detecta checkboxes"""
        fields = []
        
        try:
            # Detectar círculos pequenos (checkboxes)
            circles = cv2.HoughCircles(
                gray, cv2.HOUGH_GRADIENT, 1, 20,
                param1=50, param2=30, minRadius=5, maxRadius=20
            )
            
            if circles is not None:
                circles = np.round(circles[0, :]).astype("int")
                
                for (x, y, r) in circles:
                    field = FieldCandidate(
                        x=float(x-r), y=float(y-r),
                        width=float(2*r), height=float(2*r),
                        field_type='checkbox',
                        confidence=0.7,
                        associated_text='',
                        context=''
                    )
                    fields.append(field)
            
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de checkboxes: {e}")
            return []

    def _detect_signature_lines(self, gray: np.ndarray) -> List[FieldCandidate]:
        """Detecta linhas de assinatura"""
        fields = []
        
        try:
            # Detectar linhas horizontais
            edges = cv2.Canny(gray, 50, 150)
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=100, maxLineGap=10)
            
            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    
                    # Verificar se é uma linha horizontal
                    if abs(y2 - y1) < 5:  # Linha horizontal
                        x = min(x1, x2)
                        y = min(y1, y2)
                        w = abs(x2 - x1)
                        h = 20  # Altura padrão para linha de assinatura
                        
                        field = FieldCandidate(
                            x=float(x), y=float(y),
                            width=float(w), height=float(h),
                            field_type='rectangle',
                            confidence=0.6,
                            associated_text='',
                            context=''
                        )
                        fields.append(field)
            
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de linhas: {e}")
            return []

    def _combine_text_and_visual(self, text_elements: List[TextElement], 
                                visual_fields: List[FieldCandidate], 
                                page: fitz.Page) -> List[Dict[str, Any]]:
        """Combina texto e campos visuais para criar mapeamento inteligente"""
        intelligent_fields = []
        
        try:
            # Para cada campo visual, encontrar texto associado
            for field in visual_fields:
                # Procurar texto próximo ao campo
                associated_text = self._find_associated_text(field, text_elements)
                
                if associated_text:
                    # Determinar tipo de campo baseado no texto
                    field_type = self._determine_field_type(associated_text)
                    
                    # Gerar chave baseada no contexto
                    field_key = self._generate_field_key(associated_text, field_type)
                    
                    # Calcular confiança baseada na proximidade e contexto
                    confidence = self._calculate_confidence(field, associated_text)
                    
                    if confidence > 0.5:  # Threshold de confiança
                        intelligent_field = {
                            "key": field_key,
                            "point": {
                                "X": int(field.x),
                                "Y": int(field.y)
                            },
                            "fit": int(confidence * 100),
                            "format": field_type,
                            "context": associated_text
                        }
                        intelligent_fields.append(intelligent_field)
            
            # Adicionar campos baseados apenas em texto (sem campo visual)
            text_only_fields = self._find_text_only_fields(text_elements, visual_fields)
            intelligent_fields.extend(text_only_fields)
            
            logger.info(f"🎯 Criados {len(intelligent_fields)} campos inteligentes")
            return intelligent_fields
            
        except Exception as e:
            logger.error(f"❌ Erro na combinação texto-visual: {e}")
            return []

    def _find_associated_text(self, field: FieldCandidate, text_elements: List[TextElement]) -> str:
        """Encontra texto associado a um campo visual"""
        best_text = ""
        min_distance = float('inf')
        
        for text_elem in text_elements:
            if not text_elem.is_field_label:
                continue
            
            # Calcular distância entre campo e texto
            text_center_x = text_elem.x + text_elem.width / 2
            text_center_y = text_elem.y + text_elem.height / 2
            
            field_center_x = field.x + field.width / 2
            field_center_y = field.y + field.height / 2
            
            distance = np.sqrt((text_center_x - field_center_x)**2 + (text_center_y - field_center_y)**2)
            
            # Verificar se o texto está em posição adequada (esquerda ou acima)
            is_left = text_center_x < field_center_x
            is_above = text_center_y < field_center_y
            is_right_below = text_center_x > field_center_x and text_center_y > field_center_y
            
            if (is_left or is_above) and not is_right_below and distance < min_distance:
                min_distance = distance
                best_text = text_elem.text
        
        return best_text

    def _determine_field_type(self, text: str) -> str:
        """Determina o tipo de campo baseado no texto"""
        text_lower = text.lower()
        
        for field_type, keywords in self.field_types.items():
            for keyword in keywords:
                if keyword in text_lower:
                    return field_type
        
        return 'text'  # Padrão

    def _generate_field_key(self, text: str, field_type: str) -> str:
        """Gera chave do campo baseada no texto"""
        text_lower = text.lower().strip()
        
        # Mapeamento direto baseado no texto
        key_mapping = {
            'nome': 'tit.nome',
            'cpf': 'tit.cpf',
            'rg': 'tit.rg_numero',
            'endereço': 'tit.endereco1.logradouro',
            'endereco': 'tit.endereco1.logradouro',
            'cep': 'tit.endereco1.cep',
            'telefone': 'tit.tel_comercial',
            'celular': 'tit.tel_celular',
            'nascimento': 'tit.nascimento',
            'data': 'local_data',
            'assinatura': 'signature',
            'local': 'local',
            'bairro': 'tit.bairro',
            'cidade': 'tit.cidade',
            'estado': 'tit.estado',
            'complemento': 'tit.endereco1.complemento',
            'número': 'tit.endereco1.numero',
            'numero': 'tit.endereco1.numero',
            'apto': 'contratante.endereco1.apto',
            'apartamento': 'contratante.endereco1.apto',
            'bloco': 'contratante.endereco1.bloco',
            'andar': 'contratante.endereco1.andar',
            'sala': 'contratante.endereco1.sala',
            'empresa': 'empresa.razaosocial',
            'cnpj': 'empresa.cnpj',
            'plano': 'tit.plano',
            'categoria': 'tit.categoria',
            'parentesco': 'dep1.parentesco',
            'dependente': 'dep1.nome'
        }
        
        # Procurar correspondência exata
        for keyword, key in key_mapping.items():
            if keyword in text_lower:
                return key
        
        # Gerar chave genérica baseada no texto
        clean_text = re.sub(r'[^a-zA-Z0-9]', '_', text_lower)
        return f"field.{clean_text}"

    def _calculate_confidence(self, field: FieldCandidate, text: str) -> float:
        """Calcula confiança baseada na proximidade e contexto"""
        confidence = 0.5  # Base
        
        # Aumentar confiança se o texto é um label conhecido
        if self._is_field_label(text):
            confidence += 0.3
        
        # Aumentar confiança baseado no tipo de campo
        if field.field_type == 'text':
            confidence += 0.2
        elif field.field_type == 'checkbox':
            confidence += 0.1
        
        return min(confidence, 1.0)

    def _find_text_only_fields(self, text_elements: List[TextElement], 
                              visual_fields: List[FieldCandidate]) -> List[Dict[str, Any]]:
        """Encontra campos baseados apenas em texto (sem campo visual)"""
        text_fields = []
        
        for text_elem in text_elements:
            if text_elem.is_field_label:
                # Verificar se já existe campo visual próximo
                has_visual_field = False
                for field in visual_fields:
                    distance = np.sqrt((text_elem.x - field.x)**2 + (text_elem.y - field.y)**2)
                    if distance < 100:  # Próximo a um campo visual
                        has_visual_field = True
                        break
                
                if not has_visual_field:
                    # Criar campo baseado apenas no texto
                    field_type = self._determine_field_type(text_elem.text)
                    field_key = self._generate_field_key(text_elem.text, field_type)
                    
                    text_field = {
                        "key": field_key,
                        "point": {
                            "X": int(text_elem.x),
                            "Y": int(text_elem.y)
                        },
                        "fit": 60,  # Confiança média para campos apenas de texto
                        "format": field_type,
                        "context": text_elem.text
                    }
                    text_fields.append(text_field)
        
        return text_fields

if __name__ == "__main__":
    detector = IntelligentContextDetector()
    result = detector.process_pdf("exemplos/dados_beneficiarios.pdf")
    print(json.dumps(result, indent=2, ensure_ascii=False))
