#!/usr/bin/env python3
"""
Detector Híbrido de Precisão Máxima
Combina OpenCV, PyMuPDF, PDFPlumber, pdfminer.six e Tesseract OCR
"""

import logging
import fitz  # PyMuPDF
import cv2
import numpy as np
import pdfplumber
import pdfminer
from pdfminer.high_level import extract_text_to_fp
from pdfminer.layout import LAParams
from pdfminer.pdfpage import PDFPage
from pdfminer.pdfinterp import PDFResourceManager
from pdfminer.pdfinterp import PDFPageInterpreter
from pdfminer.converter import PDFPageAggregator
from pdfminer.layout import LTTextBox, LTTextLine, LTChar, LTFigure
import pytesseract
from PIL import Image
import io
import json
import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass
import re
from collections import defaultdict
import math

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class FieldDetection:
    """Detecção de campo com múltiplas fontes"""
    key: str
    x: float
    y: float
    width: float
    height: float
    field_type: str
    confidence: float
    source: str  # 'native', 'visual', 'ocr', 'plumber'
    label_text: str
    label_position: Tuple[float, float]

@dataclass
class TextElement:
    """Elemento de texto com posição"""
    text: str
    x: float
    y: float
    width: float
    height: float
    font_size: float
    source: str

class HybridPrecisionDetector:
    """Detector híbrido com máxima precisão"""
    
    def __init__(self):
        # Configurações de detecção
        self.min_field_width = 50
        self.max_field_width = 300
        self.min_field_height = 8
        self.max_field_height = 30
        self.label_search_radius = 150
        
        # Padrões de campos específicos
        self.field_patterns = {
            'tit.nome': ['nome', 'titular', 'beneficiário', 'beneficiario', 'nome do titular'],
            'tit.cpf': ['cpf', 'documento'],
            'tit.rg_numero': ['rg', 'registro', 'identidade'],
            'tit.nascimento': ['nascimento', 'data nascimento', 'data de nascimento', 'nascido'],
            'tit.sexo': ['sexo', 'gênero', 'genero'],
            'tit.estadocivil': ['estado civil', 'estadocivil', 'civil'],
            'tit.endereco1.logradouro': ['endereço', 'endereco', 'logradouro', 'rua'],
            'tit.endereco1.numero': ['número', 'numero', 'nº', 'n°'],
            'tit.endereco1.complemento': ['complemento', 'apto'],
            'tit.endereco1.bairro': ['bairro', 'distrito'],
            'tit.endereco1.cidade': ['cidade', 'município', 'municipio'],
            'tit.endereco1.cep': ['cep', 'código postal', 'codigo postal'],
            'tit.tel_fixo': ['telefone', 'fixo', 'tel', 'fone'],
            'tit.tel_celular': ['celular', 'móvel', 'mobile', 'whatsapp'],
            'tit.email': ['email', 'e-mail', 'correio'],
            'tit.acomodacaoColetiva': ['enfermaria', 'coletiva', 'acomodação coletiva'],
            'tit.acomodacaoIndividual': ['apartamento', 'individual', 'acomodação individual'],
            'empresa.nomefantasia2': ['empresa', 'fantasia', 'nome fantasia'],
            'dep1.nome': ['dependente', 'nome', 'nome dependente'],
            'dep1.cpf': ['cpf dependente', 'cpf'],
            'dep1.parentesco': ['parentesco', 'relação', 'relacao'],
            'valor_total': ['valor total', 'total', 'valor'],
            'tit.signature': ['assinatura titular', 'assinatura'],
            'corretor.signature': ['assinatura corretor', 'assinatura']
        }

    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF com detector híbrido"""
        try:
            logger.info(f"🔬 Iniciando detecção híbrida: {pdf_path}")
            
            # Abrir PDF com PyMuPDF
            doc = fitz.open(pdf_path)
            num_pages = len(doc)
            pages_data = []
            
            try:
                for page_num in range(num_pages):
                    logger.info(f"📄 Processando página {page_num + 1}/{num_pages}")
                    
                    page = doc[page_num]
                    page_data = self._process_page_hybrid(page, page_num + 1, pdf_path)
                    pages_data.append(page_data)
            finally:
                doc.close()
            
            result = {
                "numpages": num_pages,
                "pages": pages_data
            }
            
            logger.info(f"✅ Detecção híbrida concluída")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção híbrida: {e}")
            return {"error": str(e)}

    def _process_page_hybrid(self, page: fitz.Page, page_num: int, pdf_path: str) -> Dict[str, Any]:
        """Processa página com múltiplas técnicas"""
        try:
            # 1. Detectar campos nativos do PDF
            native_fields = self._detect_native_fields(page)
            logger.info(f"🔍 Campos nativos detectados: {len(native_fields)}")
            
            # 2. Detectar campos visuais com OpenCV
            visual_fields = self._detect_visual_fields(page)
            logger.info(f"👁️ Campos visuais detectados: {len(visual_fields)}")
            
            # 3. Extrair texto com múltiplas bibliotecas
            text_elements = self._extract_text_multiple_sources(page, pdf_path, page_num)
            logger.info(f"📝 Elementos de texto extraídos: {len(text_elements)}")
            
            # 4. Correlacionar campos com labels
            correlated_fields = self._correlate_fields_with_labels(
                native_fields + visual_fields, text_elements
            )
            logger.info(f"🔗 Campos correlacionados: {len(correlated_fields)}")
            
            # 5. Remover duplicatas e validar
            final_fields = self._remove_duplicates_and_validate(correlated_fields)
            logger.info(f"✅ Campos finais: {len(final_fields)}")
            
            # 6. Converter para formato de saída
            output_fields = []
            for field in final_fields:
                output_fields.append({
                    "key": field.key,
                    "point": {
                        "X": int(field.x),
                        "Y": int(field.y)
                    },
                    "fit": int(field.confidence * 100),
                    "format": self._get_field_format(field.key)
                })
            
            return {
                "page": page_num,
                "elements": output_fields
            }
            
        except Exception as e:
            logger.error(f"❌ Erro ao processar página {page_num}: {e}")
            return {"page": page_num, "elements": []}

    def _detect_native_fields(self, page: fitz.Page) -> List[FieldDetection]:
        """Detecta campos nativos do PDF"""
        fields = []
        
        try:
            # Obter widgets (campos de formulário)
            widgets = page.widgets()
            
            for widget in widgets:
                rect = widget.rect
                field_type = self._get_widget_type(widget)
                
                if field_type in ['text', 'checkbox', 'radio']:
                    fields.append(FieldDetection(
                        key="",  # Será preenchido na correlação
                        x=rect.x0,
                        y=rect.y0,
                        width=rect.width,
                        height=rect.height,
                        field_type=field_type,
                        confidence=0.9,
                        source='native',
                        label_text="",
                        label_position=(0, 0)
                    ))
            
            logger.info(f"🔍 Detectados {len(fields)} campos nativos")
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de campos nativos: {e}")
            return []

    def _get_widget_type(self, widget) -> str:
        """Determina o tipo do widget"""
        try:
            if hasattr(widget, 'field_type'):
                return widget.field_type
            elif hasattr(widget, 'field_type_string'):
                return widget.field_type_string
            else:
                return 'text'
        except:
            return 'text'

    def _detect_visual_fields(self, page: fitz.Page) -> List[FieldDetection]:
        """Detecta campos visuais com OpenCV"""
        fields = []
        
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_data = pix.tobytes("png")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            
            # Detectar linhas horizontais (campos de texto)
            text_fields = self._detect_text_fields_opencv(img)
            fields.extend(text_fields)
            
            # Detectar retângulos pequenos (checkboxes)
            checkbox_fields = self._detect_checkboxes_opencv(img)
            fields.extend(checkbox_fields)
            
            logger.info(f"👁️ Detectados {len(fields)} campos visuais")
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção visual: {e}")
            return []

    def _detect_text_fields_opencv(self, img: np.ndarray) -> List[FieldDetection]:
        """Detecta campos de texto com OpenCV"""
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
                            
                            fields.append(FieldDetection(
                                key="",
                                x=float(x),
                                y=float(y),
                                width=float(w),
                                height=float(h),
                                field_type='text_field',
                                confidence=0.8,
                                source='visual',
                                label_text="",
                                label_position=(0, 0)
                            ))
            
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de campos de texto: {e}")
            return []

    def _detect_checkboxes_opencv(self, img: np.ndarray) -> List[FieldDetection]:
        """Detecta checkboxes com OpenCV"""
        fields = []
        
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Detectar retângulos pequenos
            _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                if 50 < area < 500:
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / h if h > 0 else 0
                    
                    if 0.7 < aspect_ratio < 1.3 and 8 < w < 25 and 8 < h < 25:
                        fields.append(FieldDetection(
                            key="",
                            x=float(x),
                            y=float(y),
                            width=float(w),
                            height=float(h),
                            field_type='checkbox',
                            confidence=0.7,
                            source='visual',
                            label_text="",
                            label_position=(0, 0)
                        ))
            
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de checkboxes: {e}")
            return []

    def _extract_text_multiple_sources(self, page: fitz.Page, pdf_path: str, page_num: int) -> List[TextElement]:
        """Extrai texto com múltiplas bibliotecas"""
        text_elements = []
        
        try:
            # 1. PyMuPDF
            pymupdf_texts = self._extract_text_pymupdf(page)
            text_elements.extend(pymupdf_texts)
            
            # 2. PDFPlumber
            plumber_texts = self._extract_text_pdfplumber(pdf_path, page_num)
            text_elements.extend(plumber_texts)
            
            # 3. pdfminer.six
            pdfminer_texts = self._extract_text_pdfminer(pdf_path, page_num)
            text_elements.extend(pdfminer_texts)
            
            # 4. Tesseract OCR
            ocr_texts = self._extract_text_ocr(page)
            text_elements.extend(ocr_texts)
            
            logger.info(f"📝 Textos extraídos: PyMuPDF={len(pymupdf_texts)}, "
                       f"PDFPlumber={len(plumber_texts)}, pdfminer={len(pdfminer_texts)}, "
                       f"OCR={len(ocr_texts)}")
            
            return text_elements
            
        except Exception as e:
            logger.error(f"❌ Erro na extração de texto: {e}")
            return []

    def _extract_text_pymupdf(self, page: fitz.Page) -> List[TextElement]:
        """Extrai texto com PyMuPDF"""
        texts = []
        
        try:
            text_dict = page.get_text("dict")
            
            for block in text_dict["blocks"]:
                if "lines" in block:
                    for line in block["lines"]:
                        for span in line["spans"]:
                            text = span["text"].strip()
                            if text:
                                bbox = span["bbox"]
                                texts.append(TextElement(
                                    text=text,
                                    x=bbox[0],
                                    y=bbox[1],
                                    width=bbox[2] - bbox[0],
                                    height=bbox[3] - bbox[1],
                                    font_size=span["size"],
                                    source='pymupdf'
                                ))
            
            return texts
            
        except Exception as e:
            logger.error(f"❌ Erro na extração PyMuPDF: {e}")
            return []

    def _extract_text_pdfplumber(self, pdf_path: str, page_num: int) -> List[TextElement]:
        """Extrai texto com PDFPlumber"""
        texts = []
        
        try:
            with pdfplumber.open(pdf_path) as pdf:
                if page_num <= len(pdf.pages):
                    page = pdf.pages[page_num - 1]
                    chars = page.chars
                    
                    for char in chars:
                        texts.append(TextElement(
                            text=char['text'],
                            x=char['x0'],
                            y=char['y0'],
                            width=char['x1'] - char['x0'],
                            height=char['y1'] - char['y0'],
                            font_size=char.get('size', 12),
                            source='pdfplumber'
                        ))
            
            return texts
            
        except Exception as e:
            logger.error(f"❌ Erro na extração PDFPlumber: {e}")
            return []

    def _extract_text_pdfminer(self, pdf_path: str, page_num: int) -> List[TextElement]:
        """Extrai texto com pdfminer.six"""
        texts = []
        
        try:
            with open(pdf_path, 'rb') as file:
                resource_manager = PDFResourceManager()
                laparams = LAParams()
                device = PDFPageAggregator(resource_manager, laparams=laparams)
                interpreter = PDFPageInterpreter(resource_manager, device)
                
                pages = list(PDFPage.get_pages(file))
                if page_num <= len(pages):
                    page = pages[page_num - 1]
                    interpreter.process_page(page)
                    layout = device.get_result()
                    
                    for element in layout:
                        if isinstance(element, LTTextBox):
                            for line in element:
                                if isinstance(line, LTTextLine):
                                    for char in line:
                                        if isinstance(char, LTChar):
                                            texts.append(TextElement(
                                                text=char.get_text(),
                                                x=char.x0,
                                                y=char.y0,
                                                width=char.x1 - char.x0,
                                                height=char.y1 - char.y0,
                                                font_size=char.size,
                                                source='pdfminer'
                                            ))
            
            return texts
            
        except Exception as e:
            logger.error(f"❌ Erro na extração pdfminer: {e}")
            return []

    def _extract_text_ocr(self, page: fitz.Page) -> List[TextElement]:
        """Extrai texto com Tesseract OCR"""
        texts = []
        
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            
            # OCR com Tesseract
            ocr_data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
            
            for i in range(len(ocr_data['text'])):
                text = ocr_data['text'][i].strip()
                if text and int(ocr_data['conf'][i]) > 30:
                    texts.append(TextElement(
                        text=text,
                        x=float(ocr_data['left'][i]),
                        y=float(ocr_data['top'][i]),
                        width=float(ocr_data['width'][i]),
                        height=float(ocr_data['height'][i]),
                        font_size=float(ocr_data['height'][i]),
                        source='ocr'
                    ))
            
            return texts
            
        except Exception as e:
            logger.error(f"❌ Erro na extração OCR: {e}")
            return []

    def _correlate_fields_with_labels(self, fields: List[FieldDetection], 
                                    text_elements: List[TextElement]) -> List[FieldDetection]:
        """Correlaciona campos com labels"""
        correlated_fields = []
        
        try:
            for field in fields:
                # Encontrar textos próximos
                nearby_texts = self._find_nearby_texts(field, text_elements)
                
                if nearby_texts:
                    # Determinar chave do campo
                    field_key = self._determine_field_key(nearby_texts)
                    
                    if field_key:
                        # Atualizar campo com informações
                        field.key = field_key
                        field.label_text = " ".join(nearby_texts)
                        field.confidence = min(field.confidence + 0.2, 1.0)
                        
                        correlated_fields.append(field)
            
            return correlated_fields
            
        except Exception as e:
            logger.error(f"❌ Erro na correlação: {e}")
            return []

    def _find_nearby_texts(self, field: FieldDetection, text_elements: List[TextElement]) -> List[str]:
        """Encontra textos próximos a um campo"""
        nearby_texts = []
        
        for text_elem in text_elements:
            # Calcular distância
            text_center_x = text_elem.x + text_elem.width / 2
            text_center_y = text_elem.y + text_elem.height / 2
            field_center_x = field.x + field.width / 2
            field_center_y = field.y + field.height / 2
            
            distance = math.sqrt(
                (text_center_x - field_center_x)**2 + 
                (text_center_y - field_center_y)**2
            )
            
            if distance < self.label_search_radius:
                nearby_texts.append(text_elem.text)
        
        return nearby_texts

    def _determine_field_key(self, nearby_texts: List[str]) -> str:
        """Determina a chave do campo baseado nos textos próximos"""
        combined_text = " ".join(nearby_texts).lower()
        best_key = ""
        best_score = 0.0
        
        for field_key, patterns in self.field_patterns.items():
            score = 0.0
            
            for pattern in patterns:
                if pattern in combined_text:
                    score += 0.5
                elif any(word in pattern for word in combined_text.split()):
                    score += 0.2
            
            if score > best_score:
                best_score = score
                best_key = field_key
        
        return best_key if best_score > 0.3 else ""

    def _remove_duplicates_and_validate(self, fields: List[FieldDetection]) -> List[FieldDetection]:
        """Remove duplicatas e valida campos"""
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
                if distance < 30 and field.key == existing_field.key:
                    # Manter o campo com maior confiança
                    if field.confidence > existing_field.confidence:
                        unique_fields.remove(existing_field)
                        unique_fields.append(field)
                    is_duplicate = True
                    break
            
            if not is_duplicate and field.key:
                unique_fields.append(field)
        
        return unique_fields

    def _get_field_format(self, field_key: str) -> str:
        """Determina o formato do campo"""
        format_mapping = {
            'cpf': 'cpf',
            'cep': 'cep',
            'telefone': 'phone',
            'celular': 'phone',
            'email': 'email',
            'nascimento': 'date',
            'data': 'date',
            'valor': 'float',
            'total': 'float'
        }
        
        for keyword, format_type in format_mapping.items():
            if keyword in field_key.lower():
                return format_type
        
        return 'text'

if __name__ == "__main__":
    detector = HybridPrecisionDetector()
    result = detector.process_pdf("exemplos/dados_beneficiarios.pdf")
    print(json.dumps(result, indent=2, ensure_ascii=False))
