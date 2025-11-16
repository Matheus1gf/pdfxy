#!/usr/bin/env python3
"""
Detector Baseado em Estrutura Real
Foca na análise estrutural precisa do PDF
"""

import logging
import fitz  # PyMuPDF
import cv2
import numpy as np
import pdfplumber
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import json
import os
import re
import math

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class RealField:
    """Campo real detectado"""
    key: str
    x: float
    y: float
    width: float
    height: float
    field_type: str
    confidence: float
    label_text: str
    label_x: float
    label_y: float

@dataclass
class TextBlock:
    """Bloco de texto com posição"""
    text: str
    x: float
    y: float
    width: float
    height: float
    font_size: float

class StructuralFieldDetector:
    """Detector baseado na estrutura real do PDF"""
    
    def __init__(self):
        # Configurações de detecção mais precisas
        self.min_field_width = 80
        self.max_field_width = 250
        self.min_field_height = 10
        self.max_field_height = 25
        self.label_search_radius = 80  # Reduzido para maior precisão
        
        # Padrões de campos específicos
        self.field_patterns = {
            'tit.nome': ['nome', 'titular', 'beneficiário', 'beneficiario'],
            'tit.cpf': ['cpf', 'documento'],
            'tit.rg_numero': ['rg', 'registro'],
            'tit.nascimento': ['nascimento', 'data nascimento', 'data de nascimento'],
            'tit.sexo': ['sexo', 'gênero', 'genero'],
            'tit.estadocivil': ['estado civil', 'estadocivil', 'civil'],
            'tit.endereco1.logradouro': ['endereço', 'endereco', 'logradouro'],
            'tit.endereco1.numero': ['número', 'numero', 'nº', 'n°'],
            'tit.endereco1.complemento': ['complemento'],
            'tit.endereco1.bairro': ['bairro'],
            'tit.endereco1.cidade': ['cidade'],
            'tit.endereco1.cep': ['cep'],
            'tit.tel_fixo': ['telefone', 'fixo', 'tel'],
            'tit.tel_celular': ['celular', 'móvel', 'whatsapp'],
            'tit.email': ['email', 'e-mail'],
            'tit.acomodacaoColetiva': ['enfermaria', 'coletiva'],
            'tit.acomodacaoIndividual': ['apartamento', 'individual'],
            'empresa.nomefantasia2': ['empresa', 'fantasia'],
            'dep1.nome': ['dependente', 'nome'],
            'dep1.cpf': ['cpf dependente'],
            'dep1.parentesco': ['parentesco'],
            'valor_total': ['valor total', 'total'],
            'tit.signature': ['assinatura titular'],
            'corretor.signature': ['assinatura corretor']
        }

    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF com análise estrutural"""
        try:
            logger.info(f"🏗️ Iniciando análise estrutural: {pdf_path}")
            
            # Abrir PDF
            doc = fitz.open(pdf_path)
            num_pages = len(doc)
            pages_data = []
            
            try:
                for page_num in range(num_pages):
                    logger.info(f"📄 Analisando estrutura da página {page_num + 1}/{num_pages}")
                    
                    page = doc[page_num]
                    page_data = self._analyze_page_structure(page, page_num + 1)
                    pages_data.append(page_data)
            finally:
                doc.close()
            
            result = {
                "numpages": num_pages,
                "pages": pages_data
            }
            
            logger.info(f"✅ Análise estrutural concluída")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro na análise estrutural: {e}")
            return {"error": str(e)}

    def _analyze_page_structure(self, page: fitz.Page, page_num: int) -> Dict[str, Any]:
        """Analisa estrutura da página"""
        try:
            # 1. Extrair texto com posições precisas
            text_blocks = self._extract_text_blocks(page)
            logger.info(f"📝 Blocos de texto extraídos: {len(text_blocks)}")
            
            # 2. Detectar campos visuais com precisão
            visual_fields = self._detect_visual_fields_precise(page)
            logger.info(f"👁️ Campos visuais detectados: {len(visual_fields)}")
            
            # 3. Correlacionar campos com labels próximos
            correlated_fields = self._correlate_fields_precise(visual_fields, text_blocks)
            logger.info(f"🔗 Campos correlacionados: {len(correlated_fields)}")
            
            # 4. Validar e filtrar campos
            validated_fields = self._validate_fields(correlated_fields)
            logger.info(f"✅ Campos validados: {len(validated_fields)}")
            
            # 5. Converter para formato de saída
            output_fields = []
            for field in validated_fields:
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
            logger.error(f"❌ Erro ao analisar página {page_num}: {e}")
            return {"page": page_num, "elements": []}

    def _extract_text_blocks(self, page: fitz.Page) -> List[TextBlock]:
        """Extrai blocos de texto com posições precisas"""
        text_blocks = []
        
        try:
            text_dict = page.get_text("dict")
            
            for block in text_dict["blocks"]:
                if "lines" in block:
                    for line in block["lines"]:
                        line_text = ""
                        line_bbox = None
                        
                        for span in line["spans"]:
                            text = span["text"].strip()
                            if text:
                                if line_text:
                                    line_text += " " + text
                                else:
                                    line_text = text
                                    line_bbox = span["bbox"]
                        
                        if line_text and line_bbox:
                            text_blocks.append(TextBlock(
                                text=line_text,
                                x=line_bbox[0],
                                y=line_bbox[1],
                                width=line_bbox[2] - line_bbox[0],
                                height=line_bbox[3] - line_bbox[1],
                                font_size=line["spans"][0]["size"] if line["spans"] else 12
                            ))
            
            return text_blocks
            
        except Exception as e:
            logger.error(f"❌ Erro ao extrair blocos de texto: {e}")
            return []

    def _detect_visual_fields_precise(self, page: fitz.Page) -> List[Dict[str, Any]]:
        """Detecta campos visuais com precisão"""
        fields = []
        
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_data = pix.tobytes("png")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            
            # Detectar linhas horizontais (campos de texto)
            text_fields = self._detect_text_fields_precise(img)
            fields.extend(text_fields)
            
            # Detectar retângulos pequenos (checkboxes)
            checkbox_fields = self._detect_checkboxes_precise(img)
            fields.extend(checkbox_fields)
            
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção visual precisa: {e}")
            return []

    def _detect_text_fields_precise(self, img: np.ndarray) -> List[Dict[str, Any]]:
        """Detecta campos de texto com precisão"""
        fields = []
        
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Detectar linhas horizontais
            _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
            lines = cv2.HoughLinesP(thresh, 1, np.pi/180, threshold=60, 
                                   minLineLength=60, maxLineGap=5)
            
            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    
                    if abs(y2 - y1) < 3:  # Linha horizontal
                        x = min(x1, x2)
                        y = min(y1, y2)
                        w = abs(x2 - x1)
                        h = 12
                        
                        if (self.min_field_width < w < self.max_field_width and 
                            self.min_field_height < h < self.max_field_height):
                            
                            fields.append({
                                'x': float(x),
                                'y': float(y),
                                'width': float(w),
                                'height': float(h),
                                'type': 'text_field',
                                'confidence': 0.9
                            })
            
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de campos de texto: {e}")
            return []

    def _detect_checkboxes_precise(self, img: np.ndarray) -> List[Dict[str, Any]]:
        """Detecta checkboxes com precisão"""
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
                            'confidence': 0.8
                        })
            
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de checkboxes: {e}")
            return []

    def _correlate_fields_precise(self, visual_fields: List[Dict[str, Any]], 
                                text_blocks: List[TextBlock]) -> List[RealField]:
        """Correlaciona campos com labels com precisão"""
        correlated_fields = []
        
        try:
            for field in visual_fields:
                # Encontrar label mais próximo
                nearest_label = self._find_nearest_label(field, text_blocks)
                
                if nearest_label:
                    # Determinar chave do campo
                    field_key = self._determine_field_key_precise(nearest_label.text)
                    
                    if field_key:
                        correlated_fields.append(RealField(
                            key=field_key,
                            x=field['x'],
                            y=field['y'],
                            width=field['width'],
                            height=field['height'],
                            field_type=field['type'],
                            confidence=field['confidence'],
                            label_text=nearest_label.text,
                            label_x=nearest_label.x,
                            label_y=nearest_label.y
                        ))
            
            return correlated_fields
            
        except Exception as e:
            logger.error(f"❌ Erro na correlação precisa: {e}")
            return []

    def _find_nearest_label(self, field: Dict[str, Any], text_blocks: List[TextBlock]) -> Optional[TextBlock]:
        """Encontra o label mais próximo ao campo"""
        nearest_label = None
        min_distance = float('inf')
        
        field_center_x = field['x'] + field['width'] / 2
        field_center_y = field['y'] + field['height'] / 2
        
        for text_block in text_blocks:
            text_center_x = text_block.x + text_block.width / 2
            text_center_y = text_block.y + text_block.height / 2
            
            # Calcular distância
            distance = math.sqrt(
                (text_center_x - field_center_x)**2 + 
                (text_center_y - field_center_y)**2
            )
            
            # Verificar se está dentro do raio de busca
            if distance < self.label_search_radius and distance < min_distance:
                min_distance = distance
                nearest_label = text_block
        
        return nearest_label

    def _determine_field_key_precise(self, label_text: str) -> str:
        """Determina a chave do campo com precisão"""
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
            
            if score > best_score:
                best_score = score
                best_key = field_key
        
        return best_key if best_score > 0.5 else ""

    def _validate_fields(self, fields: List[RealField]) -> List[RealField]:
        """Valida e filtra campos"""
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
        unique_fields = self._remove_duplicates_precise(validated_fields)
        
        return unique_fields

    def _remove_duplicates_precise(self, fields: List[RealField]) -> List[RealField]:
        """Remove duplicatas com precisão"""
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
                if distance < 20 and field.key == existing_field.key:
                    # Manter o campo com maior confiança
                    if field.confidence > existing_field.confidence:
                        unique_fields.remove(existing_field)
                        unique_fields.append(field)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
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
    detector = StructuralFieldDetector()
    result = detector.process_pdf("exemplos/dados_beneficiarios.pdf")
    print(json.dumps(result, indent=2, ensure_ascii=False))
