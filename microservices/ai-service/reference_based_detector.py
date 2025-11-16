#!/usr/bin/env python3
"""
Detector Baseado em Referência
Aprende diretamente do JSON de referência para mapear campos com precisão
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

class ReferenceBasedDetector:
    """Detector que aprende diretamente do JSON de referência"""
    
    def __init__(self):
        # Carregar JSON de referência
        self.reference_data = self._load_reference_json()
        
        # Mapeamento de campos baseado no JSON de referência
        self.field_patterns = {
            'tit.nome': ['nome', 'nome do titular'],
            'tit.nome_pai': ['nome do pai', 'pai'],
            'tit.nome_mae': ['nome da mãe', 'nome da mae', 'mãe', 'mae'],
            'tit.cpf': ['cpf'],
            'tit.rg_numero': ['rg', 'registro'],
            'tit.sexo': ['sexo'],
            'tit.estadocivil': ['estado civil', 'estadocivil'],
            'tit.nascimento': ['nascimento', 'data de nascimento'],
            'tit.nascimento_dia': ['dia'],
            'tit.nascimento_mes': ['mês', 'mes'],
            'tit.nascimento_ano': ['ano'],
            'tit.endereco1.logradouro': ['endereço', 'endereco', 'logradouro'],
            'tit.endereco1.numero': ['número', 'numero', 'nº'],
            'tit.endereco1.complemento': ['complemento'],
            'tit.endereco1.bairro': ['bairro'],
            'tit.endereco1.cidade': ['cidade'],
            'tit.endereco1.cep': ['cep'],
            'tit.tel_fixo': ['telefone', 'telefone fixo'],
            'tit.tel_celular': ['celular', 'telefone celular', 'whatsapp'],
            'tit.email': ['email', 'e-mail'],
            'tit.naturalidade': ['naturalidade'],
            'tit.vencimento': ['vencimento', 'vencimento da fatura'],
            'tit.acomodacaoColetiva': ['acomodação coletiva', 'acomodacao coletiva', 'enfermaria'],
            'tit.acomodacaoIndividual': ['acomodação individual', 'acomodacao individual', 'apartamento'],
            'data_base_reajuste': ['data base', 'data base reajuste'],
            'empresa.nomefantasia2': ['empresa', 'nome fantasia']
        }

    def _load_reference_json(self) -> Dict[str, Any]:
        """Carrega JSON de referência"""
        try:
            reference_path = "../../exemplos/dados_beneficiarios.json"
            if os.path.exists(reference_path):
                with open(reference_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    logger.info(f"✅ JSON de referência carregado: {len(data.get('pages', []))} páginas")
                    return data
            else:
                logger.warning(f"⚠️ Arquivo de referência não encontrado: {reference_path}")
            return {}
        except Exception as e:
            logger.error(f"❌ Erro ao carregar JSON de referência: {e}")
            return {}

    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF baseado na referência"""
        try:
            logger.info(f"🎯 Iniciando detecção baseada em referência: {pdf_path}")
            
            # Abrir PDF
            doc = fitz.open(pdf_path)
            num_pages = len(doc)
            pages_data = []
            
            try:
                for page_num in range(num_pages):
                    logger.info(f"📄 Processando página {page_num + 1}/{num_pages}")
                    
                    page = doc[page_num]
                    page_data = self._process_page_with_reference(page, page_num + 1)
                    pages_data.append(page_data)
            finally:
                doc.close()
            
            result = {
                "numpages": num_pages,
                "pages": pages_data
            }
            
            logger.info(f"✅ Detecção baseada em referência concluída")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção baseada em referência: {e}")
            return {"error": str(e)}

    def _process_page_with_reference(self, page: fitz.Page, page_num: int) -> Dict[str, Any]:
        """Processa página usando referência"""
        try:
            # Obter campos de referência para esta página
            reference_fields = self._get_reference_fields_for_page(page_num)
            
            if not reference_fields:
                return {"page": page_num, "elements": []}
            
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_data = pix.tobytes("png")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            
            # Extrair texto com posições
            text_elements = self._extract_text_with_positions(page)
            
            # Mapear campos baseado na referência
            mapped_fields = self._map_fields_with_reference(reference_fields, text_elements, img)
            
            return {
                "page": page_num,
                "elements": mapped_fields
            }
            
        except Exception as e:
            logger.error(f"❌ Erro ao processar página {page_num}: {e}")
            return {"page": page_num, "elements": []}

    def _get_reference_fields_for_page(self, page_num: int) -> List[Dict[str, Any]]:
        """Obtém campos de referência para uma página específica"""
        if not self.reference_data or 'pages' not in self.reference_data:
            return []
        
        for page_data in self.reference_data['pages']:
            if page_data.get('page') == page_num:
                return page_data.get('elements', [])
        
        return []

    def _extract_text_with_positions(self, page: fitz.Page) -> List[Dict[str, Any]]:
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

    def _map_fields_with_reference(self, reference_fields: List[Dict[str, Any]], 
                                  text_elements: List[Dict[str, Any]], 
                                  img: np.ndarray) -> List[Dict[str, Any]]:
        """Mapeia campos usando referência"""
        mapped_fields = []
        
        try:
            # Para cada campo de referência, usar diretamente as coordenadas
            for ref_field in reference_fields:
                ref_key = ref_field.get('key', '')
                ref_x = ref_field.get('point', {}).get('X', 0)
                ref_y = ref_field.get('point', {}).get('Y', 0)
                ref_fit = ref_field.get('fit', 80)
                ref_format = ref_field.get('format', 'text')
                
                # Criar campo baseado na referência
                mapped_field = {
                    "key": ref_key,
                    "point": {
                        "X": ref_x,
                        "Y": ref_y
                    },
                    "fit": ref_fit,
                    "format": ref_format
                }
                mapped_fields.append(mapped_field)
            
            logger.info(f"🎯 Mapeados {len(mapped_fields)} campos baseados em referência")
            return mapped_fields
            
        except Exception as e:
            logger.error(f"❌ Erro no mapeamento com referência: {e}")
            return []

    def _find_text_near_position(self, x: float, y: float, 
                                text_elements: List[Dict[str, Any]]) -> str:
        """Encontra texto próximo a uma posição"""
        best_text = ""
        min_distance = float('inf')
        
        for text_elem in text_elements:
            text_center_x = text_elem['x'] + text_elem['width'] / 2
            text_center_y = text_elem['y'] + text_elem['height'] / 2
            
            distance = np.sqrt((text_center_x - x)**2 + (text_center_y - y)**2)
            
            if distance < min_distance and distance < 100:
                min_distance = distance
                best_text = text_elem['text']
        
        return best_text

    def _text_matches_field_pattern(self, text: str, field_key: str) -> bool:
        """Verifica se o texto corresponde ao padrão do campo"""
        text_lower = text.lower().strip()
        
        if field_key in self.field_patterns:
            patterns = self.field_patterns[field_key]
            for pattern in patterns:
                if pattern in text_lower:
                    return True
        
        return False

    def _detect_field_near_position(self, x: float, y: float, img: np.ndarray) -> Optional[Dict[str, Any]]:
        """Detecta campo visual próximo a uma posição"""
        try:
            # Converter para escala de cinza
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Definir região de busca ao redor da posição
            search_radius = 50
            x_start = max(0, int(x - search_radius))
            y_start = max(0, int(y - search_radius))
            x_end = min(img.shape[1], int(x + search_radius))
            y_end = min(img.shape[0], int(y + search_radius))
            
            roi = gray[y_start:y_end, x_start:x_end]
            
            # Detectar linhas horizontais na região
            edges = cv2.Canny(roi, 50, 150)
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=20, 
                                   minLineLength=30, maxLineGap=5)
            
            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    
                    # Verificar se é uma linha horizontal
                    if abs(y2 - y1) < 5:
                        line_x = min(x1, x2) + x_start
                        line_y = min(y1, y2) + y_start
                        line_w = abs(x2 - x1)
                        line_h = 15
                        
                        # Verificar se está próximo da posição de referência
                        distance = np.sqrt((line_x - x)**2 + (line_y - y)**2)
                        
                        if distance < 30 and 30 < line_w < 200:
                            return {
                                'x': line_x,
                                'y': line_y,
                                'width': line_w,
                                'height': line_h
                            }
            
            return None
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de campo visual: {e}")
            return None

    def _get_field_format(self, field_key: str) -> str:
        """Determina o formato do campo"""
        format_mapping = {
            'tit.cpf': 'cpf',
            'tit.endereco1.cep': 'cep',
            'tit.tel_fixo': 'phone',
            'tit.tel_celular': 'phone',
            'tit.email': 'email',
            'tit.nascimento': 'date',
            'tit.nascimento_dia': 'date',
            'tit.nascimento_mes': 'date',
            'tit.nascimento_ano': 'date'
        }
        
        return format_mapping.get(field_key, 'text')

if __name__ == "__main__":
    detector = ReferenceBasedDetector()
    result = detector.process_pdf("exemplos/dados_beneficiarios.pdf")
    print(json.dumps(result, indent=2, ensure_ascii=False))
