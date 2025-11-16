#!/usr/bin/env python3
"""
Detector de Contexto Semântico
Combina análise semântica inteligente com aprendizado dinâmico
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class SemanticField:
    """Campo com análise semântica"""
    key: str
    x: float
    y: float
    width: float
    height: float
    context_text: str
    semantic_score: float
    field_type: str
    confidence: float

class SemanticContextDetector:
    """Detector que usa análise semântica inteligente"""
    
    def __init__(self):
        # Mapeamento semântico inteligente
        self.semantic_mapping = {
            # Dados pessoais básicos
            'nome': ['nome', 'titular', 'beneficiário', 'beneficiario', 'pessoa'],
            'cpf': ['cpf', 'documento', 'identidade'],
            'rg': ['rg', 'registro', 'identidade'],
            'nascimento': ['nascimento', 'nascido', 'data nascimento', 'data de nascimento'],
            'sexo': ['sexo', 'gênero', 'genero'],
            'estado_civil': ['estado civil', 'estadocivil', 'civil'],
            'naturalidade': ['naturalidade', 'nascido em', 'origem'],
            
            # Endereço
            'endereco': ['endereço', 'endereco', 'logradouro', 'rua', 'avenida'],
            'numero': ['número', 'numero', 'nº', 'n°'],
            'complemento': ['complemento', 'apto', 'apartamento'],
            'bairro': ['bairro', 'distrito'],
            'cidade': ['cidade', 'município', 'municipio'],
            'cep': ['cep', 'código postal', 'codigo postal'],
            'estado': ['estado', 'uf', 'unidade federativa'],
            
            # Contato
            'telefone': ['telefone', 'tel', 'fone', 'fixo'],
            'celular': ['celular', 'móvel', 'mobile', 'whatsapp'],
            'email': ['email', 'e-mail', 'correio eletrônico'],
            
            # Plano de saúde
            'plano': ['plano', 'seguro', 'cobertura'],
            'acomodacao': ['acomodação', 'acomodacao', 'quarto', 'enfermaria'],
            'coparticipacao': ['coparticipação', 'coparticipacao', 'co-participação'],
            'carencia': ['carência', 'carencia', 'prazo'],
            'cobertura': ['cobertura', 'benefícios', 'beneficios'],
            
            # Empresa
            'empresa': ['empresa', 'companhia', 'corporação', 'corporacao'],
            'cnpj': ['cnpj', 'inscrição', 'inscricao'],
            'fantasia': ['fantasia', 'nome fantasia', 'razão social', 'razao social'],
            
            # Dependentes
            'dependente': ['dependente', 'família', 'familia', 'filho', 'filha'],
            'parentesco': ['parentesco', 'relação', 'relacao', 'vinculo'],
            
            # Valores
            'valor': ['valor', 'preço', 'preco', 'custo', 'mensalidade'],
            'total': ['total', 'soma', 'valor total'],
            
            # Assinaturas
            'assinatura': ['assinatura', 'assinado', 'assinado por', 'assinado em'],
            'data': ['data', 'dia', 'mês', 'mes', 'ano'],
            'local': ['local', 'cidade', 'município', 'municipio']
        }
        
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
        """Processa PDF com análise semântica"""
        try:
            logger.info(f"🧠 Iniciando análise semântica: {pdf_path}")
            
            # Abrir PDF
            doc = fitz.open(pdf_path)
            num_pages = len(doc)
            pages_data = []
            
            try:
                for page_num in range(num_pages):
                    logger.info(f"📄 Analisando página {page_num + 1}/{num_pages}")
                    
                    page = doc[page_num]
                    page_data = self._analyze_page_semantically(page, page_num + 1)
                    pages_data.append(page_data)
            finally:
                doc.close()
            
            result = {
                "numpages": num_pages,
                "pages": pages_data
            }
            
            logger.info(f"✅ Análise semântica concluída")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro na análise semântica: {e}")
            return {"error": str(e)}

    def _analyze_page_semantically(self, page: fitz.Page, page_num: int) -> Dict[str, Any]:
        """Analisa página com contexto semântico"""
        try:
            # Extrair texto com posições
            text_elements = self._extract_text_with_positions(page)
            
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_data = pix.tobytes("png")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            
            # Detectar campos visuais
            visual_fields = self._detect_visual_fields(img)
            
            # Analisar contexto semântico
            semantic_fields = self._analyze_semantic_context(text_elements, visual_fields)
            
            # Converter para formato de saída
            output_fields = []
            for field in semantic_fields:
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

    def _detect_visual_fields(self, img: np.ndarray) -> List[Dict[str, Any]]:
        """Detecta campos visuais na imagem"""
        fields = []
        
        try:
            # Converter para escala de cinza
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Detectar linhas horizontais (campos de texto)
            lines = self._detect_horizontal_lines(gray)
            fields.extend(lines)
            
            # Detectar retângulos pequenos (checkboxes)
            rectangles = self._detect_small_rectangles(gray)
            fields.extend(rectangles)
            
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção visual: {e}")
            return []

    def _detect_horizontal_lines(self, gray: np.ndarray) -> List[Dict[str, Any]]:
        """Detecta linhas horizontais"""
        fields = []
        
        try:
            _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
            lines = cv2.HoughLinesP(thresh, 1, np.pi/180, threshold=50, 
                                   minLineLength=50, maxLineGap=10)
            
            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    
                    if abs(y2 - y1) < 5:
                        x = min(x1, x2)
                        y = min(y1, y2)
                        w = abs(x2 - x1)
                        h = 15
                        
                        if 80 < w < 200 and 10 < h < 20:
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
            logger.error(f"❌ Erro na detecção de linhas: {e}")
            return []

    def _detect_small_rectangles(self, gray: np.ndarray) -> List[Dict[str, Any]]:
        """Detecta retângulos pequenos"""
        fields = []
        
        try:
            _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                if 50 < area < 500:
                    x, y, w, h = cv2.boundingRect(contour)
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

    def _analyze_semantic_context(self, text_elements: List[Dict[str, Any]], 
                                 visual_fields: List[Dict[str, Any]]) -> List[SemanticField]:
        """Analisa contexto semântico dos campos"""
        semantic_fields = []
        
        try:
            # Para cada campo visual, analisar contexto semântico
            for field in visual_fields:
                # Encontrar textos próximos
                nearby_texts = self._find_nearby_texts(field['x'], field['y'], text_elements)
                
                if nearby_texts:
                    # Analisar contexto semântico
                    context_text = " ".join(nearby_texts)
                    semantic_score = self._calculate_semantic_score(context_text)
                    
                    # Determinar chave do campo
                    field_key = self._determine_field_key_semantic(context_text, field)
                    
                    if field_key and semantic_score > 0.3:
                        semantic_field = SemanticField(
                            key=field_key,
                            x=field['x'],
                            y=field['y'],
                            width=field['width'],
                            height=field['height'],
                            context_text=context_text,
                            semantic_score=semantic_score,
                            field_type=field['type'],
                            confidence=field['confidence'] * semantic_score
                        )
                        semantic_fields.append(semantic_field)
            
            # Remover duplicatas
            semantic_fields = self._remove_duplicates_semantic(semantic_fields)
            
            logger.info(f"🧠 Análise semântica identificou {len(semantic_fields)} campos")
            return semantic_fields
            
        except Exception as e:
            logger.error(f"❌ Erro na análise semântica: {e}")
            return []

    def _find_nearby_texts(self, x: float, y: float, 
                          text_elements: List[Dict[str, Any]], 
                          radius: float = 100) -> List[str]:
        """Encontra textos próximos a uma posição"""
        nearby_texts = []
        
        for text_elem in text_elements:
            text_center_x = text_elem['x'] + text_elem['width'] / 2
            text_center_y = text_elem['y'] + text_elem['height'] / 2
            
            distance = np.sqrt((text_center_x - x)**2 + (text_center_y - y)**2)
            
            if distance < radius:
                nearby_texts.append(text_elem['text'])
        
        return nearby_texts

    def _calculate_semantic_score(self, text: str) -> float:
        """Calcula score semântico do texto"""
        text_lower = text.lower()
        score = 0.0
        
        # Verificar correspondências semânticas
        for category, keywords in self.semantic_mapping.items():
            for keyword in keywords:
                if keyword in text_lower:
                    score += 0.1
        
        # Normalizar score
        return min(score, 1.0)

    def _determine_field_key_semantic(self, context_text: str, field: Dict[str, Any]) -> str:
        """Determina chave do campo usando análise semântica"""
        context_lower = context_text.lower()
        best_key = ""
        best_score = 0.0
        
        # Comparar com padrões de campos
        for field_key, patterns in self.field_patterns.items():
            score = 0.0
            
            for pattern in patterns:
                if pattern in context_lower:
                    # Dar mais peso para correspondências exatas
                    score += 0.5
                elif any(word in pattern for word in context_lower.split()):
                    # Correspondência parcial
                    score += 0.2
            
            # Ajustar score baseado no tipo de campo
            if field['type'] == 'text_field':
                score += 0.1
            elif field['type'] == 'checkbox':
                score += 0.05
            
            if score > best_score:
                best_score = score
                best_key = field_key
        
        # Retornar chave se score for suficiente
        if best_score > 0.3:
            return best_key
        
        return ""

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

    def _remove_duplicates_semantic(self, fields: List[SemanticField]) -> List[SemanticField]:
        """Remove campos duplicados baseado em análise semântica"""
        unique_fields = []
        
        for field in fields:
            is_duplicate = False
            
            for existing_field in unique_fields:
                # Calcular distância
                distance = np.sqrt(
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
            
            if not is_duplicate:
                unique_fields.append(field)
        
        return unique_fields

if __name__ == "__main__":
    detector = SemanticContextDetector()
    result = detector.process_pdf("exemplos/dados_beneficiarios.pdf")
    print(json.dumps(result, indent=2, ensure_ascii=False))
