#!/usr/bin/env python3
"""
Detector de Aprendizado Dinâmico
Aprende dinamicamente dos exemplos e mapeia novos PDFs automaticamente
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
class LearnedPattern:
    """Padrão aprendido de um campo"""
    key: str
    text_patterns: List[str]
    position_patterns: List[Dict[str, Any]]
    visual_patterns: List[Dict[str, Any]]
    confidence: float

class DynamicLearningDetector:
    """Detector que aprende dinamicamente dos exemplos"""
    
    def __init__(self):
        self.learned_patterns = {}
        self.text_vectorizer = TfidfVectorizer(max_features=1000, stop_words=None)
        self.is_trained = False
        
        # Carregar padrões aprendidos ou treinar
        self._load_or_train_patterns()

    def _load_or_train_patterns(self):
        """Carrega padrões aprendidos ou treina novos"""
        try:
            if os.path.exists("data/learned_patterns.pkl"):
                with open("data/learned_patterns.pkl", "rb") as f:
                    self.learned_patterns = pickle.load(f)
                self.is_trained = True
                logger.info(f"✅ Padrões carregados: {len(self.learned_patterns)} campos")
            else:
                logger.info("🎓 Treinando IA com exemplos...")
                self._train_from_examples()
        except Exception as e:
            logger.error(f"❌ Erro ao carregar padrões: {e}")
            self._train_from_examples()

    def _train_from_examples(self):
        """Treina a IA com todos os exemplos disponíveis"""
        try:
            examples_dir = Path("../../exemplos")
            if not examples_dir.exists():
                logger.warning("⚠️ Pasta exemplos não encontrada")
                return
            
            # Encontrar todos os pares PDF + JSON
            pdf_files = list(examples_dir.glob("*.pdf"))
            json_files = list(examples_dir.glob("*.json"))
            
            logger.info(f"📚 Encontrados {len(pdf_files)} PDFs e {len(json_files)} JSONs")
            
            for pdf_file in pdf_files:
                # Procurar JSON correspondente
                json_file = pdf_file.with_suffix('.json')
                if json_file.exists():
                    logger.info(f"🎯 Treinando com: {pdf_file.name}")
                    self._learn_from_example(str(pdf_file), str(json_file))
            
            # Salvar padrões aprendidos
            os.makedirs("data", exist_ok=True)
            with open("data/learned_patterns.pkl", "wb") as f:
                pickle.dump(self.learned_patterns, f)
            
            self.is_trained = True
            logger.info(f"✅ Treinamento concluído: {len(self.learned_patterns)} padrões aprendidos")
            
        except Exception as e:
            logger.error(f"❌ Erro no treinamento: {e}")

    def _learn_from_example(self, pdf_path: str, json_path: str):
        """Aprende padrões de um exemplo específico"""
        try:
            # Carregar JSON de referência
            with open(json_path, 'r', encoding='utf-8') as f:
                reference_data = json.load(f)
            
            # Abrir PDF
            doc = fitz.open(pdf_path)
            
            try:
                for page_data in reference_data.get('pages', []):
                    page_num = page_data.get('page', 1) - 1
                    if page_num < len(doc):
                        page = doc[page_num]
                        self._learn_from_page(page, page_data.get('elements', []))
            finally:
                doc.close()
                
        except Exception as e:
            logger.error(f"❌ Erro ao aprender de {pdf_path}: {e}")

    def _learn_from_page(self, page: fitz.Page, elements: List[Dict[str, Any]]):
        """Aprende padrões de uma página específica"""
        try:
            # Extrair texto com posições
            text_elements = self._extract_text_with_positions(page)
            
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_data = pix.tobytes("png")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            
            # Para cada elemento de referência, aprender padrões
            for element in elements:
                key = element.get('key', '')
                x = element.get('point', {}).get('X', 0)
                y = element.get('point', {}).get('Y', 0)
                
                if key:
                    # Encontrar texto próximo
                    nearby_texts = self._find_nearby_texts(x, y, text_elements)
                    
                    # Detectar padrões visuais
                    visual_patterns = self._detect_visual_patterns_near_position(x, y, img)
                    
                    # Armazenar padrão aprendido
                    if key not in self.learned_patterns:
                        self.learned_patterns[key] = LearnedPattern(
                            key=key,
                            text_patterns=[],
                            position_patterns=[],
                            visual_patterns=[],
                            confidence=0.0
                        )
                    
                    # Adicionar padrões de texto
                    for text in nearby_texts:
                        if text not in self.learned_patterns[key].text_patterns:
                            self.learned_patterns[key].text_patterns.append(text)
                    
                    # Adicionar padrões de posição
                    self.learned_patterns[key].position_patterns.append({
                        'x': x, 'y': y,
                        'relative_positions': self._calculate_relative_positions(x, y, text_elements)
                    })
                    
                    # Adicionar padrões visuais
                    if visual_patterns:
                        self.learned_patterns[key].visual_patterns.extend(visual_patterns)
                    
                    # Atualizar confiança
                    self.learned_patterns[key].confidence = min(1.0, 
                        self.learned_patterns[key].confidence + 0.1)
                        
        except Exception as e:
            logger.error(f"❌ Erro ao aprender da página: {e}")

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

    def _calculate_relative_positions(self, x: float, y: float, 
                                    text_elements: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calcula posições relativas dos textos"""
        relative_positions = {
            'left_texts': [],
            'right_texts': [],
            'above_texts': [],
            'below_texts': []
        }
        
        for text_elem in text_elements:
            text_center_x = text_elem['x'] + text_elem['width'] / 2
            text_center_y = text_elem['y'] + text_elem['height'] / 2
            
            # Determinar posição relativa
            if text_center_x < x - 20:  # À esquerda
                relative_positions['left_texts'].append({
                    'text': text_elem['text'],
                    'distance': abs(text_center_x - x)
                })
            elif text_center_x > x + 20:  # À direita
                relative_positions['right_texts'].append({
                    'text': text_elem['text'],
                    'distance': abs(text_center_x - x)
                })
            
            if text_center_y < y - 20:  # Acima
                relative_positions['above_texts'].append({
                    'text': text_elem['text'],
                    'distance': abs(text_center_y - y)
                })
            elif text_center_y > y + 20:  # Abaixo
                relative_positions['below_texts'].append({
                    'text': text_elem['text'],
                    'distance': abs(text_center_y - y)
                })
        
        return relative_positions

    def _detect_visual_patterns_near_position(self, x: float, y: float, 
                                            img: np.ndarray) -> List[Dict[str, Any]]:
        """Detecta padrões visuais próximos a uma posição"""
        patterns = []
        
        try:
            # Converter para escala de cinza
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Definir região de busca
            search_radius = 50
            x_start = max(0, int(x - search_radius))
            y_start = max(0, int(y - search_radius))
            x_end = min(img.shape[1], int(x + search_radius))
            y_end = min(img.shape[0], int(y + search_radius))
            
            roi = gray[y_start:y_end, x_start:x_end]
            
            # Detectar linhas horizontais
            edges = cv2.Canny(roi, 50, 150)
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=20, 
                                   minLineLength=20, maxLineGap=5)
            
            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    
                    if abs(y2 - y1) < 5:  # Linha horizontal
                        patterns.append({
                            'type': 'horizontal_line',
                            'length': abs(x2 - x1),
                            'position': 'near_field'
                        })
            
            # Detectar retângulos pequenos (checkboxes)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if 20 < area < 200:
                    x_rect, y_rect, w_rect, h_rect = cv2.boundingRect(contour)
                    aspect_ratio = w_rect / h_rect if h_rect > 0 else 0
                    
                    if 0.7 < aspect_ratio < 1.3:  # Aproximadamente quadrado
                        patterns.append({
                            'type': 'checkbox',
                            'size': area,
                            'position': 'near_field'
                        })
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção visual: {e}")
        
        return patterns

    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF com aprendizado dinâmico"""
        try:
            logger.info(f"🎯 Processando PDF com IA dinâmica: {pdf_path}")
            
            if not self.is_trained:
                logger.warning("⚠️ IA não treinada, treinando agora...")
                self._train_from_examples()
            
            # Abrir PDF
            doc = fitz.open(pdf_path)
            num_pages = len(doc)
            pages_data = []
            
            try:
                for page_num in range(num_pages):
                    logger.info(f"📄 Processando página {page_num + 1}/{num_pages}")
                    
                    page = doc[page_num]
                    page_data = self._process_page_dynamically(page, page_num + 1)
                    pages_data.append(page_data)
            finally:
                doc.close()
            
            result = {
                "numpages": num_pages,
                "pages": pages_data
            }
            
            logger.info(f"✅ Processamento dinâmico concluído")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro no processamento dinâmico: {e}")
            return {"error": str(e)}

    def _process_page_dynamically(self, page: fitz.Page, page_num: int) -> Dict[str, Any]:
        """Processa página com IA dinâmica"""
        try:
            # Extrair texto com posições
            text_elements = self._extract_text_with_positions(page)
            
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_data = pix.tobytes("png")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            
            # Detectar campos visuais
            visual_fields = self._detect_visual_fields(img)
            
            # Mapear campos usando IA aprendida
            mapped_fields = self._map_fields_with_ai(text_elements, visual_fields)
            
            return {
                "page": page_num,
                "elements": mapped_fields
            }
            
        except Exception as e:
            logger.error(f"❌ Erro ao processar página {page_num}: {e}")
            return {"page": page_num, "elements": []}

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

    def _map_fields_with_ai(self, text_elements: List[Dict[str, Any]], 
                           visual_fields: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Mapeia campos usando IA aprendida"""
        mapped_fields = []
        
        try:
            # Para cada campo visual, usar IA para determinar a chave
            for field in visual_fields:
                # Encontrar texto próximo
                nearby_texts = self._find_nearby_texts(field['x'], field['y'], text_elements)
                
                if nearby_texts:
                    # Usar IA para determinar a chave do campo
                    predicted_key = self._predict_field_key_with_ai(nearby_texts, field)
                    
                    if predicted_key:
                        mapped_field = {
                            "key": predicted_key,
                            "point": {
                                "X": int(field['x']),
                                "Y": int(field['y'])
                            },
                            "fit": int(field['confidence'] * 100),
                            "format": self._get_field_format(predicted_key)
                        }
                        mapped_fields.append(mapped_field)
            
            # Remover duplicatas
            mapped_fields = self._remove_duplicates(mapped_fields)
            
            logger.info(f"🎯 IA mapeou {len(mapped_fields)} campos dinamicamente")
            return mapped_fields
            
        except Exception as e:
            logger.error(f"❌ Erro no mapeamento com IA: {e}")
            return []

    def _predict_field_key_with_ai(self, nearby_texts: List[str], 
                                  field: Dict[str, Any]) -> str:
        """Usa IA para prever a chave do campo"""
        best_key = ""
        best_confidence = 0.0
        
        # Combinar textos próximos
        combined_text = " ".join(nearby_texts).lower()
        
        # Comparar com padrões aprendidos
        for key, pattern in self.learned_patterns.items():
            confidence = 0.0
            
            # Comparar padrões de texto (mais peso para correspondências exatas)
            for learned_text in pattern.text_patterns:
                learned_lower = learned_text.lower()
                if learned_lower in combined_text:
                    # Dar mais peso para correspondências mais longas
                    confidence += 0.4 * (len(learned_lower) / max(len(combined_text), 1))
                elif any(word in learned_lower for word in combined_text.split()):
                    # Correspondência parcial de palavras
                    confidence += 0.2
            
            # Comparar padrões de posição (mais peso para posições próximas)
            for pos_pattern in pattern.position_patterns:
                distance = np.sqrt(
                    (field['x'] - pos_pattern['x'])**2 + 
                    (field['y'] - pos_pattern['y'])**2
                )
                if distance < 50:
                    confidence += 0.3
                elif distance < 100:
                    confidence += 0.2
                elif distance < 200:
                    confidence += 0.1
            
            # Comparar padrões visuais
            for visual_pattern in pattern.visual_patterns:
                if field['type'] == visual_pattern['type']:
                    confidence += 0.2
            
            # Aplicar confiança do padrão aprendido
            confidence *= pattern.confidence
            
            if confidence > best_confidence:
                best_confidence = confidence
                best_key = key
        
        # Retornar chave se confiança for suficiente (threshold mais baixo)
        if best_confidence > 0.2:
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
            'data': 'date'
        }
        
        for keyword, format_type in format_mapping.items():
            if keyword in field_key.lower():
                return format_type
        
        return 'text'

    def _remove_duplicates(self, fields: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove campos duplicados"""
        unique_fields = []
        
        for field in fields:
            is_duplicate = False
            
            for existing_field in unique_fields:
                distance = np.sqrt(
                    (field['point']['X'] - existing_field['point']['X'])**2 + 
                    (field['point']['Y'] - existing_field['point']['Y'])**2
                )
                
                if distance < 30 and field['key'] == existing_field['key']:
                    if field['fit'] > existing_field['fit']:
                        unique_fields.remove(existing_field)
                        unique_fields.append(field)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_fields.append(field)
        
        return unique_fields

if __name__ == "__main__":
    detector = DynamicLearningDetector()
    result = detector.process_pdf("exemplos/dados_beneficiarios.pdf")
    print(json.dumps(result, indent=2, ensure_ascii=False))
