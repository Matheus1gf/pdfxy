#!/usr/bin/env python3
"""
Processador de PDF com IA Adaptativa - Aprendizado Dinâmico
"""

import fitz  # PyMuPDF
import json
import os
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
import re
from dataclasses import dataclass
from sklearn.cluster import DBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
from pathlib import Path

@dataclass
class FieldPattern:
    """Padrão de campo aprendido"""
    key: str
    visual_features: Dict[str, Any]
    text_context: List[str]
    position_patterns: List[Dict[str, Any]]
    confidence: float

@dataclass
class DetectedField:
    """Campo detectado em tempo real"""
    key: str
    x: int
    y: int
    width: int
    height: int
    confidence: float
    context_text: str = ""
    visual_similarity: float = 0.0

class AdaptiveAIProcessor:
    """Processador de PDF com IA adaptativa"""
    
    def __init__(self):
        self.learned_patterns = {}
        self.field_classifier = None
        self.visual_features = {}
        self.text_patterns = {}
        self.position_clusters = {}
        
        # Carregar ou treinar modelo
        self._load_or_train_model()
    
    def _load_or_train_model(self):
        """Carrega modelo existente ou treina novo"""
        model_path = "data/models/field_patterns.pkl"
        
        if os.path.exists(model_path):
            try:
                with open(model_path, 'rb') as f:
                    self.learned_patterns = pickle.load(f)
                print("✅ Modelo carregado com sucesso")
            except Exception as e:
                print(f"❌ Erro ao carregar modelo: {e}")
                self._train_model()
        else:
            print("🔄 Treinando novo modelo...")
            self._train_model()
    
    def _train_model(self):
        """Treina modelo com exemplos disponíveis"""
        examples_dir = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos"
        
        if not os.path.exists(examples_dir):
            print("❌ Diretório de exemplos não encontrado")
            return
        
        # Buscar todos os PDFs e JSONs
        pdf_files = list(Path(examples_dir).glob("*.pdf"))
        json_files = list(Path(examples_dir).glob("*.json"))
        
        print(f"📁 Encontrados {len(pdf_files)} PDFs e {len(json_files)} JSONs")
        
        for pdf_file in pdf_files:
            # Buscar JSON correspondente
            json_file = pdf_file.with_suffix('.json')
            if json_file.exists():
                self._learn_from_example(str(pdf_file), str(json_file))
        
        # Salvar modelo treinado
        os.makedirs("data/models", exist_ok=True)
        with open("data/models/field_patterns.pkl", 'wb') as f:
            pickle.dump(self.learned_patterns, f)
        
        print(f"✅ Modelo treinado com {len(self.learned_patterns)} padrões")
    
    def _learn_from_example(self, pdf_path: str, json_path: str):
        """Aprende padrões de um exemplo PDF+JSON"""
        try:
            # Carregar JSON de referência
            with open(json_path, 'r', encoding='utf-8') as f:
                reference_data = json.load(f)
            
            # Abrir PDF
            doc = fitz.open(pdf_path)
            
            # Extrair padrões de cada página
            for page_data in reference_data.get('pages', []):
                page_num = page_data.get('page', 1) - 1
                if page_num < len(doc):
                    page = doc[page_num]
                    self._extract_page_patterns(page, page_data.get('elements', []))
            
            doc.close()
            
        except Exception as e:
            print(f"❌ Erro ao aprender de {pdf_path}: {e}")
    
    def _extract_page_patterns(self, page, elements: List[Dict[str, Any]]):
        """Extrai padrões de uma página"""
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom para melhor qualidade
            img_data = pix.tobytes("png")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            
            # Extrair texto com posições
            text_dict = page.get_text("dict")
            
            for element in elements:
                field_key = element.get('key', '')
                point = element.get('point', {})
                x, y = point.get('X', 0), point.get('Y', 0)
                
                if field_key and x > 0 and y > 0:
                    # Extrair características visuais
                    visual_features = self._extract_visual_features(img, x, y)
                    
                    # Extrair contexto textual
                    text_context = self._extract_text_context(text_dict, x, y)
                    
                    # Armazenar padrão
                    if field_key not in self.learned_patterns:
                        self.learned_patterns[field_key] = {
                            'visual_features': [],
                            'text_contexts': [],
                            'positions': [],
                            'confidence': 0.0
                        }
                    
                    self.learned_patterns[field_key]['visual_features'].append(visual_features)
                    self.learned_patterns[field_key]['text_contexts'].append(text_context)
                    self.learned_patterns[field_key]['positions'].append({'x': x, 'y': y})
                    
        except Exception as e:
            print(f"❌ Erro ao extrair padrões da página: {e}")
    
    def _extract_visual_features(self, img, x: int, y: int) -> Dict[str, Any]:
        """Extrai características visuais de uma região"""
        try:
            # Definir região de interesse (ROI)
            roi_size = 100
            x1 = max(0, x - roi_size//2)
            y1 = max(0, y - roi_size//2)
            x2 = min(img.shape[1], x + roi_size//2)
            y2 = min(img.shape[0], y + roi_size//2)
            
            roi = img[y1:y2, x1:x2]
            
            if roi.size == 0:
                return {}
            
            # Converter para escala de cinza
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
            # Extrair características
            features = {
                'mean_intensity': np.mean(gray),
                'std_intensity': np.std(gray),
                'edges': cv2.Canny(gray, 50, 150),
                'contours': len(cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]),
                'aspect_ratio': roi.shape[1] / roi.shape[0] if roi.shape[0] > 0 else 1,
                'area': roi.shape[0] * roi.shape[1]
            }
            
            return features
            
        except Exception as e:
            print(f"❌ Erro ao extrair características visuais: {e}")
            return {}
    
    def _extract_text_context(self, text_dict: Dict[str, Any], x: int, y: int) -> List[str]:
        """Extrai contexto textual ao redor de uma posição"""
        try:
            context_words = []
            search_radius = 50
            
            for block in text_dict.get("blocks", []):
                if "lines" in block:
                    for line in block["lines"]:
                        for span in line["spans"]:
                            span_x = span["bbox"][0]
                            span_y = span["bbox"][1]
                            
                            # Verificar se está próximo
                            distance = ((span_x - x) ** 2 + (span_y - y) ** 2) ** 0.5
                            
                            if distance < search_radius:
                                text = span["text"].strip().lower()
                                if text:
                                    context_words.extend(text.split())
            
            return context_words
            
        except Exception as e:
            print(f"❌ Erro ao extrair contexto textual: {e}")
            return []
    
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF com IA adaptativa"""
        try:
            # Abrir PDF
            doc = fitz.open(pdf_path)
            
            result = {
                "numpages": len(doc),
                "pages": []
            }
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Detectar campos com IA adaptativa
                detected_fields = self._detect_fields_adaptive(page, page_num + 1)
                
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
            return result
            
        except Exception as e:
            print(f"❌ Erro ao processar PDF: {e}")
            return {"numpages": 0, "pages": []}
    
    def _detect_fields_adaptive(self, page, page_num: int) -> List[DetectedField]:
        """Detecta campos usando IA adaptativa"""
        detected_fields = []
        
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_data = pix.tobytes("png")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            
            # 1. Detectar campos de formulário PDF
            form_fields = self._detect_pdf_form_fields(page)
            detected_fields.extend(form_fields)
            
            # 2. Detectar campos por análise visual
            visual_fields = self._detect_fields_by_visual_analysis(img, page)
            detected_fields.extend(visual_fields)
            
            # 3. Detectar campos por análise textual
            text_fields = self._detect_fields_by_text_analysis(page)
            detected_fields.extend(text_fields)
            
            # 4. Classificar e filtrar campos
            classified_fields = self._classify_and_filter_fields(detected_fields)
            
            return classified_fields
            
        except Exception as e:
            print(f"❌ Erro na detecção adaptativa da página {page_num}: {e}")
            return []
    
    def _detect_pdf_form_fields(self, page) -> List[DetectedField]:
        """Detecta campos de formulário PDF"""
        fields = []
        
        try:
            widgets = page.widgets()
            
            for widget in widgets:
                rect = widget.rect
                field = DetectedField(
                    key="unknown_field",
                    x=int(rect.x0),
                    y=int(rect.y0),
                    width=int(rect.width),
                    height=int(rect.height),
                    confidence=0.9
                )
                fields.append(field)
                
        except Exception as e:
            print(f"❌ Erro na detecção de campos de formulário: {e}")
        
        return fields
    
    def _detect_fields_by_visual_analysis(self, img, page) -> List[DetectedField]:
        """Detecta campos por análise visual"""
        fields = []
        
        try:
            # Converter para escala de cinza
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Aplicar threshold
            _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
            
            # Encontrar contornos
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                # Filtrar por área
                if area < 500 or area > 10000:
                    continue
                
                x, y, w, h = cv2.boundingRect(contour)
                
                # Filtrar por proporção
                aspect_ratio = w / h
                if aspect_ratio < 0.5 or aspect_ratio > 10:
                    continue
                
                # Filtrar por tamanho
                if w < 30 or h < 10:
                    continue
                
                field = DetectedField(
                    key="unknown_field",
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                    confidence=0.7
                )
                fields.append(field)
                
        except Exception as e:
            print(f"❌ Erro na análise visual: {e}")
        
        return fields
    
    def _detect_fields_by_text_analysis(self, page) -> List[DetectedField]:
        """Detecta campos por análise textual"""
        fields = []
        
        try:
            # Extrair texto com posições
            text_dict = page.get_text("dict")
            
            # Procurar por padrões de campos conhecidos
            for field_key, patterns in self.learned_patterns.items():
                if not patterns.get('text_contexts'):
                    continue
                
                # Buscar contexto similar
                for block in text_dict.get("blocks", []):
                    if "lines" in block:
                        for line in block["lines"]:
                            for span in line["spans"]:
                                text = span["text"].strip().lower()
                                bbox = span["bbox"]
                                
                                # Verificar similaridade com contextos conhecidos
                                similarity = self._calculate_text_similarity(text, patterns['text_contexts'])
                                
                                if similarity > 0.3:  # Threshold de similaridade
                                    field = DetectedField(
                                        key=field_key,
                                        x=int(bbox[0]),
                                        y=int(bbox[1]),
                                        width=int(bbox[2] - bbox[0]),
                                        height=int(bbox[3] - bbox[1]),
                                        confidence=similarity,
                                        context_text=text
                                    )
                                    fields.append(field)
                                    
        except Exception as e:
            print(f"❌ Erro na análise textual: {e}")
        
        return fields
    
    def _calculate_text_similarity(self, text: str, known_contexts: List[List[str]]) -> float:
        """Calcula similaridade entre texto e contextos conhecidos"""
        try:
            if not text or not known_contexts:
                return 0.0
            
            text_words = set(text.split())
            max_similarity = 0.0
            
            for context in known_contexts:
                if not context:
                    continue
                
                context_words = set(context)
                intersection = text_words.intersection(context_words)
                union = text_words.union(context_words)
                
                if union:
                    similarity = len(intersection) / len(union)
                    max_similarity = max(max_similarity, similarity)
            
            return max_similarity
            
        except Exception as e:
            print(f"❌ Erro ao calcular similaridade: {e}")
            return 0.0
    
    def _classify_and_filter_fields(self, fields: List[DetectedField]) -> List[DetectedField]:
        """Classifica e filtra campos detectados"""
        if not fields:
            return fields
        
        # Remover duplicatas
        filtered_fields = []
        for field in fields:
            is_duplicate = False
            
            for existing_field in filtered_fields:
                distance = ((field.x - existing_field.x) ** 2 + (field.y - existing_field.y) ** 2) ** 0.5
                
                if distance < 30:  # Campos muito próximos
                    # Manter o com maior confiança
                    if field.confidence > existing_field.confidence:
                        filtered_fields.remove(existing_field)
                        filtered_fields.append(field)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered_fields.append(field)
        
        # Classificar campos desconhecidos
        for field in filtered_fields:
            if field.key == "unknown_field":
                field.key = self._classify_unknown_field(field)
        
        # Ordenar por confiança
        filtered_fields.sort(key=lambda f: f.confidence, reverse=True)
        
        return filtered_fields
    
    def _classify_unknown_field(self, field: DetectedField) -> str:
        """Classifica campo desconhecido baseado em características"""
        try:
            # Lógica de classificação baseada em posição e contexto
            if field.context_text:
                text_lower = field.context_text.lower()
                
                # Classificar por palavras-chave
                if any(word in text_lower for word in ['nome', 'name']):
                    return "nome"
                elif any(word in text_lower for word in ['cpf']):
                    return "cpf"
                elif any(word in text_lower for word in ['email', 'e-mail']):
                    return "email"
                elif any(word in text_lower for word in ['telefone', 'celular']):
                    return "telefone"
                elif any(word in text_lower for word in ['endereço', 'endereco']):
                    return "endereco"
                elif any(word in text_lower for word in ['data', 'nascimento']):
                    return "data_nascimento"
            
            # Classificar por posição relativa
            if field.y < 100:
                return "header_field"
            elif field.y > 700:
                return "footer_field"
            else:
                return "body_field"
                
        except Exception as e:
            print(f"❌ Erro ao classificar campo: {e}")
            return "unknown_field"
    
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
        elif 'valor' in field_key.lower() or 'preço' in field_key.lower():
            return 'float'
        else:
            return 'text'

if __name__ == "__main__":
    processor = AdaptiveAIProcessor()
    
    # Testar com PDF de exemplo
    pdf_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_proposta_odonto.pdf"
    if os.path.exists(pdf_path):
        result = processor.process_pdf(pdf_path)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"❌ Arquivo não encontrado: {pdf_path}")
