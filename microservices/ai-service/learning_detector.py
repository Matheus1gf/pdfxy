#!/usr/bin/env python3
"""
Sistema de Aprendizado Real - Análise Direta dos Exemplos
Aprende diretamente dos PDFs e JSONs da pasta exemplo para máxima precisão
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
import io
import logging
from collections import defaultdict
import pickle
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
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
class LearnedField:
    """Campo aprendido dos exemplos"""
    key: str
    x: int
    y: int
    width: int
    height: int
    confidence: float
    field_type: str
    label_text: str = ""
    label_position: Tuple[int, int] = (0, 0)
    detection_method: str = ""
    is_input_field: bool = False
    nearby_text: str = ""
    context_analysis: str = ""
    learned_pattern: str = ""

class LearningDetector:
    """Sistema de Aprendizado Real dos Exemplos"""
    
    def __init__(self):
        self.tesseract_available = TESSERACT_AVAILABLE
        self.examples_dir = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos"
        
        # Dados de aprendizado
        self.learned_patterns = {}
        self.position_patterns = defaultdict(list)
        self.text_patterns = defaultdict(list)
        self.visual_patterns = defaultdict(list)
        self.context_patterns = defaultdict(list)
        
        # Modelos de aprendizado
        self.position_model = None
        self.text_model = None
        self.visual_model = None
        
        # Carregar ou aprender padrões
        self._load_or_learn_patterns()
    
    def _load_or_learn_patterns(self):
        """Carrega padrões salvos ou aprende novos"""
        patterns_dir = "data/learned_patterns"
        os.makedirs(patterns_dir, exist_ok=True)
        
        patterns_file = f"{patterns_dir}/learned_patterns.pkl"
        
        if os.path.exists(patterns_file):
            try:
                self._load_patterns()
                logger.info("✅ Padrões aprendidos carregados com sucesso")
            except Exception as e:
                logger.warning(f"❌ Erro ao carregar padrões: {e}")
                self._learn_from_examples()
        else:
            logger.info("🔄 Aprendendo padrões dos exemplos...")
            self._learn_from_examples()
    
    def _load_patterns(self):
        """Carrega padrões salvos"""
        patterns_dir = "data/learned_patterns"
        
        with open(f"{patterns_dir}/learned_patterns.pkl", 'rb') as f:
            data = pickle.load(f)
            
        self.learned_patterns = data['learned_patterns']
        self.position_patterns = data['position_patterns']
        self.text_patterns = data['text_patterns']
        self.visual_patterns = data['visual_patterns']
        self.context_patterns = data['context_patterns']
        
        # Carregar modelos se existirem
        if os.path.exists(f"{patterns_dir}/position_model.pkl"):
            with open(f"{patterns_dir}/position_model.pkl", 'rb') as f:
                self.position_model = pickle.load(f)
        
        if os.path.exists(f"{patterns_dir}/text_model.pkl"):
            with open(f"{patterns_dir}/text_model.pkl", 'rb') as f:
                self.text_model = pickle.load(f)
    
    def _learn_from_examples(self):
        """Aprende padrões dos exemplos"""
        try:
            examples_path = Path(self.examples_dir)
            
            # Buscar todos os PDFs e JSONs
            pdf_files = list(examples_path.glob("*.pdf"))
            json_files = list(examples_path.glob("*.json"))
            
            logger.info(f"📁 Encontrados {len(pdf_files)} PDFs e {len(json_files)} JSONs")
            
            # Processar exemplos para aprender padrões
            processed_count = 0
            for pdf_file in pdf_files:
                json_file = pdf_file.with_suffix('.json')
                if json_file.exists():
                    try:
                        self._process_example_for_learning(str(pdf_file), str(json_file))
                        processed_count += 1
                        
                        if processed_count % 50 == 0:
                            logger.info(f"📚 Processados {processed_count} exemplos...")
                            
                    except Exception as e:
                        logger.warning(f"❌ Erro ao processar {pdf_file.name}: {e}")
            
            # Treinar modelos de aprendizado
            self._train_learning_models()
            
            # Salvar padrões aprendidos
            self._save_patterns()
            
            logger.info(f"✅ Aprendizado concluído com {processed_count} exemplos")
            
        except Exception as e:
            logger.error(f"❌ Erro no aprendizado: {e}")
    
    def _process_example_for_learning(self, pdf_path: str, json_path: str):
        """Processa um exemplo para aprendizado"""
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
                    
                    # Extrair texto da página para contexto
                    page_text = page.get_text()
                    
                    # Processar cada elemento
                    for element in page_data.get('elements', []):
                        field_key = element.get('key', '')
                        x = element.get('point', {}).get('X', 0)
                        y = element.get('point', {}).get('Y', 0)
                        width = element.get('fit', 50)
                        
                        # Encontrar texto próximo ao campo
                        nearby_text = self._find_nearby_text(page, x, y, width)
                        
                        # Armazenar padrões aprendidos
                        self._store_learned_patterns(field_key, x, y, width, nearby_text, page_text)
            
            doc.close()
            
        except Exception as e:
            logger.warning(f"❌ Erro ao processar exemplo: {e}")
    
    def _find_nearby_text(self, page, x: int, y: int, width: int) -> str:
        """Encontra texto próximo ao campo"""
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
                            
                            # Verificar se está próximo ao campo
                            distance = ((span_x - x) ** 2 + (span_y - y) ** 2) ** 0.5
                            
                            if distance < 100 and span_text:  # Dentro de 100 pixels
                                nearby_texts.append(span_text)
            
            return " ".join(nearby_texts)
            
        except Exception as e:
            logger.warning(f"❌ Erro ao encontrar texto próximo: {e}")
            return ""
    
    def _store_learned_patterns(self, field_key: str, x: int, y: int, width: int, nearby_text: str, page_text: str):
        """Armazena padrões aprendidos"""
        try:
            # Garantir que os valores são numéricos
            x = int(x) if isinstance(x, (int, float)) else 0
            y = int(y) if isinstance(y, (int, float)) else 0
            width = int(width) if isinstance(width, (int, float)) else 50
            
            # Padrões de posição
            self.position_patterns[field_key].append({
                'x': x, 'y': y, 'width': width,
                'relative_x': x / 612.0,  # Normalizar para página padrão
                'relative_y': y / 792.0,  # Normalizar para página padrão
                'relative_width': width / 612.0
            })
            
            # Padrões de texto
            if nearby_text:
                self.text_patterns[field_key].append({
                    'nearby_text': nearby_text.lower(),
                    'keywords': nearby_text.lower().split(),
                    'text_length': len(nearby_text)
                })
            
            # Padrões de contexto
            if page_text:
                # Extrair contexto da página
                context_keywords = self._extract_context_keywords(page_text, nearby_text)
                self.context_patterns[field_key].append({
                    'context_keywords': context_keywords,
                    'page_context': page_text.lower()[:500]  # Primeiros 500 caracteres
                })
            
            # Padrões visuais (simplificados)
            self.visual_patterns[field_key].append({
                'width': width,
                'aspect_ratio': width / 20,  # Assumir altura padrão de 20
                'size_category': self._categorize_size(width)
            })
            
        except Exception as e:
            logger.warning(f"❌ Erro ao armazenar padrões: {e}")
    
    def _extract_context_keywords(self, page_text: str, nearby_text: str) -> List[str]:
        """Extrai palavras-chave de contexto"""
        try:
            # Palavras-chave importantes para planos de saúde
            important_keywords = [
                'titular', 'beneficiário', 'dependente', 'empresa', 'proposta',
                'nome', 'cpf', 'rg', 'telefone', 'email', 'endereço', 'cidade',
                'cep', 'bairro', 'nascimento', 'sexo', 'estado civil', 'mãe', 'pai',
                'naturalidade', 'corretor', 'valor', 'mensalidade', 'acomodação',
                'plano', 'saúde', 'unimed', 'cooperativa', 'ans'
            ]
            
            page_lower = page_text.lower()
            nearby_lower = nearby_text.lower()
            
            found_keywords = []
            for keyword in important_keywords:
                if keyword in page_lower or keyword in nearby_lower:
                    found_keywords.append(keyword)
            
            return found_keywords
            
        except Exception as e:
            logger.warning(f"❌ Erro ao extrair palavras-chave: {e}")
            return []
    
    def _categorize_size(self, width: int) -> str:
        """Categoriza tamanho do campo"""
        if width < 30:
            return 'small'
        elif width < 100:
            return 'medium'
        else:
            return 'large'
    
    def _train_learning_models(self):
        """Treina modelos de aprendizado"""
        try:
            # Treinar modelo de posição
            if self.position_patterns:
                self._train_position_model()
            
            # Treinar modelo de texto
            if self.text_patterns:
                self._train_text_model()
            
            logger.info("✅ Modelos de aprendizado treinados")
            
        except Exception as e:
            logger.error(f"❌ Erro ao treinar modelos: {e}")
    
    def _train_position_model(self):
        """Treina modelo de posição"""
        try:
            X_features = []
            y_labels = []
            
            for field_key, patterns in self.position_patterns.items():
                for pattern in patterns:
                    features = [
                        pattern['relative_x'],
                        pattern['relative_y'],
                        pattern['relative_width']
                    ]
                    X_features.append(features)
                    y_labels.append(field_key)
            
            if X_features:
                self.position_model = NearestNeighbors(n_neighbors=3, algorithm='ball_tree')
                self.position_model.fit(X_features)
                
                logger.info(f"✅ Modelo de posição treinado com {len(X_features)} exemplos")
            
        except Exception as e:
            logger.error(f"❌ Erro ao treinar modelo de posição: {e}")
    
    def _train_text_model(self):
        """Treina modelo de texto"""
        try:
            texts = []
            labels = []
            
            for field_key, patterns in self.text_patterns.items():
                for pattern in patterns:
                    texts.append(pattern['nearby_text'])
                    labels.append(field_key)
            
            if texts:
                self.text_model = TfidfVectorizer(max_features=1000, stop_words=None, ngram_range=(1, 3))
                X_text = self.text_model.fit_transform(texts)
                
                logger.info(f"✅ Modelo de texto treinado com {len(texts)} exemplos")
            
        except Exception as e:
            logger.error(f"❌ Erro ao treinar modelo de texto: {e}")
    
    def _save_patterns(self):
        """Salva padrões aprendidos"""
        try:
            patterns_dir = "data/learned_patterns"
            
            # Salvar dados de aprendizado
            data = {
                'learned_patterns': self.learned_patterns,
                'position_patterns': dict(self.position_patterns),
                'text_patterns': dict(self.text_patterns),
                'visual_patterns': dict(self.visual_patterns),
                'context_patterns': dict(self.context_patterns)
            }
            
            with open(f"{patterns_dir}/learned_patterns.pkl", 'wb') as f:
                pickle.dump(data, f)
            
            # Salvar modelos
            if self.position_model:
                with open(f"{patterns_dir}/position_model.pkl", 'wb') as f:
                    pickle.dump(self.position_model, f)
            
            if self.text_model:
                with open(f"{patterns_dir}/text_model.pkl", 'wb') as f:
                    pickle.dump(self.text_model, f)
            
            logger.info("✅ Padrões salvos com sucesso")
            
        except Exception as e:
            logger.error(f"❌ Erro ao salvar padrões: {e}")
    
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF usando padrões aprendidos"""
        try:
            logger.info(f"🚀 Processando PDF com padrões aprendidos: {pdf_path}")
            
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
                
                # Detectar campos usando padrões aprendidos
                detected_fields = self._detect_fields_with_learned_patterns(page, page_num + 1)
                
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
    
    def _detect_fields_with_learned_patterns(self, page, page_num: int) -> List[LearnedField]:
        """Detecta campos usando padrões aprendidos"""
        detected_fields = []
        
        try:
            # 1. Detectar campos de formulário PDF
            form_fields = self._detect_pdf_form_fields(page)
            
            # 2. Detectar campos visuais
            visual_fields = self._detect_visual_fields(page)
            
            # 3. Para cada campo detectado, classificar usando padrões aprendidos
            all_fields = form_fields + visual_fields
            
            for field in all_fields:
                # Classificar campo usando padrões aprendidos
                classified_field = self._classify_field_with_learned_patterns(field, page)
                if classified_field:
                    detected_fields.append(classified_field)
            
            # Filtrar e ordenar
            filtered_fields = self._filter_and_sort_fields(detected_fields)
            
            logger.info(f"🎯 Total de campos detectados: {len(filtered_fields)}")
            return filtered_fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção com padrões aprendidos: {e}")
            return []
    
    def _detect_pdf_form_fields(self, page) -> List[LearnedField]:
        """Detecta campos de formulário PDF"""
        fields = []
        
        try:
            widgets = page.widgets()
            
            for widget in widgets:
                rect = widget.rect
                field = LearnedField(
                    key="unknown_field",
                    x=int(rect.x0),
                    y=int(rect.y0),
                    width=int(rect.width),
                    height=int(rect.height),
                    confidence=0.95,
                    field_type="form_field",
                    detection_method="form_field",
                    is_input_field=True
                )
                fields.append(field)
                
        except Exception as e:
            logger.warning(f"❌ Erro na detecção de campos de formulário: {e}")
        
        return fields
    
    def _detect_visual_fields(self, page) -> List[LearnedField]:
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
                
                # Filtros baseados em padrões aprendidos
                if 50 < area < 50000:
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    aspect_ratio = w / h
                    if 0.05 < aspect_ratio < 20 and w > 10 and h > 5:
                        field = LearnedField(
                            key="unknown_field",
                            x=x,
                            y=y,
                            width=w,
                            height=h,
                            confidence=0.8,
                            field_type="visual_detection",
                            detection_method="visual_analysis",
                            is_input_field=True
                        )
                        fields.append(field)
                
        except Exception as e:
            logger.warning(f"❌ Erro na detecção visual: {e}")
        
        return fields
    
    def _classify_field_with_learned_patterns(self, field: LearnedField, page) -> Optional[LearnedField]:
        """Classifica campo usando padrões aprendidos"""
        try:
            # Encontrar texto próximo
            nearby_text = self._find_nearby_text(page, field.x, field.y, field.width)
            
            # Calcular características do campo
            page_width = page.rect.width
            page_height = page.rect.height
            
            relative_x = field.x / page_width
            relative_y = field.y / page_height
            relative_width = field.width / page_width
            
            # Buscar correspondência usando padrões aprendidos
            best_match = self._find_best_pattern_match(relative_x, relative_y, relative_width, nearby_text)
            
            if best_match:
                field.key = best_match['field_key']
                field.confidence = best_match['confidence']
                field.label_text = nearby_text
                field.nearby_text = nearby_text
                field.learned_pattern = best_match['pattern_type']
                
                return field
            
            return None
            
        except Exception as e:
            logger.warning(f"❌ Erro na classificação: {e}")
            return None
    
    def _find_best_pattern_match(self, relative_x: float, relative_y: float, relative_width: float, nearby_text: str) -> Optional[Dict[str, Any]]:
        """Encontra melhor correspondência de padrão"""
        try:
            best_match = None
            best_score = 0
            
            # Buscar em padrões de posição
            if self.position_model and self.position_patterns:
                position_match = self._match_position_patterns(relative_x, relative_y, relative_width)
                if position_match and position_match['score'] > best_score:
                    best_match = position_match
                    best_score = position_match['score']
            
            # Buscar em padrões de texto
            if self.text_model and self.text_patterns and nearby_text:
                text_match = self._match_text_patterns(nearby_text)
                if text_match and text_match['score'] > best_score:
                    best_match = text_match
                    best_score = text_match['score']
            
            # Buscar em padrões de contexto
            context_match = self._match_context_patterns(nearby_text)
            if context_match and context_match['score'] > best_score:
                best_match = context_match
                best_score = context_match['score']
            
            return best_match if best_score > 0.3 else None  # Threshold mínimo
            
        except Exception as e:
            logger.warning(f"❌ Erro ao encontrar correspondência: {e}")
            return None
    
    def _match_position_patterns(self, relative_x: float, relative_y: float, relative_width: float) -> Optional[Dict[str, Any]]:
        """Corresponde padrões de posição"""
        try:
            if not self.position_model or not self.position_patterns:
                return None
            
            # Buscar correspondência direta por proximidade
            best_match = None
            best_distance = float('inf')
            
            for field_key, patterns in self.position_patterns.items():
                for pattern in patterns:
                    # Calcular distância euclidiana
                    distance = ((pattern['relative_x'] - relative_x) ** 2 + 
                               (pattern['relative_y'] - relative_y) ** 2 + 
                               (pattern['relative_width'] - relative_width) ** 2) ** 0.5
                    
                    if distance < best_distance:
                        best_distance = distance
                        confidence = max(0.1, 1.0 - distance)  # Confiança baseada na distância
                        
                        best_match = {
                            'field_key': field_key,
                            'confidence': confidence,
                            'pattern_type': 'position'
                        }
            
            return best_match if best_distance < 0.3 else None  # Threshold de proximidade
            
        except Exception as e:
            logger.warning(f"❌ Erro na correspondência de posição: {e}")
            return None
    
    def _match_text_patterns(self, nearby_text: str) -> Optional[Dict[str, Any]]:
        """Corresponde padrões de texto"""
        try:
            if not self.text_model or not nearby_text:
                return None
            
            # Transformar texto
            text_vector = self.text_model.transform([nearby_text.lower()])
            
            # Buscar correspondências diretas
            for field_key, patterns in self.text_patterns.items():
                for pattern in patterns:
                    if pattern['nearby_text'] in nearby_text.lower():
                        return {
                            'field_key': field_key,
                            'confidence': 0.9,
                            'pattern_type': 'text'
                        }
            
            return None
            
        except Exception as e:
            logger.warning(f"❌ Erro na correspondência de texto: {e}")
            return None
    
    def _match_context_patterns(self, nearby_text: str) -> Optional[Dict[str, Any]]:
        """Corresponde padrões de contexto"""
        try:
            if not nearby_text:
                return None
            
            nearby_lower = nearby_text.lower()
            
            # Palavras-chave específicas para cada tipo de campo
            field_keywords = {
                'tit.nome': ['nome', 'titular'],
                'tit.cpf': ['cpf'],
                'tit.rg': ['rg'],
                'tit.email': ['email', 'e-mail'],
                'tit.telefone1.numero': ['telefone', 'celular', 'whatsapp'],
                'tit.endereco1.logradouro': ['endereço', 'endereco', 'rua'],
                'tit.endereco1.cidade': ['cidade'],
                'tit.endereco1.cep': ['cep'],
                'tit.endereco1.bairro': ['bairro'],
                'tit.nascimento_dia': ['nascimento', 'data', 'dia'],
                'tit.nascimento_mes': ['mês', 'mes'],
                'tit.nascimento_ano': ['ano'],
                'tit.sexo': ['sexo'],
                'tit.estadocivil': ['estado civil'],
                'empresa.nomefantasia2': ['empresa'],
                'proposta.numero': ['proposta', 'número', 'numero']
            }
            
            # Buscar correspondência
            for field_key, keywords in field_keywords.items():
                for keyword in keywords:
                    if keyword in nearby_lower:
                        return {
                            'field_key': field_key,
                            'confidence': 0.8,
                            'pattern_type': 'context'
                        }
            
            return None
            
        except Exception as e:
            logger.warning(f"❌ Erro na correspondência de contexto: {e}")
            return None
    
    def _filter_and_sort_fields(self, fields: List[LearnedField]) -> List[LearnedField]:
        """Filtra e ordena campos"""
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
                
                if distance < 20:  # Campos muito próximos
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
    detector = LearningDetector()
    
    # Testar com PDF de exemplo
    pdf_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_beneficiarios.pdf"
    if os.path.exists(pdf_path):
        result = detector.process_pdf(pdf_path)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"❌ Arquivo não encontrado: {pdf_path}")
