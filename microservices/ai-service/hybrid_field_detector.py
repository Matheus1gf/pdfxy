#!/usr/bin/env python3
"""
Sistema Híbrido de Detecção de Campos e Labels - Máxima Precisão
Combina OCR, análise visual, detecção de formulários e ML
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
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
import warnings
import io
warnings.filterwarnings('ignore')

# Tentar importar OCR
try:
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    print("⚠️ OCR não disponível. Instale: pip install pytesseract pillow")

@dataclass
class FieldInfo:
    """Informações de um campo detectado"""
    key: str
    x: int
    y: int
    width: int
    height: int
    confidence: float
    field_type: str
    context_text: str = ""
    label_text: str = ""
    label_position: Tuple[int, int] = (0, 0)
    detection_method: str = ""

@dataclass
class LabelInfo:
    """Informações de uma label detectada"""
    text: str
    x: int
    y: int
    width: int
    height: int
    confidence: float
    field_type: str = ""

class HybridFieldDetector:
    """Sistema Híbrido de Detecção de Campos e Labels"""
    
    def __init__(self):
        self.field_classifier = None
        self.label_classifier = None
        self.position_predictor = None
        self.context_analyzer = None
        self.training_data = []
        self.field_patterns = {}
        self.example_patterns = {}
        self.ocr_available = OCR_AVAILABLE
        
        # Carregar ou treinar modelos
        self._load_or_train_models()
    
    def _load_or_train_models(self):
        """Carrega modelos existentes ou treina novos"""
        models_dir = "data/models"
        os.makedirs(models_dir, exist_ok=True)
        
        # Verificar se modelos existem
        field_model_path = f"{models_dir}/hybrid_field_classifier.pkl"
        
        if os.path.exists(field_model_path):
            try:
                self._load_models()
                print("✅ Modelos híbridos carregados com sucesso")
            except Exception as e:
                print(f"❌ Erro ao carregar modelos: {e}")
                self._train_models()
        else:
            print("🔄 Treinando novos modelos híbridos...")
            self._train_models()
    
    def _load_models(self):
        """Carrega modelos salvos"""
        models_dir = "data/models"
        
        with open(f"{models_dir}/hybrid_field_classifier.pkl", 'rb') as f:
            self.field_classifier = pickle.load(f)
        
        with open(f"{models_dir}/hybrid_label_classifier.pkl", 'rb') as f:
            self.label_classifier = pickle.load(f)
        
        with open(f"{models_dir}/hybrid_position_predictor.pkl", 'rb') as f:
            self.position_predictor = pickle.load(f)
        
        with open(f"{models_dir}/hybrid_context_analyzer.pkl", 'rb') as f:
            self.context_analyzer = pickle.load(f)
    
    def _train_models(self):
        """Treina modelos híbridos"""
        examples_dir = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos"
        
        if not os.path.exists(examples_dir):
            print("❌ Diretório de exemplos não encontrado")
            return
        
        # Coletar exemplos de treinamento híbridos
        self._collect_hybrid_training_examples(examples_dir)
        
        if not self.training_data:
            print("❌ Nenhum exemplo de treinamento encontrado")
            return
        
        # Treinar modelos híbridos
        self._train_hybrid_field_classifier()
        self._train_hybrid_label_classifier()
        self._train_hybrid_position_predictor()
        self._train_hybrid_context_analyzer()
        
        # Salvar modelos
        self._save_models()
        
        print(f"✅ Modelos híbridos treinados com {len(self.training_data)} exemplos")
    
    def _collect_hybrid_training_examples(self, examples_dir: str):
        """Coleta exemplos de treinamento híbridos"""
        examples_path = Path(examples_dir)
        
        # Buscar todos os PDFs e JSONs
        pdf_files = list(examples_path.glob("*.pdf"))
        json_files = list(examples_path.glob("*.json"))
        
        print(f"📁 Encontrados {len(pdf_files)} PDFs e {len(json_files)} JSONs")
        
        # Processar apenas alguns exemplos para evitar sobrecarga
        exemplos_para_processar = pdf_files[:30]  # Limitar a 30 exemplos
        
        for pdf_file in exemplos_para_processar:
            # Buscar JSON correspondente
            json_file = pdf_file.with_suffix('.json')
            if json_file.exists():
                try:
                    example = self._create_hybrid_training_example(str(pdf_file), str(json_file))
                    if example:
                        self.training_data.append(example)
                except Exception as e:
                    print(f"❌ Erro ao processar {pdf_file.name}: {e}")
    
    def _create_hybrid_training_example(self, pdf_path: str, json_path: str) -> Optional[Dict[str, Any]]:
        """Cria exemplo de treinamento híbrido"""
        try:
            # Carregar JSON de referência
            with open(json_path, 'r', encoding='utf-8') as f:
                reference_data = json.load(f)
            
            # Abrir PDF com tratamento de erro
            try:
                doc = fitz.open(pdf_path)
            except Exception as e:
                print(f"❌ Erro ao abrir PDF {pdf_path}: {e}")
                return None
            
            # Extrair campos e labels híbridos
            fields = []
            labels = []
            
            for page_data in reference_data.get('pages', []):
                page_num = page_data.get('page', 1) - 1
                if page_num < len(doc):
                    page = doc[page_num]
                    
                    # Extrair campos da página
                    for element in page_data.get('elements', []):
                        field = FieldInfo(
                            key=element.get('key', ''),
                            x=element.get('point', {}).get('X', 0),
                            y=element.get('point', {}).get('Y', 0),
                            width=element.get('fit', 50),
                            height=20,
                            confidence=1.0,
                            field_type=self._classify_field_type_hybrid(element.get('key', '')),
                            context_text="",
                            label_text="",
                            label_position=(0, 0),
                            detection_method="reference"
                        )
                        fields.append(field)
                    
                    # Extrair labels da página usando OCR
                    if self.ocr_available:
                        page_labels = self._extract_labels_with_ocr(page)
                        labels.extend(page_labels)
            
            doc.close()
            
            return {
                'pdf_path': pdf_path,
                'json_path': json_path,
                'fields': fields,
                'labels': labels
            }
            
        except Exception as e:
            print(f"❌ Erro ao criar exemplo de treinamento híbrido: {e}")
            return None
    
    def _extract_labels_with_ocr(self, page) -> List[LabelInfo]:
        """Extrai labels usando OCR"""
        labels = []
        
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # Alta resolução para OCR
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            
            # Configurar OCR para português
            custom_config = r'--oem 3 --psm 6 -l por'
            
            # Extrair texto com posições
            data = pytesseract.image_to_data(img, config=custom_config, output_type=pytesseract.Output.DICT)
            
            for i in range(len(data['text'])):
                text = data['text'][i].strip()
                if text and len(text) > 2:  # Filtrar textos muito curtos
                    x = data['left'][i]
                    y = data['top'][i]
                    width = data['width'][i]
                    height = data['height'][i]
                    confidence = data['conf'][i] / 100.0  # Normalizar para 0-1
                    
                    # Classificar se é uma label
                    field_type = self._classify_text_as_label(text)
                    if field_type != "unknown":
                        label = LabelInfo(
                            text=text,
                            x=x,
                            y=y,
                            width=width,
                            height=height,
                            confidence=confidence,
                            field_type=field_type
                        )
                        labels.append(label)
                        
        except Exception as e:
            print(f"❌ Erro no OCR: {e}")
        
        return labels
    
    def _classify_text_as_label(self, text: str) -> str:
        """Classifica se um texto é uma label"""
        if not text:
            return "unknown"
        
        text_lower = text.lower()
        
        # Palavras-chave que indicam labels
        label_keywords = [
            'nome', 'name', 'titular', 'cpf', 'cnpj', 'email', 'e-mail',
            'telefone', 'celular', 'ddd', 'endereço', 'endereco', 'logradouro',
            'nascimento', 'data', 'dia', 'mês', 'ano', 'idade', 'sexo',
            'estado civil', 'parentesco', 'rg', 'cns', 'pasep', 'dnv',
            'cep', 'bairro', 'cidade', 'uf', 'estado', 'complemento',
            'número', 'numero', 'mãe', 'mae', 'corretor', 'corretora',
            'assinatura', 'signature', 'local', 'valor', 'mensalidade',
            'proposta', 'número', 'num'
        ]
        
        for keyword in label_keywords:
            if keyword in text_lower:
                return keyword
        
        return "unknown"
    
    def _classify_field_type_hybrid(self, field_key: str) -> str:
        """Classifica tipo de campo híbrido"""
        if not field_key:
            return 'unknown'
        
        field_key_lower = field_key.lower()
        
        # Classificação mais específica e precisa
        if 'nome' in field_key_lower and 'mae' not in field_key_lower:
            return 'nome'
        elif 'cpf' in field_key_lower:
            return 'cpf'
        elif 'cnpj' in field_key_lower:
            return 'cnpj'
        elif 'email' in field_key_lower:
            return 'email'
        elif 'telefone' in field_key_lower or 'celular' in field_key_lower or 'tel' in field_key_lower:
            return 'telefone'
        elif 'endereco' in field_key_lower or 'logradouro' in field_key_lower or 'rua' in field_key_lower:
            return 'endereco'
        elif 'nascimento' in field_key_lower or 'data' in field_key_lower:
            return 'data'
        elif 'idade' in field_key_lower:
            return 'idade'
        elif 'valor' in field_key_lower or 'mensalidade' in field_key_lower or 'preço' in field_key_lower:
            return 'valor'
        elif 'proposal' in field_key_lower:
            return 'proposal'
        elif 'sexo' in field_key_lower:
            return 'sexo'
        elif 'estado_civil' in field_key_lower:
            return 'estado_civil'
        elif 'parentesco' in field_key_lower:
            return 'parentesco'
        elif 'rg' in field_key_lower:
            return 'rg'
        elif 'cns' in field_key_lower:
            return 'cns'
        elif 'pasep' in field_key_lower:
            return 'pasep'
        elif 'dnv' in field_key_lower:
            return 'dnv'
        elif 'cep' in field_key_lower:
            return 'cep'
        elif 'bairro' in field_key_lower:
            return 'bairro'
        elif 'cidade' in field_key_lower:
            return 'cidade'
        elif 'uf' in field_key_lower or 'estado' in field_key_lower:
            return 'uf'
        elif 'complemento' in field_key_lower:
            return 'complemento'
        elif 'numero' in field_key_lower:
            return 'numero'
        elif 'mae' in field_key_lower:
            return 'mae'
        elif 'corretor' in field_key_lower:
            return 'corretor'
        elif 'corretora' in field_key_lower:
            return 'corretora'
        elif 'signature' in field_key_lower or 'assinatura' in field_key_lower:
            return 'signature'
        elif 'local' in field_key_lower:
            return 'local'
        elif 'dia' in field_key_lower or 'mes' in field_key_lower or 'ano' in field_key_lower:
            return 'data'
        else:
            return 'outros'
    
    def _train_hybrid_field_classifier(self):
        """Treina classificador de campos híbrido"""
        try:
            # Preparar dados de treinamento híbridos
            X_features = []
            y_labels = []
            
            for example in self.training_data:
                for field in example['fields']:
                    # Extrair características híbridas
                    features = self._extract_hybrid_field_features(field)
                    X_features.append(features)
                    y_labels.append(field.field_type)
            
            if len(X_features) > 0:
                # Treinar classificador híbrido
                self.field_classifier = RandomForestClassifier(n_estimators=150, random_state=42, max_depth=15)
                self.field_classifier.fit(X_features, y_labels)
                
                print(f"✅ Classificador de campos híbrido treinado com {len(X_features)} exemplos")
            else:
                print("❌ Nenhum dado de treinamento para classificador")
                
        except Exception as e:
            print(f"❌ Erro ao treinar classificador híbrido: {e}")
    
    def _extract_hybrid_field_features(self, field: FieldInfo) -> List[float]:
        """Extrai características híbridas de um campo"""
        try:
            features = []
            
            # Características de posição
            features.extend([field.x, field.y, field.width, field.height])
            
            # Características de contexto
            if field.context_text:
                features.extend([len(field.context_text), field.context_text.count(' ')])
            else:
                features.extend([0, 0])
            
            # Características de label
            if field.label_text:
                features.extend([len(field.label_text), field.label_text.count(' ')])
            else:
                features.extend([0, 0])
            
            # Características visuais (simplificadas)
            features.extend([0, 0])  # Placeholder para características visuais
            
            return features
            
        except Exception as e:
            print(f"❌ Erro ao extrair características híbridas: {e}")
            return [0] * 10  # Retornar características padrão
    
    def _train_hybrid_label_classifier(self):
        """Treina classificador de labels híbrido"""
        try:
            # Preparar dados de treinamento para labels
            X_features = []
            y_labels = []
            
            for example in self.training_data:
                for label in example['labels']:
                    # Extrair características de label
                    features = self._extract_label_features(label)
                    X_features.append(features)
                    y_labels.append(label.field_type)
            
            if len(X_features) > 0:
                # Treinar classificador de labels
                self.label_classifier = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
                self.label_classifier.fit(X_features, y_labels)
                
                print(f"✅ Classificador de labels híbrido treinado com {len(X_features)} exemplos")
            else:
                print("❌ Nenhum dado de treinamento para classificador de labels")
                
        except Exception as e:
            print(f"❌ Erro ao treinar classificador de labels: {e}")
    
    def _extract_label_features(self, label: LabelInfo) -> List[float]:
        """Extrai características de uma label"""
        try:
            features = []
            
            # Características de posição
            features.extend([label.x, label.y, label.width, label.height])
            
            # Características de texto
            features.extend([len(label.text), label.text.count(' ')])
            
            # Características de confiança
            features.append(label.confidence)
            
            return features
            
        except Exception as e:
            print(f"❌ Erro ao extrair características de label: {e}")
            return [0] * 7  # Retornar características padrão
    
    def _train_hybrid_position_predictor(self):
        """Treina preditor de posição híbrido"""
        try:
            # Preparar dados de treinamento híbridos
            X_features = []
            y_positions = []
            
            for example in self.training_data:
                for field in example['fields']:
                    # Extrair características híbridas
                    features = self._extract_hybrid_field_features(field)
                    X_features.append(features)
                    y_positions.append([field.x, field.y])
            
            if len(X_features) > 0:
                # Treinar preditor híbrido
                self.position_predictor = NearestNeighbors(n_neighbors=5, algorithm='ball_tree')
                self.position_predictor.fit(X_features)
                
                print(f"✅ Preditor de posição híbrido treinado com {len(X_features)} exemplos")
            else:
                print("❌ Nenhum dado de treinamento para preditor")
                
        except Exception as e:
            print(f"❌ Erro ao treinar preditor híbrido: {e}")
    
    def _train_hybrid_context_analyzer(self):
        """Treina analisador de contexto híbrido"""
        try:
            # Preparar dados de treinamento híbridos
            texts = []
            labels = []
            
            for example in self.training_data:
                for field in example['fields']:
                    if field.context_text:
                        texts.append(field.context_text)
                        labels.append(field.field_type)
                    elif field.label_text:
                        texts.append(field.label_text)
                        labels.append(field.field_type)
                    else:
                        # Usar a chave como contexto
                        texts.append(field.key)
                        labels.append(field.field_type)
            
            if len(texts) > 0:
                # Treinar analisador híbrido
                self.context_analyzer = TfidfVectorizer(max_features=1500, stop_words=None, ngram_range=(1, 3))
                X_text = self.context_analyzer.fit_transform(texts)
                
                print(f"✅ Analisador de contexto híbrido treinado com {len(texts)} exemplos")
            else:
                print("❌ Nenhum dado de treinamento para analisador")
                
        except Exception as e:
            print(f"❌ Erro ao treinar analisador híbrido: {e}")
    
    def _save_models(self):
        """Salva modelos híbridos treinados"""
        models_dir = "data/models"
        
        try:
            if self.field_classifier:
                with open(f"{models_dir}/hybrid_field_classifier.pkl", 'wb') as f:
                    pickle.dump(self.field_classifier, f)
            
            if self.label_classifier:
                with open(f"{models_dir}/hybrid_label_classifier.pkl", 'wb') as f:
                    pickle.dump(self.label_classifier, f)
            
            if self.position_predictor:
                with open(f"{models_dir}/hybrid_position_predictor.pkl", 'wb') as f:
                    pickle.dump(self.position_predictor, f)
            
            if self.context_analyzer:
                with open(f"{models_dir}/hybrid_context_analyzer.pkl", 'wb') as f:
                    pickle.dump(self.context_analyzer, f)
                
        except Exception as e:
            print(f"❌ Erro ao salvar modelos híbridos: {e}")
    
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF com sistema híbrido"""
        try:
            # Abrir PDF com tratamento de erro
            try:
                doc = fitz.open(pdf_path)
            except Exception as e:
                print(f"❌ Erro ao abrir PDF: {e}")
                return {"numpages": 0, "pages": []}
            
            result = {
                "numpages": len(doc),
                "pages": []
            }
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Detectar campos e labels com sistema híbrido
                detected_fields = self._detect_fields_hybrid(page, page_num + 1)
                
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
                        "format": self._get_field_format_hybrid(field.key)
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
    
    def _detect_fields_hybrid(self, page, page_num: int) -> List[FieldInfo]:
        """Detecta campos usando sistema híbrido"""
        detected_fields = []
        
        try:
            # 1. Detectar campos de formulário PDF
            form_fields = self._detect_pdf_form_fields_hybrid(page)
            detected_fields.extend(form_fields)
            
            # 2. Detectar campos por análise visual híbrida
            visual_fields = self._detect_fields_by_visual_analysis_hybrid(page)
            detected_fields.extend(visual_fields)
            
            # 3. Detectar campos por análise textual híbrida
            text_fields = self._detect_fields_by_text_analysis_hybrid(page)
            detected_fields.extend(text_fields)
            
            # 4. Detectar campos por OCR híbrido
            if self.ocr_available:
                ocr_fields = self._detect_fields_by_ocr_hybrid(page)
                detected_fields.extend(ocr_fields)
            
            # 5. Classificar e filtrar campos híbridos
            classified_fields = self._classify_and_filter_fields_hybrid(detected_fields)
            
            return classified_fields
            
        except Exception as e:
            print(f"❌ Erro na detecção híbrida da página {page_num}: {e}")
            return []
    
    def _detect_pdf_form_fields_hybrid(self, page) -> List[FieldInfo]:
        """Detecta campos de formulário PDF híbrido"""
        fields = []
        
        try:
            widgets = page.widgets()
            
            for widget in widgets:
                rect = widget.rect
                field = FieldInfo(
                    key="unknown_field",
                    x=int(rect.x0),
                    y=int(rect.y0),
                    width=int(rect.width),
                    height=int(rect.height),
                    confidence=0.9,
                    field_type="form_field",
                    detection_method="form_field"
                )
                fields.append(field)
                
        except Exception as e:
            print(f"❌ Erro na detecção de campos de formulário: {e}")
        
        return fields
    
    def _detect_fields_by_visual_analysis_hybrid(self, page) -> List[FieldInfo]:
        """Detecta campos por análise visual híbrida"""
        fields = []
        
        try:
            # Converter página para imagem com tratamento de erro
            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(1, 1))
                img_data = pix.tobytes("png")
                img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            except Exception as e:
                print(f"❌ Erro ao converter página para imagem: {e}")
                return fields
            
            # Converter para escala de cinza
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Aplicar threshold
            _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
            
            # Encontrar contornos
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                # FILTROS OTIMIZADOS PARA MÁXIMA PRECISÃO
                if area < 50 or area > 100000:  # Mais permissivo
                    continue
                
                x, y, w, h = cv2.boundingRect(contour)
                
                # FILTROS OTIMIZADOS PARA MÁXIMA PRECISÃO
                aspect_ratio = w / h
                if aspect_ratio < 0.05 or aspect_ratio > 50:  # Mais permissivo
                    continue
                
                # FILTROS OTIMIZADOS PARA MÁXIMA PRECISÃO
                if w < 5 or h < 3:  # Mais permissivo
                    continue
                
                field = FieldInfo(
                    key="unknown_field",
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                    confidence=0.7,
                    field_type="visual_detection",
                    detection_method="visual_analysis"
                )
                fields.append(field)
                
        except Exception as e:
            print(f"❌ Erro na análise visual híbrida: {e}")
        
        return fields
    
    def _detect_fields_by_text_analysis_hybrid(self, page) -> List[FieldInfo]:
        """Detecta campos por análise textual híbrida"""
        fields = []
        
        try:
            # Extrair texto com posições
            text_dict = page.get_text("dict")
            
            # Procurar por padrões de campos conhecidos
            for block in text_dict.get("blocks", []):
                if "lines" in block:
                    for line in block["lines"]:
                        for span in line["spans"]:
                            text = span["text"].strip().lower()
                            bbox = span["bbox"]
                            
                            # Verificar se contém palavras-chave conhecidas
                            field_type = self._classify_text_field_hybrid(text)
                            if field_type != "unknown":
                                field = FieldInfo(
                                    key=f"{field_type}_field",
                                    x=int(bbox[0]),
                                    y=int(bbox[1]),
                                    width=int(bbox[2] - bbox[0]),
                                    height=int(bbox[3] - bbox[1]),
                                    confidence=0.8,
                                    field_type=field_type,
                                    context_text=text,
                                    detection_method="text_analysis"
                                )
                                fields.append(field)
                                    
        except Exception as e:
            print(f"❌ Erro na análise textual híbrida: {e}")
        
        return fields
    
    def _detect_fields_by_ocr_hybrid(self, page) -> List[FieldInfo]:
        """Detecta campos por OCR híbrido"""
        fields = []
        
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # Alta resolução para OCR
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            
            # Configurar OCR para português
            custom_config = r'--oem 3 --psm 6 -l por'
            
            # Extrair texto com posições
            data = pytesseract.image_to_data(img, config=custom_config, output_type=pytesseract.Output.DICT)
            
            for i in range(len(data['text'])):
                text = data['text'][i].strip()
                if text and len(text) > 2:  # Filtrar textos muito curtos
                    x = data['left'][i]
                    y = data['top'][i]
                    width = data['width'][i]
                    height = data['height'][i]
                    confidence = data['conf'][i] / 100.0  # Normalizar para 0-1
                    
                    # Classificar se é uma label
                    field_type = self._classify_text_as_label(text)
                    if field_type != "unknown":
                        field = FieldInfo(
                            key=f"{field_type}_field",
                            x=x,
                            y=y,
                            width=width,
                            height=height,
                            confidence=confidence,
                            field_type=field_type,
                            context_text=text,
                            label_text=text,
                            detection_method="ocr"
                        )
                        fields.append(field)
                        
        except Exception as e:
            print(f"❌ Erro no OCR híbrido: {e}")
        
        return fields
    
    def _classify_text_field_hybrid(self, text: str) -> str:
        """Classifica campo baseado no texto híbrido"""
        if not text:
            return "unknown"
        
        text_lower = text.lower()
        
        # Palavras-chave mais específicas e precisas
        if any(word in text_lower for word in ['nome', 'name', 'titular']):
            return "nome"
        elif any(word in text_lower for word in ['cpf', 'documento']):
            return "cpf"
        elif any(word in text_lower for word in ['cnpj']):
            return "cnpj"
        elif any(word in text_lower for word in ['email', 'e-mail']):
            return "email"
        elif any(word in text_lower for word in ['telefone', 'celular', 'ddd']):
            return "telefone"
        elif any(word in text_lower for word in ['endereço', 'endereco', 'logradouro']):
            return "endereco"
        elif any(word in text_lower for word in ['nascimento', 'data', 'dia', 'mês', 'ano']):
            return "data"
        elif any(word in text_lower for word in ['idade']):
            return "idade"
        elif any(word in text_lower for word in ['valor', 'mensalidade', 'preço']):
            return "valor"
        elif any(word in text_lower for word in ['proposta', 'número', 'num']):
            return "proposal"
        elif any(word in text_lower for word in ['sexo']):
            return "sexo"
        elif any(word in text_lower for word in ['estado civil']):
            return "estado_civil"
        elif any(word in text_lower for word in ['parentesco']):
            return "parentesco"
        elif any(word in text_lower for word in ['rg']):
            return "rg"
        elif any(word in text_lower for word in ['cns']):
            return "cns"
        elif any(word in text_lower for word in ['pasep']):
            return "pasep"
        elif any(word in text_lower for word in ['dnv']):
            return "dnv"
        elif any(word in text_lower for word in ['cep']):
            return "cep"
        elif any(word in text_lower for word in ['bairro']):
            return "bairro"
        elif any(word in text_lower for word in ['cidade']):
            return "cidade"
        elif any(word in text_lower for word in ['uf', 'estado']):
            return "uf"
        elif any(word in text_lower for word in ['complemento']):
            return "complemento"
        elif any(word in text_lower for word in ['número', 'numero']):
            return "numero"
        elif any(word in text_lower for word in ['mãe', 'mae']):
            return "mae"
        elif any(word in text_lower for word in ['corretor']):
            return "corretor"
        elif any(word in text_lower for word in ['corretora']):
            return "corretora"
        elif any(word in text_lower for word in ['assinatura', 'signature']):
            return "signature"
        elif any(word in text_lower for word in ['local']):
            return "local"
        else:
            return "unknown"
    
    def _classify_and_filter_fields_hybrid(self, fields: List[FieldInfo]) -> List[FieldInfo]:
        """Classifica e filtra campos detectados híbridos"""
        if not fields:
            return fields
        
        # Remover duplicatas
        filtered_fields = []
        for field in fields:
            is_duplicate = False
            
            for existing_field in filtered_fields:
                distance = ((field.x - existing_field.x) ** 2 + (field.y - existing_field.y) ** 2) ** 0.5
                
                if distance < 15:  # Campos muito próximos
                    # Manter o com maior confiança
                    if field.confidence > existing_field.confidence:
                        filtered_fields.remove(existing_field)
                        filtered_fields.append(field)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered_fields.append(field)
        
        # Classificar campos desconhecidos usando ML híbrido
        for field in filtered_fields:
            if field.key == "unknown_field":
                field.key = self._classify_unknown_field_ml_hybrid(field)
        
        # Ordenar por confiança
        filtered_fields.sort(key=lambda f: f.confidence, reverse=True)
        
        return filtered_fields
    
    def _classify_unknown_field_ml_hybrid(self, field: FieldInfo) -> str:
        """Classifica campo desconhecido usando ML híbrido"""
        try:
            if self.field_classifier is not None:
                # Extrair características híbridas
                features = self._extract_hybrid_field_features(field)
                
                # Classificar
                prediction = self.field_classifier.predict([features])[0]
                confidence = self.field_classifier.predict_proba([features]).max()
                
                if confidence > 0.2:  # Threshold mais baixo para máxima precisão
                    return f"{prediction}_field"
            
            # Fallback para classificação por posição híbrida
            if field.y < 100:
                return "header_field"
            elif field.y > 700:
                return "footer_field"
            else:
                return "body_field"
                
        except Exception as e:
            print(f"❌ Erro ao classificar campo com ML híbrido: {e}")
            return "unknown_field"
    
    def _get_field_format_hybrid(self, field_key: str) -> str:
        """Determina formato do campo híbrido"""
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
        else:
            return 'text'

if __name__ == "__main__":
    detector = HybridFieldDetector()
    
    # Testar com PDF de exemplo
    pdf_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_proposta_odonto.pdf"
    if os.path.exists(pdf_path):
        result = detector.process_pdf(pdf_path)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"❌ Arquivo não encontrado: {pdf_path}")
