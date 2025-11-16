#!/usr/bin/env python3
"""
Processador de PDF Robusto com IA - Machine Learning + Computer Vision
Versão otimizada para PDFs de planos de saúde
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
warnings.filterwarnings('ignore')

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

class RobustAIProcessor:
    """Processador de PDF Robusto com IA"""
    
    def __init__(self):
        self.field_classifier = None
        self.position_predictor = None
        self.context_analyzer = None
        self.training_data = []
        self.field_patterns = {}
        
        # Carregar ou treinar modelos
        self._load_or_train_models()
    
    def _load_or_train_models(self):
        """Carrega modelos existentes ou treina novos"""
        models_dir = "data/models"
        os.makedirs(models_dir, exist_ok=True)
        
        # Verificar se modelos existem
        field_model_path = f"{models_dir}/field_classifier.pkl"
        
        if os.path.exists(field_model_path):
            try:
                self._load_models()
                print("✅ Modelos carregados com sucesso")
            except Exception as e:
                print(f"❌ Erro ao carregar modelos: {e}")
                self._train_models()
        else:
            print("🔄 Treinando novos modelos...")
            self._train_models()
    
    def _load_models(self):
        """Carrega modelos salvos"""
        models_dir = "data/models"
        
        with open(f"{models_dir}/field_classifier.pkl", 'rb') as f:
            self.field_classifier = pickle.load(f)
        
        with open(f"{models_dir}/position_predictor.pkl", 'rb') as f:
            self.position_predictor = pickle.load(f)
        
        with open(f"{models_dir}/context_analyzer.pkl", 'rb') as f:
            self.context_analyzer = pickle.load(f)
    
    def _train_models(self):
        """Treina modelos com exemplos"""
        examples_dir = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos"
        
        if not os.path.exists(examples_dir):
            print("❌ Diretório de exemplos não encontrado")
            return
        
        # Coletar exemplos de treinamento
        self._collect_training_examples(examples_dir)
        
        if not self.training_data:
            print("❌ Nenhum exemplo de treinamento encontrado")
            return
        
        # Treinar modelos
        self._train_field_classifier()
        self._train_position_predictor()
        self._train_context_analyzer()
        
        # Salvar modelos
        self._save_models()
        
        print(f"✅ Modelos treinados com {len(self.training_data)} exemplos")
    
    def _collect_training_examples(self, examples_dir: str):
        """Coleta exemplos de treinamento"""
        examples_path = Path(examples_dir)
        
        # Buscar todos os PDFs e JSONs
        pdf_files = list(examples_path.glob("*.pdf"))
        json_files = list(examples_path.glob("*.json"))
        
        print(f"📁 Encontrados {len(pdf_files)} PDFs e {len(json_files)} JSONs")
        
        for pdf_file in pdf_files:
            # Buscar JSON correspondente
            json_file = pdf_file.with_suffix('.json')
            if json_file.exists():
                try:
                    example = self._create_training_example(str(pdf_file), str(json_file))
                    if example:
                        self.training_data.append(example)
                except Exception as e:
                    print(f"❌ Erro ao processar {pdf_file.name}: {e}")
    
    def _create_training_example(self, pdf_path: str, json_path: str) -> Optional[Dict[str, Any]]:
        """Cria exemplo de treinamento"""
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
            
            # Extrair campos
            fields = []
            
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
                            field_type=self._classify_field_type(element.get('key', '')),
                            context_text=""
                        )
                        fields.append(field)
            
            doc.close()
            
            return {
                'pdf_path': pdf_path,
                'json_path': json_path,
                'fields': fields
            }
            
        except Exception as e:
            print(f"❌ Erro ao criar exemplo de treinamento: {e}")
            return None
    
    def _classify_field_type(self, field_key: str) -> str:
        """Classifica tipo de campo baseado na chave"""
        if 'nome' in field_key.lower():
            return 'nome'
        elif 'cpf' in field_key.lower():
            return 'cpf'
        elif 'cnpj' in field_key.lower():
            return 'cnpj'
        elif 'email' in field_key.lower():
            return 'email'
        elif 'telefone' in field_key.lower() or 'celular' in field_key.lower():
            return 'telefone'
        elif 'endereco' in field_key.lower() or 'logradouro' in field_key.lower():
            return 'endereco'
        elif 'nascimento' in field_key.lower() or 'data' in field_key.lower():
            return 'data'
        elif 'idade' in field_key.lower():
            return 'idade'
        elif 'valor' in field_key.lower() or 'mensalidade' in field_key.lower():
            return 'valor'
        elif 'proposal' in field_key.lower():
            return 'proposal'
        else:
            return 'outros'
    
    def _train_field_classifier(self):
        """Treina classificador de campos"""
        try:
            # Preparar dados de treinamento
            X_features = []
            y_labels = []
            
            for example in self.training_data:
                for field in example['fields']:
                    # Extrair características
                    features = self._extract_field_features(field)
                    X_features.append(features)
                    y_labels.append(field.field_type)
            
            if len(X_features) > 0:
                # Treinar classificador
                self.field_classifier = RandomForestClassifier(n_estimators=50, random_state=42)
                self.field_classifier.fit(X_features, y_labels)
                
                print(f"✅ Classificador de campos treinado com {len(X_features)} exemplos")
            else:
                print("❌ Nenhum dado de treinamento para classificador")
                
        except Exception as e:
            print(f"❌ Erro ao treinar classificador: {e}")
    
    def _extract_field_features(self, field: FieldInfo) -> List[float]:
        """Extrai características de um campo"""
        try:
            features = []
            
            # Características de posição
            features.extend([field.x, field.y, field.width, field.height])
            
            # Características de contexto
            if field.context_text:
                features.extend([len(field.context_text), field.context_text.count(' ')])
            else:
                features.extend([0, 0])
            
            # Características visuais (simplificadas)
            features.extend([0, 0])  # Placeholder para características visuais
            
            return features
            
        except Exception as e:
            print(f"❌ Erro ao extrair características: {e}")
            return [0] * 8  # Retornar características padrão
    
    def _train_position_predictor(self):
        """Treina preditor de posição"""
        try:
            # Preparar dados de treinamento
            X_features = []
            y_positions = []
            
            for example in self.training_data:
                for field in example['fields']:
                    # Extrair características
                    features = self._extract_field_features(field)
                    X_features.append(features)
                    y_positions.append([field.x, field.y])
            
            if len(X_features) > 0:
                # Treinar preditor
                self.position_predictor = NearestNeighbors(n_neighbors=3, algorithm='ball_tree')
                self.position_predictor.fit(X_features)
                
                print(f"✅ Preditor de posição treinado com {len(X_features)} exemplos")
            else:
                print("❌ Nenhum dado de treinamento para preditor")
                
        except Exception as e:
            print(f"❌ Erro ao treinar preditor: {e}")
    
    def _train_context_analyzer(self):
        """Treina analisador de contexto"""
        try:
            # Preparar dados de treinamento
            texts = []
            labels = []
            
            for example in self.training_data:
                for field in example['fields']:
                    if field.context_text:
                        texts.append(field.context_text)
                        labels.append(field.field_type)
            
            if len(texts) > 0:
                # Treinar analisador
                self.context_analyzer = TfidfVectorizer(max_features=500, stop_words=None)
                X_text = self.context_analyzer.fit_transform(texts)
                
                print(f"✅ Analisador de contexto treinado com {len(texts)} exemplos")
            else:
                print("❌ Nenhum dado de treinamento para analisador")
                
        except Exception as e:
            print(f"❌ Erro ao treinar analisador: {e}")
    
    def _save_models(self):
        """Salva modelos treinados"""
        models_dir = "data/models"
        
        try:
            if self.field_classifier:
                with open(f"{models_dir}/field_classifier.pkl", 'wb') as f:
                    pickle.dump(self.field_classifier, f)
            
            if self.position_predictor:
                with open(f"{models_dir}/position_predictor.pkl", 'wb') as f:
                    pickle.dump(self.position_predictor, f)
            
            if self.context_analyzer:
                with open(f"{models_dir}/context_analyzer.pkl", 'wb') as f:
                    pickle.dump(self.context_analyzer, f)
                
        except Exception as e:
            print(f"❌ Erro ao salvar modelos: {e}")
    
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF com IA robusta"""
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
                
                # Detectar campos com IA robusta
                detected_fields = self._detect_fields_robust(page, page_num + 1)
                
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
    
    def _detect_fields_robust(self, page, page_num: int) -> List[FieldInfo]:
        """Detecta campos usando IA robusta"""
        detected_fields = []
        
        try:
            # 1. Detectar campos de formulário PDF
            form_fields = self._detect_pdf_form_fields(page)
            detected_fields.extend(form_fields)
            
            # 2. Detectar campos por análise visual
            visual_fields = self._detect_fields_by_visual_analysis(page)
            detected_fields.extend(visual_fields)
            
            # 3. Detectar campos por análise textual
            text_fields = self._detect_fields_by_text_analysis(page)
            detected_fields.extend(text_fields)
            
            # 4. Classificar e filtrar campos
            classified_fields = self._classify_and_filter_fields(detected_fields)
            
            return classified_fields
            
        except Exception as e:
            print(f"❌ Erro na detecção robusta da página {page_num}: {e}")
            return []
    
    def _detect_pdf_form_fields(self, page) -> List[FieldInfo]:
        """Detecta campos de formulário PDF"""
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
                    field_type="form_field"
                )
                fields.append(field)
                
        except Exception as e:
            print(f"❌ Erro na detecção de campos de formulário: {e}")
        
        return fields
    
    def _detect_fields_by_visual_analysis(self, page) -> List[FieldInfo]:
        """Detecta campos por análise visual"""
        fields = []
        
        try:
            # Converter página para imagem com tratamento de erro
            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(1, 1))  # Reduzir qualidade para evitar erros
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
                
                field = FieldInfo(
                    key="unknown_field",
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                    confidence=0.7,
                    field_type="visual_detection"
                )
                fields.append(field)
                
        except Exception as e:
            print(f"❌ Erro na análise visual: {e}")
        
        return fields
    
    def _detect_fields_by_text_analysis(self, page) -> List[FieldInfo]:
        """Detecta campos por análise textual"""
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
                            field_type = self._classify_text_field(text)
                            if field_type != "unknown":
                                field = FieldInfo(
                                    key=f"{field_type}_field",
                                    x=int(bbox[0]),
                                    y=int(bbox[1]),
                                    width=int(bbox[2] - bbox[0]),
                                    height=int(bbox[3] - bbox[1]),
                                    confidence=0.8,
                                    field_type=field_type,
                                    context_text=text
                                )
                                fields.append(field)
                                    
        except Exception as e:
            print(f"❌ Erro na análise textual: {e}")
        
        return fields
    
    def _classify_text_field(self, text: str) -> str:
        """Classifica campo baseado no texto"""
        if not text:
            return "unknown"
        
        text_lower = text.lower()
        
        # Palavras-chave para diferentes tipos de campos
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
        else:
            return "unknown"
    
    def _classify_and_filter_fields(self, fields: List[FieldInfo]) -> List[FieldInfo]:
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
        
        # Classificar campos desconhecidos usando ML
        for field in filtered_fields:
            if field.key == "unknown_field":
                field.key = self._classify_unknown_field_ml(field)
        
        # Ordenar por confiança
        filtered_fields.sort(key=lambda f: f.confidence, reverse=True)
        
        return filtered_fields
    
    def _classify_unknown_field_ml(self, field: FieldInfo) -> str:
        """Classifica campo desconhecido usando ML"""
        try:
            if self.field_classifier is not None:
                # Extrair características
                features = self._extract_field_features(field)
                
                # Classificar
                prediction = self.field_classifier.predict([features])[0]
                confidence = self.field_classifier.predict_proba([features]).max()
                
                if confidence > 0.5:
                    return f"{prediction}_field"
            
            # Fallback para classificação por posição
            if field.y < 100:
                return "header_field"
            elif field.y > 700:
                return "footer_field"
            else:
                return "body_field"
                
        except Exception as e:
            print(f"❌ Erro ao classificar campo com ML: {e}")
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
    processor = RobustAIProcessor()
    
    # Testar com PDF de exemplo
    pdf_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_proposta_odonto.pdf"
    if os.path.exists(pdf_path):
        result = processor.process_pdf(pdf_path)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"❌ Arquivo não encontrado: {pdf_path}")
