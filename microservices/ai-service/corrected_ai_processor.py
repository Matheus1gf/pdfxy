#!/usr/bin/env python3
"""
Processador de PDF Corrigido com IA - Versão Otimizada
Corrige todos os problemas identificados no diagnóstico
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

class CorrectedAIProcessor:
    """Processador de PDF Corrigido com IA"""
    
    def __init__(self):
        self.field_classifier = None
        self.position_predictor = None
        self.context_analyzer = None
        self.training_data = []
        self.field_patterns = {}
        self.example_patterns = {}
        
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
            print("🔄 Treinando novos modelos corrigidos...")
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
        """Treina modelos com exemplos corrigidos"""
        examples_dir = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos"
        
        if not os.path.exists(examples_dir):
            print("❌ Diretório de exemplos não encontrado")
            return
        
        # Coletar exemplos de treinamento corrigidos
        self._collect_training_examples_corrected(examples_dir)
        
        if not self.training_data:
            print("❌ Nenhum exemplo de treinamento encontrado")
            return
        
        # Treinar modelos corrigidos
        self._train_field_classifier_corrected()
        self._train_position_predictor_corrected()
        self._train_context_analyzer_corrected()
        
        # Salvar modelos
        self._save_models()
        
        print(f"✅ Modelos corrigidos treinados com {len(self.training_data)} exemplos")
    
    def _collect_training_examples_corrected(self, examples_dir: str):
        """Coleta exemplos de treinamento corrigidos"""
        examples_path = Path(examples_dir)
        
        # Buscar todos os PDFs e JSONs
        pdf_files = list(examples_path.glob("*.pdf"))
        json_files = list(examples_path.glob("*.json"))
        
        print(f"📁 Encontrados {len(pdf_files)} PDFs e {len(json_files)} JSONs")
        
        # Processar apenas alguns exemplos para evitar sobrecarga
        exemplos_para_processar = pdf_files[:50]  # Limitar a 50 exemplos
        
        for pdf_file in exemplos_para_processar:
            # Buscar JSON correspondente
            json_file = pdf_file.with_suffix('.json')
            if json_file.exists():
                try:
                    example = self._create_training_example_corrected(str(pdf_file), str(json_file))
                    if example:
                        self.training_data.append(example)
                except Exception as e:
                    print(f"❌ Erro ao processar {pdf_file.name}: {e}")
    
    def _create_training_example_corrected(self, pdf_path: str, json_path: str) -> Optional[Dict[str, Any]]:
        """Cria exemplo de treinamento corrigido"""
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
            
            # Extrair campos corrigidos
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
                            field_type=self._classify_field_type_corrected(element.get('key', '')),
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
    
    def _classify_field_type_corrected(self, field_key: str) -> str:
        """Classifica tipo de campo baseado na chave - CORRIGIDO"""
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
    
    def _train_field_classifier_corrected(self):
        """Treina classificador de campos corrigido"""
        try:
            # Preparar dados de treinamento corrigidos
            X_features = []
            y_labels = []
            
            for example in self.training_data:
                for field in example['fields']:
                    # Extrair características corrigidas
                    features = self._extract_field_features_corrected(field)
                    X_features.append(features)
                    y_labels.append(field.field_type)
            
            if len(X_features) > 0:
                # Treinar classificador corrigido
                self.field_classifier = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
                self.field_classifier.fit(X_features, y_labels)
                
                print(f"✅ Classificador de campos corrigido treinado com {len(X_features)} exemplos")
            else:
                print("❌ Nenhum dado de treinamento para classificador")
                
        except Exception as e:
            print(f"❌ Erro ao treinar classificador: {e}")
    
    def _extract_field_features_corrected(self, field: FieldInfo) -> List[float]:
        """Extrai características de um campo corrigidas"""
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
    
    def _train_position_predictor_corrected(self):
        """Treina preditor de posição corrigido"""
        try:
            # Preparar dados de treinamento corrigidos
            X_features = []
            y_positions = []
            
            for example in self.training_data:
                for field in example['fields']:
                    # Extrair características corrigidas
                    features = self._extract_field_features_corrected(field)
                    X_features.append(features)
                    y_positions.append([field.x, field.y])
            
            if len(X_features) > 0:
                # Treinar preditor corrigido
                self.position_predictor = NearestNeighbors(n_neighbors=5, algorithm='ball_tree')
                self.position_predictor.fit(X_features)
                
                print(f"✅ Preditor de posição corrigido treinado com {len(X_features)} exemplos")
            else:
                print("❌ Nenhum dado de treinamento para preditor")
                
        except Exception as e:
            print(f"❌ Erro ao treinar preditor: {e}")
    
    def _train_context_analyzer_corrected(self):
        """Treina analisador de contexto corrigido"""
        try:
            # Preparar dados de treinamento corrigidos
            texts = []
            labels = []
            
            for example in self.training_data:
                for field in example['fields']:
                    if field.context_text:
                        texts.append(field.context_text)
                        labels.append(field.field_type)
                    else:
                        # Usar a chave como contexto
                        texts.append(field.key)
                        labels.append(field.field_type)
            
            if len(texts) > 0:
                # Treinar analisador corrigido
                self.context_analyzer = TfidfVectorizer(max_features=1000, stop_words=None, ngram_range=(1, 2))
                X_text = self.context_analyzer.fit_transform(texts)
                
                print(f"✅ Analisador de contexto corrigido treinado com {len(texts)} exemplos")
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
        """Processa PDF com IA corrigida"""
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
                
                # Detectar campos com IA corrigida
                detected_fields = self._detect_fields_corrected(page, page_num + 1)
                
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
                        "format": self._get_field_format_corrected(field.key)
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
    
    def _detect_fields_corrected(self, page, page_num: int) -> List[FieldInfo]:
        """Detecta campos usando IA corrigida"""
        detected_fields = []
        
        try:
            # 1. Detectar campos de formulário PDF
            form_fields = self._detect_pdf_form_fields_corrected(page)
            detected_fields.extend(form_fields)
            
            # 2. Detectar campos por análise visual corrigida
            visual_fields = self._detect_fields_by_visual_analysis_corrected(page)
            detected_fields.extend(visual_fields)
            
            # 3. Detectar campos por análise textual corrigida
            text_fields = self._detect_fields_by_text_analysis_corrected(page)
            detected_fields.extend(text_fields)
            
            # 4. Classificar e filtrar campos corrigidos
            classified_fields = self._classify_and_filter_fields_corrected(detected_fields)
            
            return classified_fields
            
        except Exception as e:
            print(f"❌ Erro na detecção corrigida da página {page_num}: {e}")
            return []
    
    def _detect_pdf_form_fields_corrected(self, page) -> List[FieldInfo]:
        """Detecta campos de formulário PDF corrigido"""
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
    
    def _detect_fields_by_visual_analysis_corrected(self, page) -> List[FieldInfo]:
        """Detecta campos por análise visual corrigida"""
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
                
                # FILTROS MAIS PERMISSIVOS - CORRIGIDO
                if area < 100 or area > 50000:  # Mais permissivo
                    continue
                
                x, y, w, h = cv2.boundingRect(contour)
                
                # FILTROS MAIS PERMISSIVOS - CORRIGIDO
                aspect_ratio = w / h
                if aspect_ratio < 0.1 or aspect_ratio > 20:  # Mais permissivo
                    continue
                
                # FILTROS MAIS PERMISSIVOS - CORRIGIDO
                if w < 10 or h < 5:  # Mais permissivo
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
    
    def _detect_fields_by_text_analysis_corrected(self, page) -> List[FieldInfo]:
        """Detecta campos por análise textual corrigida"""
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
                            field_type = self._classify_text_field_corrected(text)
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
    
    def _classify_text_field_corrected(self, text: str) -> str:
        """Classifica campo baseado no texto corrigido"""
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
    
    def _classify_and_filter_fields_corrected(self, fields: List[FieldInfo]) -> List[FieldInfo]:
        """Classifica e filtra campos detectados corrigidos"""
        if not fields:
            return fields
        
        # Remover duplicatas
        filtered_fields = []
        for field in fields:
            is_duplicate = False
            
            for existing_field in filtered_fields:
                distance = ((field.x - existing_field.x) ** 2 + (field.y - existing_field.y) ** 2) ** 0.5
                
                if distance < 20:  # Campos muito próximos
                    # Manter o com maior confiança
                    if field.confidence > existing_field.confidence:
                        filtered_fields.remove(existing_field)
                        filtered_fields.append(field)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered_fields.append(field)
        
        # Classificar campos desconhecidos usando ML corrigido
        for field in filtered_fields:
            if field.key == "unknown_field":
                field.key = self._classify_unknown_field_ml_corrected(field)
        
        # Ordenar por confiança
        filtered_fields.sort(key=lambda f: f.confidence, reverse=True)
        
        return filtered_fields
    
    def _classify_unknown_field_ml_corrected(self, field: FieldInfo) -> str:
        """Classifica campo desconhecido usando ML corrigido"""
        try:
            if self.field_classifier is not None:
                # Extrair características corrigidas
                features = self._extract_field_features_corrected(field)
                
                # Classificar
                prediction = self.field_classifier.predict([features])[0]
                confidence = self.field_classifier.predict_proba([features]).max()
                
                if confidence > 0.3:  # Threshold mais baixo
                    return f"{prediction}_field"
            
            # Fallback para classificação por posição corrigida
            if field.y < 100:
                return "header_field"
            elif field.y > 700:
                return "footer_field"
            else:
                return "body_field"
                
        except Exception as e:
            print(f"❌ Erro ao classificar campo com ML: {e}")
            return "unknown_field"
    
    def _get_field_format_corrected(self, field_key: str) -> str:
        """Determina formato do campo corrigido"""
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
    processor = CorrectedAIProcessor()
    
    # Testar com PDF de exemplo
    pdf_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_proposta_odonto.pdf"
    if os.path.exists(pdf_path):
        result = processor.process_pdf(pdf_path)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"❌ Arquivo não encontrado: {pdf_path}")
