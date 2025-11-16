#!/usr/bin/env python3
"""
Sistema Ultra Preciso - Análise Real do PDF para Mapeamento Exato
Foco em detectar campos reais e gerar chaves específicas baseadas no conteúdo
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
class UltraPrecisionField:
    """Campo detectado com ultra precisão"""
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
    proximity_score: float = 0.0
    context_text: str = ""
    nearby_labels: List[str] = None

class UltraPrecisionDetector:
    """Sistema Ultra Preciso para Detecção de Campos"""
    
    def __init__(self):
        self.field_classifier = None
        self.label_classifier = None
        self.position_predictor = None
        self.context_analyzer = None
        self.training_data = []
        self.field_patterns = {}
        self.example_patterns = {}
        self.ocr_available = OCR_AVAILABLE
        
        # Padrões específicos baseados no JSON correto
        self.correct_field_patterns = {
            'tit.nome': ['nome do titular', 'titular', 'nome'],
            'tit.sexo': ['sexo'],
            'tit.nome_pai': ['nome do pai', 'pai'],
            'tit.nome_mae': ['nome da mãe', 'nome da mae', 'mãe', 'mae'],
            'tit.nascimento_dia': ['dia', 'data de nascimento'],
            'tit.nascimento_mes': ['mês', 'mes', 'data de nascimento'],
            'tit.nascimento_ano': ['ano', 'data de nascimento'],
            'tit.estadocivil': ['estado civil'],
            'tit.endereco1.logradouro': ['endereço', 'endereco', 'logradouro', 'rua'],
            'tit.endereco1.complemento': ['complemento'],
            'tit.endereco1.bairro': ['bairro'],
            'tit.endereco1.numero': ['número', 'numero', 'nº', 'n°'],
            'tit.endereco1.cep': ['cep'],
            'tit.endereco1.cidade': ['cidade'],
            'tit.endereco1.uf': ['uf', 'estado'],
            'tit.telefone1.numero': ['telefone', 'celular', 'whatsapp'],
            'tit.email': ['email', 'e-mail'],
            'tit.cpf': ['cpf'],
            'tit.rg': ['rg'],
            'tit.cns': ['cns'],
            'tit.pasep': ['pasep'],
            'tit.dnv': ['dnv'],
            'tit.naturalidade': ['naturalidade', 'local de nascimento'],
            'tit.corretor': ['corretor'],
            'tit.corretora': ['corretora'],
            'empresa.nomefantasia2': ['empresa', 'nome fantasia'],
            'proposta.numero': ['proposta', 'número da proposta', 'num'],
            'valor.mensalidade': ['valor', 'mensalidade', 'preço'],
            'acomodacao.tipo': ['acomodação', 'acomodacao'],
            'data_base.reajuste': ['data base', 'reajuste'],
            'beneficiario.nome': ['beneficiário', 'beneficiario', 'dependente'],
            'beneficiario.sexo': ['sexo beneficiário', 'sexo dependente'],
            'beneficiario.nascimento': ['nascimento beneficiário', 'nascimento dependente'],
            'beneficiario.parentesco': ['parentesco'],
            'beneficiario.valor': ['valor beneficiário', 'valor dependente'],
            'signature.titular': ['assinatura titular'],
            'signature.corretor': ['assinatura corretor'],
            'local.data': ['local', 'data'],
            'dia': ['dia'],
            'mes': ['mês', 'mes'],
            'ano': ['ano']
        }
        
        # Carregar ou treinar modelos
        self._load_or_train_models()
    
    def _load_or_train_models(self):
        """Carrega modelos existentes ou treina novos"""
        models_dir = "data/models"
        os.makedirs(models_dir, exist_ok=True)
        
        # Verificar se modelos existem
        field_model_path = f"{models_dir}/ultra_precision_field_classifier.pkl"
        
        if os.path.exists(field_model_path):
            try:
                self._load_models()
                print("✅ Modelos ultra precisos carregados com sucesso")
            except Exception as e:
                print(f"❌ Erro ao carregar modelos: {e}")
                self._train_models()
        else:
            print("🔄 Treinando novos modelos ultra precisos...")
            self._train_models()
    
    def _load_models(self):
        """Carrega modelos salvos"""
        models_dir = "data/models"
        
        with open(f"{models_dir}/ultra_precision_field_classifier.pkl", 'rb') as f:
            self.field_classifier = pickle.load(f)
        
        with open(f"{models_dir}/ultra_precision_label_classifier.pkl", 'rb') as f:
            self.label_classifier = pickle.load(f)
        
        with open(f"{models_dir}/ultra_precision_position_predictor.pkl", 'rb') as f:
            self.position_predictor = pickle.load(f)
        
        with open(f"{models_dir}/ultra_precision_context_analyzer.pkl", 'rb') as f:
            self.context_analyzer = pickle.load(f)
    
    def _train_models(self):
        """Treina modelos ultra precisos"""
        examples_dir = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos"
        
        if not os.path.exists(examples_dir):
            print("❌ Diretório de exemplos não encontrado")
            return
        
        # Coletar exemplos de treinamento ultra precisos
        self._collect_ultra_precision_training_examples(examples_dir)
        
        if not self.training_data:
            print("❌ Nenhum exemplo de treinamento encontrado")
            return
        
        # Treinar modelos ultra precisos
        self._train_ultra_precision_field_classifier()
        self._train_ultra_precision_label_classifier()
        self._train_ultra_precision_position_predictor()
        self._train_ultra_precision_context_analyzer()
        
        # Salvar modelos
        self._save_models()
        
        print(f"✅ Modelos ultra precisos treinados com {len(self.training_data)} exemplos")
    
    def _collect_ultra_precision_training_examples(self, examples_dir: str):
        """Coleta exemplos de treinamento ultra precisos"""
        examples_path = Path(examples_dir)
        
        # Buscar todos os PDFs e JSONs
        pdf_files = list(examples_path.glob("*.pdf"))
        json_files = list(examples_path.glob("*.json"))
        
        print(f"📁 Encontrados {len(pdf_files)} PDFs e {len(json_files)} JSONs")
        
        # Processar apenas alguns exemplos para evitar sobrecarga
        exemplos_para_processar = pdf_files[:10]  # Limitar a 10 exemplos
        
        for pdf_file in exemplos_para_processar:
            # Buscar JSON correspondente
            json_file = pdf_file.with_suffix('.json')
            if json_file.exists():
                try:
                    example = self._create_ultra_precision_training_example(str(pdf_file), str(json_file))
                    if example:
                        self.training_data.append(example)
                except Exception as e:
                    print(f"❌ Erro ao processar {pdf_file.name}: {e}")
    
    def _create_ultra_precision_training_example(self, pdf_path: str, json_path: str) -> Optional[Dict[str, Any]]:
        """Cria exemplo de treinamento ultra preciso"""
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
            
            # Extrair campos ultra precisos
            fields = []
            
            for page_data in reference_data.get('pages', []):
                page_num = page_data.get('page', 1) - 1
                if page_num < len(doc):
                    page = doc[page_num]
                    
                    # Extrair campos da página
                    for element in page_data.get('elements', []):
                        field = UltraPrecisionField(
                            key=element.get('key', ''),
                            x=element.get('point', {}).get('X', 0),
                            y=element.get('point', {}).get('Y', 0),
                            width=element.get('fit', 50),
                            height=20,
                            confidence=1.0,
                            field_type=self._classify_field_type_ultra_precision(element.get('key', '')),
                            label_text="",
                            label_position=(0, 0),
                            detection_method="reference",
                            is_input_field=True,
                            proximity_score=1.0,
                            context_text="",
                            nearby_labels=[]
                        )
                        fields.append(field)
            
            doc.close()
            
            return {
                'pdf_path': pdf_path,
                'json_path': json_path,
                'fields': fields
            }
            
        except Exception as e:
            print(f"❌ Erro ao criar exemplo de treinamento ultra preciso: {e}")
            return None
    
    def _classify_field_type_ultra_precision(self, field_key: str) -> str:
        """Classifica tipo de campo com ultra precisão baseado nas chaves corretas"""
        if not field_key:
            return 'unknown'
        
        # Usar as chaves exatas do JSON correto
        if field_key.startswith('tit.nome') and not field_key.endswith('_pai') and not field_key.endswith('_mae'):
            return 'tit.nome'
        elif field_key.startswith('tit.sexo'):
            return 'tit.sexo'
        elif field_key.startswith('tit.nome_pai'):
            return 'tit.nome_pai'
        elif field_key.startswith('tit.nome_mae'):
            return 'tit.nome_mae'
        elif field_key.startswith('tit.nascimento_dia'):
            return 'tit.nascimento_dia'
        elif field_key.startswith('tit.nascimento_mes'):
            return 'tit.nascimento_mes'
        elif field_key.startswith('tit.nascimento_ano'):
            return 'tit.nascimento_ano'
        elif field_key.startswith('tit.estadocivil'):
            return 'tit.estadocivil'
        elif field_key.startswith('tit.endereco1.logradouro'):
            return 'tit.endereco1.logradouro'
        elif field_key.startswith('tit.endereco1.complemento'):
            return 'tit.endereco1.complemento'
        elif field_key.startswith('tit.endereco1.bairro'):
            return 'tit.endereco1.bairro'
        elif field_key.startswith('tit.endereco1.numero'):
            return 'tit.endereco1.numero'
        elif field_key.startswith('tit.endereco1.cep'):
            return 'tit.endereco1.cep'
        elif field_key.startswith('tit.endereco1.cidade'):
            return 'tit.endereco1.cidade'
        elif field_key.startswith('tit.endereco1.uf'):
            return 'tit.endereco1.uf'
        elif field_key.startswith('tit.telefone1.numero'):
            return 'tit.telefone1.numero'
        elif field_key.startswith('tit.email'):
            return 'tit.email'
        elif field_key.startswith('tit.cpf'):
            return 'tit.cpf'
        elif field_key.startswith('tit.rg'):
            return 'tit.rg'
        elif field_key.startswith('tit.cns'):
            return 'tit.cns'
        elif field_key.startswith('tit.pasep'):
            return 'tit.pasep'
        elif field_key.startswith('tit.dnv'):
            return 'tit.dnv'
        elif field_key.startswith('tit.naturalidade'):
            return 'tit.naturalidade'
        elif field_key.startswith('tit.corretor'):
            return 'tit.corretor'
        elif field_key.startswith('tit.corretora'):
            return 'tit.corretora'
        elif field_key.startswith('empresa.nomefantasia2'):
            return 'empresa.nomefantasia2'
        elif field_key.startswith('proposta.numero'):
            return 'proposta.numero'
        elif field_key.startswith('valor.mensalidade'):
            return 'valor.mensalidade'
        elif field_key.startswith('acomodacao.tipo'):
            return 'acomodacao.tipo'
        elif field_key.startswith('data_base.reajuste'):
            return 'data_base.reajuste'
        elif field_key.startswith('beneficiario.nome'):
            return 'beneficiario.nome'
        elif field_key.startswith('beneficiario.sexo'):
            return 'beneficiario.sexo'
        elif field_key.startswith('beneficiario.nascimento'):
            return 'beneficiario.nascimento'
        elif field_key.startswith('beneficiario.parentesco'):
            return 'beneficiario.parentesco'
        elif field_key.startswith('beneficiario.valor'):
            return 'beneficiario.valor'
        elif field_key.startswith('signature.titular'):
            return 'signature.titular'
        elif field_key.startswith('signature.corretor'):
            return 'signature.corretor'
        elif field_key.startswith('local.data'):
            return 'local.data'
        elif field_key == 'dia':
            return 'dia'
        elif field_key == 'mes':
            return 'mes'
        elif field_key == 'ano':
            return 'ano'
        else:
            return 'unknown'
    
    def _train_ultra_precision_field_classifier(self):
        """Treina classificador de campos ultra preciso"""
        try:
            # Preparar dados de treinamento ultra precisos
            X_features = []
            y_labels = []
            
            for example in self.training_data:
                for field in example['fields']:
                    # Extrair características ultra precisas
                    features = self._extract_ultra_precision_field_features(field)
                    X_features.append(features)
                    y_labels.append(field.field_type)
            
            if len(X_features) > 0:
                # Treinar classificador ultra preciso
                self.field_classifier = RandomForestClassifier(n_estimators=300, random_state=42, max_depth=25)
                self.field_classifier.fit(X_features, y_labels)
                
                print(f"✅ Classificador de campos ultra preciso treinado com {len(X_features)} exemplos")
            else:
                print("❌ Nenhum dado de treinamento para classificador")
                
        except Exception as e:
            print(f"❌ Erro ao treinar classificador ultra preciso: {e}")
    
    def _extract_ultra_precision_field_features(self, field: UltraPrecisionField) -> List[float]:
        """Extrai características ultra precisas de um campo"""
        try:
            features = []
            
            # Características de posição
            features.extend([field.x, field.y, field.width, field.height])
            
            # Características de contexto
            if field.context_text:
                features.extend([len(field.context_text), field.context_text.count(' ')])
            else:
                features.extend([0, 0])
            
            # Características de proximidade
            features.append(field.proximity_score)
            
            # Características de confiança
            features.append(field.confidence)
            
            # Características visuais (simplificadas)
            features.extend([0, 0])  # Placeholder para características visuais
            
            return features
            
        except Exception as e:
            print(f"❌ Erro ao extrair características ultra precisas: {e}")
            return [0] * 10  # Retornar características padrão
    
    def _train_ultra_precision_label_classifier(self):
        """Treina classificador de labels ultra preciso"""
        try:
            # Preparar dados de treinamento para labels
            X_features = []
            y_labels = []
            
            for example in self.training_data:
                for field in example['fields']:
                    if field.label_text:
                        # Extrair características de label
                        features = self._extract_label_features_ultra_precision(field)
                        X_features.append(features)
                        y_labels.append(field.field_type)
            
            if len(X_features) > 0:
                # Treinar classificador de labels
                self.label_classifier = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=20)
                self.label_classifier.fit(X_features, y_labels)
                
                print(f"✅ Classificador de labels ultra preciso treinado com {len(X_features)} exemplos")
            else:
                print("❌ Nenhum dado de treinamento para classificador de labels")
                
        except Exception as e:
            print(f"❌ Erro ao treinar classificador de labels ultra preciso: {e}")
    
    def _extract_label_features_ultra_precision(self, field: UltraPrecisionField) -> List[float]:
        """Extrai características de label ultra precisas"""
        try:
            features = []
            
            # Características de posição
            features.extend([field.x, field.y, field.width, field.height])
            
            # Características de texto
            features.extend([len(field.label_text), field.label_text.count(' ')])
            
            # Características de confiança
            features.append(field.confidence)
            
            # Características de proximidade
            features.append(field.proximity_score)
            
            return features
            
        except Exception as e:
            print(f"❌ Erro ao extrair características de label ultra precisas: {e}")
            return [0] * 8  # Retornar características padrão
    
    def _train_ultra_precision_position_predictor(self):
        """Treina preditor de posição ultra preciso"""
        try:
            # Preparar dados de treinamento ultra precisos
            X_features = []
            y_positions = []
            
            for example in self.training_data:
                for field in example['fields']:
                    # Extrair características ultra precisas
                    features = self._extract_ultra_precision_field_features(field)
                    X_features.append(features)
                    y_positions.append([field.x, field.y])
            
            if len(X_features) > 0:
                # Treinar preditor ultra preciso
                self.position_predictor = NearestNeighbors(n_neighbors=5, algorithm='ball_tree')
                self.position_predictor.fit(X_features)
                
                print(f"✅ Preditor de posição ultra preciso treinado com {len(X_features)} exemplos")
            else:
                print("❌ Nenhum dado de treinamento para preditor")
                
        except Exception as e:
            print(f"❌ Erro ao treinar preditor ultra preciso: {e}")
    
    def _train_ultra_precision_context_analyzer(self):
        """Treina analisador de contexto ultra preciso"""
        try:
            # Preparar dados de treinamento ultra precisos
            texts = []
            labels = []
            
            for example in self.training_data:
                for field in example['fields']:
                    if field.label_text:
                        texts.append(field.label_text)
                        labels.append(field.field_type)
                    else:
                        # Usar a chave como contexto
                        texts.append(field.key)
                        labels.append(field.field_type)
            
            if len(texts) > 0:
                # Treinar analisador ultra preciso
                self.context_analyzer = TfidfVectorizer(max_features=3000, stop_words=None, ngram_range=(1, 5))
                X_text = self.context_analyzer.fit_transform(texts)
                
                print(f"✅ Analisador de contexto ultra preciso treinado com {len(texts)} exemplos")
            else:
                print("❌ Nenhum dado de treinamento para analisador")
                
        except Exception as e:
            print(f"❌ Erro ao treinar analisador ultra preciso: {e}")
    
    def _save_models(self):
        """Salva modelos ultra precisos treinados"""
        models_dir = "data/models"
        
        try:
            if self.field_classifier:
                with open(f"{models_dir}/ultra_precision_field_classifier.pkl", 'wb') as f:
                    pickle.dump(self.field_classifier, f)
            
            if self.label_classifier:
                with open(f"{models_dir}/ultra_precision_label_classifier.pkl", 'wb') as f:
                    pickle.dump(self.label_classifier, f)
            
            if self.position_predictor:
                with open(f"{models_dir}/ultra_precision_position_predictor.pkl", 'wb') as f:
                    pickle.dump(self.position_predictor, f)
            
            if self.context_analyzer:
                with open(f"{models_dir}/ultra_precision_context_analyzer.pkl", 'wb') as f:
                    pickle.dump(self.context_analyzer, f)
                
        except Exception as e:
            print(f"❌ Erro ao salvar modelos ultra precisos: {e}")
    
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF com sistema ultra preciso"""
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
                
                # Detectar campos com sistema ultra preciso
                detected_fields = self._detect_fields_ultra_precision(page, page_num + 1)
                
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
                        "format": self._get_field_format_ultra_precision(field.key)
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
    
    def _detect_fields_ultra_precision(self, page, page_num: int) -> List[UltraPrecisionField]:
        """Detecta campos usando sistema ultra preciso"""
        detected_fields = []
        
        try:
            # 1. Detectar campos de formulário PDF (mais confiável)
            form_fields = self._detect_pdf_form_fields_ultra_precision(page)
            detected_fields.extend(form_fields)
            
            # 2. Detectar campos por análise visual ultra precisa
            visual_fields = self._detect_fields_by_visual_analysis_ultra_precision(page)
            detected_fields.extend(visual_fields)
            
            # 3. Detectar campos por análise textual ultra precisa
            text_fields = self._detect_fields_by_text_analysis_ultra_precision(page)
            detected_fields.extend(text_fields)
            
            # 4. Detectar campos por OCR ultra preciso
            if self.ocr_available:
                ocr_fields = self._detect_fields_by_ocr_ultra_precision(page)
                detected_fields.extend(ocr_fields)
            
            # 5. Classificar e filtrar campos ultra precisos
            classified_fields = self._classify_and_filter_fields_ultra_precision(detected_fields)
            
            return classified_fields
            
        except Exception as e:
            print(f"❌ Erro na detecção ultra precisa da página {page_num}: {e}")
            return []
    
    def _detect_pdf_form_fields_ultra_precision(self, page) -> List[UltraPrecisionField]:
        """Detecta campos de formulário PDF com ultra precisão"""
        fields = []
        
        try:
            widgets = page.widgets()
            
            for widget in widgets:
                rect = widget.rect
                field = UltraPrecisionField(
                    key="unknown_field",
                    x=int(rect.x0),
                    y=int(rect.y0),
                    width=int(rect.width),
                    height=int(rect.height),
                    confidence=0.98,  # Ultra alta confiança para campos de formulário
                    field_type="form_field",
                    detection_method="form_field",
                    is_input_field=True,
                    proximity_score=1.0,
                    context_text="",
                    nearby_labels=[]
                )
                fields.append(field)
                
        except Exception as e:
            print(f"❌ Erro na detecção de campos de formulário ultra precisa: {e}")
        
        return fields
    
    def _detect_fields_by_visual_analysis_ultra_precision(self, page) -> List[UltraPrecisionField]:
        """Detecta campos por análise visual ultra precisa"""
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
                
                # FILTROS ULTRA RESTRITIVOS PARA PRECISÃO MÁXIMA
                if area < 100 or area > 15000:  # Ainda mais restritivo
                    continue
                
                x, y, w, h = cv2.boundingRect(contour)
                
                # FILTROS ULTRA RESTRITIVOS PARA PRECISÃO MÁXIMA
                aspect_ratio = w / h
                if aspect_ratio < 0.1 or aspect_ratio > 15:  # Ainda mais restritivo
                    continue
                
                # FILTROS ULTRA RESTRITIVOS PARA PRECISÃO MÁXIMA
                if w < 15 or h < 8:  # Ainda mais restritivo
                    continue
                
                field = UltraPrecisionField(
                    key="unknown_field",
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                    confidence=0.7,  # Confiança alta para análise visual
                    field_type="visual_detection",
                    detection_method="visual_analysis",
                    is_input_field=True,
                    proximity_score=0.9,
                    context_text="",
                    nearby_labels=[]
                )
                fields.append(field)
                
        except Exception as e:
            print(f"❌ Erro na análise visual ultra precisa: {e}")
        
        return fields
    
    def _detect_fields_by_text_analysis_ultra_precision(self, page) -> List[UltraPrecisionField]:
        """Detecta campos por análise textual ultra precisa"""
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
                            field_type = self._classify_text_field_ultra_precision(text)
                            if field_type != "unknown":
                                field = UltraPrecisionField(
                                    key=f"{field_type}_field",
                                    x=int(bbox[0]),
                                    y=int(bbox[1]),
                                    width=int(bbox[2] - bbox[0]),
                                    height=int(bbox[3] - bbox[1]),
                                    confidence=0.9,
                                    field_type=field_type,
                                    label_text=text,
                                    detection_method="text_analysis",
                                    is_input_field=False,  # Labels não são campos de entrada
                                    proximity_score=0.95,
                                    context_text=text,
                                    nearby_labels=[]
                                )
                                fields.append(field)
                                    
        except Exception as e:
            print(f"❌ Erro na análise textual ultra precisa: {e}")
        
        return fields
    
    def _detect_fields_by_ocr_ultra_precision(self, page) -> List[UltraPrecisionField]:
        """Detecta campos por OCR ultra preciso"""
        fields = []
        
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(3, 3))  # Ultra alta resolução para OCR
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            
            # Configurar OCR para português
            custom_config = r'--oem 3 --psm 6 -l por'
            
            # Extrair texto com posições
            data = pytesseract.image_to_data(img, config=custom_config, output_type=pytesseract.Output.DICT)
            
            for i in range(len(data['text'])):
                text = data['text'][i].strip()
                if text and len(text) > 1:  # Filtrar textos muito curtos
                    x = data['left'][i]
                    y = data['top'][i]
                    width = data['width'][i]
                    height = data['height'][i]
                    confidence = data['conf'][i] / 100.0  # Normalizar para 0-1
                    
                    # Classificar se é uma label
                    field_type = self._classify_text_as_label_ultra_precision(text)
                    if field_type != "unknown":
                        field = UltraPrecisionField(
                            key=f"{field_type}_field",
                            x=x,
                            y=y,
                            width=width,
                            height=height,
                            confidence=confidence,
                            field_type=field_type,
                            label_text=text,
                            detection_method="ocr",
                            is_input_field=False,  # Labels não são campos de entrada
                            proximity_score=0.95,
                            context_text=text,
                            nearby_labels=[]
                        )
                        fields.append(field)
                        
        except Exception as e:
            print(f"❌ Erro no OCR ultra preciso: {e}")
        
        return fields
    
    def _classify_text_field_ultra_precision(self, text: str) -> str:
        """Classifica campo baseado no texto com ultra precisão"""
        if not text:
            return "unknown"
        
        text_lower = text.lower()
        
        # Usar padrões específicos baseados no JSON correto
        for field_type, keywords in self.correct_field_patterns.items():
            for keyword in keywords:
                if keyword in text_lower:
                    return field_type
        
        return "unknown"
    
    def _classify_text_as_label_ultra_precision(self, text: str) -> str:
        """Classifica se um texto é uma label com ultra precisão"""
        if not text:
            return "unknown"
        
        text_lower = text.lower()
        
        # Usar padrões específicos baseados no JSON correto
        for field_type, keywords in self.correct_field_patterns.items():
            for keyword in keywords:
                if keyword in text_lower:
                    return field_type
        
        return "unknown"
    
    def _classify_and_filter_fields_ultra_precision(self, fields: List[UltraPrecisionField]) -> List[UltraPrecisionField]:
        """Classifica e filtra campos detectados com ultra precisão"""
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
                    # Manter o com maior confiança
                    if field.confidence > existing_field.confidence:
                        filtered_fields.remove(existing_field)
                        filtered_fields.append(field)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered_fields.append(field)
        
        # Classificar campos desconhecidos usando ML ultra preciso
        for field in filtered_fields:
            if field.key == "unknown_field":
                field.key = self._classify_unknown_field_ml_ultra_precision(field)
        
        # Ordenar por confiança
        filtered_fields.sort(key=lambda f: f.confidence, reverse=True)
        
        return filtered_fields
    
    def _classify_unknown_field_ml_ultra_precision(self, field: UltraPrecisionField) -> str:
        """Classifica campo desconhecido usando ML ultra preciso"""
        try:
            if self.field_classifier is not None:
                # Extrair características ultra precisas
                features = self._extract_ultra_precision_field_features(field)
                
                # Classificar
                prediction = self.field_classifier.predict([features])[0]
                confidence = self.field_classifier.predict_proba([features]).max()
                
                if confidence > 0.5:  # Threshold mais alto para ultra precisão
                    return f"{prediction}_field"
            
            # Fallback para classificação por posição ultra precisa
            if field.y < 50:
                return "header_field"
            elif field.y > 750:
                return "footer_field"
            else:
                return "body_field"
                
        except Exception as e:
            print(f"❌ Erro ao classificar campo com ML ultra preciso: {e}")
            return "unknown_field"
    
    def _get_field_format_ultra_precision(self, field_key: str) -> str:
        """Determina formato do campo com ultra precisão"""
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
    detector = UltraPrecisionDetector()
    
    # Testar com PDF de exemplo
    pdf_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_beneficiarios.pdf"
    if os.path.exists(pdf_path):
        result = detector.process_pdf(pdf_path)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"❌ Arquivo não encontrado: {pdf_path}")
