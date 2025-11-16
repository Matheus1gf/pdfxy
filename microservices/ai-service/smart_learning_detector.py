#!/usr/bin/env python3
"""
Sistema de Aprendizado Inteligente - Versão Simplificada e Eficaz
Aprende diretamente dos exemplos e aplica conhecimento real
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
import logging
from collections import defaultdict
import pickle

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
class SmartField:
    """Campo inteligente detectado"""
    key: str
    x: int
    y: int
    width: int
    height: int
    confidence: float
    label_text: str = ""
    nearby_text: str = ""
    detection_method: str = ""
    is_input_field: bool = True

class SmartLearningDetector:
    """Sistema de Aprendizado Inteligente"""
    
    def __init__(self):
        self.tesseract_available = TESSERACT_AVAILABLE
        self.examples_dir = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos"
        
        # Padrões aprendidos
        self.field_patterns = {}
        self.position_clusters = defaultdict(list)
        self.text_keywords = defaultdict(list)
        
        # Carregar ou aprender padrões
        self._load_or_learn_patterns()
    
    def _load_or_learn_patterns(self):
        """Carrega padrões salvos ou aprende novos"""
        patterns_dir = "data/smart_patterns"
        os.makedirs(patterns_dir, exist_ok=True)
        
        patterns_file = f"{patterns_dir}/smart_patterns.pkl"
        
        if os.path.exists(patterns_file):
            try:
                self._load_smart_patterns()
                logger.info("✅ Padrões inteligentes carregados")
            except Exception as e:
                logger.warning(f"❌ Erro ao carregar padrões: {e}")
                self._learn_smart_patterns()
        else:
            logger.info("🧠 Aprendendo padrões inteligentes dos exemplos...")
            self._learn_smart_patterns()
    
    def _load_smart_patterns(self):
        """Carrega padrões salvos"""
        patterns_dir = "data/smart_patterns"
        
        with open(f"{patterns_dir}/smart_patterns.pkl", 'rb') as f:
            data = pickle.load(f)
            
        self.field_patterns = data['field_patterns']
        self.position_clusters = data['position_clusters']
        self.text_keywords = data['text_keywords']
    
    def _learn_smart_patterns(self):
        """Aprende padrões inteligentes dos exemplos"""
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
                        self._process_example_smart_learning(str(pdf_file), str(json_file))
                        processed_count += 1
                        
                        if processed_count % 100 == 0:
                            logger.info(f"🧠 Processados {processed_count} exemplos...")
                            
                    except Exception as e:
                        logger.warning(f"❌ Erro ao processar {pdf_file.name}: {e}")
            
            # Organizar padrões aprendidos
            self._organize_learned_patterns()
            
            # Salvar padrões
            self._save_smart_patterns()
            
            logger.info(f"✅ Aprendizado inteligente concluído com {processed_count} exemplos")
            
        except Exception as e:
            logger.error(f"❌ Erro no aprendizado inteligente: {e}")
    
    def _process_example_smart_learning(self, pdf_path: str, json_path: str):
        """Processa um exemplo para aprendizado inteligente"""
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
                    
                    # Extrair texto da página
                    page_text = page.get_text()
                    
                    # Processar cada elemento
                    for element in page_data.get('elements', []):
                        field_key = element.get('key', '')
                        x = element.get('point', {}).get('X', 0)
                        y = element.get('point', {}).get('Y', 0)
                        width = element.get('fit', 50)
                        
                        # Encontrar texto próximo ao campo
                        nearby_text = self._find_nearby_text_smart(page, x, y, width)
                        
                        # Armazenar padrões inteligentes
                        self._store_smart_patterns(field_key, x, y, width, nearby_text, page_text, page)
            
            doc.close()
            
        except Exception as e:
            logger.warning(f"❌ Erro ao processar exemplo: {e}")
    
    def _find_nearby_text_smart(self, page, x: int, y: int, width: int) -> str:
        """Encontra texto próximo ao campo de forma inteligente"""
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
                            
                            # Verificar se está próximo ao campo (área expandida)
                            distance = ((span_x - x) ** 2 + (span_y - y) ** 2) ** 0.5
                            
                            if distance < 150 and span_text:  # Dentro de 150 pixels
                                nearby_texts.append(span_text)
            
            return " ".join(nearby_texts)
            
        except Exception as e:
            logger.warning(f"❌ Erro ao encontrar texto próximo: {e}")
            return ""
    
    def _store_smart_patterns(self, field_key: str, x: int, y: int, width: int, nearby_text: str, page_text: str, page):
        """Armazena padrões inteligentes"""
        try:
            # Garantir tipos corretos
            x = int(x) if isinstance(x, (int, float)) else 0
            y = int(y) if isinstance(y, (int, float)) else 0
            width = int(width) if isinstance(width, (int, float)) else 50
            
            # Obter dimensões da página
            page_width = page.rect.width
            page_height = page.rect.height
            
            # Calcular posições relativas
            relative_x = x / page_width if page_width > 0 else 0
            relative_y = y / page_height if page_height > 0 else 0
            relative_width = width / page_width if page_width > 0 else 0
            
            # Armazenar padrão do campo
            if field_key not in self.field_patterns:
                self.field_patterns[field_key] = {
                    'positions': [],
                    'texts': [],
                    'contexts': [],
                    'count': 0
                }
            
            # Adicionar posição
            self.field_patterns[field_key]['positions'].append({
                'x': x, 'y': y, 'width': width,
                'relative_x': relative_x,
                'relative_y': relative_y,
                'relative_width': relative_width
            })
            
            # Adicionar texto próximo
            if nearby_text:
                self.field_patterns[field_key]['texts'].append(nearby_text.lower())
            
            # Adicionar contexto da página
            if page_text:
                context_keywords = self._extract_smart_keywords(page_text, nearby_text)
                self.field_patterns[field_key]['contexts'].append(context_keywords)
            
            # Incrementar contador
            self.field_patterns[field_key]['count'] += 1
            
        except Exception as e:
            logger.warning(f"❌ Erro ao armazenar padrões inteligentes: {e}")
    
    def _extract_smart_keywords(self, page_text: str, nearby_text: str) -> List[str]:
        """Extrai palavras-chave inteligentes"""
        try:
            # Palavras-chave específicas para planos de saúde
            health_keywords = [
                'titular', 'beneficiário', 'dependente', 'empresa', 'proposta',
                'nome', 'cpf', 'rg', 'telefone', 'email', 'endereço', 'endereco',
                'cidade', 'cep', 'bairro', 'nascimento', 'sexo', 'estado civil',
                'mãe', 'mae', 'pai', 'naturalidade', 'corretor', 'valor',
                'mensalidade', 'acomodação', 'acomodacao', 'plano', 'saúde',
                'saude', 'unimed', 'cooperativa', 'ans', 'cnpj', 'inscrição',
                'inscricao', 'fantasia', 'razão', 'razao', 'social'
            ]
            
            page_lower = page_text.lower()
            nearby_lower = nearby_text.lower()
            
            found_keywords = []
            for keyword in health_keywords:
                if keyword in page_lower or keyword in nearby_lower:
                    found_keywords.append(keyword)
            
            return found_keywords
            
        except Exception as e:
            logger.warning(f"❌ Erro ao extrair palavras-chave: {e}")
            return []
    
    def _organize_learned_patterns(self):
        """Organiza padrões aprendidos"""
        try:
            # Organizar clusters de posição
            for field_key, patterns in self.field_patterns.items():
                positions = patterns['positions']
                if positions:
                    # Calcular posição média
                    avg_x = sum(p['relative_x'] for p in positions) / len(positions)
                    avg_y = sum(p['relative_y'] for p in positions) / len(positions)
                    avg_width = sum(p['relative_width'] for p in positions) / len(positions)
                    
                    self.position_clusters[field_key] = {
                        'avg_x': avg_x,
                        'avg_y': avg_y,
                        'avg_width': avg_width,
                        'count': len(positions),
                        'positions': positions
                    }
            
            # Organizar palavras-chave de texto
            for field_key, patterns in self.field_patterns.items():
                texts = patterns['texts']
                if texts:
                    # Contar palavras mais comuns
                    word_counts = defaultdict(int)
                    for text in texts:
                        words = text.split()
                        for word in words:
                            if len(word) > 2:  # Ignorar palavras muito curtas
                                word_counts[word] += 1
                    
                    # Pegar as palavras mais comuns
                    common_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)[:10]
                    self.text_keywords[field_key] = [word for word, count in common_words]
            
            logger.info(f"✅ Organizados {len(self.position_clusters)} clusters de posição")
            logger.info(f"✅ Organizadas {len(self.text_keywords)} palavras-chave de texto")
            
        except Exception as e:
            logger.error(f"❌ Erro ao organizar padrões: {e}")
    
    def _save_smart_patterns(self):
        """Salva padrões inteligentes"""
        try:
            patterns_dir = "data/smart_patterns"
            
            data = {
                'field_patterns': self.field_patterns,
                'position_clusters': dict(self.position_clusters),
                'text_keywords': dict(self.text_keywords)
            }
            
            with open(f"{patterns_dir}/smart_patterns.pkl", 'wb') as f:
                pickle.dump(data, f)
            
            logger.info("✅ Padrões inteligentes salvos com sucesso")
            
        except Exception as e:
            logger.error(f"❌ Erro ao salvar padrões: {e}")
    
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF usando padrões inteligentes"""
        try:
            logger.info(f"🚀 Processando PDF com padrões inteligentes: {pdf_path}")
            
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
                
                # Detectar campos usando padrões inteligentes
                detected_fields = self._detect_fields_smart(page, page_num + 1)
                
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
    
    def _detect_fields_smart(self, page, page_num: int) -> List[SmartField]:
        """Detecta campos usando padrões inteligentes"""
        detected_fields = []
        
        try:
            # 1. Detectar campos de formulário PDF
            form_fields = self._detect_pdf_form_fields_smart(page)
            
            # 2. Detectar campos visuais
            visual_fields = self._detect_visual_fields_smart(page)
            
            # 3. Para cada campo detectado, classificar usando padrões inteligentes
            all_fields = form_fields + visual_fields
            
            for field in all_fields:
                # Classificar campo usando padrões inteligentes
                classified_field = self._classify_field_smart(field, page)
                if classified_field:
                    detected_fields.append(classified_field)
            
            # Filtrar e ordenar
            filtered_fields = self._filter_fields_smart(detected_fields)
            
            logger.info(f"🎯 Total de campos detectados: {len(filtered_fields)}")
            return filtered_fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção inteligente: {e}")
            return []
    
    def _detect_pdf_form_fields_smart(self, page) -> List[SmartField]:
        """Detecta campos de formulário PDF"""
        fields = []
        
        try:
            widgets = page.widgets()
            
            for widget in widgets:
                rect = widget.rect
                field = SmartField(
                    key="unknown_field",
                    x=int(rect.x0),
                    y=int(rect.y0),
                    width=int(rect.width),
                    height=int(rect.height),
                    confidence=0.95,
                    detection_method="form_field"
                )
                fields.append(field)
                
        except Exception as e:
            logger.warning(f"❌ Erro na detecção de campos de formulário: {e}")
        
        return fields
    
    def _detect_visual_fields_smart(self, page) -> List[SmartField]:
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
                        field = SmartField(
                            key="unknown_field",
                            x=x,
                            y=y,
                            width=w,
                            height=h,
                            confidence=0.8,
                            detection_method="visual_analysis"
                        )
                        fields.append(field)
                
        except Exception as e:
            logger.warning(f"❌ Erro na detecção visual: {e}")
        
        return fields
    
    def _classify_field_smart(self, field: SmartField, page) -> Optional[SmartField]:
        """Classifica campo usando padrões inteligentes"""
        try:
            # Encontrar texto próximo
            nearby_text = self._find_nearby_text_smart(page, field.x, field.y, field.width)
            
            # Calcular características do campo
            page_width = page.rect.width
            page_height = page.rect.height
            
            relative_x = field.x / page_width if page_width > 0 else 0
            relative_y = field.y / page_height if page_height > 0 else 0
            relative_width = field.width / page_width if page_width > 0 else 0
            
            # Buscar correspondência usando padrões inteligentes
            best_match = self._find_best_smart_match(relative_x, relative_y, relative_width, nearby_text)
            
            if best_match:
                field.key = best_match['field_key']
                field.confidence = best_match['confidence']
                field.label_text = nearby_text
                field.nearby_text = nearby_text
                
                return field
            
            return None
            
        except Exception as e:
            logger.warning(f"❌ Erro na classificação inteligente: {e}")
            return None
    
    def _find_best_smart_match(self, relative_x: float, relative_y: float, relative_width: float, nearby_text: str) -> Optional[Dict[str, Any]]:
        """Encontra melhor correspondência usando padrões inteligentes"""
        try:
            best_match = None
            best_score = 0
            
            # Buscar em clusters de posição
            position_match = self._match_position_clusters(relative_x, relative_y, relative_width)
            if position_match and position_match['score'] > best_score:
                best_match = position_match
                best_score = position_match['score']
            
            # Buscar em palavras-chave de texto
            if nearby_text:
                text_match = self._match_text_keywords(nearby_text)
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
            logger.warning(f"❌ Erro ao encontrar correspondência inteligente: {e}")
            return None
    
    def _match_position_clusters(self, relative_x: float, relative_y: float, relative_width: float) -> Optional[Dict[str, Any]]:
        """Corresponde clusters de posição"""
        try:
            if not self.position_clusters:
                return None
            
            best_match = None
            best_distance = float('inf')
            
            for field_key, cluster in self.position_clusters.items():
                # Calcular distância do cluster
                distance = ((cluster['avg_x'] - relative_x) ** 2 + 
                           (cluster['avg_y'] - relative_y) ** 2 + 
                           (cluster['avg_width'] - relative_width) ** 2) ** 0.5
                
                if distance < best_distance:
                    best_distance = distance
                    confidence = max(0.1, 1.0 - distance)  # Confiança baseada na distância
                    
                    best_match = {
                        'field_key': field_key,
                        'confidence': confidence,
                        'score': confidence
                    }
            
            return best_match if best_distance < 0.3 else None  # Threshold de proximidade
            
        except Exception as e:
            logger.warning(f"❌ Erro na correspondência de clusters: {e}")
            return None
    
    def _match_text_keywords(self, nearby_text: str) -> Optional[Dict[str, Any]]:
        """Corresponde palavras-chave de texto"""
        try:
            if not nearby_text or not self.text_keywords:
                return None
            
            nearby_lower = nearby_text.lower()
            
            # Buscar correspondências diretas
            for field_key, keywords in self.text_keywords.items():
                for keyword in keywords:
                    if keyword in nearby_lower:
                        return {
                            'field_key': field_key,
                            'confidence': 0.9,
                            'score': 0.9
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
                            'score': 0.8
                        }
            
            return None
            
        except Exception as e:
            logger.warning(f"❌ Erro na correspondência de contexto: {e}")
            return None
    
    def _filter_fields_smart(self, fields: List[SmartField]) -> List[SmartField]:
        """Filtra campos de forma inteligente"""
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
    detector = SmartLearningDetector()
    
    # Testar com PDF de exemplo
    pdf_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_beneficiarios.pdf"
    if os.path.exists(pdf_path):
        result = detector.process_pdf(pdf_path)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"❌ Arquivo não encontrado: {pdf_path}")
