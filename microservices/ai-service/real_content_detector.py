#!/usr/bin/env python3
"""
Sistema de Detecção de Conteúdo Real - Análise Direta do PDF
Foco em analisar o conteúdo real do PDF e gerar chaves baseadas no que realmente existe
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
class RealContentField:
    """Campo detectado baseado no conteúdo real"""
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

class RealContentDetector:
    """Sistema de Detecção de Conteúdo Real"""
    
    def __init__(self):
        self.ocr_available = OCR_AVAILABLE
        
        # Padrões específicos baseados no JSON correto
        self.field_mapping = {
            'nome do titular': 'tit.nome',
            'titular': 'tit.nome',
            'nome': 'tit.nome',
            'sexo': 'tit.sexo',
            'nome do pai': 'tit.nome_pai',
            'pai': 'tit.nome_pai',
            'nome da mãe': 'tit.nome_mae',
            'nome da mae': 'tit.nome_mae',
            'mãe': 'tit.nome_mae',
            'mae': 'tit.nome_mae',
            'data de nascimento': 'tit.nascimento_dia',
            'nascimento': 'tit.nascimento_dia',
            'dia': 'tit.nascimento_dia',
            'mês': 'tit.nascimento_mes',
            'mes': 'tit.nascimento_mes',
            'ano': 'tit.nascimento_ano',
            'estado civil': 'tit.estadocivil',
            'endereço': 'tit.endereco1.logradouro',
            'endereco': 'tit.endereco1.logradouro',
            'logradouro': 'tit.endereco1.logradouro',
            'rua': 'tit.endereco1.logradouro',
            'complemento': 'tit.endereco1.complemento',
            'bairro': 'tit.endereco1.bairro',
            'número': 'tit.endereco1.numero',
            'numero': 'tit.endereco1.numero',
            'nº': 'tit.endereco1.numero',
            'n°': 'tit.endereco1.numero',
            'cep': 'tit.endereco1.cep',
            'cidade': 'tit.endereco1.cidade',
            'uf': 'tit.endereco1.uf',
            'estado': 'tit.endereco1.uf',
            'telefone': 'tit.telefone1.numero',
            'celular': 'tit.telefone1.numero',
            'whatsapp': 'tit.telefone1.numero',
            'email': 'tit.email',
            'e-mail': 'tit.email',
            'cpf': 'tit.cpf',
            'rg': 'tit.rg',
            'cns': 'tit.cns',
            'pasep': 'tit.pasep',
            'dnv': 'tit.dnv',
            'naturalidade': 'tit.naturalidade',
            'local de nascimento': 'tit.naturalidade',
            'corretor': 'tit.corretor',
            'corretora': 'tit.corretora',
            'empresa': 'empresa.nomefantasia2',
            'nome fantasia': 'empresa.nomefantasia2',
            'proposta': 'proposta.numero',
            'número da proposta': 'proposta.numero',
            'num': 'proposta.numero',
            'valor': 'valor.mensalidade',
            'mensalidade': 'valor.mensalidade',
            'preço': 'valor.mensalidade',
            'acomodação': 'acomodacao.tipo',
            'acomodacao': 'acomodacao.tipo',
            'data base': 'data_base.reajuste',
            'reajuste': 'data_base.reajuste',
            'beneficiário': 'beneficiario.nome',
            'beneficiario': 'beneficiario.nome',
            'dependente': 'beneficiario.nome',
            'parentesco': 'beneficiario.parentesco',
            'assinatura': 'signature.titular',
            'local': 'local.data',
            'data': 'local.data'
        }
    
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF analisando conteúdo real"""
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
                
                # Detectar campos analisando conteúdo real
                detected_fields = self._detect_fields_by_real_content(page, page_num + 1)
                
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
    
    def _detect_fields_by_real_content(self, page, page_num: int) -> List[RealContentField]:
        """Detecta campos analisando conteúdo real da página"""
        detected_fields = []
        
        try:
            # 1. Extrair todo o texto da página com posições
            page_text = self._extract_text_with_positions(page)
            
            # 2. Detectar campos de formulário PDF
            form_fields = self._detect_pdf_form_fields(page)
            
            # 3. Para cada campo de formulário, encontrar label próxima
            for form_field in form_fields:
                # Encontrar label mais próxima
                nearest_label = self._find_nearest_label(form_field, page_text)
                
                if nearest_label:
                    # Gerar chave baseada na label
                    field_key = self._generate_key_from_label(nearest_label['text'])
                    
                    if field_key != "unknown":
                        field = RealContentField(
                            key=field_key,
                            x=form_field['x'],
                            y=form_field['y'],
                            width=form_field['width'],
                            height=form_field['height'],
                            confidence=0.95,
                            field_type=field_key,
                            label_text=nearest_label['text'],
                            label_position=(nearest_label['x'], nearest_label['y']),
                            detection_method="form_field_with_label",
                            is_input_field=True,
                            nearby_text=nearest_label['text'],
                            context_analysis=f"Label: {nearest_label['text']}"
                        )
                        detected_fields.append(field)
            
            # 4. Detectar campos visuais com análise de contexto
            visual_fields = self._detect_visual_fields_with_context(page, page_text)
            detected_fields.extend(visual_fields)
            
            # 5. Filtrar duplicatas e ordenar por confiança
            filtered_fields = self._filter_and_sort_fields(detected_fields)
            
            return filtered_fields
            
        except Exception as e:
            print(f"❌ Erro na detecção de conteúdo real da página {page_num}: {e}")
            return []
    
    def _extract_text_with_positions(self, page) -> List[Dict[str, Any]]:
        """Extrai texto com posições da página"""
        text_elements = []
        
        try:
            # Extrair texto com posições usando PyMuPDF
            text_dict = page.get_text("dict")
            
            for block in text_dict.get("blocks", []):
                if "lines" in block:
                    for line in block["lines"]:
                        for span in line["spans"]:
                            text = span["text"].strip()
                            if text:
                                text_elements.append({
                                    'text': text,
                                    'x': int(span["bbox"][0]),
                                    'y': int(span["bbox"][1]),
                                    'width': int(span["bbox"][2] - span["bbox"][0]),
                                    'height': int(span["bbox"][3] - span["bbox"][1]),
                                    'confidence': 1.0
                                })
            
            # Se OCR estiver disponível, usar também para capturar texto que PyMuPDF pode ter perdido
            if self.ocr_available:
                ocr_text = self._extract_text_with_ocr(page)
                text_elements.extend(ocr_text)
            
            return text_elements
            
        except Exception as e:
            print(f"❌ Erro ao extrair texto com posições: {e}")
            return []
    
    def _extract_text_with_ocr(self, page) -> List[Dict[str, Any]]:
        """Extrai texto usando OCR"""
        text_elements = []
        
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # Alta resolução
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            
            # Configurar OCR para português
            custom_config = r'--oem 3 --psm 6 -l por'
            
            # Extrair texto com posições
            data = pytesseract.image_to_data(img, config=custom_config, output_type=pytesseract.Output.DICT)
            
            for i in range(len(data['text'])):
                text = data['text'][i].strip()
                if text and len(text) > 1:
                    text_elements.append({
                        'text': text,
                        'x': data['left'][i],
                        'y': data['top'][i],
                        'width': data['width'][i],
                        'height': data['height'][i],
                        'confidence': data['conf'][i] / 100.0
                    })
            
        except Exception as e:
            print(f"❌ Erro no OCR: {e}")
        
        return text_elements
    
    def _detect_pdf_form_fields(self, page) -> List[Dict[str, Any]]:
        """Detecta campos de formulário PDF"""
        form_fields = []
        
        try:
            widgets = page.widgets()
            
            for widget in widgets:
                rect = widget.rect
                form_fields.append({
                    'x': int(rect.x0),
                    'y': int(rect.y0),
                    'width': int(rect.width),
                    'height': int(rect.height),
                    'confidence': 0.98
                })
                
        except Exception as e:
            print(f"❌ Erro na detecção de campos de formulário: {e}")
        
        return form_fields
    
    def _find_nearest_label(self, form_field: Dict[str, Any], page_text: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Encontra a label mais próxima de um campo de formulário"""
        if not page_text:
            return None
        
        best_label = None
        min_distance = float('inf')
        
        for text_element in page_text:
            text = text_element['text'].lower().strip()
            
            # Verificar se o texto contém palavras-chave conhecidas
            if self._is_potential_label(text):
                # Calcular distância entre campo e texto
                distance = self._calculate_distance(
                    form_field['x'], form_field['y'],
                    text_element['x'], text_element['y']
                )
                
                # Considerar apenas textos próximos (dentro de 200 pixels)
                if distance < 200 and distance < min_distance:
                    min_distance = distance
                    best_label = text_element
        
        return best_label
    
    def _is_potential_label(self, text: str) -> bool:
        """Verifica se um texto é uma label potencial"""
        if not text or len(text) < 2:
            return False
        
        # Verificar se contém palavras-chave conhecidas
        for keyword in self.field_mapping.keys():
            if keyword in text:
                return True
        
        # Verificar padrões comuns de labels
        label_patterns = [
            r'^[a-záàâãéèêíìîóòôõúùûç\s]+:$',  # Texto seguido de dois pontos
            r'^[a-záàâãéèêíìîóòôõúùûç\s]+\s*:$',  # Texto seguido de dois pontos com espaços
            r'^[a-záàâãéèêíìîóòôõúùûç\s]+$'  # Apenas texto
        ]
        
        for pattern in label_patterns:
            if re.match(pattern, text):
                return True
        
        return False
    
    def _calculate_distance(self, x1: int, y1: int, x2: int, y2: int) -> float:
        """Calcula distância entre dois pontos"""
        return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
    
    def _generate_key_from_label(self, label_text: str) -> str:
        """Gera chave baseada na label"""
        if not label_text:
            return "unknown"
        
        label_lower = label_text.lower().strip()
        
        # Remover caracteres especiais
        label_clean = re.sub(r'[^\w\s]', '', label_lower)
        
        # Procurar correspondência exata
        for keyword, field_key in self.field_mapping.items():
            if keyword in label_clean:
                return field_key
        
        # Procurar correspondência parcial
        for keyword, field_key in self.field_mapping.items():
            if any(word in label_clean for word in keyword.split()):
                return field_key
        
        return "unknown"
    
    def _detect_visual_fields_with_context(self, page, page_text: List[Dict[str, Any]]) -> List[RealContentField]:
        """Detecta campos visuais com análise de contexto"""
        visual_fields = []
        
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
                
                # FILTROS RESTRITIVOS PARA PRECISÃO
                if area < 50 or area > 10000:
                    continue
                
                x, y, w, h = cv2.boundingRect(contour)
                
                # FILTROS RESTRITIVOS PARA PRECISÃO
                aspect_ratio = w / h
                if aspect_ratio < 0.1 or aspect_ratio > 20:
                    continue
                
                # FILTROS RESTRITIVOS PARA PRECISÃO
                if w < 10 or h < 5:
                    continue
                
                # Encontrar label próxima
                nearest_label = self._find_nearest_label({
                    'x': x, 'y': y, 'width': w, 'height': h
                }, page_text)
                
                if nearest_label:
                    field_key = self._generate_key_from_label(nearest_label['text'])
                    
                    if field_key != "unknown":
                        field = RealContentField(
                            key=field_key,
                            x=x,
                            y=y,
                            width=w,
                            height=h,
                            confidence=0.8,
                            field_type=field_key,
                            label_text=nearest_label['text'],
                            label_position=(nearest_label['x'], nearest_label['y']),
                            detection_method="visual_with_context",
                            is_input_field=True,
                            nearby_text=nearest_label['text'],
                            context_analysis=f"Visual field with label: {nearest_label['text']}"
                        )
                        visual_fields.append(field)
                
        except Exception as e:
            print(f"❌ Erro na detecção visual com contexto: {e}")
        
        return visual_fields
    
    def _filter_and_sort_fields(self, fields: List[RealContentField]) -> List[RealContentField]:
        """Filtra duplicatas e ordena campos por confiança"""
        if not fields:
            return fields
        
        # Remover duplicatas
        filtered_fields = []
        for field in fields:
            is_duplicate = False
            
            for existing_field in filtered_fields:
                distance = self._calculate_distance(
                    field.x, field.y,
                    existing_field.x, existing_field.y
                )
                
                if distance < 15:  # Campos muito próximos
                    # Manter o com maior confiança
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
    detector = RealContentDetector()
    
    # Testar com PDF de exemplo
    pdf_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_beneficiarios.pdf"
    if os.path.exists(pdf_path):
        result = detector.process_pdf(pdf_path)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"❌ Arquivo não encontrado: {pdf_path}")
