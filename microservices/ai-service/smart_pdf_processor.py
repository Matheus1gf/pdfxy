#!/usr/bin/env python3
"""
Processador de PDF Inteligente - Detecção Dinâmica de Campos
"""

import fitz  # PyMuPDF
import json
import os
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple
import re
from dataclasses import dataclass
from pathlib import Path

@dataclass
class SmartField:
    """Campo detectado inteligentemente"""
    key: str
    x: int
    y: int
    width: int
    height: int
    confidence: float
    context_text: str = ""
    field_type: str = "unknown"

class SmartPDFProcessor:
    """Processador de PDF com detecção inteligente"""
    
    def __init__(self):
        self.field_patterns = self._load_field_patterns()
        self.context_keywords = self._load_context_keywords()
    
    def _load_field_patterns(self) -> Dict[str, Dict[str, Any]]:
        """Carrega padrões de campos dos exemplos"""
        patterns = {}
        
        # Carregar exemplo de dados_proposta_odonto.json
        example_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_proposta_odonto.json"
        if os.path.exists(example_path):
            try:
                with open(example_path, 'r', encoding='utf-8') as f:
                    example_data = json.load(f)
                    patterns = self._extract_field_patterns(example_data)
            except Exception as e:
                print(f"❌ Erro ao carregar exemplo: {e}")
        
        return patterns
    
    def _extract_field_patterns(self, example_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """Extrai padrões de campos do exemplo"""
        patterns = {}
        
        for page in example_data.get('pages', []):
            for element in page.get('elements', []):
                key = element.get('key', '')
                point = element.get('point', {})
                
                if key and point:
                    patterns[key] = {
                        'x': point.get('X', 0),
                        'y': point.get('Y', 0),
                        'fit': element.get('fit', 50),
                        'format': element.get('format', 'text')
                    }
        
        return patterns
    
    def _load_context_keywords(self) -> Dict[str, List[str]]:
        """Carrega palavras-chave de contexto para cada tipo de campo"""
        return {
            'proposal': ['proposta', 'número', 'num'],
            'vigencia.dia': ['vigência', 'dia', 'data'],
            'vigencia.mes': ['vigência', 'mês', 'data'],
            'vigencia.ano': ['vigência', 'ano', 'data'],
            'tipo.contrato': ['tipo', 'contrato'],
            'entidade_nome_abreviacao': ['entidade', 'nome', 'abreviação'],
            'tit.nome': ['nome', 'completo', 'titular'],
            'tit.mae': ['mãe', 'nome', 'materno'],
            'tit.ddd_celular': ['celular', 'ddd', 'telefone'],
            'tit.num_celular': ['celular', 'número', 'telefone'],
            'tit.ddd_comercial': ['comercial', 'ddd', 'telefone'],
            'tit.num_comercial': ['comercial', 'número', 'telefone'],
            'tit.ddd_telefone': ['telefone', 'ddd', 'residencial'],
            'tit.num_telefone': ['telefone', 'número', 'residencial'],
            'tit.email': ['email', 'e-mail', 'correio'],
            'tit.nascimento.dia': ['nascimento', 'dia', 'data'],
            'tit.nascimento.mes': ['nascimento', 'mês', 'data'],
            'tit.nascimento.ano': ['nascimento', 'ano', 'data'],
            'tit.sexo': ['sexo', 'gênero'],
            'tit.estado_civil': ['estado', 'civil', 'solteiro', 'casado'],
            'tit.naturalidade': ['naturalidade', 'nascido'],
            'tit.cns': ['cns', 'cartão'],
            'tit.pasep': ['pasep'],
            'tit.rg_numero': ['rg', 'número', 'identidade'],
            'tit.rg_emissor': ['rg', 'emissor', 'órgão'],
            'tit.cpf': ['cpf', 'documento'],
            'tit.endereco1.cep': ['cep', 'endereço', 'código'],
            'tit.endereco1.logradouro': ['logradouro', 'endereço', 'rua'],
            'tit.endereco1.numero': ['número', 'endereço'],
            'tit.endereco1.complemento': ['complemento', 'endereço'],
            'tit.endereco1.bairro': ['bairro', 'endereço'],
            'tit.endereco1.cidade': ['cidade', 'endereço'],
            'tit.endereco1.uf': ['uf', 'estado', 'endereço'],
            'tit.endereco1.referencia': ['referência', 'endereço'],
            'respl.nome': ['responsável', 'nome'],
            'respl.cpf': ['responsável', 'cpf'],
            'respl.email': ['responsável', 'email'],
            'respl.ddd_celular': ['responsável', 'celular', 'ddd'],
            'respl.num_celular': ['responsável', 'celular', 'número'],
            'respl.rg_numero': ['responsável', 'rg', 'número'],
            'respl.rg_emissor': ['responsável', 'rg', 'emissor'],
            'respl.nascimento.dia': ['responsável', 'nascimento', 'dia'],
            'respl.nascimento.mes': ['responsável', 'nascimento', 'mês'],
            'respl.nascimento.ano': ['responsável', 'nascimento', 'ano'],
            'respl.sexo': ['responsável', 'sexo'],
            'respl.estado_civil': ['responsável', 'estado', 'civil'],
            'respl.parentesco': ['responsável', 'parentesco'],
            'dep1.nome': ['dependente', 'nome'],
            'dep1.nascimento.dia': ['dependente', 'nascimento', 'dia'],
            'dep1.nascimento.mes': ['dependente', 'nascimento', 'mês'],
            'dep1.nascimento.ano': ['dependente', 'nascimento', 'ano'],
            'dep1.sexo': ['dependente', 'sexo'],
            'dep1.estado_civil': ['dependente', 'estado', 'civil'],
            'dep1.parentesco': ['dependente', 'parentesco'],
            'dep1.cpf': ['dependente', 'cpf'],
            'dep1.mae': ['dependente', 'mãe'],
            'dep1.pasep': ['dependente', 'pasep'],
            'dep1.cns': ['dependente', 'cns'],
            'dep1.dnv': ['dependente', 'dnv'],
            'dep1.idade': ['dependente', 'idade'],
            'dep1.mensalidade_odonto': ['dependente', 'mensalidade', 'odontológico'],
            'dep2.nome': ['dependente', 'nome'],
            'dep2.nascimento.dia': ['dependente', 'nascimento', 'dia'],
            'dep2.nascimento.mes': ['dependente', 'nascimento', 'mês'],
            'dep2.nascimento.ano': ['dependente', 'nascimento', 'ano'],
            'dep2.sexo': ['dependente', 'sexo'],
            'dep2.estado_civil': ['dependente', 'estado', 'civil'],
            'dep2.parentesco': ['dependente', 'parentesco'],
            'dep2.cpf': ['dependente', 'cpf'],
            'dep2.mae': ['dependente', 'mãe'],
            'dep2.pasep': ['dependente', 'pasep'],
            'dep2.cns': ['dependente', 'cns'],
            'dep2.dnv': ['dependente', 'dnv'],
            'dep2.idade': ['dependente', 'idade'],
            'dep2.mensalidade_odonto': ['dependente', 'mensalidade', 'odontológico'],
            'dep3.nome': ['dependente', 'nome'],
            'dep3.nascimento.dia': ['dependente', 'nascimento', 'dia'],
            'dep3.nascimento.mes': ['dependente', 'nascimento', 'mês'],
            'dep3.nascimento.ano': ['dependente', 'nascimento', 'ano'],
            'dep3.sexo': ['dependente', 'sexo'],
            'dep3.estado_civil': ['dependente', 'estado', 'civil'],
            'dep3.parentesco': ['dependente', 'parentesco'],
            'dep3.cpf': ['dependente', 'cpf'],
            'dep3.mae': ['dependente', 'mãe'],
            'dep3.pasep': ['dependente', 'pasep'],
            'dep3.cns': ['dependente', 'cns'],
            'dep3.dnv': ['dependente', 'dnv'],
            'dep3.idade': ['dependente', 'idade'],
            'dep3.mensalidade_odonto': ['dependente', 'mensalidade', 'odontológico'],
            'dep4.nome': ['dependente', 'nome'],
            'dep4.nascimento.dia': ['dependente', 'nascimento', 'dia'],
            'dep4.nascimento.mes': ['dependente', 'nascimento', 'mês'],
            'dep4.nascimento.ano': ['dependente', 'nascimento', 'ano'],
            'dep4.sexo': ['dependente', 'sexo'],
            'dep4.estado_civil': ['dependente', 'estado', 'civil'],
            'dep4.parentesco': ['dependente', 'parentesco'],
            'dep4.cpf': ['dependente', 'cpf'],
            'dep4.mae': ['dependente', 'mãe'],
            'dep4.pasep': ['dependente', 'pasep'],
            'dep4.cns': ['dependente', 'cns'],
            'dep4.dnv': ['dependente', 'dnv'],
            'dep4.idade': ['dependente', 'idade'],
            'dep4.mensalidade_odonto': ['dependente', 'mensalidade', 'odontológico'],
            'dep5.nome': ['dependente', 'nome'],
            'dep5.nascimento.dia': ['dependente', 'nascimento', 'dia'],
            'dep5.nascimento.mes': ['dependente', 'nascimento', 'mês'],
            'dep5.nascimento.ano': ['dependente', 'nascimento', 'ano'],
            'dep5.sexo': ['dependente', 'sexo'],
            'dep5.estado_civil': ['dependente', 'estado', 'civil'],
            'dep5.parentesco': ['dependente', 'parentesco'],
            'dep5.cpf': ['dependente', 'cpf'],
            'dep5.mae': ['dependente', 'mãe'],
            'dep5.pasep': ['dependente', 'pasep'],
            'dep5.cns': ['dependente', 'cns'],
            'dep5.dnv': ['dependente', 'dnv'],
            'dep5.idade': ['dependente', 'idade'],
            'dep5.mensalidade_odonto': ['dependente', 'mensalidade', 'odontológico'],
            'dep6.nome': ['dependente', 'nome'],
            'dep6.nascimento.dia': ['dependente', 'nascimento', 'dia'],
            'dep6.nascimento.mes': ['dependente', 'nascimento', 'mês'],
            'dep6.nascimento.ano': ['dependente', 'nascimento', 'ano'],
            'dep6.sexo': ['dependente', 'sexo'],
            'dep6.estado_civil': ['dependente', 'estado', 'civil'],
            'dep6.parentesco': ['dependente', 'parentesco'],
            'dep6.cpf': ['dependente', 'cpf'],
            'dep6.mae': ['dependente', 'mãe'],
            'dep6.pasep': ['dependente', 'pasep'],
            'dep6.cns': ['dependente', 'cns'],
            'dep6.dnv': ['dependente', 'dnv'],
            'dep6.idade': ['dependente', 'idade'],
            'dep6.mensalidade_odonto': ['dependente', 'mensalidade', 'odontológico'],
            'tit.idade': ['titular', 'idade'],
            'tit.mensalidade_odonto': ['titular', 'mensalidade', 'odontológico'],
            'valor_total_odonto': ['valor', 'total', 'odontológico'],
            'sim': ['sim', 'não'],
            'local': ['local', 'cidade'],
            'dia': ['dia', 'data'],
            'mes': ['mês', 'data'],
            'ano': ['ano', 'data'],
            'signature': ['assinatura', 'assinado'],
            'corretor.nome': ['corretor', 'nome'],
            'corretor.cpf': ['corretor', 'cpf'],
            'corretora.nome': ['corretora', 'nome'],
            'corretora.cnpj': ['corretora', 'cnpj']
        }
    
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF com detecção inteligente"""
        try:
            # Abrir PDF
            doc = fitz.open(pdf_path)
            
            result = {
                "numpages": len(doc),
                "pages": []
            }
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Detectar campos inteligentemente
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
            return result
            
        except Exception as e:
            print(f"❌ Erro ao processar PDF: {e}")
            return {"numpages": 0, "pages": []}
    
    def _detect_fields_smart(self, page, page_num: int) -> List[SmartField]:
        """Detecta campos usando abordagem inteligente"""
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
            classified_fields = self._classify_and_filter_fields(detected_fields, page_num)
            
            return classified_fields
            
        except Exception as e:
            print(f"❌ Erro na detecção inteligente da página {page_num}: {e}")
            return []
    
    def _detect_pdf_form_fields(self, page) -> List[SmartField]:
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
                    confidence=0.9,
                    field_type="form_field"
                )
                fields.append(field)
                
        except Exception as e:
            print(f"❌ Erro na detecção de campos de formulário: {e}")
        
        return fields
    
    def _detect_fields_by_visual_analysis(self, page) -> List[SmartField]:
        """Detecta campos por análise visual"""
        fields = []
        
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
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
                
                field = SmartField(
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
    
    def _detect_fields_by_text_analysis(self, page) -> List[SmartField]:
        """Detecta campos por análise textual"""
        fields = []
        
        try:
            # Extrair texto com posições
            text_dict = page.get_text("dict")
            
            # Procurar por padrões de campos conhecidos
            for field_key, keywords in self.context_keywords.items():
                for block in text_dict.get("blocks", []):
                    if "lines" in block:
                        for line in block["lines"]:
                            for span in line["spans"]:
                                text = span["text"].strip().lower()
                                bbox = span["bbox"]
                                
                                # Verificar se contém palavras-chave
                                if self._text_contains_keywords(text, keywords):
                                    field = SmartField(
                                        key=field_key,
                                        x=int(bbox[0]),
                                        y=int(bbox[1]),
                                        width=int(bbox[2] - bbox[0]),
                                        height=int(bbox[3] - bbox[1]),
                                        confidence=0.8,
                                        context_text=text,
                                        field_type="text_analysis"
                                    )
                                    fields.append(field)
                                    
        except Exception as e:
            print(f"❌ Erro na análise textual: {e}")
        
        return fields
    
    def _text_contains_keywords(self, text: str, keywords: List[str]) -> bool:
        """Verifica se o texto contém palavras-chave"""
        if not text or not keywords:
            return False
        
        text_lower = text.lower()
        matches = sum(1 for keyword in keywords if keyword.lower() in text_lower)
        return matches >= len(keywords) * 0.3  # Pelo menos 30% das palavras-chave
    
    def _classify_and_filter_fields(self, fields: List[SmartField], page_num: int) -> List[SmartField]:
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
                field.key = self._classify_unknown_field(field, page_num)
        
        # Ordenar por confiança
        filtered_fields.sort(key=lambda f: f.confidence, reverse=True)
        
        return filtered_fields
    
    def _classify_unknown_field(self, field: SmartField, page_num: int) -> str:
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
    processor = SmartPDFProcessor()
    
    # Testar com PDF de exemplo
    pdf_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_proposta_odonto.pdf"
    if os.path.exists(pdf_path):
        result = processor.process_pdf(pdf_path)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"❌ Arquivo não encontrado: {pdf_path}")
