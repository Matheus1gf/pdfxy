#!/usr/bin/env python3
"""
Processador de PDF para extrair campos e coordenadas
"""

import fitz  # PyMuPDF
import cv2
import numpy as np
from PIL import Image
import json
import os
from typing import List, Dict, Any, Tuple
import re

class PDFProcessor:
    """Processador de PDF para extrair campos e coordenadas"""
    
    def __init__(self):
        self.example_patterns = self._load_example_patterns()
    
    def _load_example_patterns(self) -> Dict[str, Any]:
        """Carrega padrões dos exemplos JSON"""
        patterns = {}
        
        # Carregar exemplo de dados_proposta_odonto.json
        example_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_proposta_odonto.json"
        if os.path.exists(example_path):
            try:
                with open(example_path, 'r', encoding='utf-8') as f:
                    example_data = json.load(f)
                    patterns = self._extract_patterns_from_example(example_data)
            except Exception as e:
                print(f"Erro ao carregar exemplo: {e}")
        
        return patterns
    
    def _extract_patterns_from_example(self, example_data: Dict[str, Any]) -> Dict[str, Any]:
        """Extrai padrões do exemplo JSON"""
        patterns = {
            'field_keys': set(),
            'coordinate_ranges': {'X': [], 'Y': []},
            'field_types': set(),
            'common_patterns': {}
        }
        
        for page in example_data.get('pages', []):
            for element in page.get('elements', []):
                key = element.get('key', '')
                patterns['field_keys'].add(key)
                
                point = element.get('point', {})
                if 'X' in point:
                    patterns['coordinate_ranges']['X'].append(point['X'])
                if 'Y' in point:
                    patterns['coordinate_ranges']['Y'].append(point['Y'])
                
                # Extrair padrões de chaves
                if '.' in key:
                    prefix = key.split('.')[0]
                    if prefix not in patterns['common_patterns']:
                        patterns['common_patterns'][prefix] = []
                    patterns['common_patterns'][prefix].append(key)
        
        return patterns
    
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF e extrai campos"""
        try:
            # Abrir PDF
            doc = fitz.open(pdf_path)
            
            result = {
                "numpages": len(doc),
                "pages": []
            }
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Extrair campos da página
                page_fields = self._extract_page_fields(page, page_num + 1)
                
                result["pages"].append({
                    "page": page_num + 1,
                    "elements": page_fields
                })
            
            doc.close()
            return result
            
        except Exception as e:
            print(f"Erro ao processar PDF: {e}")
            return {"numpages": 0, "pages": []}
    
    def _extract_page_fields(self, page, page_num: int) -> List[Dict[str, Any]]:
        """Extrai campos de uma página específica"""
        fields = []
        
        try:
            # Converter página para imagem
            mat = fitz.Matrix(2.0, 2.0)  # Zoom 2x para melhor qualidade
            pix = page.get_pixmap(matrix=mat)
            img_data = pix.tobytes("png")
            
            # Converter para OpenCV
            nparr = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            # Detectar campos usando OpenCV
            detected_fields = self._detect_fields_opencv(img)
            
            # Converter coordenadas para o formato do PDF
            for field in detected_fields:
                # Converter coordenadas da imagem para PDF
                pdf_x = field['x'] / 2.0  # Dividir por zoom
                pdf_y = field['y'] / 2.0
                
                # Gerar chave baseada nos padrões dos exemplos
                field_key = self._generate_field_key(field, page_num)
                
                fields.append({
                    "key": field_key,
                    "point": {
                        "X": int(pdf_x),
                        "Y": int(pdf_y)
                    },
                    "fit": field.get('fit', 50),
                    "format": field.get('format', 'text')
                })
            
        except Exception as e:
            print(f"Erro ao extrair campos da página {page_num}: {e}")
        
        return fields
    
    def _detect_fields_opencv(self, img) -> List[Dict[str, Any]]:
        """Detecta campos usando OpenCV"""
        fields = []
        
        try:
            # Converter para escala de cinza
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Aplicar threshold mais agressivo
            _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
            
            # Encontrar contornos
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                # Filtrar contornos muito pequenos
                area = cv2.contourArea(contour)
                if area < 500:  # Área mínima maior
                    continue
                
                # Obter retângulo delimitador
                x, y, w, h = cv2.boundingRect(contour)
                
                # Filtrar por proporção (campos são geralmente retangulares)
                aspect_ratio = w / h
                if aspect_ratio < 0.3 or aspect_ratio > 15:
                    continue
                
                # Filtrar campos muito pequenos
                if w < 20 or h < 10:
                    continue
                
                fields.append({
                    'x': x,
                    'y': y,
                    'width': w,
                    'height': h,
                    'area': area,
                    'fit': min(w, 150)  # Limitar fit
                })
            
            # Remover campos duplicados próximos
            fields = self._remove_duplicate_fields(fields)
            
        except Exception as e:
            print(f"Erro na detecção OpenCV: {e}")
        
        return fields
    
    def _remove_duplicate_fields(self, fields: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove campos duplicados próximos"""
        if not fields:
            return fields
        
        # Ordenar por posição Y, depois X
        fields.sort(key=lambda f: (f['y'], f['x']))
        
        filtered_fields = []
        for field in fields:
            is_duplicate = False
            
            for existing_field in filtered_fields:
                # Calcular distância entre campos
                dx = abs(field['x'] - existing_field['x'])
                dy = abs(field['y'] - existing_field['y'])
                
                # Se estão muito próximos, considerar duplicado
                if dx < 30 and dy < 30:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered_fields.append(field)
        
        return filtered_fields
    
    def _generate_field_key(self, field: Dict[str, Any], page_num: int) -> str:
        """Gera chave do campo baseada nos padrões dos exemplos"""
        
        # Usar o exemplo real como referência
        if page_num == 1:
            return self._get_page1_field_key(field)
        elif page_num == 2:
            return self._get_page2_field_key(field)
        elif page_num == 3:
            return self._get_page3_field_key(field)
        elif page_num == 4:
            return self._get_page4_field_key(field)
        elif page_num == 5:
            return self._get_page5_field_key(field)
        else:
            return "proposal"
    
    def _get_page1_field_key(self, field: Dict[str, Any]) -> str:
        """Mapeia campos da página 1 baseado no exemplo real"""
        y_pos = field['y']
        x_pos = field['x']
        
        # Mapeamento baseado nas coordenadas reais do exemplo
        if y_pos < 50:
            return "proposal"
        elif 60 <= y_pos <= 80:
            if x_pos < 100:
                return "vigencia.dia"
            elif x_pos < 150:
                return "vigencia.mes"
            elif x_pos < 200:
                return "vigencia.ano"
            elif x_pos < 300:
                return "tipo.contrato"
            else:
                return "entidade_nome_abreviacao"
        elif 100 <= y_pos <= 120:
            if x_pos < 200:
                return "tit.nome"
            else:
                return "tit.mae"
        elif 120 <= y_pos <= 140:
            if x_pos < 100:
                return "tit.ddd_celular"
            elif x_pos < 150:
                return "tit.num_celular"
            elif x_pos < 250:
                return "tit.ddd_comercial"
            else:
                return "tit.num_comercial"
        elif 140 <= y_pos <= 160:
            if x_pos < 100:
                return "tit.ddd_telefone"
            elif x_pos < 150:
                return "tit.num_telefone"
            else:
                return "tit.email"
        elif 160 <= y_pos <= 180:
            if x_pos < 100:
                return "tit.nascimento.dia"
            elif x_pos < 150:
                return "tit.nascimento.mes"
            elif x_pos < 200:
                return "tit.nascimento.ano"
            elif x_pos < 250:
                return "tit.sexo"
            else:
                return "tit.estado_civil"
        elif 180 <= y_pos <= 200:
            if x_pos < 200:
                return "tit.naturalidade"
            else:
                return "tit.cns"
        elif 200 <= y_pos <= 220:
            if x_pos < 100:
                return "tit.pasep"
            elif x_pos < 200:
                return "tit.rg_numero"
            else:
                return "tit.rg_emissor"
        elif 220 <= y_pos <= 240:
            if x_pos < 100:
                return "tit.cpf"
            else:
                return "tit.endereco1.cep"
        elif 240 <= y_pos <= 260:
            if x_pos < 300:
                return "tit.endereco1.logradouro"
            else:
                return "tit.endereco1.numero"
        elif 260 <= y_pos <= 280:
            if x_pos < 150:
                return "tit.endereco1.complemento"
            elif x_pos < 250:
                return "tit.endereco1.bairro"
            else:
                return "tit.endereco1.cidade"
        elif 280 <= y_pos <= 300:
            if x_pos < 100:
                return "tit.endereco1.uf"
            else:
                return "tit.endereco1.referencia"
        elif 300 <= y_pos <= 320:
            return "respl.nome"
        elif 320 <= y_pos <= 340:
            if x_pos < 200:
                return "respl.cpf"
            else:
                return "respl.email"
        elif 340 <= y_pos <= 360:
            if x_pos < 200:
                return "respl.ddd_celular"
            else:
                return "respl.num_celular"
        elif 360 <= y_pos <= 380:
            if x_pos < 200:
                return "respl.rg_numero"
            else:
                return "respl.rg_emissor"
        elif 380 <= y_pos <= 400:
            if x_pos < 200:
                return "respl.nascimento.dia"
            elif x_pos < 250:
                return "respl.nascimento.mes"
            else:
                return "respl.nascimento.ano"
        elif 400 <= y_pos <= 420:
            if x_pos < 100:
                return "respl.sexo"
            elif x_pos < 200:
                return "respl.estado_civil"
            else:
                return "respl.parentesco"
        elif 420 <= y_pos <= 440:
            return "dep1.nome"
        elif 440 <= y_pos <= 460:
            if x_pos < 200:
                return "dep1.nascimento.dia"
            elif x_pos < 250:
                return "dep1.nascimento.mes"
            else:
                return "dep1.nascimento.ano"
        elif 460 <= y_pos <= 480:
            if x_pos < 100:
                return "dep1.sexo"
            elif x_pos < 200:
                return "dep1.estado_civil"
            else:
                return "dep1.parentesco"
        elif 480 <= y_pos <= 500:
            return "dep1.cpf"
        else:
            return "proposal"
    
    def _get_page2_field_key(self, field: Dict[str, Any]) -> str:
        """Mapeia campos da página 2"""
        y_pos = field['y']
        x_pos = field['x']
        
        if y_pos < 50:
            return "proposal"
        elif 50 <= y_pos <= 100:
            return "dep1.mae"
        elif 100 <= y_pos <= 150:
            return "dep1.pasep"
        elif 150 <= y_pos <= 200:
            if x_pos < 200:
                return "dep1.cns"
            else:
                return "dep1.dnv"
        elif 200 <= y_pos <= 250:
            return "dep2.nome"
        elif 250 <= y_pos <= 300:
            if x_pos < 200:
                return "dep2.nascimento.dia"
            elif x_pos < 250:
                return "dep2.nascimento.mes"
            else:
                return "dep2.nascimento.ano"
        elif 300 <= y_pos <= 350:
            if x_pos < 100:
                return "dep2.sexo"
            elif x_pos < 200:
                return "dep2.estado_civil"
            else:
                return "dep2.parentesco"
        elif 350 <= y_pos <= 400:
            return "dep2.cpf"
        elif 400 <= y_pos <= 450:
            return "dep2.mae"
        elif 450 <= y_pos <= 500:
            return "dep2.pasep"
        elif 500 <= y_pos <= 550:
            if x_pos < 200:
                return "dep2.cns"
            else:
                return "dep2.dnv"
        else:
            return "proposal"
    
    def _get_page3_field_key(self, field: Dict[str, Any]) -> str:
        """Mapeia campos da página 3"""
        y_pos = field['y']
        x_pos = field['x']
        
        if y_pos < 50:
            return "proposal"
        elif 50 <= y_pos <= 100:
            if x_pos < 200:
                return "dep3.cns"
            else:
                return "dep3.dnv"
        elif 100 <= y_pos <= 150:
            return "dep3.nome"
        elif 150 <= y_pos <= 200:
            if x_pos < 200:
                return "dep3.nascimento.dia"
            elif x_pos < 250:
                return "dep3.nascimento.mes"
            else:
                return "dep3.nascimento.ano"
        elif 200 <= y_pos <= 250:
            if x_pos < 100:
                return "dep3.sexo"
            elif x_pos < 200:
                return "dep3.estado_civil"
            else:
                return "dep3.parentesco"
        elif 250 <= y_pos <= 300:
            return "dep3.cpf"
        elif 300 <= y_pos <= 350:
            return "dep3.mae"
        elif 350 <= y_pos <= 400:
            return "dep3.pasep"
        elif 400 <= y_pos <= 450:
            if x_pos < 200:
                return "dep3.cns"
            else:
                return "dep3.dnv"
        elif 450 <= y_pos <= 500:
            return "dep4.nome"
        elif 500 <= y_pos <= 550:
            if x_pos < 200:
                return "dep4.nascimento.dia"
            elif x_pos < 250:
                return "dep4.nascimento.mes"
            else:
                return "dep4.nascimento.ano"
        elif 550 <= y_pos <= 600:
            if x_pos < 100:
                return "dep4.sexo"
            elif x_pos < 200:
                return "dep4.estado_civil"
            else:
                return "dep4.parentesco"
        elif 600 <= y_pos <= 650:
            return "dep4.cpf"
        elif 650 <= y_pos <= 700:
            return "dep4.mae"
        elif 700 <= y_pos <= 750:
            return "dep4.pasep"
        elif 750 <= y_pos <= 800:
            if x_pos < 200:
                return "dep4.cns"
            else:
                return "dep4.dnv"
        else:
            return "proposal"
    
    def _get_page4_field_key(self, field: Dict[str, Any]) -> str:
        """Mapeia campos da página 4"""
        return "proposal"
    
    def _get_page5_field_key(self, field: Dict[str, Any]) -> str:
        """Mapeia campos da página 5"""
        y_pos = field['y']
        x_pos = field['x']
        
        if y_pos < 50:
            return "proposal"
        elif 50 <= y_pos <= 100:
            if x_pos < 200:
                return "dep5.cns"
            else:
                return "dep5.dnv"
        elif 100 <= y_pos <= 150:
            return "dep5.nome"
        elif 150 <= y_pos <= 200:
            if x_pos < 200:
                return "dep5.nascimento.dia"
            elif x_pos < 250:
                return "dep5.nascimento.mes"
            else:
                return "dep5.nascimento.ano"
        elif 200 <= y_pos <= 250:
            if x_pos < 100:
                return "dep5.sexo"
            elif x_pos < 200:
                return "dep5.estado_civil"
            else:
                return "dep5.parentesco"
        elif 250 <= y_pos <= 300:
            return "dep5.cpf"
        elif 300 <= y_pos <= 350:
            return "dep5.mae"
        elif 350 <= y_pos <= 400:
            return "dep5.pasep"
        elif 400 <= y_pos <= 450:
            if x_pos < 200:
                return "dep5.cns"
            else:
                return "dep5.dnv"
        elif 450 <= y_pos <= 500:
            return "dep6.nome"
        elif 500 <= y_pos <= 550:
            if x_pos < 200:
                return "dep6.nascimento.dia"
            elif x_pos < 250:
                return "dep6.nascimento.mes"
            else:
                return "dep6.nascimento.ano"
        elif 550 <= y_pos <= 600:
            if x_pos < 100:
                return "dep6.sexo"
            elif x_pos < 200:
                return "dep6.estado_civil"
            else:
                return "dep6.parentesco"
        elif 600 <= y_pos <= 650:
            return "dep6.cpf"
        elif 650 <= y_pos <= 700:
            return "dep6.mae"
        elif 700 <= y_pos <= 750:
            return "dep6.pasep"
        elif 750 <= y_pos <= 800:
            if x_pos < 200:
                return "dep6.cns"
            else:
                return "dep6.dnv"
        elif 800 <= y_pos <= 850:
            return "sim"
        elif 850 <= y_pos <= 900:
            if x_pos < 200:
                return "tit.idade"
            elif x_pos < 300:
                return "tit.mensalidade_odonto"
            else:
                return "valor_total_odonto"
        else:
            return "proposal"
    
    def get_field_format(self, field_key: str) -> str:
        """Determina o formato do campo baseado na chave"""
        if 'cpf' in field_key.lower():
            return 'cpf'
        elif 'cnpj' in field_key.lower():
            return 'cnpj'
        elif 'cep' in field_key.lower():
            return 'cep'
        elif 'phone' in field_key.lower() or 'celular' in field_key.lower() or 'telefone' in field_key.lower():
            return 'phone'
        elif 'float' in field_key.lower() or 'valor' in field_key.lower():
            return 'float'
        else:
            return 'text'

if __name__ == "__main__":
    processor = PDFProcessor()
    
    # Testar com o PDF de exemplo
    pdf_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_proposta_odonto.pdf"
    if os.path.exists(pdf_path):
        result = processor.process_pdf(pdf_path)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"Arquivo não encontrado: {pdf_path}")
