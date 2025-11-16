#!/usr/bin/env python3
"""
Análise Completa dos Exemplos
Analisa todos os PDFs e JSONs da pasta exemplos para entender os padrões reais
"""

import json
import os
import fitz  # PyMuPDF
import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter
import re
# import matplotlib.pyplot as plt  # Removido para evitar dependência
from typing import Dict, List, Any, Tuple

class ExampleAnalyzer:
    """Analisador de exemplos"""
    
    def __init__(self):
        self.examples_dir = Path("exemplos")
        self.analysis_results = {
            'field_types': Counter(),
            'field_positions': defaultdict(list),
            'field_patterns': defaultdict(list),
            'coordinate_ranges': defaultdict(list),
            'page_structures': defaultdict(list),
            'field_formats': Counter(),
            'visual_patterns': defaultdict(list)
        }
    
    def analyze_all_examples(self):
        """Analisa todos os exemplos"""
        print("🔍 Iniciando análise completa dos exemplos...")
        
        json_files = list(self.examples_dir.glob("*.json"))
        print(f"📚 Encontrados {len(json_files)} arquivos JSON")
        
        for json_file in json_files:
            print(f"📄 Analisando {json_file.name}...")
            self._analyze_json_file(json_file)
        
        # Analisar alguns PDFs para entender estrutura visual
        pdf_files = list(self.examples_dir.glob("*.pdf"))[:5]  # Primeiros 5 PDFs
        for pdf_file in pdf_files:
            print(f"📄 Analisando estrutura visual de {pdf_file.name}...")
            self._analyze_pdf_structure(pdf_file)
        
        self._generate_analysis_report()
    
    def _analyze_json_file(self, json_file: Path):
        """Analisa um arquivo JSON"""
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Analisar estrutura geral
            num_pages = data.get('numpages', 0)
            pages = data.get('pages', [])
            
            for page in pages:
                page_num = page.get('page', 0)
                elements = page.get('elements', [])
                
                # Analisar elementos da página
                for element in elements:
                    self._analyze_element(element, json_file.stem, page_num)
        
        except Exception as e:
            print(f"❌ Erro ao analisar {json_file}: {e}")
    
    def _analyze_element(self, element: Dict, source: str, page_num: int):
        """Analisa um elemento"""
        key = element.get('key', '')
        point = element.get('point', {})
        x = point.get('X', 0)
        y = point.get('Y', 0)
        fit = element.get('fit', 0)
        format_type = element.get('format', '')
        color = element.get('color', {})
        
        # Contar tipos de campos
        self.analysis_results['field_types'][key] += 1
        
        # Armazenar posições
        self.analysis_results['field_positions'][key].append({
            'x': x, 'y': y, 'source': source, 'page': page_num
        })
        
        # Armazenar padrões
        self.analysis_results['field_patterns'][key].append({
            'x': x, 'y': y, 'fit': fit, 'format': format_type, 'color': color
        })
        
        # Armazenar formatos
        if format_type:
            self.analysis_results['field_formats'][format_type] += 1
        
        # Armazenar estruturas de página
        self.analysis_results['page_structures'][page_num].append({
            'key': key, 'x': x, 'y': y
        })
    
    def _analyze_pdf_structure(self, pdf_file: Path):
        """Analisa estrutura visual de um PDF"""
        try:
            doc = fitz.open(pdf_file)
            
            for page_num in range(min(3, len(doc))):  # Primeiras 3 páginas
                page = doc[page_num]
                
                # Extrair texto com posições
                text_elements = self._extract_text_elements(page)
                
                # Extrair elementos visuais
                visual_elements = self._extract_visual_elements(page)
                
                # Armazenar padrões visuais
                self.analysis_results['visual_patterns'][f"{pdf_file.stem}_page_{page_num}"] = {
                    'text_elements': text_elements,
                    'visual_elements': visual_elements
                }
            
            doc.close()
        
        except Exception as e:
            print(f"❌ Erro ao analisar PDF {pdf_file}: {e}")
    
    def _extract_text_elements(self, page: fitz.Page) -> List[Dict]:
        """Extrai elementos de texto"""
        text_elements = []
        
        try:
            text_dict = page.get_text("dict")
            
            for block in text_dict["blocks"]:
                if "lines" in block:
                    for line in block["lines"]:
                        for span in line["spans"]:
                            text = span["text"].strip()
                            if text:
                                bbox = span["bbox"]
                                text_elements.append({
                                    'text': text,
                                    'x': bbox[0],
                                    'y': bbox[1],
                                    'width': bbox[2] - bbox[0],
                                    'height': bbox[3] - bbox[1],
                                    'font_size': span["size"],
                                    'font': span["font"]
                                })
            
            return text_elements
        
        except Exception as e:
            print(f"❌ Erro ao extrair texto: {e}")
            return []
    
    def _extract_visual_elements(self, page: fitz.Page) -> List[Dict]:
        """Extrai elementos visuais"""
        visual_elements = []
        
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_data = pix.tobytes("png")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            
            # Detectar linhas horizontais
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
            lines = cv2.HoughLinesP(thresh, 1, np.pi/180, threshold=50, 
                                   minLineLength=50, maxLineGap=10)
            
            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    
                    if abs(y2 - y1) < 5:  # Linha horizontal
                        x = min(x1, x2)
                        y = min(y1, y2)
                        w = abs(x2 - x1)
                        h = 15
                        
                        if 50 < w < 300 and 8 < h < 30:
                            visual_elements.append({
                                'type': 'horizontal_line',
                                'x': float(x),
                                'y': float(y),
                                'width': float(w),
                                'height': float(h)
                            })
            
            # Detectar retângulos pequenos (checkboxes)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                if 30 < area < 400:
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / h if h > 0 else 0
                    
                    if 0.8 < aspect_ratio < 1.2 and 6 < w < 20 and 6 < h < 20:
                        visual_elements.append({
                            'type': 'checkbox',
                            'x': float(x),
                            'y': float(y),
                            'width': float(w),
                            'height': float(h)
                        })
            
            return visual_elements
        
        except Exception as e:
            print(f"❌ Erro ao extrair elementos visuais: {e}")
            return []
    
    def _generate_analysis_report(self):
        """Gera relatório de análise"""
        print("\n" + "="*80)
        print("📊 RELATÓRIO DE ANÁLISE DOS EXEMPLOS")
        print("="*80)
        
        # 1. Tipos de campos mais comuns
        print("\n🎯 TIPOS DE CAMPOS MAIS COMUNS:")
        print("-" * 40)
        for field_type, count in self.analysis_results['field_types'].most_common(20):
            print(f"{field_type:30} | {count:3} ocorrências")
        
        # 2. Formatos de campos
        print("\n📝 FORMATOS DE CAMPOS:")
        print("-" * 40)
        for format_type, count in self.analysis_results['field_formats'].most_common():
            print(f"{format_type:20} | {count:3} ocorrências")
        
        # 3. Análise de posições
        print("\n📍 ANÁLISE DE POSIÇÕES:")
        print("-" * 40)
        for field_type, positions in list(self.analysis_results['field_positions'].items())[:10]:
            if positions:
                x_coords = [p['x'] for p in positions]
                y_coords = [p['y'] for p in positions]
                print(f"{field_type:30} | X: {min(x_coords):3}-{max(x_coords):3} | Y: {min(y_coords):3}-{max(y_coords):3}")
        
        # 4. Padrões de estrutura
        print("\n🏗️ PADRÕES DE ESTRUTURA:")
        print("-" * 40)
        for page_num, elements in list(self.analysis_results['page_structures'].items())[:5]:
            print(f"Página {page_num}: {len(elements)} elementos")
        
        # 5. Salvar análise detalhada
        self._save_detailed_analysis()
    
    def _save_detailed_analysis(self):
        """Salva análise detalhada"""
        analysis_file = "analysis_results.json"
        
        # Converter para JSON serializable
        json_data = {}
        for key, value in self.analysis_results.items():
            if isinstance(value, Counter):
                json_data[key] = dict(value)
            elif isinstance(value, defaultdict):
                json_data[key] = dict(value)
            else:
                json_data[key] = value
        
        with open(analysis_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Análise detalhada salva em: {analysis_file}")

if __name__ == "__main__":
    analyzer = ExampleAnalyzer()
    analyzer.analyze_all_examples()
