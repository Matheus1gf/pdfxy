"""
Sistema Avançado de OCR
Implementa OCR com múltiplas engines (Tesseract, EasyOCR, PaddleOCR)
com extração híbrida e seleção inteligente de resultados
"""

import cv2
import numpy as np
import logging
from typing import Dict, Any, List, Optional, Tuple
import fitz  # PyMuPDF
from PIL import Image
import io
import time
from pathlib import Path
import json

logger = logging.getLogger(__name__)

# Tesseract OCR
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    logger.warning("⚠️ Tesseract não disponível")

# EasyOCR
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    logger.warning("⚠️ EasyOCR não disponível")

# PaddleOCR
try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except ImportError:
    PADDLEOCR_AVAILABLE = False
    logger.warning("⚠️ PaddleOCR não disponível")

class AdvancedOCREngine:
    """Engine OCR avançado com múltiplas bibliotecas"""
    
    def __init__(self):
        self.tesseract_available = TESSERACT_AVAILABLE
        self.easyocr_available = EASYOCR_AVAILABLE
        self.paddleocr_available = PADDLEOCR_AVAILABLE
        
        # Inicializar engines
        self.easyocr_reader = None
        self.paddleocr_reader = None
        
        if self.easyocr_available:
            try:
                logger.info("🔧 Inicializando EasyOCR...")
                self.easyocr_reader = easyocr.Reader(['pt', 'en'], gpu=False)
                logger.info("✅ EasyOCR inicializado com sucesso")
            except Exception as e:
                logger.error(f"❌ Erro ao inicializar EasyOCR: {e}")
                self.easyocr_available = False
        
        if self.paddleocr_available:
            try:
                logger.info("🔧 Inicializando PaddleOCR...")
                self.paddleocr_reader = PaddleOCR(use_angle_cls=True, lang='pt', use_gpu=False)
                logger.info("✅ PaddleOCR inicializado com sucesso")
            except Exception as e:
                logger.error(f"❌ Erro ao inicializar PaddleOCR: {e}")
                self.paddleocr_available = False
        
        logger.info(f"📊 Engines disponíveis: Tesseract={self.tesseract_available}, "
                   f"EasyOCR={self.easyocr_available}, PaddleOCR={self.paddleocr_available}")
    
    def extract_with_tesseract(self, image: np.ndarray, config: Optional[str] = None) -> List[Dict[str, Any]]:
        """Extrai texto usando Tesseract OCR"""
        if not self.tesseract_available:
            return []
        
        try:
            if config is None:
                # Configuração otimizada para formulários
                config = r'--oem 3 --psm 6 -l por+eng'
            
            # Extrair texto com coordenadas
            data = pytesseract.image_to_data(
                image, 
                config=config, 
                output_type=pytesseract.Output.DICT,
                lang='por+eng'
            )
            
            results = []
            for i in range(len(data['text'])):
                text = data['text'][i].strip()
                conf = int(data['conf'][i])
                
                if text and conf > 30:  # Confiança mínima de 30%
                    results.append({
                        'text': text,
                        'confidence': conf / 100.0,
                        'bbox': [
                            int(data['left'][i]),
                            int(data['top'][i]),
                            int(data['left'][i] + data['width'][i]),
                            int(data['top'][i] + data['height'][i])
                        ],
                        'engine': 'tesseract',
                        'level': int(data['level'][i]),
                        'page_num': int(data['page_num'][i])
                    })
            
            logger.info(f"✅ Tesseract extraiu {len(results)} elementos")
            return results
            
        except Exception as e:
            logger.error(f"❌ Erro no Tesseract OCR: {e}")
            return []
    
    def extract_with_easyocr(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Extrai texto usando EasyOCR"""
        if not self.easyocr_available or self.easyocr_reader is None:
            return []
        
        try:
            results = self.easyocr_reader.readtext(image)
            
            extracted = []
            for (bbox, text, confidence) in results:
                if confidence > 0.3:  # Confiança mínima
                    # Converter bbox para formato [x1, y1, x2, y2]
                    x_coords = [point[0] for point in bbox]
                    y_coords = [point[1] for point in bbox]
                    x1, x2 = int(min(x_coords)), int(max(x_coords))
                    y1, y2 = int(min(y_coords)), int(max(y_coords))
                    
                    extracted.append({
                        'text': text.strip(),
                        'confidence': float(confidence),
                        'bbox': [x1, y1, x2, y2],
                        'engine': 'easyocr'
                    })
            
            logger.info(f"✅ EasyOCR extraiu {len(extracted)} elementos")
            return extracted
            
        except Exception as e:
            logger.error(f"❌ Erro no EasyOCR: {e}")
            return []
    
    def extract_with_paddleocr(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Extrai texto usando PaddleOCR"""
        if not self.paddleocr_available or self.paddleocr_reader is None:
            return []
        
        try:
            results = self.paddleocr_reader.ocr(image, cls=True)
            
            extracted = []
            if results and results[0]:
                for line in results[0]:
                    if line and len(line) >= 2:
                        bbox, (text, confidence) = line
                        if confidence > 0.3:  # Confiança mínima
                            # Converter bbox para formato [x1, y1, x2, y2]
                            x_coords = [point[0] for point in bbox]
                            y_coords = [point[1] for point in bbox]
                            x1, x2 = int(min(x_coords)), int(max(x_coords))
                            y1, y2 = int(min(y_coords)), int(max(y_coords))
                            
                            extracted.append({
                                'text': text.strip(),
                                'confidence': float(confidence),
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'engine': 'paddleocr'
                            })
            
            logger.info(f"✅ PaddleOCR extraiu {len(extracted)} elementos")
            return extracted
            
        except Exception as e:
            logger.error(f"❌ Erro no PaddleOCR: {e}")
            return []
    
    def extract_hybrid(self, image: np.ndarray, 
                      engines: Optional[List[str]] = None,
                      combine_strategy: str = 'confidence') -> Dict[str, Any]:
        """Extrai texto usando múltiplas engines e combina resultados"""
        
        if engines is None:
            engines = []
            if self.tesseract_available:
                engines.append('tesseract')
            if self.easyocr_available:
                engines.append('easyocr')
            if self.paddleocr_available:
                engines.append('paddleocr')
        
        all_results = {}
        extraction_times = {}
        
        # Extrair com cada engine
        if 'tesseract' in engines:
            start_time = time.time()
            all_results['tesseract'] = self.extract_with_tesseract(image)
            extraction_times['tesseract'] = time.time() - start_time
        
        if 'easyocr' in engines:
            start_time = time.time()
            all_results['easyocr'] = self.extract_with_easyocr(image)
            extraction_times['easyocr'] = time.time() - start_time
        
        if 'paddleocr' in engines:
            start_time = time.time()
            all_results['paddleocr'] = self.extract_with_paddleocr(image)
            extraction_times['paddleocr'] = time.time() - start_time
        
        # Combinar resultados
        combined_results = self._combine_results(all_results, combine_strategy)
        
        return {
            'success': True,
            'engines_used': engines,
            'individual_results': all_results,
            'combined_results': combined_results,
            'extraction_times': extraction_times,
            'total_elements': len(combined_results),
            'statistics': self._calculate_statistics(all_results, combined_results)
        }
    
    def _combine_results(self, all_results: Dict[str, List[Dict]], 
                        strategy: str = 'confidence') -> List[Dict]:
        """Combina resultados de múltiplas engines"""
        
        if strategy == 'confidence':
            # Estratégia: selecionar elemento com maior confiança para cada posição
            combined = []
            
            # Agrupar elementos por posição espacial
            all_elements = []
            for engine, results in all_results.items():
                for result in results:
                    all_elements.append({
                        **result,
                        'source_engine': engine
                    })
            
            # Agrupar elementos sobrepostos
            grouped = self._group_overlapping_elements(all_elements)
            
            # Para cada grupo, selecionar o melhor elemento
            for group in grouped:
                if not group:
                    continue
                
                # Selecionar elemento com maior confiança
                best = max(group, key=lambda x: x['confidence'])
                combined.append({
                    'text': best['text'],
                    'confidence': best['confidence'],
                    'bbox': best['bbox'],
                    'engine': best['source_engine'],
                    'engines_agreed': len(set(e['source_engine'] for e in group)),
                    'alternative_texts': [
                        {'text': e['text'], 'confidence': e['confidence'], 'engine': e['source_engine']}
                        for e in group if e['text'] != best['text']
                    ]
                })
            
            return combined
        
        elif strategy == 'union':
            # Estratégia: união de todos os elementos únicos
            combined = []
            seen_texts = set()
            
            for engine, results in all_results.items():
                for result in results:
                    text_key = (result['text'], tuple(result['bbox']))
                    if text_key not in seen_texts:
                        seen_texts.add(text_key)
                        combined.append({
                            **result,
                            'source_engine': engine
                        })
            
            return combined
        
        else:
            # Estratégia padrão: união simples
            combined = []
            for engine, results in all_results.items():
                for result in results:
                    combined.append({
                        **result,
                        'source_engine': engine
                    })
            
            return combined
    
    def _group_overlapping_elements(self, elements: List[Dict], 
                                   overlap_threshold: float = 0.5) -> List[List[Dict]]:
        """Agrupa elementos que se sobrepõem espacialmente"""
        
        groups = []
        used = set()
        
        for i, elem1 in enumerate(elements):
            if i in used:
                continue
            
            group = [elem1]
            used.add(i)
            
            for j, elem2 in enumerate(elements):
                if j in used or i == j:
                    continue
                
                overlap = self._calculate_bbox_overlap(elem1['bbox'], elem2['bbox'])
                if overlap > overlap_threshold:
                    group.append(elem2)
                    used.add(j)
            
            groups.append(group)
        
        return groups
    
    def _calculate_bbox_overlap(self, bbox1: List[int], bbox2: List[int]) -> float:
        """Calcula sobreposição entre dois bounding boxes"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calcular interseção
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_statistics(self, individual_results: Dict[str, List[Dict]], 
                            combined_results: List[Dict]) -> Dict[str, Any]:
        """Calcula estatísticas sobre os resultados"""
        
        stats = {
            'total_elements_by_engine': {
                engine: len(results) 
                for engine, results in individual_results.items()
            },
            'average_confidence_by_engine': {},
            'total_unique_texts': len(set(e['text'] for e in combined_results)),
            'average_confidence': 0.0
        }
        
        # Calcular confiança média por engine
        for engine, results in individual_results.items():
            if results:
                avg_conf = sum(e['confidence'] for e in results) / len(results)
                stats['average_confidence_by_engine'][engine] = avg_conf
        
        # Calcular confiança média geral
        if combined_results:
            stats['average_confidence'] = sum(e['confidence'] for e in combined_results) / len(combined_results)
        
        return stats
    
    def extract_from_pdf(self, pdf_path: str, 
                        page_numbers: Optional[List[int]] = None,
                        engines: Optional[List[str]] = None,
                        combine_strategy: str = 'confidence') -> Dict[str, Any]:
        """Extrai texto de um PDF usando múltiplas engines"""
        
        try:
            logger.info(f"📄 Extraindo texto do PDF: {pdf_path}")
            
            doc = fitz.open(pdf_path)
            total_pages = len(doc)
            
            if page_numbers is None:
                page_numbers = list(range(total_pages))
            
            all_page_results = []
            
            for page_num in page_numbers:
                if page_num >= total_pages:
                    continue
                
                logger.info(f"🔄 Processando página {page_num + 1}/{total_pages}")
                
                page = doc[page_num]
                
                # Converter página para imagem com alta resolução
                mat = fitz.Matrix(2.0, 2.0)  # 2x zoom
                pix = page.get_pixmap(matrix=mat)
                img_data = pix.tobytes("png")
                
                # Converter para OpenCV
                nparr = np.frombuffer(img_data, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                # Extrair texto
                page_result = self.extract_hybrid(image, engines, combine_strategy)
                page_result['page_number'] = page_num + 1
                all_page_results.append(page_result)
            
            doc.close()
            
            # Consolidar resultados de todas as páginas
            consolidated = self._consolidate_page_results(all_page_results)
            
            return {
                'success': True,
                'pdf_path': pdf_path,
                'total_pages': total_pages,
                'pages_processed': len(page_numbers),
                'page_results': all_page_results,
                'consolidated_results': consolidated,
                'total_extraction_time': sum(
                    sum(r['extraction_times'].values()) 
                    for r in all_page_results
                )
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na extração do PDF: {e}")
            return {
                'success': False,
                'error': str(e),
                'pdf_path': pdf_path
            }
    
    def _consolidate_page_results(self, page_results: List[Dict]) -> Dict[str, Any]:
        """Consolida resultados de múltiplas páginas"""
        
        all_elements = []
        total_by_engine = {}
        total_time_by_engine = {}
        
        for page_result in page_results:
            combined = page_result.get('combined_results', [])
            all_elements.extend(combined)
            
            # Estatísticas por engine
            for engine, count in page_result.get('statistics', {}).get('total_elements_by_engine', {}).items():
                total_by_engine[engine] = total_by_engine.get(engine, 0) + count
            
            for engine, time_taken in page_result.get('extraction_times', {}).items():
                total_time_by_engine[engine] = total_time_by_engine.get(engine, 0.0) + time_taken
        
        return {
            'total_elements': len(all_elements),
            'total_by_engine': total_by_engine,
            'total_time_by_engine': total_time_by_engine,
            'all_elements': all_elements,
            'average_confidence': sum(e['confidence'] for e in all_elements) / len(all_elements) if all_elements else 0.0
        }

# Função de conveniência
def extract_text_advanced(image: np.ndarray, engines: Optional[List[str]] = None) -> Dict[str, Any]:
    """Função de conveniência para extração avançada"""
    engine = AdvancedOCREngine()
    return engine.extract_hybrid(image, engines)

def extract_text_from_pdf(pdf_path: str, page_numbers: Optional[List[int]] = None) -> Dict[str, Any]:
    """Função de conveniência para extração de PDF"""
    engine = AdvancedOCREngine()
    return engine.extract_from_pdf(pdf_path, page_numbers)

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando sistema de OCR avançado...")
    
    engine = AdvancedOCREngine()
    
    print(f"✅ Tesseract disponível: {engine.tesseract_available}")
    print(f"✅ EasyOCR disponível: {engine.easyocr_available}")
    print(f"✅ PaddleOCR disponível: {engine.paddleocr_available}")
