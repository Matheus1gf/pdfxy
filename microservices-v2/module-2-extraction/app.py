"""
Módulo II: Extração (Visão Computacional)
Responsabilidade: Localização de campos (Coordenadas X, Y) e extração de texto/valores
Tecnologia: OCR, Modelos Orientados a Layout (LayoutLM/Donut), Modelos de Detecção de Objetos
Funcionalidades: Detecção de campos e rótulos, extração de texto contextual
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import logging
from pathlib import Path
import asyncio
from typing import Dict, Any, List, Optional, Tuple
import json
from datetime import datetime
import numpy as np
import cv2
import fitz  # PyMuPDF
import pdfplumber
from PIL import Image
import io
import time
import os

# OCR Libraries - Importar módulo avançado
from advanced_ocr import AdvancedOCREngine, extract_text_advanced, extract_text_from_pdf

# Verificar disponibilidade
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False

try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except ImportError:
    PADDLEOCR_AVAILABLE = False

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="PDFXY - Módulo II: Extração (Visão Computacional)",
    description="Localização de campos e extração de texto/valores",
    version="2.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AdvancedOCRExtractor:
    """Extrator OCR avançado com múltiplas engines - Wrapper para compatibilidade"""
    
    def __init__(self):
        self.ocr_engine = AdvancedOCREngine()
        self.tesseract_available = TESSERACT_AVAILABLE
        self.easyocr_available = EASYOCR_AVAILABLE
        self.paddleocr_available = PADDLEOCR_AVAILABLE
    
    def extract_text_tesseract(self, image: np.ndarray) -> List[Dict]:
        """Extrai texto usando Tesseract OCR"""
        return self.ocr_engine.extract_with_tesseract(image)
    
    def extract_text_easyocr(self, image: np.ndarray) -> List[Dict]:
        """Extrai texto usando EasyOCR"""
        return self.ocr_engine.extract_with_easyocr(image)
    
    def extract_text_paddleocr(self, image: np.ndarray) -> List[Dict]:
        """Extrai texto usando PaddleOCR"""
        return self.ocr_engine.extract_with_paddleocr(image)
    
    def extract_hybrid(self, image: np.ndarray, engines: Optional[List[str]] = None) -> Dict[str, Any]:
        """Extrai texto usando múltiplas engines"""
        return self.ocr_engine.extract_hybrid(image, engines)

class FieldDetector:
    """Detector de campos usando visão computacional"""
    
    def __init__(self):
        self.min_field_area = 100
        self.max_field_area = 10000
        self.min_aspect_ratio = 0.1
        self.max_aspect_ratio = 10.0
    
    def detect_form_fields(self, image: np.ndarray) -> List[Dict]:
        """Detecta campos de formulário usando OpenCV"""
        try:
            # Converter para escala de cinza
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Aplicar threshold adaptativo
            thresh = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
            )
            
            # Encontrar contornos
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            fields = []
            for i, contour in enumerate(contours):
                # Calcular área e proporção
                area = cv2.contourArea(contour)
                if self.min_field_area < area < self.max_field_area:
                    # Obter bounding box
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / h if h > 0 else 0
                    
                    if self.min_aspect_ratio < aspect_ratio < self.max_aspect_ratio:
                        # Classificar tipo de campo baseado na forma
                        field_type = self._classify_field_type(contour, w, h)
                        
                        fields.append({
                            'id': f'field_{i}',
                            'bbox': [x, y, x + w, y + h],
                            'area': area,
                            'aspect_ratio': aspect_ratio,
                            'field_type': field_type,
                            'confidence': min(area / 1000, 1.0)  # Confiança baseada na área
                        })
            
            return fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de campos: {e}")
            return []
    
    def _classify_field_type(self, contour, width: int, height: int) -> str:
        """Classifica o tipo de campo baseado na forma"""
        try:
            # Calcular características da forma
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            
            if perimeter == 0:
                return "unknown"
            
            # Circularidade
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            
            # Proporção largura/altura
            aspect_ratio = width / height if height > 0 else 0
            
            # Classificar baseado nas características
            if circularity > 0.7:
                return "checkbox"
            elif aspect_ratio > 3:
                return "text_field"
            elif aspect_ratio < 0.5 and height > 50:
                return "signature_field"
            else:
                return "text_field"
                
        except Exception as e:
            logger.error(f"❌ Erro na classificação de campo: {e}")
            return "unknown"

class DocumentExtractor:
    """Extrator principal de documentos"""
    
    def __init__(self):
        self.ocr_extractor = AdvancedOCRExtractor()
        self.field_detector = FieldDetector()
    
    def extract_from_pdf(self, pdf_content: bytes) -> Dict[str, Any]:
        """Extrai campos e texto de um PDF"""
        try:
            # Converter PDF para imagem
            doc = fitz.open(stream=pdf_content, filetype="pdf")
            num_pages = len(doc)
            
            all_combined_results = []
            all_ocr_results = []
            all_fields = []
            
            # Processar todas as páginas
            for page_num in range(num_pages):
                page = doc[page_num]
                
                # Converter para imagem com alta resolução
                mat = fitz.Matrix(2.0, 2.0)  # 2x zoom para melhor qualidade
                pix = page.get_pixmap(matrix=mat)
                img_data = pix.tobytes("png")
                
                # Converter para OpenCV
                image = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
                
                # Extrair texto com múltiplas engines OCR
                ocr_results = []
                ocr_results.extend(self.ocr_extractor.extract_text_tesseract(image))
                ocr_results.extend(self.ocr_extractor.extract_text_easyocr(image))
                ocr_results.extend(self.ocr_extractor.extract_text_paddleocr(image))
                
                # Adicionar número da página aos resultados OCR
                for ocr_result in ocr_results:
                    ocr_result['page'] = page_num + 1
                
                # Detectar campos
                fields = self.field_detector.detect_form_fields(image)
                
                # Adicionar número da página aos campos
                for field in fields:
                    field['page'] = page_num + 1
                
                # Combinar resultados OCR com campos detectados
                combined_results = self._combine_ocr_and_fields(ocr_results, fields)
                
                # Adicionar número da página aos resultados combinados
                for result in combined_results:
                    result['page'] = page_num + 1
                
                all_combined_results.extend(combined_results)
                all_ocr_results.extend(ocr_results)
                all_fields.extend(fields)
            
            doc.close()
            
            return {
                "success": True,
                "num_pages": num_pages,
                "total_fields": len(all_fields),
                "total_text_elements": len(all_ocr_results),
                "combined_results": all_combined_results,
                "ocr_results": all_ocr_results,
                "detected_fields": all_fields
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na extração do PDF: {e}")
            return {
                "success": False,
                "error": str(e),
                "total_fields": 0,
                "total_text_elements": 0,
                "combined_results": [],
                "ocr_results": [],
                "detected_fields": []
            }
    
    def _combine_ocr_and_fields(self, ocr_results: List[Dict], fields: List[Dict]) -> List[Dict]:
        """Combina resultados OCR com campos detectados"""
        combined = []
        
        for field in fields:
            field_bbox = field['bbox']
            
            # Encontrar textos próximos ao campo (aumentar raio de busca)
            nearby_texts = []
            for ocr_result in ocr_results:
                text_bbox = ocr_result['bbox']
                
                # Calcular sobreposição e distância
                overlap = self._calculate_overlap(field_bbox, text_bbox)
                # Reduzir threshold de sobreposição e considerar textos próximos também
                if overlap > 0.05 or self._is_nearby(field_bbox, text_bbox, max_distance=50):
                    nearby_texts.append({
                        'text': ocr_result['text'],
                        'confidence': ocr_result['confidence'],
                        'engine': ocr_result['engine'],
                        'overlap': overlap,
                        'distance': self._calculate_distance(field_bbox, text_bbox)
                    })
            
            # Obter melhor texto (agora considera textos próximos também)
            best_text = self._get_best_text(nearby_texts)
            
            # Combinar todos os textos próximos para formar texto completo
            combined_text = self._combine_nearby_texts(nearby_texts, field_bbox)
            
            # Usar texto combinado se for mais completo que o best_text
            final_text = combined_text if len(combined_text) > len(best_text.get('text', '')) else best_text.get('text', '')
            
            # Criar resultado combinado
            combined_result = {
                'field_id': field['id'],
                'field_bbox': field_bbox,
                'field_type': field['field_type'],
                'field_confidence': field['confidence'],
                'nearby_texts': nearby_texts,
                'best_text': best_text,
                'text': final_text,
                'value': final_text,  # Adicionar value também
                'point': {'X': field_bbox[0], 'Y': field_bbox[1]} if field_bbox and len(field_bbox) >= 2 else {'X': 0, 'Y': 0}
            }
            
            combined.append(combined_result)
        
        # Se não temos campos detectados, usar apenas resultados OCR
        if not fields and ocr_results:
            for ocr_result in ocr_results:
                bbox = ocr_result.get('bbox', [])
                combined_result = {
                    'text': ocr_result.get('text', ''),
                    'point': {'X': bbox[0], 'Y': bbox[1]} if bbox and len(bbox) >= 2 else {'X': 0, 'Y': 0},
                    'confidence': ocr_result.get('confidence', 0),
                    'engine': ocr_result.get('engine', 'unknown'),
                    'bbox': bbox
                }
                combined.append(combined_result)
        
        return combined
    
    def _calculate_overlap(self, bbox1: List[int], bbox2: List[int]) -> float:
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
    
    def _get_best_text(self, texts: List[Dict]) -> Dict:
        """Seleciona o melhor texto baseado na confiança e sobreposição"""
        if not texts:
            return {'text': '', 'confidence': 0.0, 'engine': 'none'}
        
        # Ordenar por score combinado (confiança * sobreposição)
        # Considerar também textos com maior comprimento
        for text in texts:
            text['score'] = text['confidence'] * (text.get('overlap', 0) + 0.1) * (1 + len(text['text']) / 100)
        
        texts.sort(key=lambda x: x.get('score', 0), reverse=True)
        return texts[0] if texts else {'text': '', 'confidence': 0.0, 'engine': 'none'}
    
    def _is_nearby(self, bbox1: List[int], bbox2: List[int], max_distance: int = 50) -> bool:
        """Verifica se dois bboxes estão próximos"""
        try:
            # Calcular centro de cada bbox
            center1_x = (bbox1[0] + bbox1[2]) / 2 if len(bbox1) >= 4 else bbox1[0]
            center1_y = (bbox1[1] + bbox1[3]) / 2 if len(bbox1) >= 4 else bbox1[1]
            center2_x = (bbox2[0] + bbox2[2]) / 2 if len(bbox2) >= 4 else bbox2[0]
            center2_y = (bbox2[1] + bbox2[3]) / 2 if len(bbox2) >= 4 else bbox2[1]
            
            # Calcular distância euclidiana
            distance = ((center1_x - center2_x) ** 2 + (center1_y - center2_y) ** 2) ** 0.5
            return distance <= max_distance
        except:
            return False
    
    def _calculate_distance(self, bbox1: List[int], bbox2: List[int]) -> float:
        """Calcula distância entre dois bboxes"""
        try:
            center1_x = (bbox1[0] + bbox1[2]) / 2 if len(bbox1) >= 4 else bbox1[0]
            center1_y = (bbox1[1] + bbox1[3]) / 2 if len(bbox1) >= 4 else bbox1[1]
            center2_x = (bbox2[0] + bbox2[2]) / 2 if len(bbox2) >= 4 else bbox2[0]
            center2_y = (bbox2[1] + bbox2[3]) / 2 if len(bbox2) >= 4 else bbox2[1]
            
            return ((center1_x - center2_x) ** 2 + (center1_y - center2_y) ** 2) ** 0.5
        except:
            return float('inf')
    
    def _combine_nearby_texts(self, nearby_texts: List[Dict], field_bbox: List[int]) -> str:
        """Combina textos próximos para formar texto completo"""
        if not nearby_texts:
            return ""
        
        # Ordenar por distância ao campo
        sorted_texts = sorted(nearby_texts, key=lambda x: x.get('distance', float('inf')))
        
        # Combinar textos próximos (dentro de 30 pixels)
        combined_parts = []
        for text_info in sorted_texts[:5]:  # Limitar a 5 textos mais próximos
            text = text_info.get('text', '').strip()
            if text and len(text) > 1:  # Ignorar textos muito curtos (provavelmente fragmentos)
                combined_parts.append(text)
        
        # Juntar textos, removendo duplicatas
        combined = " ".join(combined_parts)
        
        # Limpar texto (remover espaços múltiplos)
        combined = " ".join(combined.split())
        
        return combined

# Importar LayoutLM e Donut
try:
    from layoutlm_extractor import LayoutLMExtractor, LayoutLMAnalyzer
    LAYOUTLM_AVAILABLE = True
except (ImportError, Exception) as e:
    logger.warning(f"⚠️ LayoutLM não disponível: {e}")
    LAYOUTLM_AVAILABLE = False
    LayoutLMExtractor = None
    LayoutLMAnalyzer = None

try:
    from donut_extractor import DonutExtractor, DonutAnalyzer
    DONUT_AVAILABLE = True
except ImportError:
    DONUT_AVAILABLE = False

try:
    from object_detector import ObjectDetector, FieldLabelDetector
    OBJECT_DETECTION_AVAILABLE = True
except (ImportError, Exception) as e:
    logger.warning(f"⚠️ Detecção de objetos não disponível: {e}")
    OBJECT_DETECTION_AVAILABLE = False
    ObjectDetector = None
    FieldLabelDetector = None

try:
    from precise_coordinates import BoundingBox, BoundingBoxManager, CoordinateSystem, match_boxes_by_iou, validate_bbox, calculate_iou_matrix
    COORDINATE_SYSTEM_AVAILABLE = True
except (ImportError, Exception) as e:
    logger.warning(f"⚠️ Sistema de coordenadas não disponível: {e}")
    COORDINATE_SYSTEM_AVAILABLE = False
    BoundingBox = None
    BoundingBoxManager = None
    CoordinateSystem = None
    match_boxes_by_iou = None
    validate_bbox = None
    calculate_iou_matrix = None

try:
    from contextual_extraction import ContextualExtractor
    CONTEXTUAL_EXTRACTION_AVAILABLE = True
except (ImportError, Exception) as e:
    logger.warning(f"⚠️ Extração contextual não disponível: {e}")
    CONTEXTUAL_EXTRACTION_AVAILABLE = False
    ContextualExtractor = None

try:
    from field_type_detector import FieldTypeDetector
    FIELD_TYPE_DETECTION_AVAILABLE = True
except (ImportError, Exception) as e:
    logger.warning(f"⚠️ Detecção de tipos de campo não disponível: {e}")
    FIELD_TYPE_DETECTION_AVAILABLE = False
    FieldTypeDetector = None

# Instanciar extratores
document_extractor = DocumentExtractor()

# Instanciar LayoutLM se disponível
if LAYOUTLM_AVAILABLE:
    try:
        layoutlm_extractor = LayoutLMExtractor()
        layoutlm_analyzer = LayoutLMAnalyzer()
    except Exception as e:
        logger.warning(f"⚠️ Erro ao inicializar LayoutLM: {e}")
        layoutlm_extractor = None
        layoutlm_analyzer = None
else:
    layoutlm_extractor = None
    layoutlm_analyzer = None

# Instanciar Donut se disponível
if DONUT_AVAILABLE:
    try:
        donut_extractor = DonutExtractor()
        donut_analyzer = DonutAnalyzer()
    except Exception as e:
        logger.warning(f"⚠️ Erro ao inicializar Donut: {e}")
        donut_extractor = None
        donut_analyzer = None
else:
    donut_extractor = None
    donut_analyzer = None

# Instanciar detector de objetos se disponível
if OBJECT_DETECTION_AVAILABLE:
    try:
        object_detector = ObjectDetector()
        field_label_detector = FieldLabelDetector()
    except Exception as e:
        logger.warning(f"⚠️ Erro ao inicializar detector de objetos: {e}")
        object_detector = None
        field_label_detector = None
else:
    object_detector = None
    field_label_detector = None

# Instanciar extrator contextual se disponível
if CONTEXTUAL_EXTRACTION_AVAILABLE:
    try:
        contextual_extractor = ContextualExtractor()
    except Exception as e:
        logger.warning(f"⚠️ Erro ao inicializar extrator contextual: {e}")
        contextual_extractor = None
else:
    contextual_extractor = None

# Instanciar detector de tipos de campo se disponível
if FIELD_TYPE_DETECTION_AVAILABLE:
    try:
        field_type_detector = FieldTypeDetector()
    except Exception as e:
        logger.warning(f"⚠️ Erro ao inicializar detector de tipos: {e}")
        field_type_detector = None
else:
    field_type_detector = None

@app.get("/")
async def root():
    return {
        "module": "Módulo II - Extração",
        "version": "2.0.0",
        "status": "active",
        "description": "Extração usando visão computacional, OCR avançado e modelos de IA",
        "ocr_engines": {
            "tesseract": TESSERACT_AVAILABLE,
            "easyocr": EASYOCR_AVAILABLE,
            "paddleocr": PADDLEOCR_AVAILABLE
        },
        "ai_models": {
            "layoutlm_available": LAYOUTLM_AVAILABLE,
            "donut_available": DONUT_AVAILABLE,
            "object_detection_available": OBJECT_DETECTION_AVAILABLE,
            "coordinate_system_available": COORDINATE_SYSTEM_AVAILABLE,
            "contextual_extraction_available": CONTEXTUAL_EXTRACTION_AVAILABLE,
            "field_type_detection_available": FIELD_TYPE_DETECTION_AVAILABLE
        }
    }

@app.get("/health")
async def health_check():
    """Health check do módulo"""
    return {
        "status": "healthy",
        "module": "extraction",
        "version": "2.0.0",
        "timestamp": datetime.now().isoformat(),
        "ocr_engines": {
            "tesseract": TESSERACT_AVAILABLE,
            "easyocr": EASYOCR_AVAILABLE,
            "paddleocr": PADDLEOCR_AVAILABLE
        }
    }

@app.post("/extract")
async def extract_fields(file: UploadFile = File(...)):
    """
    Extrai campos de formulário usando visão computacional
    """
    try:
        start_time = time.time()
        
        # Ler conteúdo do arquivo
        pdf_content = await file.read()
        
        # Extrair campos e texto
        extraction_result = document_extractor.extract_from_pdf(pdf_content)
        
        processing_time = time.time() - start_time
        
        return JSONResponse({
            "success": extraction_result["success"],
            "module": "extraction",
            "processing_time": processing_time,
            "filename": file.filename,
            "extraction_stats": {
                "total_fields": extraction_result["total_fields"],
                "total_text_elements": extraction_result["total_text_elements"],
                "combined_results": len(extraction_result["combined_results"])
            },
            "extracted_data": extraction_result["combined_results"],
            "raw_ocr": extraction_result["ocr_results"],
            "raw_fields": extraction_result["detected_fields"],
            "message": "Extração realizada com sucesso" if extraction_result["success"] else "Erro na extração"
        })
        
    except Exception as e:
        logger.error(f"❌ Erro na extração: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erro na extração: {str(e)}")

@app.get("/engines")
async def get_available_engines():
    """Retorna informações sobre engines OCR disponíveis"""
    return {
        "tesseract": {
            "available": TESSERACT_AVAILABLE,
            "description": "Google Tesseract OCR"
        },
        "easyocr": {
            "available": EASYOCR_AVAILABLE,
            "description": "EasyOCR - Deep Learning OCR"
        },
        "paddleocr": {
            "available": PADDLEOCR_AVAILABLE,
            "description": "PaddleOCR - Baidu OCR"
        }
    }

@app.post("/extract-ocr")
async def extract_ocr(file: UploadFile = File(...), engine: str = "tesseract"):
    """Extrai texto usando OCR específico"""
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Converter PDF para imagem
        doc = fitz.open(temp_path)
        page = doc[0]
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        image = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
        
        # Extrair com engine específico
        if engine == "tesseract":
            results = document_extractor.ocr_extractor.extract_text_tesseract(image)
        elif engine == "easyocr":
            results = document_extractor.ocr_extractor.extract_text_easyocr(image)
        elif engine == "paddleocr":
            results = document_extractor.ocr_extractor.extract_text_paddleocr(image)
        else:
            raise ValueError(f"Engine não suportado: {engine}")
        
        doc.close()
        os.remove(temp_path)
        
        return {
            "engine": engine,
            "results": results,
            "count": len(results),
            "success": True
        }
        
    except Exception as e:
        logger.error(f"❌ Erro na extração OCR: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/extract-ocr-advanced")
async def extract_ocr_advanced(file: UploadFile = File(...), 
                               engines: Optional[str] = None,
                               combine_strategy: str = "confidence"):
    """Extrai texto usando OCR avançado com múltiplas engines"""
    try:
        start_time = time.time()
        
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Converter PDF para imagem (primeira página)
        doc = fitz.open(temp_path)
        page = doc[0]
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        image = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
        
        # Determinar engines a usar
        engines_list = None
        if engines:
            engines_list = [e.strip() for e in engines.split(',')]
        
        # Extrair com OCR avançado
        ocr_engine = AdvancedOCREngine()
        result = ocr_engine.extract_hybrid(image, engines_list, combine_strategy)
        
        processing_time = time.time() - start_time
        
        doc.close()
        os.remove(temp_path)
        
        return {
            "success": result["success"],
            "processing_time": processing_time,
            "engines_used": result["engines_used"],
            "extraction_times": result["extraction_times"],
            "individual_results": result["individual_results"],
            "combined_results": result["combined_results"],
            "statistics": result["statistics"],
            "total_elements": result["total_elements"]
        }
        
    except Exception as e:
        logger.error(f"❌ Erro na extração OCR avançada: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/extract-ocr-pdf")
async def extract_ocr_pdf(file: UploadFile = File(...),
                          pages: Optional[str] = None):
    """Extrai texto de PDF completo usando OCR avançado"""
    try:
        start_time = time.time()
        
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Determinar páginas a processar
        page_numbers = None
        if pages:
            page_numbers = [int(p) - 1 for p in pages.split(',')]  # Converter para 0-indexed
        
        # Extrair texto do PDF
        ocr_engine = AdvancedOCREngine()
        result = ocr_engine.extract_from_pdf(temp_path, page_numbers)
        
        processing_time = time.time() - start_time
        
        os.remove(temp_path)
        
        return {
            "success": result["success"],
            "processing_time": processing_time,
            "pdf_path": result.get("pdf_path"),
            "total_pages": result.get("total_pages"),
            "pages_processed": result.get("pages_processed"),
            "consolidated_results": result.get("consolidated_results"),
            "page_results": result.get("page_results")
        }
        
    except Exception as e:
        logger.error(f"❌ Erro na extração OCR do PDF: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/detect-fields")
async def detect_fields(file: UploadFile = File(...)):
    """Detecta campos usando OpenCV"""
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Converter PDF para imagem
        doc = fitz.open(temp_path)
        page = doc[0]
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        image = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
        
        # Detectar campos
        fields = document_extractor.field_detector.detect_form_fields(image)
        
        doc.close()
        os.remove(temp_path)
        
        return {
            "fields": fields,
            "count": len(fields),
            "success": True
        }
        
    except Exception as e:
        logger.error(f"❌ Erro na detecção de campos: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/extract-layoutlm")
async def extract_layoutlm(file: UploadFile = File(...), 
                          pages: Optional[str] = None,
                          use_ocr: bool = True):
    """Extrai layout usando LayoutLM"""
    if not LAYOUTLM_AVAILABLE or layoutlm_extractor is None:
        raise HTTPException(status_code=503, detail="LayoutLM não está disponível")
    
    try:
        start_time = time.time()
        
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Determinar páginas a processar
        page_numbers = None
        if pages:
            page_numbers = [int(p) - 1 for p in pages.split(',')]
        
        # Se use_ocr, extrair OCR primeiro
        ocr_results = None
        if use_ocr:
            try:
                from advanced_ocr import AdvancedOCREngine
                ocr_engine = AdvancedOCREngine()
                ocr_pdf_result = ocr_engine.extract_from_pdf(temp_path, page_numbers)
                
                # Organizar OCR por página
                ocr_results = {}
                if ocr_pdf_result.get("success"):
                    for page_result in ocr_pdf_result.get("page_results", []):
                        page_num = page_result.get("page_number", 1) - 1
                        ocr_results[page_num] = page_result.get("combined_results", [])
            except Exception as e:
                logger.warning(f"⚠️ Erro ao extrair OCR para LayoutLM: {e}")
        
        # Extrair layout com LayoutLM
        layout_result = layoutlm_extractor.extract_from_pdf(temp_path, page_numbers, ocr_results)
        
        processing_time = time.time() - start_time
        
        # Limpar arquivo temporário
        os.remove(temp_path)
        
        return JSONResponse({
            "success": layout_result["success"],
            "module": "extraction",
            "processing_time": processing_time,
            "filename": file.filename,
            "layout_result": layout_result,
            "message": "Extração LayoutLM realizada com sucesso" if layout_result["success"] else "Erro na extração LayoutLM"
        })
        
    except Exception as e:
        logger.error(f"❌ Erro na extração LayoutLM: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erro na extração LayoutLM: {str(e)}")

@app.post("/analyze-structure")
async def analyze_structure(file: UploadFile = File(...), use_ocr: bool = True):
    """Analisa estrutura do documento usando LayoutLM"""
    if not LAYOUTLM_AVAILABLE or layoutlm_analyzer is None:
        raise HTTPException(status_code=503, detail="LayoutLM não está disponível")
    
    try:
        start_time = time.time()
        
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Converter PDF para imagem (primeira página)
        doc = fitz.open(temp_path)
        page = doc[0]
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        image = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
        
        # Se use_ocr, extrair OCR primeiro
        ocr_results = None
        if use_ocr:
            try:
                from advanced_ocr import AdvancedOCREngine
                ocr_engine = AdvancedOCREngine()
                ocr_result = ocr_engine.extract_hybrid(image)
                ocr_results = ocr_result.get("combined_results", [])
            except Exception as e:
                logger.warning(f"⚠️ Erro ao extrair OCR para análise: {e}")
        
        # Analisar estrutura
        analysis_result = layoutlm_analyzer.analyze_document_structure(image, ocr_results)
        
        processing_time = time.time() - start_time
        
        doc.close()
        os.remove(temp_path)
        
        return JSONResponse({
            "success": analysis_result["success"],
            "module": "extraction",
            "processing_time": processing_time,
            "filename": file.filename,
            "structure_analysis": analysis_result,
            "message": "Análise de estrutura realizada com sucesso" if analysis_result["success"] else "Erro na análise de estrutura"
        })
        
    except Exception as e:
        logger.error(f"❌ Erro na análise de estrutura: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erro na análise de estrutura: {str(e)}")

@app.post("/extract-donut")
async def extract_donut(file: UploadFile = File(...), 
                        task: str = "document_parsing",
                        pages: Optional[str] = None):
    """Extrai informações usando Donut"""
    if not DONUT_AVAILABLE or donut_extractor is None:
        raise HTTPException(status_code=503, detail="Donut não está disponível")
    
    try:
        start_time = time.time()
        
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Determinar páginas a processar
        page_numbers = None
        if pages:
            page_numbers = [int(p) - 1 for p in pages.split(',')]
        
        # Extrair com Donut
        donut_result = donut_extractor.extract_from_pdf(temp_path, page_numbers, task)
        
        processing_time = time.time() - start_time
        
        # Limpar arquivo temporário
        os.remove(temp_path)
        
        return JSONResponse({
            "success": donut_result["success"],
            "module": "extraction",
            "processing_time": processing_time,
            "filename": file.filename,
            "task": task,
            "donut_result": donut_result,
            "message": "Extração Donut realizada com sucesso" if donut_result["success"] else "Erro na extração Donut"
        })
        
    except Exception as e:
        logger.error(f"❌ Erro na extração Donut: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erro na extração Donut: {str(e)}")

@app.post("/analyze-donut")
async def analyze_donut(file: UploadFile = File(...),
                        tasks: Optional[str] = None):
    """Analisa documento usando Donut com múltiplas tarefas"""
    if not DONUT_AVAILABLE or donut_analyzer is None:
        raise HTTPException(status_code=503, detail="Donut não está disponível")
    
    try:
        start_time = time.time()
        
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Converter PDF para imagem (primeira página)
        doc = fitz.open(temp_path)
        page = doc[0]
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        image = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
        
        # Determinar tarefas a executar
        task_list = None
        if tasks:
            task_list = [t.strip() for t in tasks.split(',')]
        
        # Analisar com Donut
        analysis_result = donut_analyzer.analyze_document(image, task_list)
        
        processing_time = time.time() - start_time
        
        doc.close()
        os.remove(temp_path)
        
        return JSONResponse({
            "success": analysis_result["success"],
            "module": "extraction",
            "processing_time": processing_time,
            "filename": file.filename,
            "donut_analysis": analysis_result,
            "message": "Análise Donut realizada com sucesso" if analysis_result["success"] else "Erro na análise Donut"
        })
        
    except Exception as e:
        logger.error(f"❌ Erro na análise Donut: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erro na análise Donut: {str(e)}")

@app.post("/extract-hybrid")
async def extract_hybrid(file: UploadFile = File(...)):
    """Pipeline híbrido combinando OCR, LayoutLM e Donut"""
    try:
        start_time = time.time()
        
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Converter PDF para imagem
        doc = fitz.open(temp_path)
        page = doc[0]
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        image = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
        
        # 1. Extração básica com OCR
        with open(temp_path, "rb") as f:
            pdf_content = f.read()
        basic_result = document_extractor.extract_from_pdf(pdf_content)
        
        # 2. LayoutLM (se disponível)
        layoutlm_result = None
        if LAYOUTLM_AVAILABLE and layoutlm_extractor:
            try:
                # Extrair OCR primeiro para melhorar LayoutLM
                ocr_result = document_extractor.ocr_extractor.extract_hybrid(image)
                ocr_results = ocr_result.get("combined_results", [])
                
                layoutlm_result = layoutlm_extractor.extract_layout(image, ocr_results)
            except Exception as e:
                logger.warning(f"⚠️ Erro ao usar LayoutLM no pipeline híbrido: {e}")
        
        # 3. Donut (se disponível)
        donut_result = None
        if DONUT_AVAILABLE and donut_extractor:
            try:
                donut_result = donut_extractor.extract_document(image, "form_extraction")
            except Exception as e:
                logger.warning(f"⚠️ Erro ao usar Donut no pipeline híbrido: {e}")
        
        # Combinar resultados
        hybrid_result = {
            "success": True,
            "module": "extraction",
            "processing_time": time.time() - start_time,
            "filename": file.filename,
            "basic_extraction": basic_result,
            "layoutlm_result": layoutlm_result,
            "donut_result": donut_result,
            "models_used": {
                "ocr": True,
                "layoutlm": LAYOUTLM_AVAILABLE,
                "donut": DONUT_AVAILABLE
            },
            "message": "Extração híbrida realizada com sucesso"
        }
        
        doc.close()
        os.remove(temp_path)
        
        return JSONResponse(hybrid_result)
        
    except Exception as e:
        logger.error(f"❌ Erro na extração híbrida: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erro na extração híbrida: {str(e)}")

@app.post("/detect-objects")
async def detect_objects(file: UploadFile = File(...),
                        pages: Optional[str] = None,
                        confidence: float = 0.5,
                        model_type: str = "yolo"):
    """Detecta campos e rótulos usando modelos de detecção de objetos"""
    if not OBJECT_DETECTION_AVAILABLE or object_detector is None:
        raise HTTPException(status_code=503, detail="Detecção de objetos não está disponível")
    
    try:
        start_time = time.time()
        
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Determinar páginas a processar
        page_numbers = None
        if pages:
            page_numbers = [int(p) - 1 for p in pages.split(',')]
        
        # Detectar objetos
        detection_result = object_detector.detect_from_pdf(temp_path, page_numbers, confidence)
        
        processing_time = time.time() - start_time
        
        # Limpar arquivo temporário
        os.remove(temp_path)
        
        return JSONResponse({
            "success": detection_result["success"],
            "module": "extraction",
            "processing_time": processing_time,
            "filename": file.filename,
            "model_type": model_type,
            "confidence_threshold": confidence,
            "detection_result": detection_result,
            "message": "Detecção de objetos realizada com sucesso" if detection_result["success"] else "Erro na detecção de objetos"
        })
        
    except Exception as e:
        logger.error(f"❌ Erro na detecção de objetos: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erro na detecção de objetos: {str(e)}")

@app.post("/detect-form-structure")
async def detect_form_structure(file: UploadFile = File(...),
                               confidence: float = 0.5,
                               model_type: str = "yolo"):
    """Detecta estrutura completa do formulário (campos + rótulos)"""
    if not OBJECT_DETECTION_AVAILABLE or field_label_detector is None:
        raise HTTPException(status_code=503, detail="Detecção de objetos não está disponível")
    
    try:
        start_time = time.time()
        
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Converter PDF para imagem (primeira página)
        doc = fitz.open(temp_path)
        page = doc[0]
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        image = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
        
        # Detectar estrutura do formulário
        structure_result = field_label_detector.detect_form_structure(image, confidence)
        
        processing_time = time.time() - start_time
        
        doc.close()
        os.remove(temp_path)
        
        return JSONResponse({
            "success": structure_result["success"],
            "module": "extraction",
            "processing_time": processing_time,
            "filename": file.filename,
            "model_type": model_type,
            "confidence_threshold": confidence,
            "structure_result": structure_result,
            "message": "Detecção de estrutura realizada com sucesso" if structure_result["success"] else "Erro na detecção de estrutura"
        })
        
    except Exception as e:
        logger.error(f"❌ Erro na detecção de estrutura: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erro na detecção de estrutura: {str(e)}")

@app.post("/validate-bounding-boxes")
async def validate_bounding_boxes(file: UploadFile = File(...),
                                 boxes: str = None):
    """Valida e normaliza bounding boxes"""
    if not COORDINATE_SYSTEM_AVAILABLE:
        raise HTTPException(status_code=503, detail="Sistema de coordenadas não está disponível")
    
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Converter PDF para imagem (primeira página)
        doc = fitz.open(temp_path)
        page = doc[0]
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        image = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
        
        image_height, image_width = image.shape[:2]
        page_width = page.rect.width
        page_height = page.rect.height
        
        # Parse boxes se fornecidos
        validated_boxes = []
        if boxes:
            import json
            try:
                boxes_data = json.loads(boxes)
                for box_data in boxes_data:
                    bbox_list = box_data.get("bbox", [])
                    is_valid, corrected_bbox = validate_bbox(bbox_list, image_width, image_height)
                    
                    if is_valid:
                        bbox_obj = BoundingBox.from_list(
                            corrected_bbox,
                            confidence=box_data.get("confidence", 1.0),
                            page_number=1
                        )
                        validated_boxes.append(bbox_obj.to_dict())
            except Exception as e:
                logger.warning(f"⚠️ Erro ao processar boxes: {e}")
        
        doc.close()
        os.remove(temp_path)
        
        return JSONResponse({
            "success": True,
            "module": "extraction",
            "image_dimensions": {"width": image_width, "height": image_height},
            "page_dimensions": {"width": page_width, "height": page_height},
            "validated_boxes": validated_boxes,
            "total_valid_boxes": len(validated_boxes),
            "message": "Validação de bounding boxes realizada com sucesso"
        })
        
    except Exception as e:
        logger.error(f"❌ Erro na validação de bounding boxes: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erro na validação: {str(e)}")

@app.post("/calculate-iou")
async def calculate_iou_endpoint(boxes1: str, boxes2: str):
    """Calcula IoU entre dois conjuntos de bounding boxes"""
    if not COORDINATE_SYSTEM_AVAILABLE:
        raise HTTPException(status_code=503, detail="Sistema de coordenadas não está disponível")
    
    try:
        import json
        
        boxes1_data = json.loads(boxes1)
        boxes2_data = json.loads(boxes2)
        
        bboxes1 = [BoundingBox.from_list(b["bbox"], b.get("confidence", 1.0)) 
                   for b in boxes1_data]
        bboxes2 = [BoundingBox.from_list(b["bbox"], b.get("confidence", 1.0)) 
                   for b in boxes2_data]
        
        # Calcular matriz de IoU
        iou_matrix = calculate_iou_matrix(bboxes1, bboxes2)
        
        # Encontrar matches
        matches = match_boxes_by_iou(bboxes1, bboxes2, iou_threshold=0.5)
        
        matches_data = []
        for box1, box2, iou in matches:
            matches_data.append({
                "box1": box1.to_dict(),
                "box2": box2.to_dict(),
                "iou": float(iou)
            })
        
        return JSONResponse({
            "success": True,
            "module": "extraction",
            "iou_matrix": iou_matrix.tolist(),
            "matches": matches_data,
            "total_matches": len(matches),
            "message": "Cálculo de IoU realizado com sucesso"
        })
        
    except Exception as e:
        logger.error(f"❌ Erro no cálculo de IoU: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erro no cálculo: {str(e)}")

@app.post("/detect-field-types")
async def detect_field_types(file: UploadFile = File(...)):
    """Detecta tipos de campos (texto, checkbox, assinatura)"""
    if not FIELD_TYPE_DETECTION_AVAILABLE or field_type_detector is None:
        raise HTTPException(status_code=503, detail="Detecção de tipos de campo não está disponível")
    
    try:
        start_time = time.time()
        
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Converter PDF para imagem (primeira página)
        doc = fitz.open(temp_path)
        page = doc[0]
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        image = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
        
        # Detectar campos
        fields = []
        if OBJECT_DETECTION_AVAILABLE and object_detector:
            detection_result = object_detector.detect_fields_and_labels(image)
            if detection_result["success"]:
                fields = detection_result.get("fields", [])
        
        # Se não houver campos detectados, usar FieldDetector básico
        if not fields:
            field_detector = FieldDetector()
            fields = field_detector.detect_form_fields(image)
        
        # Detectar tipos
        type_results = field_type_detector.detect_multiple_field_types(fields, image)
        
        # Calcular estatísticas
        stats = field_type_detector.get_field_type_statistics(type_results)
        
        processing_time = time.time() - start_time
        
        doc.close()
        os.remove(temp_path)
        
        return JSONResponse({
            "success": True,
            "module": "extraction",
            "processing_time": processing_time,
            "filename": file.filename,
            "field_type_results": type_results,
            "statistics": stats,
            "total_fields": len(type_results),
            "message": "Detecção de tipos de campo realizada com sucesso"
        })
        
    except Exception as e:
        logger.error(f"❌ Erro na detecção de tipos: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erro na detecção: {str(e)}")

@app.post("/extract-contextual")
async def extract_contextual(file: UploadFile = File(...)):
    """Extrai texto contextual combinando rótulos com campos"""
    if not CONTEXTUAL_EXTRACTION_AVAILABLE or contextual_extractor is None:
        raise HTTPException(status_code=503, detail="Extração contextual não está disponível")
    
    try:
        start_time = time.time()
        
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Converter PDF para imagem (primeira página)
        doc = fitz.open(temp_path)
        page = doc[0]
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        image = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
        
        # 1. Detectar campos e rótulos usando object detector
        fields = []
        labels = []
        
        if OBJECT_DETECTION_AVAILABLE and object_detector:
            detection_result = object_detector.detect_fields_and_labels(image)
            if detection_result["success"]:
                fields = detection_result.get("fields", [])
                labels = detection_result.get("labels", [])
        
        # 2. Extrair OCR
        ocr_results = []
        if TESSERACT_AVAILABLE:
            try:
                from advanced_ocr import AdvancedOCREngine
                ocr_engine = AdvancedOCREngine()
                ocr_result = ocr_engine.extract_hybrid(image)
                ocr_results = ocr_result.get("combined_results", [])
            except Exception as e:
                logger.warning(f"⚠️ Erro ao extrair OCR: {e}")
        
        # 3. Extrair contexto
        contextual_results = contextual_extractor.extract_contextual_text(fields, labels, ocr_results)
        
        processing_time = time.time() - start_time
        
        doc.close()
        os.remove(temp_path)
        
        return JSONResponse({
            "success": True,
            "module": "extraction",
            "processing_time": processing_time,
            "filename": file.filename,
            "contextual_results": contextual_results,
            "total_contextual_pairs": len(contextual_results),
            "message": "Extração contextual realizada com sucesso"
        })
        
    except Exception as e:
        logger.error(f"❌ Erro na extração contextual: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erro na extração contextual: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8002,
        reload=True,
        log_level="info"
    )