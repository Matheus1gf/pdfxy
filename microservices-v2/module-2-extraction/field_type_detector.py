"""
Detecção de Tipos de Campo para PDFXY V2
Detecta tipos de campos (texto, checkbox, assinatura) usando análise de características
"""

import logging
import numpy as np
import cv2
from typing import Dict, List, Any, Optional, Tuple
import fitz  # PyMuPDF
from precise_coordinates import BoundingBox

logger = logging.getLogger(__name__)

class FieldTypeDetector:
    """Detector de tipos de campo usando análise de características"""
    
    def __init__(self):
        self.text_field_thresholds = {
            "min_aspect_ratio": 2.0,  # Campos de texto são geralmente largos
            "max_aspect_ratio": 20.0,
            "min_area": 200,
            "max_area": 50000
        }
        
        self.checkbox_thresholds = {
            "min_aspect_ratio": 0.8,  # Checkboxes são quase quadrados
            "max_aspect_ratio": 1.2,
            "min_area": 50,
            "max_area": 500
        }
        
        self.signature_thresholds = {
            "min_aspect_ratio": 0.3,  # Assinaturas são altas e estreitas
            "max_aspect_ratio": 0.7,
            "min_area": 500,
            "max_area": 10000
        }
    
    def detect_field_type(self, bbox: List[int], image: np.ndarray, 
                         ocr_text: Optional[str] = None) -> Dict[str, Any]:
        """Detecta o tipo de campo baseado em características"""
        try:
            x1, y1, x2, y2 = bbox
            width = x2 - x1
            height = y2 - y1
            area = width * height
            aspect_ratio = width / height if height > 0 else 0
            
            # Extrair ROI (Region of Interest)
            roi = image[y1:y2, x1:x2] if len(image.shape) == 3 else image[y1:y2, x1:x2]
            
            # Análise de características
            features = self._extract_features(roi, width, height, area, aspect_ratio, ocr_text)
            
            # Classificar tipo
            field_type = self._classify_field_type(features)
            
            return {
                "field_type": field_type,
                "confidence": features["confidence"],
                "features": {
                    "aspect_ratio": aspect_ratio,
                    "area": area,
                    "width": width,
                    "height": height,
                    "edge_density": features["edge_density"],
                    "text_density": features["text_density"],
                    "circularity": features["circularity"]
                },
                "bbox": bbox
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de tipo: {e}")
            return {
                "field_type": "unknown",
                "confidence": 0.0,
                "features": {},
                "bbox": bbox
            }
    
    def _extract_features(self, roi: np.ndarray, width: int, height: int,
                         area: int, aspect_ratio: float, ocr_text: Optional[str]) -> Dict[str, Any]:
        """Extrai características do ROI"""
        features = {
            "edge_density": 0.0,
            "text_density": 0.0,
            "circularity": 0.0,
            "has_borders": False,
            "has_fill": False,
            "confidence": 0.5
        }
        
        try:
            if roi.size == 0:
                return features
            
            # Converter para escala de cinza se necessário
            if len(roi.shape) == 3:
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            else:
                gray = roi
            
            # 1. Densidade de bordas (campos geralmente têm bordas)
            edges = cv2.Canny(gray, 50, 150)
            edge_pixels = np.sum(edges > 0)
            features["edge_density"] = edge_pixels / area if area > 0 else 0.0
            
            # 2. Detecção de bordas (campos têm bordas retangulares)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                # Verificar se há contorno retangular grande
                for contour in contours:
                    area_contour = cv2.contourArea(contour)
                    if area_contour > area * 0.5:
                        # Aproximar polígono
                        epsilon = 0.02 * cv2.arcLength(contour, True)
                        approx = cv2.approxPolyDP(contour, epsilon, True)
                        features["has_borders"] = len(approx) >= 4
            
            # 3. Densidade de texto (OCR)
            if ocr_text:
                features["text_density"] = len(ocr_text) / max(width, height) if max(width, height) > 0 else 0.0
            
            # 4. Circularidade (para checkboxes)
            if contours:
                for contour in contours:
                    area_contour = cv2.contourArea(contour)
                    if area_contour > 0:
                        perimeter = cv2.arcLength(contour, True)
                        if perimeter > 0:
                            circularity = 4 * np.pi * area_contour / (perimeter * perimeter)
                            features["circularity"] = max(features["circularity"], circularity)
            
            # 5. Verificar se há preenchimento (checkbox marcado)
            mean_intensity = np.mean(gray)
            std_intensity = np.std(gray)
            features["has_fill"] = mean_intensity < 100 and std_intensity < 30
            
        except Exception as e:
            logger.warning(f"⚠️ Erro na extração de características: {e}")
        
        return features
    
    def _classify_field_type(self, features: Dict[str, Any]) -> str:
        """Classifica tipo de campo baseado em características"""
        aspect_ratio = features.get("aspect_ratio", 0)
        area = features.get("area", 0)
        edge_density = features.get("edge_density", 0)
        circularity = features.get("circularity", 0)
        has_borders = features.get("has_borders", False)
        has_fill = features.get("has_fill", False)
        text_density = features.get("text_density", 0)
        
        # Verificar checkbox primeiro (mais específico)
        checkbox_score = 0.0
        if (self.checkbox_thresholds["min_aspect_ratio"] <= aspect_ratio <= 
            self.checkbox_thresholds["max_aspect_ratio"]):
            checkbox_score += 0.3
        if (self.checkbox_thresholds["min_area"] <= area <= 
            self.checkbox_thresholds["max_area"]):
            checkbox_score += 0.3
        if circularity > 0.7:
            checkbox_score += 0.2
        if has_fill:
            checkbox_score += 0.2
        
        if checkbox_score >= 0.6:
            features["confidence"] = checkbox_score
            return "checkbox"
        
        # Verificar assinatura
        signature_score = 0.0
        if (self.signature_thresholds["min_aspect_ratio"] <= aspect_ratio <= 
            self.signature_thresholds["max_aspect_ratio"]):
            signature_score += 0.4
        if (self.signature_thresholds["min_area"] <= area <= 
            self.signature_thresholds["max_area"]):
            signature_score += 0.3
        if edge_density > 0.1:
            signature_score += 0.2
        if has_borders:
            signature_score += 0.1
        
        if signature_score >= 0.6:
            features["confidence"] = signature_score
            return "signature_field"
        
        # Verificar campo de texto
        text_field_score = 0.0
        if (self.text_field_thresholds["min_aspect_ratio"] <= aspect_ratio <= 
            self.text_field_thresholds["max_aspect_ratio"]):
            text_field_score += 0.4
        if (self.text_field_thresholds["min_area"] <= area <= 
            self.text_field_thresholds["max_area"]):
            text_field_score += 0.3
        if edge_density > 0.05:
            text_field_score += 0.2
        if has_borders:
            text_field_score += 0.1
        
        if text_field_score >= 0.5:
            features["confidence"] = text_field_score
            return "text_field"
        
        # Tipo desconhecido
        features["confidence"] = max(checkbox_score, signature_score, text_field_score)
        return "unknown"
    
    def detect_multiple_field_types(self, fields: List[Dict], image: np.ndarray) -> List[Dict[str, Any]]:
        """Detecta tipos para múltiplos campos"""
        results = []
        
        for field in fields:
            bbox = field.get("bbox", [])
            if len(bbox) >= 4:
                ocr_text = field.get("text", None)
                result = self.detect_field_type(bbox, image, ocr_text)
                result["field_id"] = field.get("id", f"field_{len(results)}")
                result["original_field"] = field
                results.append(result)
        
        return results
    
    def get_field_type_statistics(self, detection_results: List[Dict]) -> Dict[str, Any]:
        """Calcula estatísticas dos tipos detectados"""
        type_counts = {}
        type_confidences = {}
        
        for result in detection_results:
            field_type = result.get("field_type", "unknown")
            confidence = result.get("confidence", 0.0)
            
            if field_type not in type_counts:
                type_counts[field_type] = 0
                type_confidences[field_type] = []
            
            type_counts[field_type] += 1
            type_confidences[field_type].append(confidence)
        
        # Calcular médias de confiança
        avg_confidences = {}
        for field_type, confidences in type_confidences.items():
            avg_confidences[field_type] = sum(confidences) / len(confidences) if confidences else 0.0
        
        return {
            "type_counts": type_counts,
            "total_fields": len(detection_results),
            "average_confidences": avg_confidences,
            "type_distribution": {
                field_type: count / len(detection_results) 
                for field_type, count in type_counts.items()
            }
        }

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando detecção de tipos de campo...")
    
    detector = FieldTypeDetector()
    
    # Criar imagem de teste
    img = np.ones((200, 400, 3), dtype=np.uint8) * 255
    
    # Campo de texto (retângulo largo)
    cv2.rectangle(img, (50, 50), (350, 80), (0, 0, 0), 2)
    
    # Checkbox (quadrado pequeno)
    cv2.rectangle(img, (50, 100), (80, 130), (0, 0, 0), 2)
    cv2.rectangle(img, (55, 105), (75, 125), (0, 0, 0), -1)  # Preenchido
    
    # Campo de assinatura (retângulo alto)
    cv2.rectangle(img, (50, 150), (150, 190), (0, 0, 0), 2)
    
    # Testar detecção
    result1 = detector.detect_field_type([50, 50, 350, 80], img)
    result2 = detector.detect_field_type([50, 100, 80, 130], img)
    result3 = detector.detect_field_type([50, 150, 150, 190], img)
    
    print(f"✅ Campo 1 (texto): {result1['field_type']} (confiança: {result1['confidence']:.2f})")
    print(f"✅ Campo 2 (checkbox): {result2['field_type']} (confiança: {result2['confidence']:.2f})")
    print(f"✅ Campo 3 (assinatura): {result3['field_type']} (confiança: {result3['confidence']:.2f})")
