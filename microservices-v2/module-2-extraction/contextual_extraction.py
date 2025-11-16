"""
Extração de Texto Contextual para PDFXY V2
Extrai texto contextual combinando rótulos com campos usando técnicas avançadas
"""

import logging
import numpy as np
import cv2
from typing import Dict, List, Any, Optional, Tuple
import fitz  # PyMuPDF
from precise_coordinates import BoundingBox, BoundingBoxManager, match_boxes_by_iou

logger = logging.getLogger(__name__)

class ContextualExtractor:
    """Extrator que combina rótulos com campos para extração contextual"""
    
    def __init__(self):
        self.bbox_manager = BoundingBoxManager()
    
    def extract_contextual_text(self, 
                               fields: List[Dict],
                               labels: List[Dict],
                               ocr_results: List[Dict],
                               proximity_threshold: int = 50) -> List[Dict[str, Any]]:
        """Extrai texto contextual combinando rótulos com campos"""
        try:
            contextual_results = []
            
            # Converter para BoundingBox objects
            field_boxes = []
            label_boxes = []
            ocr_boxes = []
            
            for field in fields:
                bbox = field.get("bbox", [])
                if len(bbox) >= 4:
                    field_boxes.append(BoundingBox.from_list(
                        bbox,
                        confidence=field.get("confidence", 1.0)
                    ))
            
            for label in labels:
                bbox = label.get("bbox", [])
                if len(bbox) >= 4:
                    label_boxes.append(BoundingBox.from_list(
                        bbox,
                        confidence=label.get("confidence", 1.0)
                    ))
            
            for ocr_result in ocr_results:
                bbox = ocr_result.get("bbox", [])
                if len(bbox) >= 4:
                    ocr_boxes.append({
                        "box": BoundingBox.from_list(
                            bbox,
                            confidence=ocr_result.get("confidence", 1.0)
                        ),
                        "text": ocr_result.get("text", "")
                    })
            
            # Para cada campo, encontrar rótulo associado
            for i, field_box in enumerate(field_boxes):
                field_data = fields[i]
                
                # Encontrar rótulo mais próximo
                nearest_label = self._find_nearest_label(field_box, label_boxes, labels, proximity_threshold)
                
                # Encontrar texto OCR dentro ou próximo ao campo
                field_text = self._extract_text_from_box(field_box, ocr_boxes)
                
                # Encontrar texto OCR próximo ao rótulo
                label_text = ""
                if nearest_label:
                    label_box = nearest_label["box"]
                    label_text = self._extract_text_from_box(label_box, ocr_boxes)
                
                # Construir resultado contextual
                contextual_result = {
                    "field_id": field_data.get("id", f"field_{i}"),
                    "field_bbox": field_box.to_dict(),
                    "field_type": field_data.get("type", "unknown"),
                    "field_text": field_text,
                    "label": nearest_label["label_data"] if nearest_label else None,
                    "label_text": label_text,
                    "label_bbox": nearest_label["box"].to_dict() if nearest_label else None,
                    "distance_to_label": nearest_label["distance"] if nearest_label else None,
                    "contextual_pair": {
                        "label": label_text,
                        "field": field_text,
                        "combined": f"{label_text}: {field_text}".strip(": ")
                    },
                    "confidence": self._calculate_contextual_confidence(
                        field_box, nearest_label["box"] if nearest_label else None,
                        field_text, label_text
                    )
                }
                
                contextual_results.append(contextual_result)
            
            return contextual_results
            
        except Exception as e:
            logger.error(f"❌ Erro na extração contextual: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return []
    
    def _find_nearest_label(self, field_box: BoundingBox, 
                           label_boxes: List[BoundingBox],
                           labels: List[Dict],
                           max_distance: int) -> Optional[Dict]:
        """Encontra rótulo mais próximo ao campo"""
        if not label_boxes:
            return None
        
        nearest = None
        min_distance = float('inf')
        
        for i, label_box in enumerate(label_boxes):
            # Calcular distância horizontal (campos geralmente estão à direita dos rótulos)
            fx1, fy1, fx2, fy2 = field_box.to_list()
            lx1, ly1, lx2, ly2 = label_box.to_list()
            
            # Verificar se estão na mesma linha (tolerância vertical)
            field_center_y = (fy1 + fy2) / 2
            label_center_y = (ly1 + ly2) / 2
            
            if abs(field_center_y - label_center_y) < max_distance:
                # Calcular distância horizontal
                distance = abs(lx2 - fx1) if lx2 < fx1 else abs(lx1 - fx2)
                
                # Preferir rótulos à esquerda do campo
                if lx2 < fx1 and distance < min_distance:
                    min_distance = distance
                    nearest = {
                        "box": label_box,
                        "label_data": labels[i],
                        "distance": distance
                    }
        
        return nearest
    
    def _extract_text_from_box(self, bbox: BoundingBox, ocr_boxes: List[Dict]) -> str:
        """Extrai texto OCR dentro ou próximo a uma bounding box"""
        texts = []
        
        for ocr_item in ocr_boxes:
            ocr_box = ocr_item["box"]
            
            # Verificar se OCR está dentro da box
            if bbox.contains_bbox(ocr_box) or bbox.iou(ocr_box) > 0.3:
                texts.append({
                    "text": ocr_item["text"],
                    "confidence": ocr_box.confidence,
                    "overlap": bbox.iou(ocr_box)
                })
        
        # Ordenar por sobreposição e confiança
        texts.sort(key=lambda x: x["overlap"] * x["confidence"], reverse=True)
        
        # Combinar textos
        if texts:
            return " ".join([t["text"] for t in texts])
        
        return ""
    
    def _calculate_contextual_confidence(self, 
                                       field_box: BoundingBox,
                                       label_box: Optional[BoundingBox],
                                       field_text: str,
                                       label_text: str) -> float:
        """Calcula confiança contextual baseada em múltiplos fatores"""
        confidence = 0.5  # Base
        
        # Se há rótulo associado
        if label_box is not None:
            confidence += 0.2
            
            # Se há texto no campo
            if field_text:
                confidence += 0.2
            
            # Se há texto no rótulo
            if label_text:
                confidence += 0.1
        
        return min(confidence, 1.0)
    
    def extract_field_label_pairs(self,
                                  fields: List[Dict],
                                  labels: List[Dict],
                                  ocr_results: List[Dict]) -> List[Dict[str, Any]]:
        """Extrai pares campo-rótulo com contexto completo"""
        try:
            pairs = []
            
            # Extrair contexto textual
            contextual_results = self.extract_contextual_text(fields, labels, ocr_results)
            
            for result in contextual_results:
                pair = {
                    "field": {
                        "id": result["field_id"],
                        "bbox": result["field_bbox"]["bbox"],
                        "type": result["field_type"],
                        "text": result["field_text"]
                    },
                    "label": {
                        "bbox": result["label_bbox"]["bbox"] if result["label_bbox"] else None,
                        "text": result["label_text"]
                    } if result["label"] else None,
                    "contextual_text": result["contextual_pair"]["combined"],
                    "distance": result["distance_to_label"],
                    "confidence": result["confidence"]
                }
                
                pairs.append(pair)
            
            return pairs
            
        except Exception as e:
            logger.error(f"❌ Erro na extração de pares: {e}")
            return []
    
    def group_by_regions(self, fields: List[Dict], labels: List[Dict]) -> List[Dict]:
        """Agrupa campos e rótulos por regiões do documento"""
        try:
            regions = []
            
            # Criar bounding boxes
            all_boxes = []
            for field in fields:
                bbox = field.get("bbox", [])
                if len(bbox) >= 4:
                    all_boxes.append({
                        "box": BoundingBox.from_list(bbox),
                        "type": "field",
                        "data": field
                    })
            
            for label in labels:
                bbox = label.get("bbox", [])
                if len(bbox) >= 4:
                    all_boxes.append({
                        "box": BoundingBox.from_list(bbox),
                        "type": "label",
                        "data": label
                    })
            
            # Agrupar por proximidade
            manager = BoundingBoxManager()
            for item in all_boxes:
                manager.add_box(item["box"])
            
            groups = manager.group_by_proximity(distance_threshold=100.0)
            
            # Organizar grupos em regiões
            for group in groups:
                region_fields = []
                region_labels = []
                
                for box in group:
                    # Encontrar item correspondente
                    for item in all_boxes:
                        if item["box"] == box:
                            if item["type"] == "field":
                                region_fields.append(item["data"])
                            else:
                                region_labels.append(item["data"])
                            break
                
                if region_fields or region_labels:
                    # Calcular bounding box da região
                    region_bbox = group[0]
                    for box in group[1:]:
                        region_bbox = region_bbox.union(box)
                    
                    regions.append({
                        "bbox": region_bbox.to_dict(),
                        "fields": region_fields,
                        "labels": region_labels,
                        "field_count": len(region_fields),
                        "label_count": len(region_labels)
                    })
            
            return regions
            
        except Exception as e:
            logger.error(f"❌ Erro no agrupamento por regiões: {e}")
            return []

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando extração contextual...")
    
    extractor = ContextualExtractor()
    
    # Criar dados de teste
    fields = [
        {"id": "field1", "bbox": [100, 50, 300, 80], "type": "text_field", "confidence": 0.9},
        {"id": "field2", "bbox": [100, 100, 300, 130], "type": "text_field", "confidence": 0.8}
    ]
    
    labels = [
        {"id": "label1", "bbox": [10, 50, 90, 80], "type": "label", "confidence": 0.9},
        {"id": "label2", "bbox": [10, 100, 90, 130], "type": "label", "confidence": 0.8}
    ]
    
    ocr_results = [
        {"text": "Nome", "bbox": [10, 50, 90, 80], "confidence": 0.9},
        {"text": "João Silva", "bbox": [100, 50, 300, 80], "confidence": 0.85},
        {"text": "CPF", "bbox": [10, 100, 90, 130], "confidence": 0.9},
        {"text": "123.456.789-00", "bbox": [100, 100, 300, 130], "confidence": 0.8}
    ]
    
    results = extractor.extract_contextual_text(fields, labels, ocr_results)
    print(f"✅ Extração contextual funciona: {len(results)} resultados")
    
    for result in results:
        print(f"  Campo: {result['field_id']}, Rótulo: {result['label_text']}, Texto: {result['field_text']}")
