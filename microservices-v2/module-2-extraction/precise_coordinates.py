"""
Sistema de Coordenadas Precisas para PDFXY V2
Gerencia bounding boxes precisos e normalização de coordenadas entre diferentes sistemas
"""

import logging
import numpy as np
import cv2
from typing import Dict, List, Any, Optional, Tuple
import fitz  # PyMuPDF
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class BoundingBox:
    """Classe para representar uma bounding box com validação"""
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float = 1.0
    page_number: int = 1
    
    def __post_init__(self):
        """Valida e normaliza coordenadas"""
        # Garantir ordem correta
        if self.x1 > self.x2:
            self.x1, self.x2 = self.x2, self.x1
        if self.y1 > self.y2:
            self.y1, self.y2 = self.y2, self.y1
        
        # Garantir valores não negativos
        self.x1 = max(0, self.x1)
        self.y1 = max(0, self.y1)
    
    @property
    def width(self) -> int:
        """Largura da bounding box"""
        return self.x2 - self.x1
    
    @property
    def height(self) -> int:
        """Altura da bounding box"""
        return self.y2 - self.y1
    
    @property
    def area(self) -> int:
        """Área da bounding box"""
        return self.width * self.height
    
    @property
    def center(self) -> Tuple[int, int]:
        """Centro da bounding box"""
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)
    
    @property
    def aspect_ratio(self) -> float:
        """Aspect ratio (largura/altura)"""
        return self.width / self.height if self.height > 0 else 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Converte para dicionário"""
        return {
            "bbox": [self.x1, self.y1, self.x2, self.y2],
            "confidence": self.confidence,
            "page_number": self.page_number,
            "width": self.width,
            "height": self.height,
            "area": self.area,
            "center": self.center,
            "aspect_ratio": self.aspect_ratio
        }
    
    def to_list(self) -> List[int]:
        """Converte para lista [x1, y1, x2, y2]"""
        return [self.x1, self.y1, self.x2, self.y2]
    
    @classmethod
    def from_list(cls, bbox: List[int], confidence: float = 1.0, page_number: int = 1) -> 'BoundingBox':
        """Cria BoundingBox a partir de lista"""
        if len(bbox) < 4:
            raise ValueError("Bounding box deve ter pelo menos 4 valores [x1, y1, x2, y2]")
        return cls(bbox[0], bbox[1], bbox[2], bbox[3], confidence, page_number)
    
    def intersect(self, other: 'BoundingBox') -> 'BoundingBox':
        """Calcula interseção com outra bounding box"""
        x1 = max(self.x1, other.x1)
        y1 = max(self.y1, other.y1)
        x2 = min(self.x2, other.x2)
        y2 = min(self.y2, other.y2)
        
        if x2 <= x1 or y2 <= y1:
            # Sem interseção
            return BoundingBox(0, 0, 0, 0)
        
        return BoundingBox(x1, y1, x2, y2)
    
    def union(self, other: 'BoundingBox') -> 'BoundingBox':
        """Calcula união com outra bounding box"""
        x1 = min(self.x1, other.x1)
        y1 = min(self.y1, other.y1)
        x2 = max(self.x2, other.x2)
        y2 = max(self.y2, other.y2)
        
        return BoundingBox(x1, y1, x2, y2)
    
    def iou(self, other: 'BoundingBox') -> float:
        """Calcula Intersection over Union (IoU)"""
        intersection = self.intersect(other)
        intersection_area = intersection.area
        
        union_area = self.area + other.area - intersection_area
        
        if union_area == 0:
            return 0.0
        
        return intersection_area / union_area
    
    def contains(self, point: Tuple[int, int]) -> bool:
        """Verifica se um ponto está dentro da bounding box"""
        x, y = point
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2
    
    def contains_bbox(self, other: 'BoundingBox') -> bool:
        """Verifica se outra bounding box está completamente contida"""
        return (self.x1 <= other.x1 and self.y1 <= other.y1 and
                self.x2 >= other.x2 and self.y2 >= other.y2)
    
    def distance_to(self, other: 'BoundingBox') -> float:
        """Calcula distância euclidiana entre centros"""
        cx1, cy1 = self.center
        cx2, cy2 = other.center
        return np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)

class CoordinateSystem:
    """Gerencia conversão entre diferentes sistemas de coordenadas"""
    
    @staticmethod
    def normalize_to_pdf_coords(bbox: List[int], page_width: float, page_height: float) -> List[float]:
        """Normaliza coordenadas de pixels para coordenadas PDF (0-1)"""
        x1, y1, x2, y2 = bbox
        return [
            x1 / page_width,
            y1 / page_height,
            x2 / page_width,
            y2 / page_height
        ]
    
    @staticmethod
    def pdf_to_pixel_coords(bbox: List[float], page_width: int, page_height: int) -> List[int]:
        """Converte coordenadas PDF (0-1) para pixels"""
        x1, y1, x2, y2 = bbox
        return [
            int(x1 * page_width),
            int(y1 * page_height),
            int(x2 * page_width),
            int(y2 * page_height)
        ]
    
    @staticmethod
    def normalize_from_1000_scale(bbox: List[int], page_width: int, page_height: int) -> List[int]:
        """Normaliza coordenadas do formato LayoutLM (0-1000) para pixels"""
        x1, y1, x2, y2 = bbox
        return [
            int(x1 * page_width / 1000),
            int(y1 * page_height / 1000),
            int(x2 * page_width / 1000),
            int(y2 * page_height / 1000)
        ]
    
    @staticmethod
    def scale_coords(bbox: List[int], scale_factor: float) -> List[int]:
        """Aplica fator de escala às coordenadas"""
        return [int(c * scale_factor) for c in bbox]
    
    @staticmethod
    def translate_coords(bbox: List[int], dx: int, dy: int) -> List[int]:
        """Translada coordenadas"""
        x1, y1, x2, y2 = bbox
        return [x1 + dx, y1 + dy, x2 + dx, y2 + dy]

class BoundingBoxManager:
    """Gerenciador de bounding boxes com funcionalidades avançadas"""
    
    def __init__(self):
        self.boxes: List[BoundingBox] = []
    
    def add_box(self, bbox: BoundingBox) -> None:
        """Adiciona uma bounding box"""
        self.boxes.append(bbox)
    
    def add_from_list(self, bbox_list: List[int], confidence: float = 1.0, 
                     page_number: int = 1) -> BoundingBox:
        """Adiciona bounding box a partir de lista"""
        bbox = BoundingBox.from_list(bbox_list, confidence, page_number)
        self.add_box(bbox)
        return bbox
    
    def merge_overlapping(self, iou_threshold: float = 0.5) -> List[BoundingBox]:
        """Mescla bounding boxes sobrepostas"""
        if not self.boxes:
            return []
        
        # Ordenar por confiança (maior primeiro)
        sorted_boxes = sorted(self.boxes, key=lambda b: b.confidence, reverse=True)
        merged = []
        used = set()
        
        for i, box1 in enumerate(sorted_boxes):
            if i in used:
                continue
            
            current_box = box1
            for j, box2 in enumerate(sorted_boxes[i+1:], start=i+1):
                if j in used:
                    continue
                
                iou = current_box.iou(box2)
                if iou >= iou_threshold:
                    # Mesclar boxes
                    current_box = current_box.union(box2)
                    # Atualizar confiança (média ponderada)
                    total_area = current_box.area
                    if total_area > 0:
                        weight1 = box1.area / total_area
                        weight2 = box2.area / total_area
                        current_box.confidence = (current_box.confidence * weight1 + 
                                                 box2.confidence * weight2)
                    used.add(j)
            
            merged.append(current_box)
            used.add(i)
        
        return merged
    
    def filter_by_confidence(self, min_confidence: float) -> List[BoundingBox]:
        """Filtra boxes por confiança mínima"""
        return [box for box in self.boxes if box.confidence >= min_confidence]
    
    def filter_by_size(self, min_area: int = 100, max_area: int = None) -> List[BoundingBox]:
        """Filtra boxes por tamanho"""
        filtered = []
        for box in self.boxes:
            if box.area >= min_area:
                if max_area is None or box.area <= max_area:
                    filtered.append(box)
        return filtered
    
    def find_nearest(self, target_bbox: BoundingBox, max_distance: float = None) -> Optional[BoundingBox]:
        """Encontra bounding box mais próxima"""
        if not self.boxes:
            return None
        
        nearest = None
        min_distance = float('inf')
        
        for box in self.boxes:
            distance = target_bbox.distance_to(box)
            if max_distance is None or distance <= max_distance:
                if distance < min_distance:
                    min_distance = distance
                    nearest = box
        
        return nearest
    
    def find_overlapping(self, target_bbox: BoundingBox, iou_threshold: float = 0.1) -> List[BoundingBox]:
        """Encontra boxes que sobrepõem com a target"""
        overlapping = []
        for box in self.boxes:
            if target_bbox.iou(box) >= iou_threshold:
                overlapping.append(box)
        return overlapping
    
    def group_by_proximity(self, distance_threshold: float = 50.0) -> List[List[BoundingBox]]:
        """Agrupa boxes por proximidade"""
        if not self.boxes:
            return []
        
        groups = []
        unassigned = set(range(len(self.boxes)))
        
        while unassigned:
            # Começar novo grupo com primeiro box não atribuído
            group_idx = next(iter(unassigned))
            group = [self.boxes[group_idx]]
            unassigned.remove(group_idx)
            
            # Encontrar boxes próximos
            changed = True
            while changed:
                changed = False
                for idx in list(unassigned):
                    box = self.boxes[idx]
                    # Verificar se está próximo de algum box do grupo
                    for group_box in group:
                        if box.distance_to(group_box) <= distance_threshold:
                            group.append(box)
                            unassigned.remove(idx)
                            changed = True
                            break
            
            groups.append(group)
        
        return groups
    
    def get_all(self) -> List[BoundingBox]:
        """Retorna todas as bounding boxes"""
        return self.boxes
    
    def clear(self) -> None:
        """Limpa todas as bounding boxes"""
        self.boxes.clear()
    
    def to_dict_list(self) -> List[Dict[str, Any]]:
        """Converte todas as boxes para lista de dicionários"""
        return [box.to_dict() for box in self.boxes]

def calculate_iou_matrix(boxes1: List[BoundingBox], boxes2: List[BoundingBox]) -> np.ndarray:
    """Calcula matriz de IoU entre duas listas de bounding boxes"""
    matrix = np.zeros((len(boxes1), len(boxes2)))
    
    for i, box1 in enumerate(boxes1):
        for j, box2 in enumerate(boxes2):
            matrix[i, j] = box1.iou(box2)
    
    return matrix

def match_boxes_by_iou(boxes1: List[BoundingBox], boxes2: List[BoundingBox],
                       iou_threshold: float = 0.5) -> List[Tuple[BoundingBox, BoundingBox, float]]:
    """Encontra matches entre duas listas de boxes baseado em IoU"""
    matches = []
    used_indices = set()
    
    # Calcular matriz de IoU
    iou_matrix = calculate_iou_matrix(boxes1, boxes2)
    
    # Encontrar matches (greedy)
    while True:
        max_iou = -1
        best_match = None
        
        for i in range(len(boxes1)):
            if i in used_indices:
                continue
            for j in range(len(boxes2)):
                if j in used_indices:
                    continue
                
                iou = iou_matrix[i, j]
                if iou > max_iou and iou >= iou_threshold:
                    max_iou = iou
                    best_match = (i, j)
        
        if best_match is None:
            break
        
        i, j = best_match
        matches.append((boxes1[i], boxes2[j], max_iou))
        used_indices.add(i)
        used_indices.add(j)
    
    return matches

def validate_bbox(bbox: List[int], image_width: int, image_height: int) -> Tuple[bool, List[int]]:
    """Valida e corrige bounding box"""
    if len(bbox) < 4:
        return False, bbox
    
    x1, y1, x2, y2 = bbox
    
    # Garantir ordem correta
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    
    # Garantir limites da imagem
    x1 = max(0, min(x1, image_width))
    y1 = max(0, min(y1, image_height))
    x2 = max(0, min(x2, image_width))
    y2 = max(0, min(y2, image_height))
    
    # Verificar se box é válida (área > 0)
    if x2 <= x1 or y2 <= y1:
        return False, [x1, y1, x2, y2]
    
    return True, [x1, y1, x2, y2]

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando sistema de coordenadas precisas...")
    
    # Criar bounding boxes de teste
    box1 = BoundingBox(10, 20, 100, 80, confidence=0.9)
    box2 = BoundingBox(50, 40, 150, 120, confidence=0.8)
    
    print(f"✅ Box1: {box1.to_dict()}")
    print(f"✅ Box2: {box2.to_dict()}")
    print(f"✅ IoU: {box1.iou(box2):.3f}")
    print(f"✅ Distância: {box1.distance_to(box2):.2f}")
    
    # Testar manager
    manager = BoundingBoxManager()
    manager.add_box(box1)
    manager.add_box(box2)
    
    overlapping = manager.find_overlapping(box1, iou_threshold=0.1)
    print(f"✅ Boxes sobrepostas: {len(overlapping)}")
