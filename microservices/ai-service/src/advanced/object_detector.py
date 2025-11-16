"""
Object Detection Integration para PDFXY V2
Implementa modelos de detecção de objetos para campos e rótulos em documentos
"""

import logging
import numpy as np
import cv2
from PIL import Image
from typing import Dict, List, Any, Optional, Tuple
import fitz  # PyMuPDF
import os
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# Tentar importar bibliotecas necessárias
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("⚠️ PyTorch não disponível")

try:
    import torchvision
    from torchvision import transforms
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False
    logger.warning("⚠️ Torchvision não disponível")

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logger.warning("⚠️ YOLO (ultralytics) não disponível")

try:
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("⚠️ Transformers não disponível")

class ObjectDetector:
    """Detector de objetos usando modelos de deep learning"""
    
    def __init__(self, model_type: str = "yolo", use_gpu: bool = True):
        self.model_type = model_type.lower()
        self.model = None
        self.processor = None
        self.device = None
        self.initialized = False
        self.use_gpu = use_gpu and TORCH_AVAILABLE
        
        # Classes de objetos a detectar
        self.field_classes = ["field", "input_field", "form_field", "text_field", "checkbox", "radio"]
        self.label_classes = ["label", "text_label", "form_label", "heading", "title"]
        
        if not TORCH_AVAILABLE:
            logger.warning("⚠️ PyTorch não disponível para detecção de objetos")
            return
        
        try:
            self._initialize_model()
        except Exception as e:
            logger.warning(f"⚠️ Detector de objetos não pôde ser inicializado: {e}")
    
    def _initialize_model(self):
        """Inicializa o modelo de detecção"""
        try:
            logger.info(f"🎯 Inicializando detector de objetos: {self.model_type}")
            
            # Determinar device
            if self.use_gpu and torch.cuda.is_available():
                self.device = torch.device("cuda")
                logger.info("🚀 Usando GPU")
            else:
                self.device = torch.device("cpu")
                logger.info("💻 Usando CPU")
            
            if self.model_type == "yolo" and YOLO_AVAILABLE:
                # Tentar carregar YOLO
                try:
                    # Modelo YOLO pré-treinado para detecção genérica
                    model_path = os.getenv("YOLO_MODEL_PATH", "yolov8n.pt")
                    self.model = YOLO(model_path)
                    self.initialized = True
                    logger.info("✅ YOLO inicializado com sucesso")
                except Exception as e:
                    logger.warning(f"⚠️ Erro ao carregar YOLO: {e}")
                    self._initialize_fallback()
            
            elif self.model_type == "transformers" and TRANSFORMERS_AVAILABLE:
                # Tentar carregar modelo do Hugging Face
                try:
                    model_name = "facebook/detr-resnet-50"
                    self.processor = AutoImageProcessor.from_pretrained(model_name)
                    self.model = AutoModelForObjectDetection.from_pretrained(model_name)
                    self.model.to(self.device)
                    self.model.eval()
                    self.initialized = True
                    logger.info("✅ Transformers detector inicializado com sucesso")
                except Exception as e:
                    logger.warning(f"⚠️ Erro ao carregar Transformers detector: {e}")
                    self._initialize_fallback()
            
            else:
                # Fallback para OpenCV
                self._initialize_fallback()
            
        except Exception as e:
            logger.error(f"❌ Erro ao inicializar detector: {e}")
            import traceback
            logger.error(traceback.format_exc())
            self._initialize_fallback()
    
    def _initialize_fallback(self):
        """Inicializa detector fallback usando OpenCV"""
        logger.info("🔄 Usando detector fallback (OpenCV)")
        self.model = "opencv"
        self.initialized = True
    
    def detect_fields_and_labels(self, image: np.ndarray, 
                                  confidence_threshold: float = 0.5) -> Dict[str, Any]:
        """Detecta campos e rótulos em uma imagem"""
        if not self.initialized:
            return self._fallback_detection(image)
        
        try:
            start_time = time.time()
            
            if self.model_type == "yolo" and isinstance(self.model, YOLO):
                results = self._detect_with_yolo(image, confidence_threshold)
            elif self.model_type == "transformers" and self.model is not None:
                results = self._detect_with_transformers(image, confidence_threshold)
            else:
                results = self._detect_with_opencv(image)
            
            results["processing_time"] = time.time() - start_time
            results["model_type"] = self.model_type if self.initialized else "fallback"
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return self._fallback_detection(image)
    
    def _detect_with_yolo(self, image: np.ndarray, confidence_threshold: float) -> Dict[str, Any]:
        """Detecção usando YOLO"""
        try:
            # Converter para PIL se necessário
            if isinstance(image, np.ndarray):
                pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            else:
                pil_image = image
            
            # Executar detecção
            results = self.model(pil_image, conf=confidence_threshold)
            
            fields = []
            labels = []
            other_objects = []
            
            # Processar resultados
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # Obter coordenadas
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = self.model.names[class_id]
                    
                    bbox = [int(x1), int(y1), int(x2), int(y2)]
                    
                    # Classificar objeto
                    obj_type = self._classify_object(class_name, bbox, image.shape)
                    
                    detection = {
                        "id": f"{obj_type}_{len(fields) + len(labels) + len(other_objects)}",
                        "bbox": bbox,
                        "confidence": confidence,
                        "type": obj_type,
                        "class_name": class_name,
                        "class_id": class_id,
                        "area": (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                    }
                    
                    if obj_type == "field":
                        fields.append(detection)
                    elif obj_type == "label":
                        labels.append(detection)
                    else:
                        other_objects.append(detection)
            
            return {
                "success": True,
                "fields": fields,
                "labels": labels,
                "other_objects": other_objects,
                "total_detections": len(fields) + len(labels) + len(other_objects),
                "field_count": len(fields),
                "label_count": len(labels)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção YOLO: {e}")
            return self._detect_with_opencv(image)
    
    def _detect_with_transformers(self, image: np.ndarray, confidence_threshold: float) -> Dict[str, Any]:
        """Detecção usando Transformers"""
        try:
            # Converter para PIL
            if isinstance(image, np.ndarray):
                pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            else:
                pil_image = image
            
            # Processar imagem
            inputs = self.processor(images=pil_image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Fazer inferência
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            # Processar resultados
            target_sizes = torch.tensor([pil_image.size[::-1]]).to(self.device)
            results = self.processor.post_process_object_detection(
                outputs, threshold=confidence_threshold, target_sizes=target_sizes
            )[0]
            
            fields = []
            labels = []
            other_objects = []
            
            for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
                confidence = float(score)
                class_id = int(label)
                x1, y1, x2, y2 = box.cpu().numpy()
                
                bbox = [int(x1), int(y1), int(x2), int(y2)]
                class_name = self.model.config.id2label[class_id]
                
                # Classificar objeto
                obj_type = self._classify_object(class_name, bbox, image.shape)
                
                detection = {
                    "id": f"{obj_type}_{len(fields) + len(labels) + len(other_objects)}",
                    "bbox": bbox,
                    "confidence": confidence,
                    "type": obj_type,
                    "class_name": class_name,
                    "class_id": class_id,
                    "area": (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                }
                
                if obj_type == "field":
                    fields.append(detection)
                elif obj_type == "label":
                    labels.append(detection)
                else:
                    other_objects.append(detection)
            
            return {
                "success": True,
                "fields": fields,
                "labels": labels,
                "other_objects": other_objects,
                "total_detections": len(fields) + len(labels) + len(other_objects),
                "field_count": len(fields),
                "label_count": len(labels)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção Transformers: {e}")
            return self._detect_with_opencv(image)
    
    def _detect_with_opencv(self, image: np.ndarray) -> Dict[str, Any]:
        """Detecção usando OpenCV (fallback)"""
        try:
            fields = []
            labels = []
            
            # Converter para escala de cinza
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
            
            # Detectar retângulos (campos de formulário)
            # Usar threshold adaptativo
            thresh = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
            )
            
            # Encontrar contornos
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for i, contour in enumerate(contours):
                area = cv2.contourArea(contour)
                
                # Filtrar por tamanho
                if 100 < area < 50000:
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / h if h > 0 else 0
                    
                    # Classificar baseado em características
                    if 0.5 < aspect_ratio < 5:  # Campos geralmente têm aspect ratio moderado
                        # Verificar se há texto próximo (poderia ser label)
                        roi = gray[max(0, y-10):min(gray.shape[0], y+h+10), 
                                  max(0, x-10):min(gray.shape[1], x+w+10)]
                        
                        # Detectar bordas para identificar campos
                        edges = cv2.Canny(roi, 50, 150)
                        edge_density = np.sum(edges > 0) / (roi.shape[0] * roi.shape[1])
                        
                        if edge_density > 0.1:  # Campo tem bordas definidas
                            fields.append({
                                "id": f"field_{i}",
                                "bbox": [x, y, x + w, y + h],
                                "confidence": 0.7,
                                "type": "field",
                                "class_name": "form_field",
                                "area": area,
                                "aspect_ratio": aspect_ratio
                            })
                        else:
                            labels.append({
                                "id": f"label_{i}",
                                "bbox": [x, y, x + w, y + h],
                                "confidence": 0.6,
                                "type": "label",
                                "class_name": "text_label",
                                "area": area,
                                "aspect_ratio": aspect_ratio
                            })
            
            return {
                "success": True,
                "fields": fields,
                "labels": labels,
                "other_objects": [],
                "total_detections": len(fields) + len(labels),
                "field_count": len(fields),
                "label_count": len(labels)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção OpenCV: {e}")
            return {
                "success": False,
                "fields": [],
                "labels": [],
                "other_objects": [],
                "total_detections": 0,
                "field_count": 0,
                "label_count": 0,
                "error": str(e)
            }
    
    def _classify_object(self, class_name: str, bbox: List[int], image_shape: Tuple) -> str:
        """Classifica objeto como campo ou rótulo"""
        class_lower = class_name.lower()
        
        # Verificar se é campo
        for field_class in self.field_classes:
            if field_class in class_lower:
                return "field"
        
        # Verificar se é label
        for label_class in self.label_classes:
            if label_class in class_lower:
                return "label"
        
        # Classificação baseada em características geométricas
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        aspect_ratio = width / height if height > 0 else 0
        area = width * height
        
        # Campos geralmente têm aspect ratio mais largo e área média
        if aspect_ratio > 2 and 500 < area < 50000:
            return "field"
        elif aspect_ratio < 1.5 and area < 10000:
            return "label"
        else:
            return "other"
    
    def _fallback_detection(self, image: np.ndarray) -> Dict[str, Any]:
        """Detecção fallback"""
        return self._detect_with_opencv(image)
    
    def detect_from_pdf(self, pdf_path: str, page_numbers: Optional[List[int]] = None,
                       confidence_threshold: float = 0.5) -> Dict[str, Any]:
        """Detecta campos e rótulos em um PDF"""
        try:
            logger.info(f"📄 Detectando objetos no PDF: {pdf_path}")
            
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
                
                # Converter para imagem com alta resolução
                mat = fitz.Matrix(2.0, 2.0)
                pix = page.get_pixmap(matrix=mat)
                img_data = pix.tobytes("png")
                
                # Converter para OpenCV
                nparr = np.frombuffer(img_data, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                # Detectar objetos
                result = self.detect_fields_and_labels(image, confidence_threshold)
                result['page_number'] = page_num + 1
                all_page_results.append(result)
            
            doc.close()
            
            # Consolidar resultados
            consolidated = self._consolidate_page_results(all_page_results)
            
            return {
                "success": True,
                "pdf_path": pdf_path,
                "total_pages": total_pages,
                "pages_processed": len(page_numbers),
                "page_results": all_page_results,
                "consolidated_results": consolidated
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de PDF: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                "success": False,
                "pdf_path": pdf_path,
                "error": str(e),
                "page_results": [],
                "consolidated_results": {}
            }
    
    def _consolidate_page_results(self, page_results: List[Dict]) -> Dict[str, Any]:
        """Consolida resultados de múltiplas páginas"""
        total_fields = []
        total_labels = []
        total_processing_time = 0.0
        
        for page_result in page_results:
            if page_result.get("success"):
                total_fields.extend(page_result.get("fields", []))
                total_labels.extend(page_result.get("labels", []))
                total_processing_time += page_result.get("processing_time", 0.0)
        
        # Calcular estatísticas
        field_confidences = [f.get("confidence", 0.0) for f in total_fields]
        label_confidences = [l.get("confidence", 0.0) for l in total_labels]
        
        return {
            "total_fields": len(total_fields),
            "total_labels": len(total_labels),
            "total_detections": len(total_fields) + len(total_labels),
            "average_field_confidence": sum(field_confidences) / len(field_confidences) if field_confidences else 0.0,
            "average_label_confidence": sum(label_confidences) / len(label_confidences) if label_confidences else 0.0,
            "total_processing_time": total_processing_time,
            "average_processing_time_per_page": total_processing_time / len(page_results) if page_results else 0.0
        }
    
    def match_fields_with_labels(self, fields: List[Dict], labels: List[Dict]) -> List[Dict]:
        """Combina campos com seus rótulos correspondentes"""
        matched_pairs = []
        
        for field in fields:
            field_bbox = field["bbox"]
            fx1, fy1, fx2, fy2 = field_bbox
            field_center_y = (fy1 + fy2) / 2
            
            best_match = None
            min_distance = float('inf')
            
            for label in labels:
                label_bbox = label["bbox"]
                lx1, ly1, lx2, ly2 = label_bbox
                label_center_y = (ly1 + ly2) / 2
                
                # Verificar se estão na mesma linha (tolerância de 20 pixels)
                if abs(field_center_y - label_center_y) < 20:
                    # Calcular distância horizontal
                    distance = abs(lx2 - fx1) if lx2 < fx1 else abs(lx1 - fx2)
                    
                    if distance < min_distance and distance < 200:  # Máximo 200 pixels
                        min_distance = distance
                        best_match = label
            
            if best_match:
                matched_pairs.append({
                    "field": field,
                    "label": best_match,
                    "distance": min_distance,
                    "confidence": (field["confidence"] + best_match["confidence"]) / 2
                })
            else:
                matched_pairs.append({
                    "field": field,
                    "label": None,
                    "distance": None,
                    "confidence": field["confidence"]
                })
        
        return matched_pairs

class FieldLabelDetector:
    """Detector especializado para campos e rótulos"""
    
    def __init__(self, model_type: str = "yolo"):
        self.detector = ObjectDetector(model_type)
    
    def detect_form_structure(self, image: np.ndarray, 
                             confidence_threshold: float = 0.5) -> Dict[str, Any]:
        """Detecta estrutura completa do formulário"""
        try:
            # Detectar campos e rótulos
            detection_result = self.detector.detect_fields_and_labels(image, confidence_threshold)
            
            if not detection_result["success"]:
                return detection_result
            
            fields = detection_result["fields"]
            labels = detection_result["labels"]
            
            # Combinar campos com rótulos
            matched_pairs = self.detector.match_fields_with_labels(fields, labels)
            
            # Analisar estrutura
            structure_analysis = self._analyze_structure(fields, labels, matched_pairs)
            
            return {
                "success": True,
                "detection_result": detection_result,
                "matched_pairs": matched_pairs,
                "structure_analysis": structure_analysis,
                "processing_time": detection_result.get("processing_time", 0.0)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de estrutura: {e}")
            return {
                "success": False,
                "error": str(e),
                "detection_result": {},
                "matched_pairs": [],
                "structure_analysis": {}
            }
    
    def _analyze_structure(self, fields: List[Dict], labels: List[Dict], 
                          matched_pairs: List[Dict]) -> Dict[str, Any]:
        """Analisa estrutura do formulário"""
        try:
            # Calcular estatísticas
            matched_count = sum(1 for p in matched_pairs if p["label"] is not None)
            unmatched_fields = len(fields) - matched_count
            
            # Analisar layout
            field_positions = [f["bbox"] for f in fields]
            label_positions = [l["bbox"] for l in labels]
            
            # Verificar alinhamento vertical
            vertical_alignment = self._check_vertical_alignment(field_positions)
            
            # Verificar alinhamento horizontal
            horizontal_alignment = self._check_horizontal_alignment(field_positions)
            
            return {
                "total_fields": len(fields),
                "total_labels": len(labels),
                "matched_pairs": matched_count,
                "unmatched_fields": unmatched_fields,
                "match_rate": matched_count / len(fields) if fields else 0.0,
                "vertical_alignment": vertical_alignment,
                "horizontal_alignment": horizontal_alignment,
                "layout_type": self._classify_layout_type(fields, labels)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na análise de estrutura: {e}")
            return {}
    
    def _check_vertical_alignment(self, positions: List[List[int]]) -> bool:
        """Verifica se há alinhamento vertical"""
        if len(positions) < 2:
            return False
        
        # Agrupar por coordenada X similar
        x_groups = {}
        for pos in positions:
            x_center = (pos[0] + pos[2]) / 2
            x_key = int(x_center / 50) * 50  # Agrupar por 50 pixels
            
            if x_key not in x_groups:
                x_groups[x_key] = []
            x_groups[x_key].append(pos)
        
        # Verificar se há múltiplos elementos em grupos
        return any(len(group) > 1 for group in x_groups.values())
    
    def _check_horizontal_alignment(self, positions: List[List[int]]) -> bool:
        """Verifica se há alinhamento horizontal"""
        if len(positions) < 2:
            return False
        
        # Agrupar por coordenada Y similar
        y_groups = {}
        for pos in positions:
            y_center = (pos[1] + pos[3]) / 2
            y_key = int(y_center / 50) * 50  # Agrupar por 50 pixels
            
            if y_key not in y_groups:
                y_groups[y_key] = []
            y_groups[y_key].append(pos)
        
        # Verificar se há múltiplos elementos em grupos
        return any(len(group) > 1 for group in y_groups.values())
    
    def _classify_layout_type(self, fields: List[Dict], labels: List[Dict]) -> str:
        """Classifica tipo de layout"""
        if len(fields) > 20:
            return "complex_form"
        elif len(fields) > 10:
            return "standard_form"
        elif len(fields) > 5:
            return "simple_form"
        else:
            return "minimal_form"

# Função de conveniência
def detect_fields_and_labels(image: np.ndarray, model_type: str = "yolo") -> Dict[str, Any]:
    """Função de conveniência para detecção"""
    detector = ObjectDetector(model_type)
    return detector.detect_fields_and_labels(image)

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando sistema de detecção de objetos...")
    
    detector = ObjectDetector()
    print(f"✅ Detector inicializado: {detector.initialized}")
    print(f"📊 Tipo de modelo: {detector.model_type}")
    print(f"🖥️  Device: {detector.device}")
