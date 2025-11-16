"""
LayoutLM Integration Avançada para PDFXY V2
Implementa modelos LayoutLM para detecção de layout e extração de documentos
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
    from transformers import (
        LayoutLMv3Processor, 
        LayoutLMv3Model,
        LayoutLMv2Processor,
        LayoutLMv2Model,
        AutoProcessor,
        AutoModel
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("⚠️ Transformers não disponível")

class LayoutLMExtractor:
    """Extrator usando LayoutLM para análise de layout"""
    
    def __init__(self, model_name: str = None, use_gpu: bool = True):
        self.model_name = model_name or os.getenv("LAYOUTLM_MODEL_NAME", "microsoft/layoutlmv3-base")
        self.processor = None
        self.model = None
        self.device = None
        self.initialized = False
        self.use_gpu = use_gpu and TORCH_AVAILABLE
        
        if not TRANSFORMERS_AVAILABLE:
            logger.warning("⚠️ LayoutLM não disponível - bibliotecas não instaladas")
            return
        
        if not TORCH_AVAILABLE:
            logger.warning("⚠️ LayoutLM não disponível - PyTorch não instalado")
            return
        
        try:
            self._initialize_model()
        except Exception as e:
            logger.warning(f"⚠️ LayoutLM não pôde ser inicializado: {e}")
    
    def _initialize_model(self):
        """Inicializa o modelo LayoutLM"""
        try:
            logger.info(f"🧠 Inicializando LayoutLM: {self.model_name}")
            
            # Determinar device
            if self.use_gpu and torch.cuda.is_available():
                self.device = torch.device("cuda")
                logger.info("🚀 Usando GPU")
            else:
                self.device = torch.device("cpu")
                logger.info("💻 Usando CPU")
            
            # Carregar processor e modelo baseado no nome
            if "layoutlmv3" in self.model_name.lower():
                try:
                    processor_path = os.getenv("LAYOUTLM_PROCESSOR_PATH", self.model_name)
                    model_path = os.getenv("LAYOUTLM_MODEL_PATH", self.model_name)
                    self.processor = LayoutLMv3Processor.from_pretrained(processor_path)
                    self.model = LayoutLMv3Model.from_pretrained(model_path)
                except Exception as e:
                    logger.warning(f"⚠️ Erro ao carregar LayoutLMv3, tentando AutoProcessor: {e}")
                    self.processor = AutoProcessor.from_pretrained(self.model_name)
                    self.model = AutoModel.from_pretrained(self.model_name)
            elif "layoutlmv2" in self.model_name.lower():
                try:
                    processor_path = os.getenv("LAYOUTLM_PROCESSOR_PATH", self.model_name)
                    model_path = os.getenv("LAYOUTLM_MODEL_PATH", self.model_name)
                    self.processor = LayoutLMv2Processor.from_pretrained(processor_path)
                    self.model = LayoutLMv2Model.from_pretrained(model_path)
                except Exception as e:
                    logger.warning(f"⚠️ Erro ao carregar LayoutLMv2, tentando AutoProcessor: {e}")
                    self.processor = AutoProcessor.from_pretrained(self.model_name)
                    self.model = AutoModel.from_pretrained(self.model_name)
            else:
                # Tentar AutoProcessor/AutoModel como fallback
                self.processor = AutoProcessor.from_pretrained(self.model_name)
                self.model = AutoModel.from_pretrained(self.model_name)
            
            # Mover para device
            self.model.to(self.device)
            self.model.eval()
            
            self.initialized = True
            logger.info(f"✅ LayoutLM inicializado com sucesso: {self.model_name}")
            
        except Exception as e:
            logger.error(f"❌ Erro ao inicializar LayoutLM: {e}")
            import traceback
            logger.error(traceback.format_exc())
            self.initialized = False
    
    def extract_layout(self, image: np.ndarray, ocr_results: Optional[List[Dict]] = None) -> Dict[str, Any]:
        """Extrai layout usando LayoutLM com opção de usar OCR pré-processado"""
        if not self.initialized:
            return self._fallback_extraction(image)
        
        try:
            start_time = time.time()
            
            # Converter imagem para PIL
            if len(image.shape) == 3:
                pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            else:
                pil_image = Image.fromarray(image)
            
            # Se OCR results fornecidos, usar para melhorar extração
            words = []
            boxes = []
            if ocr_results:
                for ocr_result in ocr_results:
                    words.append(ocr_result.get('text', ''))
                    boxes.append(ocr_result.get('bbox', [0, 0, 0, 0]))
            
            # Processar com LayoutLM
            if words and boxes:
                # Usar OCR pré-processado
                inputs = self.processor(
                    pil_image,
                    words,
                    boxes=boxes,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512
                )
            else:
                # Processar apenas imagem
                inputs = self.processor(
                    pil_image,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512
                )
            
            # Mover inputs para device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Fazer inferência
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            # Extrair informações de layout
            layout_info = self._process_layout_outputs(
                inputs, outputs, pil_image, ocr_results
            )
            
            processing_time = time.time() - start_time
            
            return {
                "success": True,
                "model": "layoutlm",
                "model_name": self.model_name,
                "layout_info": layout_info,
                "processing_time": processing_time,
                "device": str(self.device)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na extração LayoutLM: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return self._fallback_extraction(image)
    
    def _process_layout_outputs(self, inputs, outputs, image: Image.Image, 
                               ocr_results: Optional[List[Dict]] = None) -> Dict[str, Any]:
        """Processa as saídas do LayoutLM"""
        try:
            # Extrair hidden states
            if hasattr(outputs, 'last_hidden_state'):
                hidden_states = outputs.last_hidden_state
            elif hasattr(outputs, 'hidden_states'):
                hidden_states = outputs.hidden_states[-1]
            else:
                hidden_states = outputs[0] if isinstance(outputs, tuple) else outputs
            
            # Extrair informações de layout
            text_blocks = []
            fields = []
            tables = []
            figures = []
            
            # Obter dimensões da imagem
            img_width, img_height = image.size
            
            # Processar bboxes se disponíveis
            if 'bbox' in inputs:
                bboxes = inputs['bbox'].squeeze().cpu().numpy()
                
                # Obter palavras se disponíveis
                words = []
                if ocr_results:
                    words = [r.get('text', '') for r in ocr_results]
                elif 'input_ids' in inputs:
                    # Tentar decodificar tokens
                    try:
                        tokens = self.processor.tokenizer.convert_ids_to_tokens(
                            inputs['input_ids'].squeeze().cpu().numpy()
                        )
                        words = [t for t in tokens if t not in ['[CLS]', '[SEP]', '[PAD]']]
                    except:
                        words = []
                
                # Processar cada elemento
                for i, bbox in enumerate(bboxes):
                    if len(bbox) >= 4:
                        x1, y1, x2, y2 = bbox[:4]
                        
                        # Normalizar coordenadas se necessário
                        if x1 < 0 or y1 < 0 or x2 > img_width or y2 > img_height:
                            # Bbox pode estar em formato normalizado
                            x1 = int(x1 * img_width / 1000)
                            y1 = int(y1 * img_height / 1000)
                            x2 = int(x2 * img_width / 1000)
                            y2 = int(y2 * img_height / 1000)
                        else:
                            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                        
                        # Obter texto correspondente
                        text = words[i] if i < len(words) else ""
                        
                        # Classificar elemento baseado em características
                        element_type = self._classify_element_by_features(
                            x1, y1, x2, y2, text, hidden_states[i] if i < hidden_states.shape[1] else None
                        )
                        
                        element = {
                            "id": f"layoutlm_{element_type}_{i}",
                            "text": text,
                            "bbox": [x1, y1, x2, y2],
                            "type": element_type,
                            "confidence": 0.8  # Confiança padrão
                        }
                        
                        if element_type == "text_block":
                            text_blocks.append(element)
                        elif element_type == "form_field":
                            fields.append(element)
                        elif element_type == "table":
                            tables.append(element)
                        elif element_type == "figure":
                            figures.append(element)
            
            # Análise de relações espaciais
            spatial_relations = self._analyze_spatial_relations(text_blocks + fields)
            
            return {
                "text_blocks": text_blocks,
                "fields": fields,
                "tables": tables,
                "figures": figures,
                "spatial_relations": spatial_relations,
                "total_elements": len(text_blocks) + len(fields) + len(tables) + len(figures),
                "layout_analysis": {
                    "has_form_fields": len(fields) > 0,
                    "has_tables": len(tables) > 0,
                    "has_figures": len(figures) > 0,
                    "field_density": len(fields) / max(len(text_blocks), 1) if text_blocks else 0
                }
            }
            
        except Exception as e:
            logger.error(f"❌ Erro no processamento de layout: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                "text_blocks": [],
                "fields": [],
                "tables": [],
                "figures": [],
                "spatial_relations": {},
                "total_elements": 0,
                "layout_analysis": {}
            }
    
    def _classify_element_by_features(self, x1: int, y1: int, x2: int, y2: int, 
                                     text: str, hidden_state: Optional[Any] = None) -> str:
        """Classifica elemento baseado em características"""
        width = x2 - x1
        height = y2 - y1
        area = width * height
        aspect_ratio = width / height if height > 0 else 0
        
        # Classificação baseada em características geométricas
        if area < 100:
            return "unknown"
        elif aspect_ratio > 5:
            # Muito largo - provavelmente campo de texto
            return "form_field"
        elif aspect_ratio < 0.3:
            # Muito alto - provavelmente campo de assinatura
            return "form_field"
        elif width > 300 and height > 200:
            # Grande - pode ser tabela ou figura
            if text and len(text) > 10:
                return "table"
            else:
                return "figure"
        elif text and len(text.strip()) > 0:
            return "text_block"
        else:
            return "form_field"
    
    def _analyze_spatial_relations(self, elements: List[Dict]) -> Dict[str, Any]:
        """Analisa relações espaciais entre elementos"""
        relations = {
            "vertical_alignments": [],
            "horizontal_alignments": [],
            "field_label_pairs": []
        }
        
        # Agrupar elementos por posição vertical
        y_positions = {}
        for element in elements:
            y_center = (element['bbox'][1] + element['bbox'][3]) / 2
            y_key = int(y_center / 10) * 10  # Agrupar por 10 pixels
            if y_key not in y_positions:
                y_positions[y_key] = []
            y_positions[y_key].append(element)
        
        # Identificar alinhamentos verticais
        for y_pos, elems in y_positions.items():
            if len(elems) > 1:
                relations["vertical_alignments"].append({
                    "y_position": y_pos,
                    "elements": [e['id'] for e in elems],
                    "count": len(elems)
                })
        
        # Identificar pares campo-label
        fields = [e for e in elements if e['type'] == 'form_field']
        labels = [e for e in elements if e['type'] == 'text_block']
        
        for field in fields:
            fx1, fy1, fx2, fy2 = field['bbox']
            field_y_center = (fy1 + fy2) / 2
            
            # Procurar label mais próximo horizontalmente
            closest_label = None
            min_distance = float('inf')
            
            for label in labels:
                lx1, ly1, lx2, ly2 = label['bbox']
                label_y_center = (ly1 + ly2) / 2
                
                # Verificar se estão na mesma linha
                if abs(field_y_center - label_y_center) < 20:
                    distance = abs(lx2 - fx1)  # Distância horizontal
                    if distance < min_distance:
                        min_distance = distance
                        closest_label = label
            
            if closest_label and min_distance < 200:
                relations["field_label_pairs"].append({
                    "field_id": field['id'],
                    "label_id": closest_label['id'],
                    "label_text": closest_label.get('text', ''),
                    "distance": min_distance
                })
        
        return relations
    
    def _fallback_extraction(self, image: np.ndarray) -> Dict[str, Any]:
        """Extração fallback usando OpenCV quando LayoutLM não está disponível"""
        try:
            logger.info("🔄 Usando extração fallback (OpenCV)")
            
            # Detectar campos usando OpenCV
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
            thresh = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
            )
            
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            fields = []
            for i, contour in enumerate(contours):
                area = cv2.contourArea(contour)
                if 100 < area < 10000:
                    x, y, w, h = cv2.boundingRect(contour)
                    fields.append({
                        "id": f"fallback_field_{i}",
                        "bbox": [x, y, x + w, y + h],
                        "confidence": 0.7,
                        "type": "form_field",
                        "text": "",
                        "label": f"Field {i}"
                    })
            
            return {
                "success": True,
                "model": "fallback_opencv",
                "layout_info": {
                    "text_blocks": [],
                    "fields": fields,
                    "tables": [],
                    "figures": [],
                    "spatial_relations": {},
                    "total_elements": len(fields),
                    "layout_analysis": {
                        "has_form_fields": len(fields) > 0,
                        "has_tables": False,
                        "has_figures": False,
                        "field_density": 0
                    }
                },
                "processing_time": 0.1,
                "device": "cpu"
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na extração fallback: {e}")
            return {
                "success": False,
                "model": "fallback_opencv",
                "layout_info": {
                    "text_blocks": [],
                    "fields": [],
                    "tables": [],
                    "figures": [],
                    "spatial_relations": {},
                    "total_elements": 0,
                    "layout_analysis": {}
                },
                "processing_time": 0.0,
                "device": "cpu",
                "error": str(e)
            }
    
    def extract_from_pdf(self, pdf_path: str, page_numbers: Optional[List[int]] = None,
                         ocr_results: Optional[Dict[int, List[Dict]]] = None) -> Dict[str, Any]:
        """Extrai layout de um PDF usando LayoutLM"""
        try:
            logger.info(f"📄 Extraindo layout do PDF: {pdf_path}")
            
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
                
                # Obter OCR results para esta página se disponível
                page_ocr = ocr_results.get(page_num, []) if ocr_results else None
                
                # Extrair layout
                result = self.extract_layout(image, page_ocr)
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
            logger.error(f"❌ Erro na extração de PDF: {e}")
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
        total_text_blocks = []
        total_fields = []
        total_tables = []
        total_figures = []
        total_processing_time = 0.0
        
        for page_result in page_results:
            layout_info = page_result.get('layout_info', {})
            total_text_blocks.extend(layout_info.get('text_blocks', []))
            total_fields.extend(layout_info.get('fields', []))
            total_tables.extend(layout_info.get('tables', []))
            total_figures.extend(layout_info.get('figures', []))
            total_processing_time += page_result.get('processing_time', 0.0)
        
        return {
            "total_text_blocks": len(total_text_blocks),
            "total_fields": len(total_fields),
            "total_tables": len(total_tables),
            "total_figures": len(total_figures),
            "total_elements": len(total_text_blocks) + len(total_fields) + len(total_tables) + len(total_figures),
            "total_processing_time": total_processing_time,
            "average_processing_time_per_page": total_processing_time / len(page_results) if page_results else 0.0
        }

class LayoutLMAnalyzer:
    """Analisador de layout usando LayoutLM"""
    
    def __init__(self, model_name: str = "microsoft/layoutlmv3-base"):
        self.extractor = LayoutLMExtractor(model_name)
    
    def analyze_document_structure(self, image: np.ndarray, 
                                   ocr_results: Optional[List[Dict]] = None) -> Dict[str, Any]:
        """Analisa a estrutura do documento"""
        try:
            layout_result = self.extractor.extract_layout(image, ocr_results)
            
            if not layout_result["success"]:
                return layout_result
            
            layout_info = layout_result["layout_info"]
            
            # Analisar estrutura
            structure_analysis = self._analyze_structure(layout_info)
            
            return {
                "success": True,
                "layout_result": layout_result,
                "structure_analysis": structure_analysis,
                "confidence": layout_result.get("processing_time", 0.0)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na análise de estrutura: {e}")
            return {
                "success": False,
                "error": str(e),
                "structure_analysis": {}
            }
    
    def _analyze_structure(self, layout_info: Dict[str, Any]) -> Dict[str, Any]:
        """Analisa a estrutura do layout"""
        try:
            text_blocks = layout_info.get("text_blocks", [])
            fields = layout_info.get("fields", [])
            tables = layout_info.get("tables", [])
            figures = layout_info.get("figures", [])
            spatial_relations = layout_info.get("spatial_relations", {})
            
            # Agrupar elementos por região
            regions = self._group_by_regions(text_blocks + fields)
            
            # Identificar padrões
            patterns = self._identify_patterns(regions, spatial_relations)
            
            return {
                "total_regions": len(regions),
                "regions": regions[:10],  # Limitar para não sobrecarregar resposta
                "patterns": patterns,
                "field_density": len(fields) / max(len(text_blocks), 1) if text_blocks else 0,
                "layout_type": self._classify_layout_type(regions, fields, tables),
                "spatial_analysis": {
                    "vertical_alignments": len(spatial_relations.get("vertical_alignments", [])),
                    "field_label_pairs": len(spatial_relations.get("field_label_pairs", []))
                }
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na análise de estrutura: {e}")
            return {}
    
    def _group_by_regions(self, elements: List[Dict]) -> List[Dict]:
        """Agrupa elementos por região"""
        regions = []
        
        for element in elements:
            bbox = element["bbox"]
            x1, y1, x2, y2 = bbox
            
            # Encontrar região existente próxima
            added_to_region = False
            for region in regions:
                region_bbox = region["bbox"]
                rx1, ry1, rx2, ry2 = region_bbox
                
                # Verificar proximidade (50 pixels de tolerância)
                if (abs(x1 - rx1) < 50 and abs(y1 - ry1) < 50):
                    region["elements"].append(element)
                    # Expandir região
                    region["bbox"] = [
                        min(x1, rx1), min(y1, ry1),
                        max(x2, rx2), max(y2, ry2)
                    ]
                    added_to_region = True
                    break
            
            if not added_to_region:
                regions.append({
                    "bbox": bbox,
                    "elements": [element],
                    "type": element.get("type", "unknown")
                })
        
        return regions
    
    def _identify_patterns(self, regions: List[Dict], spatial_relations: Dict) -> Dict[str, Any]:
        """Identifica padrões no layout"""
        patterns = {
            "form_fields": 0,
            "text_blocks": 0,
            "vertical_alignment": len(spatial_relations.get("vertical_alignments", [])) > 0,
            "horizontal_alignment": False,
            "field_label_pairs": len(spatial_relations.get("field_label_pairs", []))
        }
        
        for region in regions:
            elements = region["elements"]
            for element in elements:
                if element.get("type") == "form_field":
                    patterns["form_fields"] += 1
                elif element.get("type") == "text_block":
                    patterns["text_blocks"] += 1
        
        return patterns
    
    def _classify_layout_type(self, regions: List[Dict], fields: List[Dict], 
                             tables: List[Dict]) -> str:
        """Classifica o tipo de layout"""
        if len(tables) > 0:
            return "table_document"
        elif len(fields) > 10:
            return "complex_form"
        elif len(fields) > 5:
            return "standard_form"
        elif len(regions) > 10:
            return "complex_layout"
        else:
            return "simple_layout"

# Função de conveniência
def extract_layout_with_layoutlm(image: np.ndarray, ocr_results: Optional[List[Dict]] = None) -> Dict[str, Any]:
    """Função de conveniência para extração de layout"""
    extractor = LayoutLMExtractor()
    return extractor.extract_layout(image, ocr_results)

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando sistema LayoutLM...")
    
    extractor = LayoutLMExtractor()
    print(f"✅ LayoutLM inicializado: {extractor.initialized}")
    print(f"📊 Modelo: {extractor.model_name}")
    print(f"🖥️  Device: {extractor.device}")
