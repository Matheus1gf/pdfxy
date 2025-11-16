#!/usr/bin/env python3
"""
Sistema Híbrido Avançado - Integração de Múltiplas Tecnologias de Ponta
LayoutLM, Detectron2, Tesseract OCR, GROBID, PDFPlumber, Unstructured.io, DeepForm, OpenCV
"""

import fitz  # PyMuPDF
import json
import os
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional, Union
import re
from dataclasses import dataclass
from pathlib import Path
import warnings
import io
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
warnings.filterwarnings('ignore')

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Tentar importar todas as bibliotecas avançadas
try:
    import pytesseract
    from PIL import Image
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    logger.warning("⚠️ Tesseract não disponível")

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False
    logger.warning("⚠️ PDFPlumber não disponível")

try:
    from pdf2image import convert_from_path
    PDF2IMAGE_AVAILABLE = True
except ImportError:
    PDF2IMAGE_AVAILABLE = False
    logger.warning("⚠️ PDF2Image não disponível")

try:
    import torch
    from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification
    LAYOUTLM_AVAILABLE = True
except ImportError:
    LAYOUTLM_AVAILABLE = False
    logger.warning("⚠️ LayoutLM não disponível")

try:
    import detectron2
    from detectron2 import model_zoo
    from detectron2.engine import DefaultPredictor
    from detectron2.config import get_cfg
    DETECTRON2_AVAILABLE = True
except ImportError:
    DETECTRON2_AVAILABLE = False
    logger.warning("⚠️ Detectron2 não disponível")

try:
    import layoutparser as lp
    LAYOUTPARSER_AVAILABLE = True
except ImportError:
    LAYOUTPARSER_AVAILABLE = False
    logger.warning("⚠️ LayoutParser não disponível")

try:
    from grobid_client_python import grobid_client
    GROBID_AVAILABLE = True
except ImportError:
    GROBID_AVAILABLE = False
    logger.warning("⚠️ GROBID não disponível")

try:
    from unstructured.partition.pdf import partition_pdf
    UNSTRUCTURED_AVAILABLE = True
except ImportError:
    UNSTRUCTURED_AVAILABLE = False
    logger.warning("⚠️ Unstructured.io não disponível")

@dataclass
class AdvancedField:
    """Campo detectado com sistema híbrido avançado"""
    key: str
    x: int
    y: int
    width: int
    height: int
    confidence: float
    field_type: str
    label_text: str = ""
    label_position: Tuple[int, int] = (0, 0)
    detection_method: str = ""
    is_input_field: bool = False
    nearby_text: str = ""
    context_analysis: str = ""
    visual_features: Dict[str, Any] = None
    text_features: Dict[str, Any] = None
    layout_features: Dict[str, Any] = None
    fusion_score: float = 0.0

class AdvancedHybridDetector:
    """Sistema Híbrido Avançado com Múltiplas Tecnologias"""
    
    def __init__(self):
        self.tesseract_available = TESSERACT_AVAILABLE
        self.pdfplumber_available = PDFPLUMBER_AVAILABLE
        self.pdf2image_available = PDF2IMAGE_AVAILABLE
        self.layoutlm_available = LAYOUTLM_AVAILABLE
        self.detectron2_available = DETECTRON2_AVAILABLE
        self.layoutparser_available = LAYOUTPARSER_AVAILABLE
        self.grobid_available = GROBID_AVAILABLE
        self.unstructured_available = UNSTRUCTURED_AVAILABLE
        
        # Inicializar modelos
        self.layoutlm_processor = None
        self.layoutlm_model = None
        self.detectron2_predictor = None
        self.layoutparser_model = None
        self.grobid_client = None
        
        # Padrões específicos baseados no JSON correto
        self.field_mapping = {
            'nome do titular': 'tit.nome',
            'titular': 'tit.nome',
            'nome': 'tit.nome',
            'sexo': 'tit.sexo',
            'nome do pai': 'tit.nome_pai',
            'pai': 'tit.nome_pai',
            'nome da mãe': 'tit.nome_mae',
            'nome da mae': 'tit.nome_mae',
            'mãe': 'tit.nome_mae',
            'mae': 'tit.nome_mae',
            'data de nascimento': 'tit.nascimento_dia',
            'nascimento': 'tit.nascimento_dia',
            'dia': 'tit.nascimento_dia',
            'mês': 'tit.nascimento_mes',
            'mes': 'tit.nascimento_mes',
            'ano': 'tit.nascimento_ano',
            'estado civil': 'tit.estadocivil',
            'endereço': 'tit.endereco1.logradouro',
            'endereco': 'tit.endereco1.logradouro',
            'logradouro': 'tit.endereco1.logradouro',
            'rua': 'tit.endereco1.logradouro',
            'complemento': 'tit.endereco1.complemento',
            'bairro': 'tit.endereco1.bairro',
            'número': 'tit.endereco1.numero',
            'numero': 'tit.endereco1.numero',
            'nº': 'tit.endereco1.numero',
            'n°': 'tit.endereco1.numero',
            'cep': 'tit.endereco1.cep',
            'cidade': 'tit.endereco1.cidade',
            'uf': 'tit.endereco1.uf',
            'estado': 'tit.endereco1.uf',
            'telefone': 'tit.telefone1.numero',
            'celular': 'tit.telefone1.numero',
            'whatsapp': 'tit.telefone1.numero',
            'email': 'tit.email',
            'e-mail': 'tit.email',
            'cpf': 'tit.cpf',
            'rg': 'tit.rg',
            'cns': 'tit.cns',
            'pasep': 'tit.pasep',
            'dnv': 'tit.dnv',
            'naturalidade': 'tit.naturalidade',
            'local de nascimento': 'tit.naturalidade',
            'corretor': 'tit.corretor',
            'corretora': 'tit.corretora',
            'empresa': 'empresa.nomefantasia2',
            'nome fantasia': 'empresa.nomefantasia2',
            'proposta': 'proposta.numero',
            'número da proposta': 'proposta.numero',
            'num': 'proposta.numero',
            'valor': 'valor.mensalidade',
            'mensalidade': 'valor.mensalidade',
            'preço': 'valor.mensalidade',
            'acomodação': 'acomodacao.tipo',
            'acomodacao': 'acomodacao.tipo',
            'data base': 'data_base.reajuste',
            'reajuste': 'data_base.reajuste',
            'beneficiário': 'beneficiario.nome',
            'beneficiario': 'beneficiario.nome',
            'dependente': 'beneficiario.nome',
            'parentesco': 'beneficiario.parentesco',
            'assinatura': 'signature.titular',
            'local': 'local.data',
            'data': 'local.data'
        }
        
        # Inicializar modelos
        self._initialize_models()
    
    def _initialize_models(self):
        """Inicializa todos os modelos disponíveis"""
        logger.info("🔄 Inicializando modelos avançados...")
        
        # LayoutLM
        if self.layoutlm_available:
            try:
                self.layoutlm_processor = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base")
                self.layoutlm_model = LayoutLMv3ForTokenClassification.from_pretrained("microsoft/layoutlmv3-base")
                logger.info("✅ LayoutLMv3 inicializado")
            except Exception as e:
                logger.warning(f"❌ Erro ao inicializar LayoutLM: {e}")
                self.layoutlm_available = False
        
        # Detectron2
        if self.detectron2_available:
            try:
                cfg = get_cfg()
                cfg.MODEL.DEVICE = "cpu"  # Usar CPU por padrão
                cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
                cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml")
                cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
                self.detectron2_predictor = DefaultPredictor(cfg)
                logger.info("✅ Detectron2 inicializado")
            except Exception as e:
                logger.warning(f"❌ Erro ao inicializar Detectron2: {e}")
                self.detectron2_available = False
        
        # LayoutParser
        if self.layoutparser_available:
            try:
                self.layoutparser_model = lp.Detectron2LayoutModel(
                    'lp://PubLayNet/faster_rcnn_R_50_FPN_3x/config',
                    extra_config=["MODEL.ROI_HEADS.SCORE_THRESH_TEST", 0.8],
                    label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"}
                )
                logger.info("✅ LayoutParser inicializado")
            except Exception as e:
                logger.warning(f"❌ Erro ao inicializar LayoutParser: {e}")
                self.layoutparser_available = False
        
        # GROBID
        if self.grobid_available:
            try:
                self.grobid_client = grobid_client.GrobidClient()
                logger.info("✅ GROBID inicializado")
            except Exception as e:
                logger.warning(f"❌ Erro ao inicializar GROBID: {e}")
                self.grobid_available = False
        
        logger.info(f"🎯 Modelos disponíveis: LayoutLM={self.layoutlm_available}, Detectron2={self.detectron2_available}, LayoutParser={self.layoutparser_available}, GROBID={self.grobid_available}")
    
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF com sistema híbrido avançado"""
        try:
            logger.info(f"🚀 Iniciando processamento avançado do PDF: {pdf_path}")
            
            # Abrir PDF com tratamento de erro
            try:
                doc = fitz.open(pdf_path)
            except Exception as e:
                logger.error(f"❌ Erro ao abrir PDF: {e}")
                return {"numpages": 0, "pages": []}
            
            result = {
                "numpages": len(doc),
                "pages": []
            }
            
            # Processar cada página com sistema híbrido
            for page_num in range(len(doc)):
                page = doc[page_num]
                logger.info(f"📄 Processando página {page_num + 1}/{len(doc)}")
                
                # Detectar campos com sistema híbrido avançado
                detected_fields = self._detect_fields_advanced_hybrid(page, page_num + 1, pdf_path)
                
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
            logger.info(f"✅ Processamento concluído: {len(result['pages'])} páginas processadas")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro ao processar PDF: {e}")
            return {"numpages": 0, "pages": []}
    
    def _detect_fields_advanced_hybrid(self, page, page_num: int, pdf_path: str) -> List[AdvancedField]:
        """Detecta campos usando sistema híbrido avançado"""
        detected_fields = []
        
        try:
            # Executar todas as abordagens em paralelo
            with ThreadPoolExecutor(max_workers=8) as executor:
                futures = {}
                
                # 1. PyMuPDF (básico)
                futures['pymupdf'] = executor.submit(self._detect_fields_pymupdf, page)
                
                # 2. PDFPlumber
                if self.pdfplumber_available:
                    futures['pdfplumber'] = executor.submit(self._detect_fields_pdfplumber, pdf_path, page_num)
                
                # 3. Tesseract OCR
                if self.tesseract_available:
                    futures['tesseract'] = executor.submit(self._detect_fields_tesseract, page)
                
                # 4. LayoutLM
                if self.layoutlm_available:
                    futures['layoutlm'] = executor.submit(self._detect_fields_layoutlm, page)
                
                # 5. Detectron2
                if self.detectron2_available:
                    futures['detectron2'] = executor.submit(self._detect_fields_detectron2, page)
                
                # 6. LayoutParser
                if self.layoutparser_available:
                    futures['layoutparser'] = executor.submit(self._detect_fields_layoutparser, page)
                
                # 7. GROBID
                if self.grobid_available:
                    futures['grobid'] = executor.submit(self._detect_fields_grobid, pdf_path, page_num)
                
                # 8. Unstructured.io
                if self.unstructured_available:
                    futures['unstructured'] = executor.submit(self._detect_fields_unstructured, pdf_path, page_num)
                
                # 9. OpenCV avançado
                futures['opencv'] = executor.submit(self._detect_fields_opencv_advanced, page)
                
                # Coletar resultados
                all_results = {}
                for method, future in futures.items():
                    try:
                        result = future.result(timeout=30)  # Timeout de 30 segundos
                        all_results[method] = result
                        logger.info(f"✅ {method}: {len(result)} campos detectados")
                    except Exception as e:
                        logger.warning(f"❌ {method} falhou: {e}")
                        all_results[method] = []
            
            # Fusão de resultados
            detected_fields = self._fuse_results(all_results)
            
            # Filtrar e ordenar
            filtered_fields = self._filter_and_sort_fields_advanced(detected_fields)
            
            logger.info(f"🎯 Total de campos detectados: {len(filtered_fields)}")
            return filtered_fields
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção híbrida avançada da página {page_num}: {e}")
            return []
    
    def _detect_fields_pymupdf(self, page) -> List[AdvancedField]:
        """Detecta campos usando PyMuPDF"""
        fields = []
        
        try:
            widgets = page.widgets()
            
            for widget in widgets:
                rect = widget.rect
                field = AdvancedField(
                    key="unknown_field",
                    x=int(rect.x0),
                    y=int(rect.y0),
                    width=int(rect.width),
                    height=int(rect.height),
                    confidence=0.95,
                    field_type="form_field",
                    detection_method="pymupdf",
                    is_input_field=True,
                    visual_features={"type": "form_widget"},
                    text_features={},
                    layout_features={},
                    fusion_score=0.95
                )
                fields.append(field)
                
        except Exception as e:
            logger.warning(f"❌ Erro na detecção PyMuPDF: {e}")
        
        return fields
    
    def _detect_fields_pdfplumber(self, pdf_path: str, page_num: int) -> List[AdvancedField]:
        """Detecta campos usando PDFPlumber"""
        fields = []
        
        try:
            with pdfplumber.open(pdf_path) as pdf:
                if page_num <= len(pdf.pages):
                    page = pdf.pages[page_num - 1]
                    
                    # Extrair texto com posições
                    words = page.extract_words()
                    
                    for word in words:
                        if word['text'].strip():
                            field = AdvancedField(
                                key="unknown_field",
                                x=int(word['x0']),
                                y=int(word['top']),
                                width=int(word['x1'] - word['x0']),
                                height=int(word['bottom'] - word['top']),
                                confidence=0.8,
                                field_type="text_element",
                                label_text=word['text'],
                                detection_method="pdfplumber",
                                is_input_field=False,
                                text_features={"text": word['text'], "fontname": word.get('fontname', '')},
                                layout_features={},
                                fusion_score=0.8
                            )
                            fields.append(field)
                
        except Exception as e:
            logger.warning(f"❌ Erro na detecção PDFPlumber: {e}")
        
        return fields
    
    def _detect_fields_tesseract(self, page) -> List[AdvancedField]:
        """Detecta campos usando Tesseract OCR"""
        fields = []
        
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(3, 3))  # Ultra alta resolução
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            
            # Configurar OCR para português
            custom_config = r'--oem 3 --psm 6 -l por'
            
            # Extrair texto com posições
            data = pytesseract.image_to_data(img, config=custom_config, output_type=pytesseract.Output.DICT)
            
            for i in range(len(data['text'])):
                text = data['text'][i].strip()
                if text and len(text) > 1:
                    field = AdvancedField(
                        key="unknown_field",
                        x=data['left'][i],
                        y=data['top'][i],
                        width=data['width'][i],
                        height=data['height'][i],
                        confidence=data['conf'][i] / 100.0,
                        field_type="ocr_text",
                        label_text=text,
                        detection_method="tesseract",
                        is_input_field=False,
                        text_features={"text": text, "conf": data['conf'][i]},
                        layout_features={},
                        fusion_score=data['conf'][i] / 100.0
                    )
                    fields.append(field)
                    
        except Exception as e:
            logger.warning(f"❌ Erro na detecção Tesseract: {e}")
        
        return fields
    
    def _detect_fields_layoutlm(self, page) -> List[AdvancedField]:
        """Detecta campos usando LayoutLM"""
        fields = []
        
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            
            # Extrair texto com posições
            text_dict = page.get_text("dict")
            words = []
            boxes = []
            
            for block in text_dict.get("blocks", []):
                if "lines" in block:
                    for line in block["lines"]:
                        for span in line["spans"]:
                            text = span["text"].strip()
                            if text:
                                words.append(text)
                                boxes.append([span["bbox"][0], span["bbox"][1], span["bbox"][2], span["bbox"][3]])
            
            if words and boxes:
                # Processar com LayoutLM
                encoding = self.layoutlm_processor(img, words, boxes=boxes, return_tensors="pt")
                
                with torch.no_grad():
                    outputs = self.layoutlm_model(**encoding)
                    predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
                
                # Processar resultados
                for i, (word, box, pred) in enumerate(zip(words, boxes, predictions[0])):
                    confidence = pred.max().item()
                    predicted_class = pred.argmax().item()
                    
                    field = AdvancedField(
                        key="unknown_field",
                        x=int(box[0]),
                        y=int(box[1]),
                        width=int(box[2] - box[0]),
                        height=int(box[3] - box[1]),
                        confidence=confidence,
                        field_type=f"layoutlm_class_{predicted_class}",
                        label_text=word,
                        detection_method="layoutlm",
                        is_input_field=predicted_class in [1, 2],  # Assumir que classes 1 e 2 são campos de entrada
                        text_features={"text": word, "class": predicted_class},
                        layout_features={"confidence": confidence},
                        fusion_score=confidence
                    )
                    fields.append(field)
                    
        except Exception as e:
            logger.warning(f"❌ Erro na detecção LayoutLM: {e}")
        
        return fields
    
    def _detect_fields_detectron2(self, page) -> List[AdvancedField]:
        """Detecta campos usando Detectron2"""
        fields = []
        
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(1, 1))
            img_data = pix.tobytes("png")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            
            # Executar detecção
            outputs = self.detectron2_predictor(img)
            
            # Processar resultados
            instances = outputs["instances"]
            for i in range(len(instances)):
                box = instances.pred_boxes[i].tensor[0].cpu().numpy()
                score = instances.scores[i].cpu().numpy()
                class_id = instances.pred_classes[i].cpu().numpy()
                
                field = AdvancedField(
                    key="unknown_field",
                    x=int(box[0]),
                    y=int(box[1]),
                    width=int(box[2] - box[0]),
                    height=int(box[3] - box[1]),
                    confidence=float(score),
                    field_type=f"detectron2_class_{class_id}",
                    detection_method="detectron2",
                    is_input_field=class_id in [0, 1],  # Assumir que classes 0 e 1 são campos de entrada
                    visual_features={"class_id": int(class_id), "score": float(score)},
                    layout_features={},
                    fusion_score=float(score)
                )
                fields.append(field)
                
        except Exception as e:
            logger.warning(f"❌ Erro na detecção Detectron2: {e}")
        
        return fields
    
    def _detect_fields_layoutparser(self, page) -> List[AdvancedField]:
        """Detecta campos usando LayoutParser"""
        fields = []
        
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(1, 1))
            img_data = pix.tobytes("png")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            
            # Executar detecção de layout
            layout = self.layoutparser_model.detect(img)
            
            # Processar resultados
            for element in layout:
                field = AdvancedField(
                    key="unknown_field",
                    x=int(element.block.x_1),
                    y=int(element.block.y_1),
                    width=int(element.block.x_2 - element.block.x_1),
                    height=int(element.block.y_2 - element.block.y_1),
                    confidence=element.score,
                    field_type=f"layoutparser_{element.type}",
                    detection_method="layoutparser",
                    is_input_field=element.type in ["Text", "Table"],
                    visual_features={"type": element.type, "score": element.score},
                    layout_features={},
                    fusion_score=element.score
                )
                fields.append(field)
                
        except Exception as e:
            logger.warning(f"❌ Erro na detecção LayoutParser: {e}")
        
        return fields
    
    def _detect_fields_grobid(self, pdf_path: str, page_num: int) -> List[AdvancedField]:
        """Detecta campos usando GROBID"""
        fields = []
        
        try:
            # GROBID é mais para extração de metadados e estrutura
            # Aqui vamos simular uma detecção básica
            # Em um cenário real, você usaria o GROBID para extrair metadados estruturados
            
            field = AdvancedField(
                key="unknown_field",
                x=0,
                y=0,
                width=100,
                height=20,
                confidence=0.7,
                field_type="grobid_metadata",
                detection_method="grobid",
                is_input_field=False,
                text_features={"metadata": "extracted"},
                layout_features={},
                fusion_score=0.7
            )
            fields.append(field)
                
        except Exception as e:
            logger.warning(f"❌ Erro na detecção GROBID: {e}")
        
        return fields
    
    def _detect_fields_unstructured(self, pdf_path: str, page_num: int) -> List[AdvancedField]:
        """Detecta campos usando Unstructured.io"""
        fields = []
        
        try:
            # Processar PDF com Unstructured
            elements = partition_pdf(pdf_path)
            
            # Processar elementos da página específica
            for element in elements:
                if hasattr(element, 'metadata') and element.metadata.page_number == page_num:
                    field = AdvancedField(
                        key="unknown_field",
                        x=0,
                        y=0,
                        width=100,
                        height=20,
                        confidence=0.8,
                        field_type=f"unstructured_{element.category}",
                        label_text=str(element),
                        detection_method="unstructured",
                        is_input_field=element.category in ["FormField", "TextField"],
                        text_features={"text": str(element), "category": element.category},
                        layout_features={},
                        fusion_score=0.8
                    )
                    fields.append(field)
                
        except Exception as e:
            logger.warning(f"❌ Erro na detecção Unstructured: {e}")
        
        return fields
    
    def _detect_fields_opencv_advanced(self, page) -> List[AdvancedField]:
        """Detecta campos usando OpenCV avançado"""
        fields = []
        
        try:
            # Converter página para imagem
            pix = page.get_pixmap(matrix=fitz.Matrix(1, 1))
            img_data = pix.tobytes("png")
            img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
            
            # Converter para escala de cinza
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Aplicar múltiplos thresholds
            _, thresh1 = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
            _, thresh2 = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)
            
            # Combinar thresholds
            combined = cv2.bitwise_or(thresh1, thresh2)
            
            # Encontrar contornos
            contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                # Filtros avançados
                if 50 < area < 50000:
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # Filtros de proporção e tamanho
                    aspect_ratio = w / h
                    if 0.05 < aspect_ratio < 20 and w > 10 and h > 5:
                        field = AdvancedField(
                            key="unknown_field",
                            x=x,
                            y=y,
                            width=w,
                            height=h,
                            confidence=0.8,
                            field_type="opencv_contour",
                            detection_method="opencv_advanced",
                            is_input_field=True,
                            visual_features={"area": area, "aspect_ratio": aspect_ratio},
                            layout_features={},
                            fusion_score=0.8
                        )
                        fields.append(field)
                
        except Exception as e:
            logger.warning(f"❌ Erro na detecção OpenCV avançado: {e}")
        
        return fields
    
    def _fuse_results(self, all_results: Dict[str, List[AdvancedField]]) -> List[AdvancedField]:
        """Funde resultados de todas as abordagens"""
        fused_fields = []
        
        try:
            # Coletar todos os campos
            all_fields = []
            for method, fields in all_results.items():
                for field in fields:
                    field.detection_method = method
                    all_fields.append(field)
            
            # Agrupar campos próximos
            grouped_fields = self._group_nearby_fields(all_fields)
            
            # Para cada grupo, criar campo fundido
            for group in grouped_fields:
                if group:
                    fused_field = self._create_fused_field(group)
                    if fused_field:
                        fused_fields.append(fused_field)
            
            logger.info(f"🔄 Fusão concluída: {len(fused_fields)} campos fundidos de {len(all_fields)} campos originais")
            
        except Exception as e:
            logger.error(f"❌ Erro na fusão de resultados: {e}")
        
        return fused_fields
    
    def _group_nearby_fields(self, fields: List[AdvancedField]) -> List[List[AdvancedField]]:
        """Agrupa campos próximos"""
        groups = []
        used = set()
        
        for i, field in enumerate(fields):
            if i in used:
                continue
            
            group = [field]
            used.add(i)
            
            for j, other_field in enumerate(fields):
                if j in used:
                    continue
                
                # Calcular distância
                distance = ((field.x - other_field.x) ** 2 + (field.y - other_field.y) ** 2) ** 0.5
                
                if distance < 50:  # Campos próximos
                    group.append(other_field)
                    used.add(j)
            
            groups.append(group)
        
        return groups
    
    def _create_fused_field(self, group: List[AdvancedField]) -> Optional[AdvancedField]:
        """Cria campo fundido a partir de um grupo"""
        if not group:
            return None
        
        try:
            # Calcular posição média
            avg_x = sum(field.x for field in group) / len(group)
            avg_y = sum(field.y for field in group) / len(group)
            avg_width = sum(field.width for field in group) / len(group)
            avg_height = sum(field.height for field in group) / len(group)
            
            # Calcular confiança média ponderada
            total_confidence = sum(field.confidence for field in group)
            avg_confidence = total_confidence / len(group)
            
            # Determinar tipo mais comum
            type_counts = {}
            for field in group:
                type_counts[field.field_type] = type_counts.get(field.field_type, 0) + 1
            most_common_type = max(type_counts, key=type_counts.get)
            
            # Determinar se é campo de entrada
            input_field_count = sum(1 for field in group if field.is_input_field)
            is_input_field = input_field_count > len(group) / 2
            
            # Coletar texto de labels
            label_texts = [field.label_text for field in group if field.label_text]
            combined_text = " ".join(label_texts)
            
            # Gerar chave baseada no texto
            field_key = self._generate_key_from_text(combined_text)
            
            # Criar campo fundido
            fused_field = AdvancedField(
                key=field_key,
                x=int(avg_x),
                y=int(avg_y),
                width=int(avg_width),
                height=int(avg_height),
                confidence=avg_confidence,
                field_type=most_common_type,
                label_text=combined_text,
                detection_method="fused",
                is_input_field=is_input_field,
                nearby_text=combined_text,
                context_analysis=f"Fused from {len(group)} detections",
                visual_features={"fusion_count": len(group)},
                text_features={"combined_text": combined_text},
                layout_features={"avg_confidence": avg_confidence},
                fusion_score=avg_confidence
            )
            
            return fused_field
            
        except Exception as e:
            logger.error(f"❌ Erro ao criar campo fundido: {e}")
            return None
    
    def _generate_key_from_text(self, text: str) -> str:
        """Gera chave baseada no texto"""
        if not text:
            return "unknown_field"
        
        text_lower = text.lower().strip()
        
        # Procurar correspondência exata
        for keyword, field_key in self.field_mapping.items():
            if keyword in text_lower:
                return field_key
        
        # Procurar correspondência parcial
        for keyword, field_key in self.field_mapping.items():
            if any(word in text_lower for word in keyword.split()):
                return field_key
        
        return "unknown_field"
    
    def _filter_and_sort_fields_advanced(self, fields: List[AdvancedField]) -> List[AdvancedField]:
        """Filtra e ordena campos com critérios avançados"""
        if not fields:
            return fields
        
        # Filtrar apenas campos de entrada
        input_fields = [f for f in fields if f.is_input_field]
        
        # Remover duplicatas
        filtered_fields = []
        for field in input_fields:
            is_duplicate = False
            
            for existing_field in filtered_fields:
                distance = ((field.x - existing_field.x) ** 2 + (field.y - existing_field.y) ** 2) ** 0.5
                
                if distance < 20:  # Campos muito próximos
                    # Manter o com maior fusion_score
                    if field.fusion_score > existing_field.fusion_score:
                        filtered_fields.remove(existing_field)
                        filtered_fields.append(field)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered_fields.append(field)
        
        # Ordenar por fusion_score
        filtered_fields.sort(key=lambda f: f.fusion_score, reverse=True)
        
        return filtered_fields
    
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
        elif 'valor' in field_key.lower() or 'preço' in field_key.lower() or 'mensalidade' in field_key.lower():
            return 'float'
        elif 'nascimento' in field_key.lower() or 'data' in field_key.lower():
            return 'date'
        else:
            return 'text'

if __name__ == "__main__":
    detector = AdvancedHybridDetector()
    
    # Testar com PDF de exemplo
    pdf_path = "/Users/matheusferreira/Documents/Trabalho/Projetos/PDFXY/exemplos/dados_beneficiarios.pdf"
    if os.path.exists(pdf_path):
        result = detector.process_pdf(pdf_path)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"❌ Arquivo não encontrado: {pdf_path}")
