#!/usr/bin/env python3
"""Integrações opcionais com LayoutLM, Donut e YOLO/DETR."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fitz  # PyMuPDF

from src.models import Point

# Resolver caminho para módulo v2 (contém implementações avançadas)
PROJECT_ROOT = Path(__file__).resolve().parents[3].parent
V2_EXTRACTION_PATH = PROJECT_ROOT / "microservices-v2" / "module-2-extraction"
if V2_EXTRACTION_PATH.exists() and str(V2_EXTRACTION_PATH) not in sys.path:
    sys.path.append(str(V2_EXTRACTION_PATH))

try:
    from object_detector import ObjectDetector  # type: ignore
except ImportError:  # pragma: no cover
    ObjectDetector = None  # type: ignore

try:
    from layoutlm_extractor import LayoutLMExtractor  # type: ignore
except ImportError:  # pragma: no cover
    LayoutLMExtractor = None  # type: ignore

try:
    from donut_extractor import DonutExtractor  # type: ignore
except ImportError:  # pragma: no cover
    DonutExtractor = None  # type: ignore


class AdvancedExtractionManager:
    """Controla o uso opcional de detectores YOLO/DETR, LayoutLM e Donut."""

    def __init__(self, use_yolo: bool = False, use_layoutlm: bool = False, use_donut: bool = False):
        self.use_yolo = use_yolo
        self.use_layoutlm = use_layoutlm
        self.use_donut = use_donut

        self._yolo_detector = self._init_yolo()
        self._layoutlm = self._init_layoutlm()
        self._donut = self._init_donut()

    def _init_yolo(self):
        if not self.use_yolo or ObjectDetector is None:
            return None
        try:
            return ObjectDetector(model_type="yolo")
        except Exception:
            return None

    def _init_layoutlm(self):
        if not self.use_layoutlm or LayoutLMExtractor is None:
            return None
        try:
            return LayoutLMExtractor()
        except Exception:
            return None

    def _init_donut(self):
        if not self.use_donut or DonutExtractor is None:
            return None
        try:
            return DonutExtractor()
        except Exception:
            return None

    def extract_additional_fields(self, pdf_path: str) -> List[Dict]:
        """Retorna lista de campos detectados (dicts) para ser consumido pelo FieldDetector."""
        detections: List[Dict] = []
        if self._yolo_detector:
            detections.extend(self._extract_with_yolo(pdf_path))
        if self._layoutlm:
            detections.extend(self._extract_with_layoutlm(pdf_path))
        if self._donut:
            detections.extend(self._extract_with_donut(pdf_path))
        return detections

    # ------------------------------------------------------------------
    def _extract_with_yolo(self, pdf_path: str) -> List[Dict]:
        results: List[Dict] = []
        doc = fitz.open(pdf_path)
        for page_index, page in enumerate(doc):
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            image = self._pix_to_cv(pix)
            detection = self._yolo_detector.detect_fields_and_labels(image)  # type: ignore
            text_lookup = self._build_text_lookup(page)
            for field in detection.get("fields", []):
                bbox = field["bbox"]
                context = self._extract_text_near(text_lookup, bbox)
                results.append({
                    "page_number": page_index + 1,
                    "bounding_box": tuple(bbox),
                    "confidence": field.get("confidence", 0.7),
                    "field_type": field.get("type", "yolo_field"),
                    "context": context,
                    "label_text": context
                })
        doc.close()
        return results

    def _extract_with_layoutlm(self, pdf_path: str) -> List[Dict]:
        layout_results = self._layoutlm.extract_from_pdf(pdf_path)  # type: ignore
        detections: List[Dict] = []
        for page_result in layout_results.get("page_results", []):
            page_number = page_result.get("page_number", 1)
            layout_info = page_result.get("layout_info", {})
            for field in layout_info.get("fields", []):
                bbox = field.get("bbox", [0, 0, 0, 0])
                text = field.get("text", "")
                detections.append({
                    "page_number": page_number,
                    "bounding_box": tuple(bbox),
                    "confidence": field.get("confidence", 0.6),
                    "field_type": "layoutlm_field",
                    "context": text,
                    "label_text": text
                })
        return detections

    def _extract_with_donut(self, pdf_path: str) -> List[Dict]:
        donut_result = self._donut.extract_from_pdf(pdf_path, task="key_value_extraction")  # type: ignore
        detections: List[Dict] = []
        consolidated = donut_result.get("consolidated_results", {})
        key_values = consolidated.get("combined_key_value_pairs") or {}
        for key, value in key_values.items():
            detections.append({
                "page_number": 1,
                "bounding_box": (0, 0, 0, 0),
                "confidence": 0.5,
                "field_type": "donut_field",
                "context": f"{key} {value}",
                "label_text": key
            })
        return detections

    # ------------------------------------------------------------------
    def _pix_to_cv(self, pix: fitz.Pixmap):
        data = pix.tobytes("png")
        import numpy as np
        import cv2
        nparr = np.frombuffer(data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return image

    def _build_text_lookup(self, page: fitz.Page) -> fitz.Rect:
        return page

    def _extract_text_near(self, page: fitz.Page, bbox: List[int]) -> str:
        rect = fitz.Rect(
            max(bbox[0] - 20, 0),
            max(bbox[1] - 10, 0),
            bbox[2] + 20,
            bbox[3] + 10,
        )
        try:
            text = page.get_textbox(rect).strip()
        except Exception:
            text = ""
        return text


__all__ = ["AdvancedExtractionManager"]
