#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modelos de dados para o PDF Service
"""

from dataclasses import dataclass
from typing import List, Optional, Dict, Any
from enum import Enum

class ProcessingStatus(Enum):
    """Status de processamento"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

@dataclass
class Point:
    """Representa um ponto com coordenadas X e Y"""
    X: float
    Y: float

@dataclass
class FieldElement:
    """Representa um elemento de campo detectado"""
    key: str
    point: Point
    width: float
    height: float
    confidence: float
    field_type: str
    label_text: str

@dataclass
class PDFPage:
    """Representa uma página do PDF"""
    page: int
    elements: List[FieldElement]

@dataclass
class PDFMapping:
    """Representa o mapeamento completo do PDF"""
    numpages: int
    pages: List[PDFPage]

@dataclass
class ProcessingStats:
    """Estatísticas do processamento"""
    total_pages: int
    pages_with_fields: int
    total_fields: int
    processing_time: float
    service_name: str
    success: bool

@dataclass
class ProcessingJob:
    """Job de processamento"""
    job_id: str
    status: ProcessingStatus
    created_at: str
    completed_at: Optional[str] = None
    result: Optional[Dict[str, Any]] = None

@dataclass
class APIResponse:
    """Resposta da API"""
    success: bool
    message: str
    data: Optional[PDFMapping] = None
    stats: Optional[ProcessingStats] = None
    download_url: Optional[str] = None
    processing_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Converte para dicionário"""
        result = {
            "success": self.success,
            "message": self.message
        }
        
        if self.data:
            result["data"] = {
                "numpages": self.data.numpages,
                "pages": [
                    {
                        "page": page.page,
                        "elements": [
                            {
                                "key": element.key,
                                "point": {"X": element.point.X, "Y": element.point.Y},
                                "width": element.width,
                                "height": element.height,
                                "confidence": element.confidence,
                                "field_type": element.field_type,
                                "label_text": element.label_text
                            }
                            for element in page.elements
                        ]
                    }
                    for page in self.data.pages
                ]
            }
        
        if self.stats:
            result["stats"] = {
                "total_pages": self.stats.total_pages,
                "pages_with_fields": self.stats.pages_with_fields,
                "total_fields": self.stats.total_fields,
                "processing_time": self.stats.processing_time,
                "service_name": self.stats.service_name,
                "success": self.stats.success
            }
        
        if self.download_url:
            result["download_url"] = self.download_url
        
        if self.processing_id:
            result["processing_id"] = self.processing_id
            
        return result
