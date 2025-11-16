#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modelos de dados compartilhados entre microsserviços
"""

from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Any, Union
from datetime import datetime
from enum import Enum
import json

class ServiceStatus(Enum):
    """Status de um microsserviço"""
    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"
    DEGRADED = "degraded"
    STARTING = "starting"
    STOPPING = "stopping"

class ProcessingStatus(Enum):
    """Status de processamento"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

@dataclass
class Point:
    """Representa um ponto com coordenadas X e Y"""
    x: float
    y: float
    
    def to_dict(self) -> Dict[str, float]:
        return {"X": self.x, "Y": self.y}
    
    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> 'Point':
        return cls(x=data["X"], y=data["Y"])

@dataclass
class FieldElement:
    """Representa um elemento de campo no PDF"""
    key: str
    point: Point
    width: Optional[float] = None
    height: Optional[float] = None
    confidence: Optional[float] = None
    field_type: Optional[str] = None
    label_text: Optional[str] = None
    context: Optional[str] = None
    page_number: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Converte para dicionário no formato esperado pelo frontend"""
        element = {
            "key": self.key,
            "point": self.point.to_dict()
        }
        
        # Adicionar propriedades opcionais apenas se existirem
        if self.width is not None:
            element["width"] = self.width
        if self.height is not None:
            element["height"] = self.height
        if self.confidence is not None:
            element["confidence"] = self.confidence
        if self.field_type is not None:
            element["field_type"] = self.field_type
        if self.label_text is not None:
            element["label_text"] = self.label_text
        if self.context is not None:
            element["context"] = self.context
        if self.page_number is not None:
            element["page_number"] = self.page_number
            
        return element
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'FieldElement':
        """Cria FieldElement a partir de dicionário"""
        return cls(
            key=data["key"],
            point=Point.from_dict(data["point"]),
            width=data.get("width"),
            height=data.get("height"),
            confidence=data.get("confidence"),
            field_type=data.get("field_type"),
            label_text=data.get("label_text"),
            context=data.get("context"),
            page_number=data.get("page_number")
        )

@dataclass
class PDFPage:
    """Representa uma página do PDF"""
    page_number: int
    elements: List[FieldElement]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "page": self.page_number,
            "elements": [element.to_dict() for element in self.elements]
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PDFPage':
        return cls(
            page_number=data["page"],
            elements=[FieldElement.from_dict(elem) for elem in data["elements"]]
        )

@dataclass
class PDFMapping:
    """Representa o mapeamento completo de um PDF"""
    numpages: int
    pages: List[PDFPage]
    created_at: Optional[datetime] = None
    file_name: Optional[str] = None
    processing_id: Optional[str] = None
    status: ProcessingStatus = ProcessingStatus.COMPLETED
    
    def to_dict(self) -> Dict[str, Any]:
        mapping = {
            "numpages": self.numpages,
            "pages": [page.to_dict() for page in self.pages],
            "status": self.status.value
        }
        
        if self.created_at:
            mapping["created_at"] = self.created_at.isoformat()
        if self.file_name:
            mapping["file_name"] = self.file_name
        if self.processing_id:
            mapping["processing_id"] = self.processing_id
            
        return mapping
    
    def to_json(self) -> str:
        """Converte para JSON string"""
        return json.dumps(self.to_dict(), indent=4, ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PDFMapping':
        """Cria PDFMapping a partir de dicionário"""
        return cls(
            numpages=data["numpages"],
            pages=[PDFPage.from_dict(page) for page in data["pages"]],
            created_at=datetime.fromisoformat(data["created_at"]) if data.get("created_at") else None,
            file_name=data.get("file_name"),
            processing_id=data.get("processing_id"),
            status=ProcessingStatus(data.get("status", "completed"))
        )

@dataclass
class ProcessingStats:
    """Estatísticas do processamento"""
    total_pages: int
    pages_with_fields: int
    total_fields: int
    processing_time: Optional[float] = None
    success: bool = True
    error_message: Optional[str] = None
    service_name: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_pages": self.total_pages,
            "pages_with_fields": self.pages_with_fields,
            "total_fields": self.total_fields,
            "processing_time": self.processing_time,
            "success": self.success,
            "error_message": self.error_message,
            "service_name": self.service_name
        }

@dataclass
class APIResponse:
    """Resposta padronizada da API"""
    success: bool
    message: str
    data: Optional[Any] = None
    stats: Optional[ProcessingStats] = None
    download_url: Optional[str] = None
    processing_id: Optional[str] = None
    status_code: int = 200
    
    def to_dict(self) -> Dict[str, Any]:
        response = {
            "success": self.success,
            "message": self.message,
            "status_code": self.status_code
        }
        
        if self.data is not None:
            response["data"] = self.data
        if self.stats is not None:
            response["stats"] = self.stats.to_dict()
        if self.download_url is not None:
            response["download_url"] = self.download_url
        if self.processing_id is not None:
            response["processing_id"] = self.processing_id
            
        return response

@dataclass
class ServiceHealth:
    """Status de saúde de um microsserviço"""
    service_name: str
    status: ServiceStatus
    version: str
    uptime: Optional[float] = None
    dependencies: Dict[str, ServiceStatus] = None
    timestamp: Optional[datetime] = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
        if self.dependencies is None:
            self.dependencies = {}
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "service_name": self.service_name,
            "status": self.status.value,
            "version": self.version,
            "uptime": self.uptime,
            "dependencies": {k: v.value for k, v in self.dependencies.items()},
            "timestamp": self.timestamp.isoformat()
        }

@dataclass
class ProcessingJob:
    """Job de processamento"""
    job_id: str
    file_name: str
    file_path: str
    status: ProcessingStatus
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None
    result: Optional[PDFMapping] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "file_name": self.file_name,
            "file_path": self.file_path,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "error_message": self.error_message,
            "result": self.result.to_dict() if self.result else None
        }
