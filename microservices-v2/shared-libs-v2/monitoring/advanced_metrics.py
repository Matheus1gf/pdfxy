"""
Sistema de Monitoramento Avançado para PDFXY V2
Implementa métricas detalhadas, alertas e dashboards
"""

import logging
import time
import json
import asyncio
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum
import structlog

from prometheus_client import (
    Counter, Histogram, Gauge, Summary, Info,
    generate_latest, CONTENT_TYPE_LATEST, CollectorRegistry
)
from prometheus_client.core import GaugeMetricFamily, CounterMetricFamily

logger = logging.getLogger(__name__)

class AlertLevel(Enum):
    """Níveis de alerta"""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"

@dataclass
class Alert:
    """Estrutura de alerta"""
    level: AlertLevel
    message: str
    timestamp: datetime
    service: str
    metric_name: str
    value: float
    threshold: float
    resolved: bool = False

class AdvancedMetricsCollector:
    """Coletor avançado de métricas"""
    
    def __init__(self):
        self.registry = CollectorRegistry()
        self.alerts = []
        self.metrics_history = []
        
        # Métricas básicas
        self._setup_basic_metrics()
        
        # Métricas avançadas
        self._setup_advanced_metrics()
        
        # Métricas de negócio
        self._setup_business_metrics()
        
        logger.info("📊 Sistema de monitoramento avançado inicializado")
    
    def _setup_basic_metrics(self):
        """Configura métricas básicas"""
        # Contadores
        self.requests_total = Counter(
            'pdfxy_requests_total',
            'Total number of requests',
            ['method', 'endpoint', 'status_code', 'service'],
            registry=self.registry
        )
        
        self.processing_jobs_total = Counter(
            'pdfxy_processing_jobs_total',
            'Total number of processing jobs',
            ['status', 'module'],
            registry=self.registry
        )
        
        self.errors_total = Counter(
            'pdfxy_errors_total',
            'Total number of errors',
            ['error_type', 'service', 'module'],
            registry=self.registry
        )
        
        # Histogramas
        self.request_duration = Histogram(
            'pdfxy_request_duration_seconds',
            'Request duration in seconds',
            ['method', 'endpoint', 'service'],
            buckets=[0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0],
            registry=self.registry
        )
        
        self.processing_duration = Histogram(
            'pdfxy_processing_duration_seconds',
            'Processing duration in seconds',
            ['module', 'status'],
            buckets=[1.0, 5.0, 10.0, 30.0, 60.0, 300.0, 600.0],
            registry=self.registry
        )
        
        # Gauges
        self.active_jobs = Gauge(
            'pdfxy_active_jobs',
            'Number of active processing jobs',
            ['module'],
            registry=self.registry
        )
        
        self.queue_length = Gauge(
            'pdfxy_queue_length',
            'Number of jobs in queue',
            ['queue_name'],
            registry=self.registry
        )
        
        self.memory_usage = Gauge(
            'pdfxy_memory_usage_bytes',
            'Memory usage in bytes',
            ['service', 'type'],
            registry=self.registry
        )
        
        self.cpu_usage = Gauge(
            'pdfxy_cpu_usage_percent',
            'CPU usage percentage',
            ['service'],
            registry=self.registry
        )
    
    def _setup_advanced_metrics(self):
        """Configura métricas avançadas"""
        # Métricas de qualidade
        self.quality_score = Gauge(
            'pdfxy_quality_score',
            'Quality score of processed documents',
            ['module', 'document_type'],
            registry=self.registry
        )
        
        self.field_detection_accuracy = Gauge(
            'pdfxy_field_detection_accuracy',
            'Field detection accuracy',
            ['module', 'field_type'],
            registry=self.registry
        )
        
        self.ocr_confidence = Gauge(
            'pdfxy_ocr_confidence',
            'OCR confidence score',
            ['engine', 'document_type'],
            registry=self.registry
        )
        
        # Métricas de performance
        self.throughput = Gauge(
            'pdfxy_throughput_documents_per_minute',
            'Documents processed per minute',
            ['module'],
            registry=self.registry
        )
        
        self.latency_p95 = Gauge(
            'pdfxy_latency_p95_seconds',
            '95th percentile latency',
            ['module', 'operation'],
            registry=self.registry
        )
        
        # Métricas de recursos
        self.gpu_usage = Gauge(
            'pdfxy_gpu_usage_percent',
            'GPU usage percentage',
            ['gpu_id'],
            registry=self.registry
        )
        
        self.disk_usage = Gauge(
            'pdfxy_disk_usage_bytes',
            'Disk usage in bytes',
            ['path', 'type'],
            registry=self.registry
        )
    
    def _setup_business_metrics(self):
        """Configura métricas de negócio"""
        # Métricas de documentos
        self.documents_processed = Counter(
            'pdfxy_documents_processed_total',
            'Total documents processed',
            ['document_type', 'status'],
            registry=self.registry
        )
        
        self.fields_extracted = Counter(
            'pdfxy_fields_extracted_total',
            'Total fields extracted',
            ['field_type', 'module'],
            registry=self.registry
        )
        
        self.validation_errors = Counter(
            'pdfxy_validation_errors_total',
            'Total validation errors',
            ['error_type', 'severity'],
            registry=self.registry
        )
        
        # Métricas de usuário
        self.user_sessions = Gauge(
            'pdfxy_user_sessions_active',
            'Active user sessions',
            registry=self.registry
        )
        
        self.api_usage = Counter(
            'pdfxy_api_usage_total',
            'Total API usage',
            ['endpoint', 'user_type'],
            registry=self.registry
        )
    
    def record_request(self, method: str, endpoint: str, status_code: int, 
                      service: str, duration: float):
        """Registra métrica de requisição"""
        self.requests_total.labels(
            method=method,
            endpoint=endpoint,
            status_code=str(status_code),
            service=service
        ).inc()
        
        self.request_duration.labels(
            method=method,
            endpoint=endpoint,
            service=service
        ).observe(duration)
    
    def record_processing_job(self, status: str, module: str, duration: float):
        """Registra métrica de job de processamento"""
        self.processing_jobs_total.labels(
            status=status,
            module=module
        ).inc()
        
        self.processing_duration.labels(
            module=module,
            status=status
        ).observe(duration)
    
    def record_error(self, error_type: str, service: str, module: str):
        """Registra métrica de erro"""
        self.errors_total.labels(
            error_type=error_type,
            service=service,
            module=module
        ).inc()
    
    def update_active_jobs(self, module: str, count: int):
        """Atualiza contador de jobs ativos"""
        self.active_jobs.labels(module=module).set(count)
    
    def update_queue_length(self, queue_name: str, length: int):
        """Atualiza tamanho da fila"""
        self.queue_length.labels(queue_name=queue_name).set(length)
    
    def update_quality_score(self, module: str, document_type: str, score: float):
        """Atualiza score de qualidade"""
        self.quality_score.labels(
            module=module,
            document_type=document_type
        ).set(score)
    
    def update_field_detection_accuracy(self, module: str, field_type: str, accuracy: float):
        """Atualiza precisão de detecção de campos"""
        self.field_detection_accuracy.labels(
            module=module,
            field_type=field_type
        ).set(accuracy)
    
    def update_ocr_confidence(self, engine: str, document_type: str, confidence: float):
        """Atualiza confiança do OCR"""
        self.ocr_confidence.labels(
            engine=engine,
            document_type=document_type
        ).set(confidence)
    
    def update_throughput(self, module: str, documents_per_minute: float):
        """Atualiza throughput"""
        self.throughput.labels(module=module).set(documents_per_minute)
    
    def update_resource_usage(self, service: str, memory_bytes: int, cpu_percent: float):
        """Atualiza uso de recursos"""
        self.memory_usage.labels(service=service, type="rss").set(memory_bytes)
        self.cpu_usage.labels(service=service).set(cpu_percent)
    
    def record_document_processed(self, document_type: str, status: str):
        """Registra documento processado"""
        self.documents_processed.labels(
            document_type=document_type,
            status=status
        ).inc()
    
    def record_fields_extracted(self, field_type: str, module: str, count: int):
        """Registra campos extraídos"""
        self.fields_extracted.labels(
            field_type=field_type,
            module=module
        ).inc(count)
    
    def record_validation_error(self, error_type: str, severity: str):
        """Registra erro de validação"""
        self.validation_errors.labels(
            error_type=error_type,
            severity=severity
        ).inc()
    
    def check_alerts(self) -> List[Alert]:
        """Verifica alertas baseados nas métricas"""
        alerts = []
        
        # Verificar métricas críticas
        for metric_name, metric in self.registry._names_to_collectors.items():
            if hasattr(metric, '_metrics'):
                for labels, value in metric._metrics.items():
                    # Verificar thresholds específicos
                    if metric_name == 'pdfxy_quality_score' and value < 0.8:
                        alerts.append(Alert(
                            level=AlertLevel.WARNING,
                            message=f"Quality score below threshold: {value}",
                            timestamp=datetime.now(),
                            service=labels.get('module', 'unknown'),
                            metric_name=metric_name,
                            value=value,
                            threshold=0.8
                        ))
                    
                    elif metric_name == 'pdfxy_queue_length' and value > 100:
                        alerts.append(Alert(
                            level=AlertLevel.ERROR,
                            message=f"Queue length too high: {value}",
                            timestamp=datetime.now(),
                            service=labels.get('queue_name', 'unknown'),
                            metric_name=metric_name,
                            value=value,
                            threshold=100
                        ))
                    
                    elif metric_name == 'pdfxy_cpu_usage_percent' and value > 90:
                        alerts.append(Alert(
                            level=AlertLevel.CRITICAL,
                            message=f"CPU usage too high: {value}%",
                            timestamp=datetime.now(),
                            service=labels.get('service', 'unknown'),
                            metric_name=metric_name,
                            value=value,
                            threshold=90
                        ))
        
        # Adicionar alertas à lista
        self.alerts.extend(alerts)
        
        # Manter apenas alertas dos últimos 24 horas
        cutoff_time = datetime.now() - timedelta(hours=24)
        self.alerts = [alert for alert in self.alerts if alert.timestamp > cutoff_time]
        
        return alerts
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Obtém resumo das métricas"""
        summary = {
            "timestamp": datetime.now().isoformat(),
            "total_requests": self.requests_total._value.sum(),
            "total_processing_jobs": self.processing_jobs_total._value.sum(),
            "total_errors": self.errors_total._value.sum(),
            "active_alerts": len([a for a in self.alerts if not a.resolved]),
            "metrics_count": len(self.registry._names_to_collectors),
            "alerts": [
                {
                    "level": alert.level.value,
                    "message": alert.message,
                    "timestamp": alert.timestamp.isoformat(),
                    "service": alert.service,
                    "resolved": alert.resolved
                }
                for alert in self.alerts[-10:]  # Últimos 10 alertas
            ]
        }
        
        return summary
    
    def get_metrics_data(self) -> str:
        """Obtém dados das métricas em formato Prometheus"""
        return generate_latest(self.registry)
    
    def export_metrics(self, file_path: str):
        """Exporta métricas para arquivo"""
        try:
            with open(file_path, 'w') as f:
                f.write(self.get_metrics_data())
            logger.info(f"📊 Métricas exportadas para: {file_path}")
        except Exception as e:
            logger.error(f"❌ Erro ao exportar métricas: {e}")

# Instância global
advanced_metrics = AdvancedMetricsCollector()
