"""
Sistema de Monitoramento e Logging Estruturado para API Gateway V2
Implementa métricas Prometheus e logging estruturado
"""

import logging
import json
import time
from typing import Dict, Any, Optional
from datetime import datetime
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from fastapi import Request, Response
from fastapi.responses import PlainTextResponse
import structlog

logger = logging.getLogger(__name__)

# Métricas Prometheus
REQUEST_COUNT = Counter(
    'pdfxy_requests_total',
    'Total number of requests',
    ['method', 'endpoint', 'status_code']
)

REQUEST_DURATION = Histogram(
    'pdfxy_request_duration_seconds',
    'Request duration in seconds',
    ['method', 'endpoint']
)

PROCESSING_DURATION = Histogram(
    'pdfxy_processing_duration_seconds',
    'PDF processing duration in seconds',
    ['filename', 'status']
)

ACTIVE_PROCESSING = Gauge(
    'pdfxy_active_processing',
    'Number of active processing jobs'
)

QUEUE_LENGTH = Gauge(
    'pdfxy_queue_length',
    'Number of jobs in processing queue'
)

SUCCESS_RATE = Gauge(
    'pdfxy_success_rate',
    'Success rate of processing jobs'
)

class StructuredLogger:
    """Logger estruturado com contexto"""
    
    def __init__(self):
        # Configurar structlog
        structlog.configure(
            processors=[
                structlog.stdlib.filter_by_level,
                structlog.stdlib.add_logger_name,
                structlog.stdlib.add_log_level,
                structlog.stdlib.PositionalArgumentsFormatter(),
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.StackInfoRenderer(),
                structlog.processors.format_exc_info,
                structlog.processors.UnicodeDecoder(),
                structlog.processors.JSONRenderer()
            ],
            context_class=dict,
            logger_factory=structlog.stdlib.LoggerFactory(),
            wrapper_class=structlog.stdlib.BoundLogger,
            cache_logger_on_first_use=True,
        )
        
        self.logger = structlog.get_logger("pdfxy_gateway")
    
    def log_request(self, 
                   method: str, 
                   endpoint: str, 
                   status_code: int, 
                   duration: float,
                   user_agent: Optional[str] = None,
                   client_ip: Optional[str] = None):
        """Log de requisição estruturado"""
        self.logger.info(
            "Request processed",
            method=method,
            endpoint=endpoint,
            status_code=status_code,
            duration=duration,
            user_agent=user_agent,
            client_ip=client_ip
        )
    
    def log_processing_start(self, 
                            processing_id: str, 
                            filename: str,
                            file_size: int):
        """Log de início de processamento"""
        self.logger.info(
            "Processing started",
            processing_id=processing_id,
            filename=filename,
            file_size=file_size
        )
    
    def log_processing_complete(self, 
                               processing_id: str, 
                               filename: str,
                               duration: float,
                               success: bool,
                               fields_count: Optional[int] = None,
                               quality_score: Optional[float] = None):
        """Log de conclusão de processamento"""
        self.logger.info(
            "Processing completed",
            processing_id=processing_id,
            filename=filename,
            duration=duration,
            success=success,
            fields_count=fields_count,
            quality_score=quality_score
        )
    
    def log_error(self, 
                  error_type: str, 
                  error_message: str,
                  processing_id: Optional[str] = None,
                  filename: Optional[str] = None):
        """Log de erro estruturado"""
        self.logger.error(
            "Error occurred",
            error_type=error_type,
            error_message=error_message,
            processing_id=processing_id,
            filename=filename
        )
    
    def log_metric(self, 
                  metric_name: str, 
                  metric_value: float,
                  labels: Optional[Dict[str, str]] = None):
        """Log de métrica customizada"""
        self.logger.info(
            "Custom metric",
            metric_name=metric_name,
            metric_value=metric_value,
            labels=labels or {}
        )

class MetricsCollector:
    """Coletor de métricas customizadas"""
    
    def __init__(self):
        self.structured_logger = StructuredLogger()
    
    def record_request(self, 
                      method: str, 
                      endpoint: str, 
                      status_code: int, 
                      duration: float):
        """Registra métrica de requisição"""
        REQUEST_COUNT.labels(
            method=method,
            endpoint=endpoint,
            status_code=str(status_code)
        ).inc()
        
        REQUEST_DURATION.labels(
            method=method,
            endpoint=endpoint
        ).observe(duration)
    
    def record_processing(self, 
                         filename: str, 
                         duration: float, 
                         success: bool):
        """Registra métrica de processamento"""
        status = "success" if success else "failure"
        
        PROCESSING_DURATION.labels(
            filename=filename,
            status=status
        ).observe(duration)
    
    def update_active_processing(self, count: int):
        """Atualiza métrica de processamentos ativos"""
        ACTIVE_PROCESSING.set(count)
    
    def update_queue_length(self, length: int):
        """Atualiza métrica de tamanho da fila"""
        QUEUE_LENGTH.set(length)
    
    def update_success_rate(self, rate: float):
        """Atualiza métrica de taxa de sucesso"""
        SUCCESS_RATE.set(rate)
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Retorna resumo das métricas"""
        return {
            "request_count": REQUEST_COUNT._value.sum(),
            "active_processing": ACTIVE_PROCESSING._value.get(),
            "queue_length": QUEUE_LENGTH._value.get(),
            "success_rate": SUCCESS_RATE._value.get(),
            "timestamp": datetime.now().isoformat()
        }

class MonitoringMiddleware:
    """Middleware de monitoramento"""
    
    def __init__(self, metrics_collector: MetricsCollector):
        self.metrics_collector = metrics_collector
    
    async def __call__(self, request: Request, call_next):
        """Middleware para capturar métricas de requisições"""
        start_time = time.time()
        
        # Extrair informações da requisição
        method = request.method
        endpoint = request.url.path
        client_ip = request.client.host if request.client else "unknown"
        user_agent = request.headers.get("user-agent", "unknown")
        
        # Processar requisição
        response = await call_next(request)
        
        # Calcular duração
        duration = time.time() - start_time
        
        # Registrar métricas
        self.metrics_collector.record_request(
            method=method,
            endpoint=endpoint,
            status_code=response.status_code,
            duration=duration
        )
        
        # Log estruturado
        self.metrics_collector.structured_logger.log_request(
            method=method,
            endpoint=endpoint,
            status_code=response.status_code,
            duration=duration,
            user_agent=user_agent,
            client_ip=client_ip
        )
        
        return response

class HealthChecker:
    """Verificador de saúde dos serviços"""
    
    def __init__(self):
        self.structured_logger = StructuredLogger()
    
    async def check_service_health(self, service_name: str, service_url: str) -> Dict[str, Any]:
        """Verifica saúde de um serviço específico"""
        try:
            import httpx
            
            start_time = time.time()
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{service_url}/health")
                duration = time.time() - start_time
            
            is_healthy = response.status_code == 200
            
            health_info = {
                "service": service_name,
                "url": service_url,
                "status": "healthy" if is_healthy else "unhealthy",
                "status_code": response.status_code,
                "response_time": duration,
                "timestamp": datetime.now().isoformat()
            }
            
            if is_healthy:
                try:
                    health_data = response.json()
                    health_info.update(health_data)
                except:
                    pass
            
            # Log de saúde do serviço
            self.structured_logger.logger.info(
                "Service health check",
                **health_info
            )
            
            return health_info
            
        except Exception as e:
            health_info = {
                "service": service_name,
                "url": service_url,
                "status": "unreachable",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
            
            self.structured_logger.logger.error(
                "Service health check failed",
                **health_info
            )
            
            return health_info
    
    async def check_all_services(self, services: Dict[str, str]) -> Dict[str, Any]:
        """Verifica saúde de todos os serviços"""
        health_results = {}
        
        for service_name, service_url in services.items():
            health_results[service_name] = await self.check_service_health(service_name, service_url)
        
        # Calcular saúde geral
        healthy_services = sum(1 for result in health_results.values() 
                              if result["status"] == "healthy")
        total_services = len(health_results)
        
        overall_health = {
            "overall_status": "healthy" if healthy_services == total_services else "degraded",
            "healthy_services": healthy_services,
            "total_services": total_services,
            "services": health_results,
            "timestamp": datetime.now().isoformat()
        }
        
        return overall_health

# Instâncias globais
metrics_collector = MetricsCollector()
monitoring_middleware = MonitoringMiddleware(metrics_collector)
health_checker = HealthChecker()

def get_metrics_endpoint():
    """Endpoint para métricas Prometheus"""
    def metrics_handler():
        return PlainTextResponse(
            generate_latest(),
            media_type=CONTENT_TYPE_LATEST
        )
    return metrics_handler
