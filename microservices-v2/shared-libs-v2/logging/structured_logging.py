"""
Sistema de Logging Estruturado Avançado para PDFXY V2
Implementa logging contextual, correlação e análise
"""

import logging
import json
import time
import uuid
import traceback
from typing import Dict, Any, Optional, List, Union
from datetime import datetime
from dataclasses import dataclass, asdict
from enum import Enum
from contextvars import ContextVar
import structlog
from structlog.types import Processor

logger = logging.getLogger(__name__)

class LogLevel(Enum):
    """Níveis de log"""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"

class LogContext(Enum):
    """Contextos de log"""
    REQUEST = "request"
    PROCESSING = "processing"
    ERROR = "error"
    PERFORMANCE = "performance"
    BUSINESS = "business"
    SECURITY = "security"
    AUDIT = "audit"

@dataclass
class LogEntry:
    """Estrutura de entrada de log"""
    timestamp: datetime
    level: LogLevel
    message: str
    context: LogContext
    correlation_id: str
    service: str
    module: Optional[str] = None
    user_id: Optional[str] = None
    request_id: Optional[str] = None
    processing_id: Optional[str] = None
    duration_ms: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None
    error_details: Optional[Dict[str, Any]] = None

# Context variables para correlação
correlation_id: ContextVar[str] = ContextVar('correlation_id', default='')
request_id: ContextVar[str] = ContextVar('request_id', default='')
user_id: ContextVar[str] = ContextVar('user_id', default='')
processing_id: ContextVar[str] = ContextVar('processing_id', default='')

class StructuredLogger:
    """Logger estruturado avançado"""
    
    def __init__(self, service_name: str, log_level: LogLevel = LogLevel.INFO):
        self.service_name = service_name
        self.log_level = log_level
        self.logger = structlog.get_logger(service_name)
        
        # Configurar processadores
        self._setup_processors()
        
        # Configurar handlers
        self._setup_handlers()
        
        logger.info(f"📝 Logger estruturado inicializado para: {service_name}")
    
    def _setup_processors(self):
        """Configura processadores do structlog"""
        structlog.configure(
            processors=[
                structlog.stdlib.filter_by_level,
                structlog.stdlib.add_logger_name,
                structlog.stdlib.add_log_level,
                structlog.stdlib.PositionalArgumentsFormatter(),
                self._add_correlation_context,
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.StackInfoRenderer(),
                structlog.processors.format_exc_info,
                structlog.processors.UnicodeDecoder(),
                structlog.processors.JSONRenderer(),
            ],
            context_class=dict,
            logger_factory=structlog.stdlib.LoggerFactory(),
            wrapper_class=structlog.stdlib.BoundLogger,
            cache_logger_on_first_use=True,
        )
    
    def _setup_handlers(self):
        """Configura handlers de log"""
        # Handler para arquivo
        file_handler = logging.FileHandler(
            f'logs/{self.service_name}.log',
            encoding='utf-8'
        )
        file_handler.setLevel(getattr(logging, self.log_level.value))
        
        # Handler para console
        console_handler = logging.StreamHandler()
        console_handler.setLevel(getattr(logging, self.log_level.value))
        
        # Configurar logger
        logger = logging.getLogger(self.service_name)
        logger.setLevel(getattr(logging, self.log_level.value))
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
    
    def _add_correlation_context(self, logger, method_name, event_dict):
        """Adiciona contexto de correlação"""
        event_dict['correlation_id'] = correlation_id.get('')
        event_dict['request_id'] = request_id.get('')
        event_dict['user_id'] = user_id.get('')
        event_dict['processing_id'] = processing_id.get('')
        event_dict['service'] = self.service_name
        return event_dict
    
    def _create_log_entry(self, level: LogLevel, message: str, 
                         context: LogContext, **kwargs) -> LogEntry:
        """Cria entrada de log estruturada"""
        return LogEntry(
            timestamp=datetime.now(),
            level=level,
            message=message,
            context=context,
            correlation_id=correlation_id.get(''),
            service=self.service_name,
            module=kwargs.get('module'),
            user_id=kwargs.get('user_id'),
            request_id=kwargs.get('request_id'),
            processing_id=kwargs.get('processing_id'),
            duration_ms=kwargs.get('duration_ms'),
            metadata=kwargs.get('metadata'),
            error_details=kwargs.get('error_details')
        )
    
    def debug(self, message: str, context: LogContext = LogContext.REQUEST, **kwargs):
        """Log de debug"""
        if self.log_level.value <= LogLevel.DEBUG.value:
            self.logger.debug(message, context=context.value, **kwargs)
    
    def info(self, message: str, context: LogContext = LogContext.REQUEST, **kwargs):
        """Log de informação"""
        if self.log_level.value <= LogLevel.INFO.value:
            self.logger.info(message, context=context.value, **kwargs)
    
    def warning(self, message: str, context: LogContext = LogContext.REQUEST, **kwargs):
        """Log de aviso"""
        if self.log_level.value <= LogLevel.WARNING.value:
            self.logger.warning(message, context=context.value, **kwargs)
    
    def error(self, message: str, context: LogContext = LogContext.ERROR, **kwargs):
        """Log de erro"""
        if self.log_level.value <= LogLevel.ERROR.value:
            self.logger.error(message, context=context.value, **kwargs)
    
    def critical(self, message: str, context: LogContext = LogContext.ERROR, **kwargs):
        """Log crítico"""
        if self.log_level.value <= LogLevel.CRITICAL.value:
            self.logger.critical(message, context=context.value, **kwargs)
    
    def log_request(self, method: str, endpoint: str, status_code: int, 
                   duration_ms: float, **kwargs):
        """Log de requisição"""
        self.info(
            f"Request {method} {endpoint} - {status_code}",
            context=LogContext.REQUEST,
            method=method,
            endpoint=endpoint,
            status_code=status_code,
            duration_ms=duration_ms,
            **kwargs
        )
    
    def log_processing_start(self, processing_id: str, module: str, **kwargs):
        """Log de início de processamento"""
        self.info(
            f"Processing started: {processing_id}",
            context=LogContext.PROCESSING,
            processing_id=processing_id,
            module=module,
            **kwargs
        )
    
    def log_processing_end(self, processing_id: str, module: str, 
                          duration_ms: float, status: str, **kwargs):
        """Log de fim de processamento"""
        self.info(
            f"Processing completed: {processing_id} - {status}",
            context=LogContext.PROCESSING,
            processing_id=processing_id,
            module=module,
            duration_ms=duration_ms,
            status=status,
            **kwargs
        )
    
    def log_error(self, error: Exception, context: LogContext = LogContext.ERROR, **kwargs):
        """Log de erro com detalhes"""
        error_details = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc()
        }
        
        self.error(
            f"Error: {str(error)}",
            context=context,
            error_details=error_details,
            **kwargs
        )
    
    def log_performance(self, operation: str, duration_ms: float, **kwargs):
        """Log de performance"""
        self.info(
            f"Performance: {operation} - {duration_ms}ms",
            context=LogContext.PERFORMANCE,
            operation=operation,
            duration_ms=duration_ms,
            **kwargs
        )
    
    def log_business_event(self, event: str, **kwargs):
        """Log de evento de negócio"""
        self.info(
            f"Business event: {event}",
            context=LogContext.BUSINESS,
            event=event,
            **kwargs
        )
    
    def log_security_event(self, event: str, **kwargs):
        """Log de evento de segurança"""
        self.warning(
            f"Security event: {event}",
            context=LogContext.SECURITY,
            event=event,
            **kwargs
        )
    
    def log_audit_event(self, action: str, resource: str, **kwargs):
        """Log de evento de auditoria"""
        self.info(
            f"Audit: {action} on {resource}",
            context=LogContext.AUDIT,
            action=action,
            resource=resource,
            **kwargs
        )

class LogCorrelation:
    """Gerenciador de correlação de logs"""
    
    @staticmethod
    def set_correlation_id(corr_id: str):
        """Define ID de correlação"""
        correlation_id.set(corr_id)
    
    @staticmethod
    def set_request_id(req_id: str):
        """Define ID de requisição"""
        request_id.set(req_id)
    
    @staticmethod
    def set_user_id(uid: str):
        """Define ID do usuário"""
        user_id.set(uid)
    
    @staticmethod
    def set_processing_id(proc_id: str):
        """Define ID de processamento"""
        processing_id.set(proc_id)
    
    @staticmethod
    def generate_correlation_id() -> str:
        """Gera novo ID de correlação"""
        return str(uuid.uuid4())
    
    @staticmethod
    def get_context() -> Dict[str, str]:
        """Obtém contexto atual"""
        return {
            "correlation_id": correlation_id.get(''),
            "request_id": request_id.get(''),
            "user_id": user_id.get(''),
            "processing_id": processing_id.get('')
        }

class LogAnalyzer:
    """Analisador de logs"""
    
    def __init__(self, log_file: str):
        self.log_file = log_file
    
    def analyze_logs(self, start_time: datetime, end_time: datetime) -> Dict[str, Any]:
        """Analisa logs em um período"""
        analysis = {
            "period": {
                "start": start_time.isoformat(),
                "end": end_time.isoformat()
            },
            "total_entries": 0,
            "by_level": {},
            "by_context": {},
            "by_service": {},
            "errors": [],
            "performance": [],
            "business_events": [],
            "security_events": []
        }
        
        try:
            with open(self.log_file, 'r') as f:
                for line in f:
                    try:
                        log_entry = json.loads(line.strip())
                        
                        # Verificar se está no período
                        log_time = datetime.fromisoformat(log_entry.get('timestamp', ''))
                        if not (start_time <= log_time <= end_time):
                            continue
                        
                        analysis["total_entries"] += 1
                        
                        # Contar por nível
                        level = log_entry.get('level', 'UNKNOWN')
                        analysis["by_level"][level] = analysis["by_level"].get(level, 0) + 1
                        
                        # Contar por contexto
                        context = log_entry.get('context', 'UNKNOWN')
                        analysis["by_context"][context] = analysis["by_context"].get(context, 0) + 1
                        
                        # Contar por serviço
                        service = log_entry.get('service', 'UNKNOWN')
                        analysis["by_service"][service] = analysis["by_service"].get(service, 0) + 1
                        
                        # Coletar erros
                        if level == 'ERROR' or level == 'CRITICAL':
                            analysis["errors"].append({
                                "timestamp": log_entry.get('timestamp'),
                                "message": log_entry.get('event'),
                                "service": service,
                                "error_details": log_entry.get('error_details')
                            })
                        
                        # Coletar eventos de performance
                        if context == 'performance':
                            analysis["performance"].append({
                                "timestamp": log_entry.get('timestamp'),
                                "operation": log_entry.get('operation'),
                                "duration_ms": log_entry.get('duration_ms'),
                                "service": service
                            })
                        
                        # Coletar eventos de negócio
                        if context == 'business':
                            analysis["business_events"].append({
                                "timestamp": log_entry.get('timestamp'),
                                "event": log_entry.get('event'),
                                "service": service
                            })
                        
                        # Coletar eventos de segurança
                        if context == 'security':
                            analysis["security_events"].append({
                                "timestamp": log_entry.get('timestamp'),
                                "event": log_entry.get('event'),
                                "service": service
                            })
                    
                    except json.JSONDecodeError:
                        continue
        
        except FileNotFoundError:
            logger.error(f"❌ Arquivo de log não encontrado: {self.log_file}")
        
        return analysis
    
    def get_error_summary(self, hours: int = 24) -> Dict[str, Any]:
        """Obtém resumo de erros das últimas horas"""
        end_time = datetime.now()
        start_time = end_time - timedelta(hours=hours)
        
        analysis = self.analyze_logs(start_time, end_time)
        
        return {
            "period_hours": hours,
            "total_errors": len(analysis["errors"]),
            "error_types": {},
            "services_with_errors": set(),
            "recent_errors": analysis["errors"][-10:]  # Últimos 10 erros
        }

# Instâncias globais por serviço
loggers = {}

def get_logger(service_name: str) -> StructuredLogger:
    """Obtém logger para um serviço"""
    if service_name not in loggers:
        loggers[service_name] = StructuredLogger(service_name)
    return loggers[service_name]

# Logger padrão
default_logger = get_logger("pdfxy-v2")
