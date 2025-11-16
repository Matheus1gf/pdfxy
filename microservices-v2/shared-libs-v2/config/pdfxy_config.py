"""
Sistema de Configuração Centralizado para PDFXY V2
Gerencia configurações de todos os módulos e serviços
"""

import os
import json
import yaml
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path
from dataclasses import dataclass, asdict
from enum import Enum
import structlog

logger = logging.getLogger(__name__)

class Environment(Enum):
    """Ambientes de execução"""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TESTING = "testing"

class LogLevel(Enum):
    """Níveis de log"""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"

@dataclass
class DatabaseConfig:
    """Configuração do banco de dados"""
    host: str = "localhost"
    port: int = 5432
    name: str = "pdfxy"
    user: str = "pdfxy"
    password: str = "pdfxy123"
    pool_size: int = 10
    max_overflow: int = 20
    echo: bool = False

@dataclass
class RedisConfig:
    """Configuração do Redis"""
    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: Optional[str] = None
    max_connections: int = 20
    socket_timeout: int = 5
    socket_connect_timeout: int = 5

@dataclass
class MLflowConfig:
    """Configuração do MLflow"""
    tracking_uri: str = "http://localhost:5000"
    experiment_name: str = "pdfxy-v2"
    registry_uri: str = "http://localhost:5000"
    artifact_root: str = "./mlflow_artifacts"
    backend_store_uri: str = "postgresql://mlflow:pdfxy123@localhost:5432/mlflow"

@dataclass
class MonitoringConfig:
    """Configuração de monitoramento"""
    prometheus_enabled: bool = True
    prometheus_port: int = 9090
    grafana_enabled: bool = True
    grafana_port: int = 3000
    metrics_path: str = "/metrics"
    health_check_interval: int = 30
    log_level: LogLevel = LogLevel.INFO
    structured_logging: bool = True
    log_format: str = "json"

@dataclass
class ServiceConfig:
    """Configuração dos serviços"""
    preprocessing_url: str = "http://module-1-preprocessing:8001"
    extraction_url: str = "http://module-2-extraction:8002"
    semantic_mapping_url: str = "http://module-3-semantic-mapping:8003"
    validation_curation_url: str = "http://module-4-validation-curation:8004"
    timeout: int = 60
    retry_attempts: int = 3
    retry_delay: int = 1

@dataclass
class QueueConfig:
    """Configuração das filas"""
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/0"
    max_retries: int = 3
    retry_delay: int = 60
    task_time_limit: int = 300
    task_soft_time_limit: int = 240
    worker_concurrency: int = 4

@dataclass
class SecurityConfig:
    """Configuração de segurança"""
    secret_key: str = "pdfxy-secret-key-change-in-production"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    cors_origins: List[str] = None
    rate_limit_per_minute: int = 100
    
    def __post_init__(self):
        if self.cors_origins is None:
            self.cors_origins = ["http://localhost:3000", "http://localhost:8000"]

@dataclass
class PDFConfig:
    """Configuração de processamento de PDF"""
    max_file_size_mb: int = 50
    allowed_extensions: List[str] = None
    temp_directory: str = "./data/temp"
    cleanup_after_hours: int = 24
    ocr_engines: List[str] = None
    
    def __post_init__(self):
        if self.allowed_extensions is None:
            self.allowed_extensions = [".pdf"]
        if self.ocr_engines is None:
            self.ocr_engines = ["tesseract", "easyocr", "paddleocr"]

@dataclass
class AIConfig:
    """Configuração de IA"""
    model_cache_dir: str = "./models"
    max_model_size_mb: int = 1000
    gpu_enabled: bool = False
    batch_size: int = 32
    confidence_threshold: float = 0.8
    iou_threshold: float = 0.5

class PDFXYConfig:
    """Configuração centralizada do PDFXY V2"""
    
    def __init__(self, config_file: Optional[str] = None, environment: Environment = Environment.DEVELOPMENT):
        self.environment = environment
        self.config_file = config_file or self._get_default_config_file()
        
        # Carregar configurações
        self._load_config()
        
        # Configurar logging
        self._setup_logging()
        
        logger.info(f"🔧 Configuração carregada para ambiente: {environment.value}")
    
    def _get_default_config_file(self) -> str:
        """Obtém arquivo de configuração padrão"""
        config_dir = Path(__file__).parent.parent.parent / "config"
        return str(config_dir / f"pdfxy_config_{self.environment.value}.yaml")
    
    def _load_config(self):
        """Carrega configurações do arquivo"""
        try:
            if os.path.exists(self.config_file):
                with open(self.config_file, 'r') as f:
                    config_data = yaml.safe_load(f)
                
                # Carregar configurações específicas
                self.database = DatabaseConfig(**config_data.get('database', {}))
                self.redis = RedisConfig(**config_data.get('redis', {}))
                self.mlflow = MLflowConfig(**config_data.get('mlflow', {}))
                self.monitoring = MonitoringConfig(**config_data.get('monitoring', {}))
                self.services = ServiceConfig(**config_data.get('services', {}))
                self.queue = QueueConfig(**config_data.get('queue', {}))
                self.security = SecurityConfig(**config_data.get('security', {}))
                self.pdf = PDFConfig(**config_data.get('pdf', {}))
                self.ai = AIConfig(**config_data.get('ai', {}))
                
            else:
                # Usar configurações padrão
                self._load_default_config()
                
        except Exception as e:
            logger.error(f"❌ Erro ao carregar configuração: {e}")
            self._load_default_config()
    
    def _load_default_config(self):
        """Carrega configurações padrão"""
        self.database = DatabaseConfig()
        self.redis = RedisConfig()
        self.mlflow = MLflowConfig()
        self.monitoring = MonitoringConfig()
        self.services = ServiceConfig()
        self.queue = QueueConfig()
        self.security = SecurityConfig()
        self.pdf = PDFConfig()
        self.ai = AIConfig()
    
    def _setup_logging(self):
        """Configura logging estruturado"""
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
                structlog.processors.JSONRenderer() if self.monitoring.structured_logging else structlog.dev.ConsoleRenderer(),
            ],
            context_class=dict,
            logger_factory=structlog.stdlib.LoggerFactory(),
            wrapper_class=structlog.stdlib.BoundLogger,
            cache_logger_on_first_use=True,
        )
        
        # Configurar logging padrão
        log_level = getattr(logging, self.monitoring.log_level.value)
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler('logs/pdfxy.log', encoding='utf-8')
            ]
        )
        
        # Criar diretório de logs se não existir
        os.makedirs('logs', exist_ok=True)
    
    def get_database_url(self) -> str:
        """Obtém URL do banco de dados"""
        return f"postgresql://{self.database.user}:{self.database.password}@{self.database.host}:{self.database.port}/{self.database.name}"
    
    def get_redis_url(self) -> str:
        """Obtém URL do Redis"""
        auth = f":{self.redis.password}@" if self.redis.password else ""
        return f"redis://{auth}{self.redis.host}:{self.redis.port}/{self.redis.db}"
    
    def get_mlflow_tracking_uri(self) -> str:
        """Obtém URI de tracking do MLflow"""
        return self.mlflow.tracking_uri
    
    def get_service_urls(self) -> Dict[str, str]:
        """Obtém URLs dos serviços"""
        return {
            "preprocessing": self.services.preprocessing_url,
            "extraction": self.services.extraction_url,
            "semantic_mapping": self.services.semantic_mapping_url,
            "validation_curation": self.services.validation_curation_url
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Converte configuração para dicionário"""
        return {
            "environment": self.environment.value,
            "database": asdict(self.database),
            "redis": asdict(self.redis),
            "mlflow": asdict(self.mlflow),
            "monitoring": asdict(self.monitoring),
            "services": asdict(self.services),
            "queue": asdict(self.queue),
            "security": asdict(self.security),
            "pdf": asdict(self.pdf),
            "ai": asdict(self.ai)
        }
    
    def save_config(self, file_path: Optional[str] = None):
        """Salva configuração em arquivo"""
        file_path = file_path or self.config_file
        
        # Criar diretório se não existir
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, indent=2)
        
        logger.info(f"💾 Configuração salva em: {file_path}")
    
    def validate_config(self) -> List[str]:
        """Valida configuração e retorna erros"""
        errors = []
        
        # Validar URLs dos serviços
        for service_name, url in self.get_service_urls().items():
            if not url.startswith(('http://', 'https://')):
                errors.append(f"URL inválida para {service_name}: {url}")
        
        # Validar configurações de banco
        if not self.database.host:
            errors.append("Host do banco de dados não configurado")
        
        # Validar configurações de Redis
        if not self.redis.host:
            errors.append("Host do Redis não configurado")
        
        # Validar configurações de PDF
        if self.pdf.max_file_size_mb <= 0:
            errors.append("Tamanho máximo de arquivo deve ser positivo")
        
        return errors
    
    def get_environment_variables(self) -> Dict[str, str]:
        """Obtém variáveis de ambiente necessárias"""
        return {
            "PDFXY_ENVIRONMENT": self.environment.value,
            "PDFXY_DATABASE_URL": self.get_database_url(),
            "PDFXY_REDIS_URL": self.get_redis_url(),
            "PDFXY_MLFLOW_TRACKING_URI": self.get_mlflow_tracking_uri(),
            "PDFXY_SECRET_KEY": self.security.secret_key,
            "PDFXY_LOG_LEVEL": self.monitoring.log_level.value,
            "PDFXY_STRUCTURED_LOGGING": str(self.monitoring.structured_logging),
        }

# Instâncias globais por ambiente
configs = {
    Environment.DEVELOPMENT: PDFXYConfig(environment=Environment.DEVELOPMENT),
    Environment.STAGING: PDFXYConfig(environment=Environment.STAGING),
    Environment.PRODUCTION: PDFXYConfig(environment=Environment.PRODUCTION),
    Environment.TESTING: PDFXYConfig(environment=Environment.TESTING),
}

# Configuração padrão (desenvolvimento)
config = configs[Environment.DEVELOPMENT]
