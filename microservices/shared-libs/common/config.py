#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Configurações compartilhadas entre microsserviços
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass

@dataclass
class DatabaseConfig:
    """Configurações de banco de dados"""
    host: str = "localhost"
    port: int = 5432
    name: str = "pdfxy"
    user: str = "postgres"
    password: str = "password"
    
    @property
    def url(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.name}"

@dataclass
class RedisConfig:
    """Configurações do Redis"""
    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: Optional[str] = None
    
    @property
    def url(self) -> str:
        auth = f":{self.password}@" if self.password else ""
        return f"redis://{auth}{self.host}:{self.port}/{self.db}"

@dataclass
class ServiceConfig:
    """Configurações base de um microsserviço"""
    name: str
    version: str = "1.0.0"
    debug: bool = False
    port: int = 8000
    host: str = "0.0.0.0"
    
    # Configurações de logging
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Configurações de CORS
    cors_origins: list = None
    
    def __post_init__(self):
        if self.cors_origins is None:
            self.cors_origins = ["http://localhost:4200", "http://localhost:3000"]

class ConfigManager:
    """Gerenciador de configurações centralizado"""
    
    def __init__(self, service_name: str):
        self.service_name = service_name
        self._config = {}
        self._load_from_env()
    
    def _load_from_env(self):
        """Carrega configurações das variáveis de ambiente"""
        self._config = {
            'service': ServiceConfig(
                name=self.service_name,
                debug=os.getenv('DEBUG', 'false').lower() == 'true',
                port=int(os.getenv('PORT', '8000')),
                host=os.getenv('HOST', '0.0.0.0'),
                log_level=os.getenv('LOG_LEVEL', 'INFO')
            ),
            'database': DatabaseConfig(
                host=os.getenv('DB_HOST', 'localhost'),
                port=int(os.getenv('DB_PORT', '5432')),
                name=os.getenv('DB_NAME', 'pdfxy'),
                user=os.getenv('DB_USER', 'postgres'),
                password=os.getenv('DB_PASSWORD', 'password')
            ),
            'redis': RedisConfig(
                host=os.getenv('REDIS_HOST', 'localhost'),
                port=int(os.getenv('REDIS_PORT', '6379')),
                db=int(os.getenv('REDIS_DB', '0')),
                password=os.getenv('REDIS_PASSWORD')
            )
        }
    
    def get(self, section: str, key: str = None, default: Any = None) -> Any:
        """Obtém configuração por seção e chave"""
        if key is None:
            return self._config.get(section, default)
        return self._config.get(section, {}).get(key, default)
    
    def get_service_config(self) -> ServiceConfig:
        """Obtém configurações do serviço"""
        return self._config['service']
    
    def get_database_config(self) -> DatabaseConfig:
        """Obtém configurações do banco de dados"""
        return self._config['database']
    
    def get_redis_config(self) -> RedisConfig:
        """Obtém configurações do Redis"""
        return self._config['redis']
