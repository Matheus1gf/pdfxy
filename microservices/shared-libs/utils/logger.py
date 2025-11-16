#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sistema de logging compartilhado entre microsserviços
"""

import logging
import sys
from typing import Optional
from pathlib import Path

class MicroserviceLogger:
    """Logger padronizado para microsserviços"""
    
    def __init__(self, service_name: str, log_level: str = "INFO"):
        self.service_name = service_name
        self.log_level = log_level
        self.logger = self._setup_logger()
    
    def _setup_logger(self) -> logging.Logger:
        """Configura o logger do microsserviço"""
        logger = logging.getLogger(self.service_name)
        logger.setLevel(getattr(logging, self.log_level.upper()))
        
        # Evitar duplicação de handlers
        if logger.handlers:
            return logger
        
        # Formatter padronizado
        formatter = logging.Formatter(
            f'%(asctime)s - {self.service_name} - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Handler para console
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # Handler para arquivo (se especificado)
        log_file = Path(f"logs/{self.service_name}.log")
        log_file.parent.mkdir(exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        return logger
    
    def info(self, message: str, **kwargs):
        """Log de informação"""
        self.logger.info(message, extra=kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log de aviso"""
        self.logger.warning(message, extra=kwargs)
    
    def error(self, message: str, **kwargs):
        """Log de erro"""
        self.logger.error(message, extra=kwargs)
    
    def debug(self, message: str, **kwargs):
        """Log de debug"""
        self.logger.debug(message, extra=kwargs)
    
    def critical(self, message: str, **kwargs):
        """Log crítico"""
        self.logger.critical(message, extra=kwargs)

def get_logger(service_name: str, log_level: str = "INFO") -> MicroserviceLogger:
    """Factory function para criar logger"""
    return MicroserviceLogger(service_name, log_level)
