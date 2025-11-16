#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Utilitários para o AI Service
"""

import logging
import sys
from pathlib import Path

def get_logger(name: str) -> logging.Logger:
    """Cria um logger configurado"""
    logger = logging.getLogger(name)
    
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    
    return logger
