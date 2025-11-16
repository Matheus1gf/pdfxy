#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Controller para o PDF Service
"""

import os
import uuid
import sys
from datetime import datetime
from pathlib import Path
from flask import request, jsonify, send_file, abort


def _configure_shared_libs():
    """Habilita uso das shared-libs fora do container."""
    shared_env = os.getenv("SHARED_LIBS_PATH")
    candidate_paths = []
    if shared_env:
        candidate_paths.append(Path(shared_env))
    candidate_paths.append(Path("/app/shared-libs"))

    current_file = Path(__file__).resolve()
    for parent in current_file.parents:
        candidate_paths.append(parent / "shared-libs")

    for candidate in candidate_paths:
        if not candidate:
            continue
        try:
            if candidate.exists():
                path_str = str(candidate)
                if path_str not in sys.path:
                    sys.path.append(path_str)
                break
        except OSError:
            continue


_configure_shared_libs()
from src.models import APIResponse
from src.utils import get_logger

from ..services.pdf_service import PDFService

logger = get_logger("pdf-service.controller")

class PDFController:
    """Controller para operações de PDF"""
    
    def __init__(self):
        self.pdf_service = PDFService()
    
    def upload_pdf(self):
        """Endpoint para upload de PDF"""
        try:
            if 'file' not in request.files:
                return jsonify({
                    "success": False,
                    "message": "Nenhum arquivo enviado"
                }), 400
            
            file = request.files['file']
            if file.filename == '':
                return jsonify({
                    "success": False,
                    "message": "Nenhum arquivo selecionado"
                }), 400
            
            # Processar PDF
            response = self.pdf_service.process_pdf(file)
            
            return jsonify(response.to_dict()), 200 if response.success else 500
            
        except Exception as e:
            logger.error(f"Erro no upload: {e}")
            return jsonify({
                "success": False,
                "message": f"Erro interno do servidor: {str(e)}"
            }), 500
    
    def get_stats(self):
        """Endpoint para estatísticas do serviço"""
        try:
            stats = self.pdf_service.get_service_stats()
            return jsonify(stats), 200
        except Exception as e:
            logger.error(f"Erro ao obter stats: {e}")
            return jsonify({
                "success": False,
                "message": f"Erro interno do servidor: {str(e)}"
            }), 500
    
    def health_check(self):
        """Endpoint de health check"""
        return jsonify({
            "service": "pdf-service",
            "status": "healthy",
            "timestamp": datetime.now().isoformat()
        }), 200
