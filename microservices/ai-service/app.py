#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aplicação Flask do Microsserviço de IA
"""

import os
import logging
import sys
from pathlib import Path
from flask import Flask, jsonify
from flask_cors import CORS


def _configure_shared_libs():
    """Adiciona o diretório compartilhado ao sys.path (docker ou ambiente local)."""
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
from common.config import ConfigManager
from utils.logger import get_logger

from src.controllers.ai_controller import AIController

# Configurar logging
logger = get_logger("ai-service")

def create_app():
    """Factory function para criar a aplicação Flask"""
    
    app = Flask(__name__)
    
    # Configurar configurações
    config_manager = ConfigManager("ai-service")
    service_config = config_manager.get_service_config()
    
    app.config.update({
        'DEBUG': service_config.debug,
        'SECRET_KEY': os.environ.get('SECRET_KEY', 'ai-service-secret-key'),
        'MAX_CONTENT_LENGTH': 50 * 1024 * 1024  # 50MB
    })
    
    # Configurar CORS
    CORS(app, origins=service_config.cors_origins)
    
    # Inicializar controller
    ai_controller = AIController()
    
    # Registrar rotas
    register_routes(app, ai_controller)
    
    # Registrar handlers de erro
    register_error_handlers(app)
    
    logger.info("🚀 Microsserviço de IA inicializado com sucesso!")
    return app

def register_routes(app, ai_controller):
    """Registra as rotas da aplicação"""
    
    @app.route('/')
    def index():
        return jsonify({
            "service": "AI Service",
            "version": "1.0.0",
            "description": "Microsserviço de IA para processamento de PDFs",
            "status": "online"
        })
    
    @app.route('/health')
    def health():
        return ai_controller.health_check()
    
    @app.route('/api/health')
    def api_health():
        return ai_controller.health_check()
    
    @app.route('/api/stats')
    def api_stats():
        return ai_controller.get_stats()
    
    @app.route('/api/process', methods=['POST'])
    def api_process():
        return ai_controller.process_pdf()
    
    @app.route('/api/jobs/<job_id>')
    def api_job_status(job_id):
        return ai_controller.get_job_status(job_id)
    
    @app.route('/download/<filename>')
    def download_file(filename):
        return ai_controller.download_file(filename)

def register_error_handlers(app):
    """Registra handlers de erro"""
    
    @app.errorhandler(404)
    def not_found(error):
        return jsonify({
            "success": False,
            "message": "Endpoint não encontrado",
            "service": "ai-service"
        }), 404
    
    @app.errorhandler(405)
    def method_not_allowed(error):
        return jsonify({
            "success": False,
            "message": "Método não permitido",
            "service": "ai-service"
        }), 405
    
    @app.errorhandler(413)
    def request_entity_too_large(error):
        return jsonify({
            "success": False,
            "message": "Arquivo muito grande. Máximo permitido: 50MB",
            "service": "ai-service"
        }), 413
    
    @app.errorhandler(500)
    def internal_error(error):
        logger.error(f"Erro interno: {error}")
        return jsonify({
            "success": False,
            "message": "Erro interno do serviço de IA",
            "service": "ai-service"
        }), 500

if __name__ == '__main__':
    app = create_app()
    config_manager = ConfigManager("ai-service")
    service_config = config_manager.get_service_config()
    
    app.run(
        host=service_config.host,
        port=service_config.port,
        debug=service_config.debug
    )
