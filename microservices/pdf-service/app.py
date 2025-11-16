#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aplicação Flask do Microsserviço de PDF
"""

import os
import logging
import sys
from pathlib import Path
from flask import Flask, jsonify
from flask_cors import CORS


def _configure_shared_libs():
    """Adiciona shared-libs ao sys.path em qualquer ambiente."""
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

from src.services.pdf_service import PDFService

# Configurar logging
logger = get_logger("pdf-service")

def create_app():
    """Factory function para criar a aplicação Flask"""
    
    app = Flask(__name__)
    
    # Configurar configurações
    config_manager = ConfigManager("pdf-service")
    service_config = config_manager.get_service_config()
    
    app.config.update({
        'DEBUG': service_config.debug,
        'SECRET_KEY': os.environ.get('SECRET_KEY', 'pdf-service-secret-key'),
        'MAX_CONTENT_LENGTH': 50 * 1024 * 1024  # 50MB
    })
    
    # Configurar CORS
    CORS(app, origins=service_config.cors_origins)
    
    # Inicializar serviço
    pdf_service = PDFService()
    
    # Registrar rotas
    register_routes(app, pdf_service)
    
    # Registrar handlers de erro
    register_error_handlers(app)
    
    logger.info("🚀 Microsserviço de PDF inicializado com sucesso!")
    return app

def register_routes(app, pdf_service):
    """Registra as rotas da aplicação"""
    
    @app.route('/')
    def index():
        return jsonify({
            "service": "PDF Service",
            "version": "1.0.0",
            "description": "Microsserviço de PDF para operações básicas",
            "status": "online"
        })
    
    @app.route('/health')
    def health():
        return jsonify(pdf_service.health_check())
    
    @app.route('/api/health')
    def api_health():
        return jsonify(pdf_service.health_check())
    
    @app.route('/api/stats')
    def api_stats():
        return jsonify(pdf_service.get_service_stats())
    
    @app.route('/api/upload', methods=['POST'])
    def api_upload():
        """Endpoint para upload e processamento de PDF"""
        try:
            # Verificar se há arquivo na requisição
            if 'file' not in request.files:
                return jsonify({
                    "success": False,
                    "message": "Nenhum arquivo enviado"
                }), 400
            
            file = request.files['file']
            
            # Verificar se o arquivo foi selecionado
            if file.filename == '':
                return jsonify({
                    "success": False,
                    "message": "Nenhum arquivo selecionado"
                }), 400
            
            # Verificar extensão do arquivo
            if not _is_allowed_file(file.filename):
                return jsonify({
                    "success": False,
                    "message": "Tipo de arquivo não permitido. Apenas PDFs são aceitos."
                }), 400
            
            # Salvar arquivo temporariamente
            from werkzeug.utils import secure_filename
            filename = secure_filename(file.filename)
            file_path = f"/tmp/{filename}"
            file.save(file_path)
            
            # Processar PDF delegando para AI Service
            response, output_path = pdf_service.process_pdf(file_path, filename)
            
            # Limpar arquivo temporário
            import os
            if os.path.exists(file_path):
                os.remove(file_path)
            
            return jsonify(response.to_dict()), 200 if response.success else 500
            
        except Exception as e:
            logger.error(f"❌ Erro no upload: {e}")
            return jsonify({
                "success": False,
                "message": f"Erro interno do servidor: {str(e)}"
            }), 500

def _is_allowed_file(filename):
    """Verifica se o arquivo tem extensão permitida"""
    allowed_extensions = {'pdf'}
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in allowed_extensions

def register_error_handlers(app):
    """Registra handlers de erro"""
    
    @app.errorhandler(404)
    def not_found(error):
        return jsonify({
            "success": False,
            "message": "Endpoint não encontrado",
            "service": "pdf-service"
        }), 404
    
    @app.errorhandler(500)
    def internal_error(error):
        logger.error(f"Erro interno: {error}")
        return jsonify({
            "success": False,
            "message": "Erro interno do serviço de PDF",
            "service": "pdf-service"
        }), 500

if __name__ == '__main__':
    app = create_app()
    config_manager = ConfigManager("pdf-service")
    service_config = config_manager.get_service_config()
    
    app.run(
        host=service_config.host,
        port=service_config.port,
        debug=service_config.debug
    )
