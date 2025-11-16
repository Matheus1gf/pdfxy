#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aplicação Flask do API Gateway
"""

import os
import logging
import sys
from pathlib import Path
from flask import Flask, jsonify, request
from flask_cors import CORS


def _configure_shared_libs():
    """Disponibiliza shared-libs independentemente do ambiente."""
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

from src.services.gateway_service import GatewayService

# Configurar logging
logger = get_logger("api-gateway")

def create_app():
    """Factory function para criar a aplicação Flask"""
    
    app = Flask(__name__)
    
    # Configurar configurações
    config_manager = ConfigManager("api-gateway")
    service_config = config_manager.get_service_config()
    
    app.config.update({
        'DEBUG': service_config.debug,
        'SECRET_KEY': os.environ.get('SECRET_KEY', 'api-gateway-secret-key'),
        'MAX_CONTENT_LENGTH': 50 * 1024 * 1024  # 50MB
    })
    
    # Configurar CORS
    CORS(app, origins=service_config.cors_origins)
    
    # Inicializar serviço
    gateway_service = GatewayService()
    
    # Registrar rotas
    register_routes(app, gateway_service)
    
    # Registrar handlers de erro
    register_error_handlers(app)
    
    logger.info("🚀 API Gateway inicializado com sucesso!")
    return app

def register_routes(app, gateway_service):
    """Registra as rotas da aplicação"""
    
    @app.route('/')
    def index():
        return jsonify({
            "service": "API Gateway",
            "version": "1.0.0",
            "description": "Gateway para roteamento entre microsserviços",
            "status": "online",
            "services": list(gateway_service.services.keys())
        })
    
    @app.route('/health')
    def health():
        services_health = gateway_service.get_services_health()
        return jsonify({
            "service": "api-gateway",
            "status": "healthy",
            "services": {name: health.to_dict() for name, health in services_health.items()}
        })
    
    @app.route('/api/health')
    def api_health():
        return health()
    
    @app.route('/api/stats')
    def api_stats():
        stats = gateway_service.get_gateway_stats()
        return jsonify(stats)
    
    @app.route('/api/upload', methods=['POST'])
    def api_upload():
        """Roteia upload para o serviço de PDF"""
        try:
            # Obter arquivo da requisição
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
            
            # Rotear para o serviço de PDF
            files = {'file': (file.filename, file.stream, file.content_type)}
            response = gateway_service.route_request(
                'pdf-service', 
                '/api/upload', 
                'POST', 
                files=files
            )
            
            return jsonify(response.get('data', {})), response.get('status_code', 500)
            
        except Exception as e:
            logger.error(f"Erro no upload via gateway: {e}")
            return jsonify({
                "success": False,
                "message": f"Erro interno do gateway: {str(e)}"
            }), 500
    
    @app.route('/api/download/<filename>')
    def api_download(filename):
        """Roteia download para o AI Service"""
        try:
            response = gateway_service.route_request(
                'ai-service',
                f'/download/{filename}',
                'GET'
            )
            
            if response.get('success', False):
                return jsonify(response.get('data', {})), 200
            else:
                return jsonify(response.get('data', {})), 404
                
        except Exception as e:
            logger.error(f"Erro no download via gateway: {e}")
            return jsonify({
                "success": False,
                "message": f"Erro interno do gateway: {str(e)}"
            }), 500
    
    @app.route('/api/services/<service_name>/<path:endpoint>', methods=['GET', 'POST', 'PUT', 'DELETE'])
    def route_to_service(service_name, endpoint):
        """Rota genérica para serviços"""
        try:
            response = gateway_service.route_request(
                service_name,
                f'/{endpoint}',
                request.method,
                data=request.get_json() if request.is_json else None,
                files=request.files if request.files else None
            )
            
            return jsonify(response.get('data', {})), response.get('status_code', 500)
            
        except Exception as e:
            logger.error(f"Erro ao rotear para {service_name}: {e}")
            return jsonify({
                "success": False,
                "message": f"Erro ao rotear para {service_name}: {str(e)}"
            }), 500

def register_error_handlers(app):
    """Registra handlers de erro"""
    
    @app.errorhandler(404)
    def not_found(error):
        return jsonify({
            "success": False,
            "message": "Endpoint não encontrado",
            "service": "api-gateway"
        }), 404
    
    @app.errorhandler(500)
    def internal_error(error):
        logger.error(f"Erro interno: {error}")
        return jsonify({
            "success": False,
            "message": "Erro interno do API Gateway",
            "service": "api-gateway"
        }), 500

if __name__ == '__main__':
    app = create_app()
    config_manager = ConfigManager("api-gateway")
    service_config = config_manager.get_service_config()
    
    app.run(
        host=service_config.host,
        port=service_config.port,
        debug=service_config.debug
    )
