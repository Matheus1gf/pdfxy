#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Controller para endpoints do serviço de IA
"""

import os
import logging
import sys
from pathlib import Path
from flask import request, jsonify, send_file, abort


def _configure_shared_libs():
    """Disponibiliza o diretório shared-libs para execução local ou em container."""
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

from ..services.ai_service import AIService

logger = get_logger("ai-service.controller")

class AIController:
    """Controller para operações de IA"""
    
    def __init__(self):
        self.ai_service = AIService()
        self.data_dir = Path("/app/data")
        self.data_dir.mkdir(exist_ok=True)
        
        # Criar diretórios necessários
        (self.data_dir / "uploads").mkdir(exist_ok=True)
        (self.data_dir / "outputs").mkdir(exist_ok=True)
        (self.data_dir / "models").mkdir(exist_ok=True)
    
    def process_pdf(self):
        """Endpoint para processamento de PDF com IA"""
        try:
            # Verificar se há arquivo na requisição
            if 'file' not in request.files:
                response = APIResponse(
                    success=False,
                    message="Nenhum arquivo enviado"
                )
                return jsonify(response.to_dict()), 400
            
            file = request.files['file']
            
            # Verificar se o arquivo foi selecionado
            if file.filename == '':
                response = APIResponse(
                    success=False,
                    message="Nenhum arquivo selecionado"
                )
                return jsonify(response.to_dict()), 400
            
            # Verificar extensão do arquivo
            if not self._is_allowed_file(file.filename):
                response = APIResponse(
                    success=False,
                    message="Tipo de arquivo não permitido. Apenas PDFs são aceitos."
                )
                return jsonify(response.to_dict()), 400
            
            # Salvar arquivo
            filename = self._secure_filename(file.filename)
            file_path = self.data_dir / "uploads" / filename
            file.save(str(file_path))
            
            logger.info(f"📁 Arquivo salvo: {file_path}")
            
            # Processar PDF com IA
            response, output_path = self.ai_service.process_pdf(str(file_path), filename)
            
            return jsonify(response.to_dict()), 200 if response.success else 500
            
        except Exception as e:
            logger.error(f"❌ Erro no processamento: {e}")
            response = APIResponse(
                success=False,
                message=f"Erro interno do serviço de IA: {str(e)}"
            )
            return jsonify(response.to_dict()), 500
    
    def get_job_status(self, job_id: str):
        """Endpoint para status de job de processamento"""
        try:
            job = self.ai_service.get_job_status(job_id)
            if not job:
                abort(404)
            
            return jsonify(job.to_dict()), 200
            
        except Exception as e:
            logger.error(f"❌ Erro ao obter status do job: {e}")
            return jsonify({"error": str(e)}), 500
    
    def download_file(self, filename):
        """Endpoint para download de arquivos processados"""
        try:
            # Verificar se o arquivo existe
            file_path = self.data_dir / "outputs" / filename
            
            if not file_path.exists():
                abort(404)
            
            # Verificar se é um arquivo JSON
            if not filename.endswith('.json'):
                abort(400)
            
            return send_file(
                str(file_path),
                as_attachment=True,
                download_name=filename,
                mimetype='application/json'
            )
            
        except Exception as e:
            logger.error(f"❌ Erro no download: {e}")
            abort(500)
    
    def get_stats(self):
        """Endpoint para estatísticas do serviço de IA"""
        try:
            stats = self.ai_service.get_service_stats()
            return jsonify(stats), 200
        except Exception as e:
            logger.error(f"❌ Erro ao obter estatísticas: {e}")
            return jsonify({"error": str(e)}), 500
    
    def health_check(self):
        """Endpoint para verificação de saúde do serviço"""
        try:
            health = self.ai_service.health_check()
            status_code = 200 if health.get("status") == "healthy" else 503
            return jsonify(health), status_code
        except Exception as e:
            logger.error(f"❌ Erro no health check: {e}")
            return jsonify({"status": "unhealthy", "error": str(e)}), 503
    
    def _is_allowed_file(self, filename):
        """Verifica se o arquivo tem extensão permitida"""
        allowed_extensions = {'pdf'}
        return '.' in filename and \
               filename.rsplit('.', 1)[1].lower() in allowed_extensions
    
    def _secure_filename(self, filename):
        """Gera nome de arquivo seguro"""
        from werkzeug.utils import secure_filename
        return secure_filename(filename)
