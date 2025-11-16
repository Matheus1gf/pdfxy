#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Serviço de IA para processamento de PDFs
"""

import time
import uuid
import os
import sys
from typing import Tuple, Optional
from pathlib import Path


def _configure_shared_libs():
    """Garante que shared-libs esteja no sys.path para execuções locais."""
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
from models.pdf_models import ProcessingStatus
from src.models import PDFMapping, ProcessingStats, APIResponse, ProcessingJob
from src.utils import get_logger

from ..core.ai_engine import AIPDFMapper

class AIService:
    """Serviço principal de IA para processamento de PDFs"""
    
    def __init__(self):
        self.logger = get_logger("ai-service")
        self.ai_mapper = AIPDFMapper()
        self.processing_jobs = {}  # Em produção usar Redis
        self.logger.info("✅ Serviço de IA inicializado com sucesso")
    
    def process_pdf(self, file_path: str, file_name: str) -> Tuple[APIResponse, Optional[str]]:
        """
        Processa um PDF e retorna o mapeamento
        
        Args:
            file_path: Caminho do arquivo PDF
            file_name: Nome do arquivo
            
        Returns:
            Tuple[APIResponse, Optional[str]]: Resposta da API e caminho do arquivo de saída
        """
        start_time = time.time()
        job_id = str(uuid.uuid4())
        
        try:
            # Criar job de processamento
            job = ProcessingJob(
                job_id=job_id,
                file_name=file_name,
                file_path=file_path,
                status=ProcessingStatus.PROCESSING,
                created_at=time.time()
            )
            self.processing_jobs[job_id] = job
            
            # Gerar nome do arquivo de saída
            output_filename = f"mapeamento_{Path(file_name).stem}_{job_id[:8]}.json"
            output_path = Path("/app/data/outputs") / output_filename
            output_path.parent.mkdir(exist_ok=True)
            
            # Processar com IA
            self.logger.info(f"🔄 Iniciando processamento do PDF: {file_name}")
            result = self.ai_mapper.process_pdf(file_path, str(output_path))
            
            # Calcular estatísticas
            processing_time = time.time() - start_time
            stats = self._calculate_stats(result, processing_time)
            
            # Atualizar job
            job.status = ProcessingStatus.COMPLETED
            job.completed_at = time.time()
            job.result = PDFMapping.from_dict(result)
            
            # Criar resposta de sucesso
            response = APIResponse(
                success=True,
                message="PDF processado com sucesso pela IA!",
                data=result,
                stats=stats,
                download_url=f"/download/{output_filename}",
                processing_id=job_id
            )
            
            self.logger.info(f"✅ PDF processado com sucesso em {processing_time:.2f}s")
            return response, str(output_path)
            
        except Exception as e:
            self.logger.error(f"❌ Erro ao processar PDF: {e}")
            processing_time = time.time() - start_time
            
            # Atualizar job com erro
            if job_id in self.processing_jobs:
                job = self.processing_jobs[job_id]
                job.status = ProcessingStatus.FAILED
                job.error_message = str(e)
                job.completed_at = time.time()
            
            stats = ProcessingStats(
                total_pages=0,
                pages_with_fields=0,
                total_fields=0,
                processing_time=processing_time,
                success=False,
                error_message=str(e),
                service_name="ai-service"
            )
            
            response = APIResponse(
                success=False,
                message=f"Erro no processamento pela IA: {str(e)}",
                stats=stats,
                processing_id=job_id
            )
            
            return response, None
    
    def _calculate_stats(self, mapping_data: dict, processing_time: float) -> ProcessingStats:
        """Calcula estatísticas do processamento"""
        try:
            total_pages = mapping_data.get('numpages', 0)
            pages_with_fields = len([p for p in mapping_data.get('pages', []) if p.get('elements')])
            total_fields = sum(len(p.get('elements', [])) for p in mapping_data.get('pages', []))
            
            return ProcessingStats(
                total_pages=total_pages,
                pages_with_fields=pages_with_fields,
                total_fields=total_fields,
                processing_time=processing_time,
                success=True,
                service_name="ai-service"
            )
        except Exception as e:
            self.logger.error(f"Erro ao calcular estatísticas: {e}")
            return ProcessingStats(
                total_pages=0,
                pages_with_fields=0,
                total_fields=0,
                processing_time=processing_time,
                success=False,
                error_message=str(e),
                service_name="ai-service"
            )
    
    def get_job_status(self, job_id: str) -> Optional[ProcessingJob]:
        """Obtém status de um job de processamento"""
        return self.processing_jobs.get(job_id)
    
    def get_service_stats(self) -> dict:
        """Retorna estatísticas do serviço de IA"""
        try:
            total_jobs = len(self.processing_jobs)
            completed_jobs = len([j for j in self.processing_jobs.values() if j.status == ProcessingStatus.COMPLETED])
            failed_jobs = len([j for j in self.processing_jobs.values() if j.status == ProcessingStatus.FAILED])
            
            return {
                "service_name": "ai-service",
                "total_jobs": total_jobs,
                "completed_jobs": completed_jobs,
                "failed_jobs": failed_jobs,
                "success_rate": (completed_jobs / total_jobs * 100) if total_jobs > 0 else 0,
                "ai_mapper_available": self.ai_mapper is not None
            }
        except Exception as e:
            self.logger.error(f"Erro ao obter estatísticas do serviço: {e}")
            return {
                "service_name": "ai-service",
                "error": str(e)
            }
    
    def health_check(self) -> dict:
        """Verifica a saúde do serviço de IA"""
        try:
            return {
                "service_name": "ai-service",
                "status": "healthy",
                "ai_mapper": self.ai_mapper is not None,
                "processing_jobs": len(self.processing_jobs),
                "timestamp": time.time()
            }
        except Exception as e:
            return {
                "service_name": "ai-service",
                "status": "unhealthy",
                "error": str(e),
                "timestamp": time.time()
            }
