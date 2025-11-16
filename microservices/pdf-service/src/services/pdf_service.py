#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Serviço de PDF para operações básicas de arquivos
"""

import time
import uuid
import requests
import os
import sys
from typing import Tuple, Optional
from pathlib import Path


def _configure_shared_libs():
    """Permite que o serviço encontre shared-libs no ambiente local."""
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
from src.models import PDFMapping, ProcessingStats, APIResponse, ProcessingJob, ProcessingStatus
from src.utils import get_logger

class PDFService:
    """Serviço principal para operações com PDFs"""
    
    def __init__(self):
        self.logger = get_logger("pdf-service")
        self.ai_service_url = os.getenv('AI_SERVICE_URL', 'http://ai-service:8001')
        self.processing_jobs = {}  # Em produção usar Redis
        self.logger.info("✅ Serviço de PDF inicializado com sucesso")
    
    def process_pdf(self, file_path: str, file_name: str) -> Tuple[APIResponse, Optional[str]]:
        """
        Processa um PDF delegando para o serviço de IA
        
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
            
            self.logger.info(f"🔄 Delegando processamento para IA: {file_name}")
            
            # Delegar processamento para o serviço de IA
            with open(file_path, 'rb') as f:
                files = {'file': (file_name, f, 'application/pdf')}
                response = requests.post(
                    f"{self.ai_service_url}/api/process",
                    files=files,
                    timeout=300  # 5 minutos timeout
                )
            
            if response.status_code == 200:
                ai_response = response.json()
                
                # Calcular estatísticas
                processing_time = time.time() - start_time
                stats = self._calculate_stats(ai_response.get('data', {}), processing_time)
                
                # Atualizar job
                job.status = ProcessingStatus.COMPLETED
                job.completed_at = time.time()
                if ai_response.get('data'):
                    job.result = PDFMapping.from_dict(ai_response['data'])
                
                # Criar resposta de sucesso
                response_data = APIResponse(
                    success=True,
                    message="PDF processado com sucesso!",
                    data=ai_response.get('data'),
                    stats=stats,
                    download_url=ai_response.get('download_url'),
                    processing_id=job_id
                )
                
                self.logger.info(f"✅ PDF processado com sucesso em {processing_time:.2f}s")
                return response_data, ai_response.get('download_url')
            else:
                raise Exception(f"Erro no serviço de IA: {response.status_code} - {response.text}")
            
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
                service_name="pdf-service"
            )
            
            response = APIResponse(
                success=False,
                message=f"Erro no processamento: {str(e)}",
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
                service_name="pdf-service"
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
                service_name="pdf-service"
            )
    
    def get_job_status(self, job_id: str) -> Optional[ProcessingJob]:
        """Obtém status de um job de processamento"""
        return self.processing_jobs.get(job_id)
    
    def get_service_stats(self) -> dict:
        """Retorna estatísticas do serviço de PDF"""
        try:
            total_jobs = len(self.processing_jobs)
            completed_jobs = len([j for j in self.processing_jobs.values() if j.status == ProcessingStatus.COMPLETED])
            failed_jobs = len([j for j in self.processing_jobs.values() if j.status == ProcessingStatus.FAILED])
            
            return {
                "service_name": "pdf-service",
                "total_jobs": total_jobs,
                "completed_jobs": completed_jobs,
                "failed_jobs": failed_jobs,
                "success_rate": (completed_jobs / total_jobs * 100) if total_jobs > 0 else 0,
                "ai_service_url": self.ai_service_url
            }
        except Exception as e:
            self.logger.error(f"Erro ao obter estatísticas do serviço: {e}")
            return {
                "service_name": "pdf-service",
                "error": str(e)
            }
    
    def health_check(self) -> dict:
        """Verifica a saúde do serviço de PDF"""
        try:
            # Verificar conectividade com serviço de IA
            ai_health = "unknown"
            try:
                response = requests.get(f"{self.ai_service_url}/health", timeout=5)
                ai_health = "healthy" if response.status_code == 200 else "unhealthy"
            except:
                ai_health = "unreachable"
            
            return {
                "service_name": "pdf-service",
                "status": "healthy",
                "ai_service_health": ai_health,
                "processing_jobs": len(self.processing_jobs),
                "timestamp": time.time()
            }
        except Exception as e:
            return {
                "service_name": "pdf-service",
                "status": "unhealthy",
                "error": str(e),
                "timestamp": time.time()
            }
