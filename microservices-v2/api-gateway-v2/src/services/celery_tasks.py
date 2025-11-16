"""
Tarefas Celery para PDFXY V2
Implementa processamento assíncrono robusto com Celery
"""

import asyncio
import httpx
import logging
import json
import os
import tempfile
from datetime import datetime, timedelta
from typing import Dict, Any, Optional
import time

from celery import current_task
from celery_config import celery_app

logger = logging.getLogger(__name__)

class CeleryProcessor:
    """Processador Celery para tarefas assíncronas"""
    
    def __init__(self):
        self.client = httpx.AsyncClient(timeout=60.0)
        self.service_urls = {
            "preprocessing": "http://module-1-preprocessing:8001",
            "extraction": "http://module-2-extraction:8002", 
            "semantic_mapping": "http://module-3-semantic-mapping:8003",
            "validation_curation": "http://module-4-validation-curation:8004"
        }
        
        # Criar diretório temporário
        os.makedirs("data/temp", exist_ok=True)
        
        logger.info("🚀 Processador Celery inicializado")
    
    async def _call_service(self, service_name: str, endpoint: str, data: Dict[str, Any] = None, files: Dict[str, Any] = None) -> Dict[str, Any]:
        """Chama um serviço específico"""
        try:
            url = f"{self.service_urls[service_name]}/{endpoint}"
            
            if files:
                response = await self.client.post(url, files=files)
            elif data:
                response = await self.client.post(url, json=data)
            else:
                response = await self.client.get(url)
            
            response.raise_for_status()
            return response.json()
            
        except Exception as e:
            logger.error(f"❌ Erro ao chamar {service_name}/{endpoint}: {e}")
            return {
                "success": False,
                "error": str(e),
                "module": service_name,
                "endpoint": endpoint
            }

# Instância global do processador
celery_processor = CeleryProcessor()

@celery_app.task(bind=True, name='pdfxy_v2.tasks.process_pdf')
def process_pdf(self, filename: str, file_content: bytes, processing_id: str):
    """Tarefa principal de processamento de PDF"""
    try:
        logger.info(f"🔄 Iniciando processamento Celery: {processing_id}")
        
        # Atualizar progresso
        self.update_state(
            state='PROGRESS',
            meta={'progress': 5, 'status': 'Iniciando processamento'}
        )
        
        # Salvar arquivo temporário
        temp_path = f"data/temp/{filename}"
        with open(temp_path, "wb") as f:
            f.write(file_content)
        
        # Executar pipeline completo
        result = asyncio.run(_run_complete_pipeline(temp_path, filename, processing_id, self))
        
        # Limpar arquivo temporário
        os.remove(temp_path)
        
        logger.info(f"✅ Processamento Celery concluído: {processing_id}")
        
        return {
            "processing_id": processing_id,
            "success": True,
            "result": result,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"❌ Erro no processamento Celery {processing_id}: {e}")
        
        # Limpar arquivo temporário se existir
        temp_path = f"data/temp/{filename}"
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        return {
            "processing_id": processing_id,
            "success": False,
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

async def _run_complete_pipeline(file_path: str, filename: str, processing_id: str, task) -> Dict[str, Any]:
    """Executa pipeline completo de processamento"""
    try:
        start_time = time.time()
        
        # Ler arquivo
        with open(file_path, "rb") as f:
            file_content = f.read()
        
        # 1. Pré-processamento (Módulo I)
        logger.info(f"🔧 Etapa 1: Pré-processamento - {processing_id}")
        task.update_state(
            state='PROGRESS',
            meta={'progress': 20, 'status': 'Pré-processamento'}
        )
        
        preprocessing_result = await celery_processor._call_service(
            "preprocessing", "preprocess", 
            files={"file": (filename, file_content, "application/pdf")}
        )
        
        # 2. Extração (Módulo II)
        logger.info(f"🔍 Etapa 2: Extração - {processing_id}")
        task.update_state(
            state='PROGRESS',
            meta={'progress': 40, 'status': 'Extração'}
        )
        
        extraction_result = await celery_processor._call_service(
            "extraction", "extract",
            files={"file": (filename, file_content, "application/pdf")}
        )
        
        # 3. Mapeamento Semântico (Módulo III)
        logger.info(f"🧠 Etapa 3: Mapeamento Semântico - {processing_id}")
        task.update_state(
            state='PROGRESS',
            meta={'progress': 60, 'status': 'Mapeamento Semântico'}
        )
        
        semantic_result = await celery_processor._call_service(
            "semantic_mapping", "map",
            data=extraction_result
        )
        
        # 4. Validação e Curadoria (Módulo IV)
        logger.info(f"🔍 Etapa 4: Validação e Curadoria - {processing_id}")
        task.update_state(
            state='PROGRESS',
            meta={'progress': 80, 'status': 'Validação e Curadoria'}
        )
        
        validation_result = await celery_processor._call_service(
            "validation_curation", "validate",
            data=semantic_result
        )
        
        # Calcular tempo total
        processing_time = time.time() - start_time
        
        # Resultado final
        final_result = {
            "processing_id": processing_id,
            "filename": filename,
            "processing_time": processing_time,
            "timestamp": datetime.now().isoformat(),
            "pipeline_results": {
                "preprocessing": preprocessing_result,
                "extraction": extraction_result,
                "semantic_mapping": semantic_result,
                "validation_curation": validation_result
            },
            "summary": {
                "total_fields": len(semantic_result.get("fields", [])),
                "valid_fields": validation_result.get("text_validation", {}).get("valid_count", 0),
                "quality_score": validation_result.get("quality_metrics", {}).get("quality_score", 0),
                "overall_quality": validation_result.get("quality_metrics", {}).get("overall_quality", False)
            },
            "success": True
        }
        
        logger.info(f"✅ Pipeline completo concluído: {processing_id} em {processing_time:.2f}s")
        return final_result
        
    except Exception as e:
        logger.error(f"❌ Erro no pipeline completo: {e}")
        raise

@celery_app.task(name='pdfxy_v2.tasks.preprocess_pdf')
def preprocess_pdf(filename: str, file_content: bytes):
    """Tarefa de pré-processamento"""
    try:
        temp_path = f"data/temp/{filename}"
        with open(temp_path, "wb") as f:
            f.write(file_content)
        
        result = asyncio.run(celery_processor._call_service(
            "preprocessing", "preprocess",
            files={"file": (filename, file_content, "application/pdf")}
        ))
        
        os.remove(temp_path)
        return result
        
    except Exception as e:
        logger.error(f"❌ Erro no pré-processamento: {e}")
        return {"success": False, "error": str(e)}

@celery_app.task(name='pdfxy_v2.tasks.extract_fields')
def extract_fields(filename: str, file_content: bytes):
    """Tarefa de extração"""
    try:
        temp_path = f"data/temp/{filename}"
        with open(temp_path, "wb") as f:
            f.write(file_content)
        
        result = asyncio.run(celery_processor._call_service(
            "extraction", "extract",
            files={"file": (filename, file_content, "application/pdf")}
        ))
        
        os.remove(temp_path)
        return result
        
    except Exception as e:
        logger.error(f"❌ Erro na extração: {e}")
        return {"success": False, "error": str(e)}

@celery_app.task(name='pdfxy_v2.tasks.map_semantic')
def map_semantic(extraction_data: Dict[str, Any]):
    """Tarefa de mapeamento semântico"""
    try:
        result = asyncio.run(celery_processor._call_service(
            "semantic_mapping", "map",
            data=extraction_data
        ))
        return result
        
    except Exception as e:
        logger.error(f"❌ Erro no mapeamento semântico: {e}")
        return {"success": False, "error": str(e)}

@celery_app.task(name='pdfxy_v2.tasks.validate_curate')
def validate_curate(semantic_data: Dict[str, Any]):
    """Tarefa de validação e curadoria"""
    try:
        result = asyncio.run(celery_processor._call_service(
            "validation_curation", "validate",
            data=semantic_data
        ))
        return result
        
    except Exception as e:
        logger.error(f"❌ Erro na validação e curadoria: {e}")
        return {"success": False, "error": str(e)}

@celery_app.task(name='pdfxy_v2.tasks.cleanup_old_results')
def cleanup_old_results():
    """Limpa resultados antigos do Redis"""
    try:
        import redis
        redis_client = redis.from_url('redis://localhost:6379', decode_responses=True)
        
        # Limpar resultados mais antigos que 24 horas
        cutoff_time = datetime.now() - timedelta(hours=24)
        
        # Buscar chaves antigas
        old_keys = []
        for key in redis_client.scan_iter(match="pdfxy:results:*"):
            try:
                data = redis_client.get(key)
                if data:
                    result_data = json.loads(data)
                    created_at = datetime.fromisoformat(result_data.get("timestamp", "1970-01-01"))
                    if created_at < cutoff_time:
                        old_keys.append(key)
            except Exception:
                continue
        
        # Remover chaves antigas
        if old_keys:
            redis_client.delete(*old_keys)
            logger.info(f"🧹 Limpeza: {len(old_keys)} resultados antigos removidos")
        
        return {"cleaned": len(old_keys)}
        
    except Exception as e:
        logger.error(f"❌ Erro na limpeza: {e}")
        return {"error": str(e)}

@celery_app.task(name='pdfxy_v2.tasks.health_check_services')
def health_check_services():
    """Verifica saúde dos serviços"""
    try:
        health_status = asyncio.run(celery_processor._check_services_health())
        return health_status
        
    except Exception as e:
        logger.error(f"❌ Erro no health check: {e}")
        return {"error": str(e)}

# Adicionar método ao processador
async def _check_services_health(self):
    """Verifica saúde de todos os serviços"""
    health_status = {}
    
    for service_name, service_url in self.service_urls.items():
        try:
            response = await self.client.get(f"{service_url}/health", timeout=5.0)
            health_status[service_name] = response.status_code == 200
        except Exception as e:
            logger.warning(f"⚠️ Serviço {service_name} não está saudável: {e}")
            health_status[service_name] = False
    
    return health_status

# Adicionar método ao processador
celery_processor._check_services_health = _check_services_health.__get__(celery_processor, CeleryProcessor)
