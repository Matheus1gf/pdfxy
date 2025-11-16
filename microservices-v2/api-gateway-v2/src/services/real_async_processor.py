"""
Processador Assíncrono Real para PDFXY V2
Implementa processamento real integrando com os 4 módulos
"""

import asyncio
import httpx
import logging
import json
import time
from typing import Dict, Any, Optional
from datetime import datetime
import os
import tempfile

from .message_queue import MessageQueue, ProcessingStatus, AsyncProcessor

logger = logging.getLogger(__name__)

class RealAsyncProcessor(AsyncProcessor):
    """Processador assíncrono real que integra com os módulos"""
    
    def __init__(self, message_queue: MessageQueue):
        super().__init__(message_queue)
        self.client = httpx.AsyncClient(timeout=60.0)
        self.service_urls = {
            "preprocessing": "http://module-1-preprocessing:8001",
            "extraction": "http://module-2-extraction:8002", 
            "semantic_mapping": "http://module-3-semantic-mapping:8003",
            "validation_curation": "http://module-4-validation-curation:8004"
        }
        
        # Criar diretório temporário se não existir
        os.makedirs("data/temp", exist_ok=True)
        
        logger.info("🚀 Processador assíncrono real inicializado")
    
    async def _process_job(self, job: Dict[str, Any]):
        """Processa um job real integrando com os módulos"""
        processing_id = job["processing_id"]
        filename = job["filename"]
        file_content = job["file_content"]
        
        try:
            logger.info(f"🔄 Processando job real: {processing_id}")
            
            # Atualizar status para processando
            self.message_queue.update_processing_status(
                processing_id, 
                ProcessingStatus.PROCESSING,
                progress=5
            )
            
            # Salvar arquivo temporário
            temp_path = f"data/temp/{filename}"
            with open(temp_path, "wb") as f:
                f.write(file_content)
            
            # Pipeline completo de processamento
            result = await self._run_complete_pipeline(temp_path, filename, processing_id)
            
            # Salvar resultado
            self.message_queue.save_processing_result(processing_id, result)
            
            # Marcar como concluído
            self.message_queue.update_processing_status(
                processing_id, 
                ProcessingStatus.COMPLETED,
                progress=100
            )
            
            # Limpar arquivo temporário
            os.remove(temp_path)
            
            logger.info(f"✅ Job real concluído: {processing_id}")
            
        except Exception as e:
            logger.error(f"❌ Erro ao processar job real {processing_id}: {e}")
            
            # Marcar como falhado
            self.message_queue.update_processing_status(
                processing_id, 
                ProcessingStatus.FAILED,
                error_message=str(e)
            )
            
            # Limpar arquivo temporário se existir
            temp_path = f"data/temp/{filename}"
            if os.path.exists(temp_path):
                os.remove(temp_path)
    
    async def _run_complete_pipeline(self, file_path: str, filename: str, processing_id: str) -> Dict[str, Any]:
        """Executa pipeline completo de processamento"""
        try:
            start_time = time.time()
            
            # Ler arquivo
            with open(file_path, "rb") as f:
                file_content = f.read()
            
            # 1. Pré-processamento (Módulo I)
            logger.info(f"🔧 Etapa 1: Pré-processamento - {processing_id}")
            self.message_queue.update_processing_status(
                processing_id, 
                ProcessingStatus.PROCESSING,
                progress=20
            )
            
            preprocessing_result = await self._call_preprocessing(file_content, filename)
            
            # 2. Extração (Módulo II)
            logger.info(f"🔍 Etapa 2: Extração - {processing_id}")
            self.message_queue.update_processing_status(
                processing_id, 
                ProcessingStatus.PROCESSING,
                progress=40
            )
            
            extraction_result = await self._call_extraction(file_content, filename)
            
            # 3. Mapeamento Semântico (Módulo III)
            logger.info(f"🧠 Etapa 3: Mapeamento Semântico - {processing_id}")
            self.message_queue.update_processing_status(
                processing_id, 
                ProcessingStatus.PROCESSING,
                progress=60
            )
            
            semantic_result = await self._call_semantic_mapping(extraction_result)
            
            # 4. Validação e Curadoria (Módulo IV)
            logger.info(f"🔍 Etapa 4: Validação e Curadoria - {processing_id}")
            self.message_queue.update_processing_status(
                processing_id, 
                ProcessingStatus.PROCESSING,
                progress=80
            )
            
            validation_result = await self._call_validation_curation(semantic_result)
            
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
    
    async def _call_preprocessing(self, file_content: bytes, filename: str) -> Dict[str, Any]:
        """Chama módulo de pré-processamento"""
        try:
            url = f"{self.service_urls['preprocessing']}/preprocess"
            files = {"file": (filename, file_content, "application/pdf")}
            
            response = await self.client.post(url, files=files)
            response.raise_for_status()
            
            return response.json()
            
        except Exception as e:
            logger.error(f"❌ Erro no pré-processamento: {e}")
            return {
                "success": False,
                "error": str(e),
                "module": "preprocessing"
            }
    
    async def _call_extraction(self, file_content: bytes, filename: str) -> Dict[str, Any]:
        """Chama módulo de extração"""
        try:
            url = f"{self.service_urls['extraction']}/extract"
            files = {"file": (filename, file_content, "application/pdf")}
            
            response = await self.client.post(url, files=files)
            response.raise_for_status()
            
            return response.json()
            
        except Exception as e:
            logger.error(f"❌ Erro na extração: {e}")
            return {
                "success": False,
                "error": str(e),
                "module": "extraction"
            }
    
    async def _call_semantic_mapping(self, extraction_result: Dict[str, Any]) -> Dict[str, Any]:
        """Chama módulo de mapeamento semântico"""
        try:
            url = f"{self.service_urls['semantic_mapping']}/map"
            
            response = await self.client.post(url, json=extraction_result)
            response.raise_for_status()
            
            return response.json()
            
        except Exception as e:
            logger.error(f"❌ Erro no mapeamento semântico: {e}")
            return {
                "success": False,
                "error": str(e),
                "module": "semantic_mapping"
            }
    
    async def _call_validation_curation(self, semantic_result: Dict[str, Any]) -> Dict[str, Any]:
        """Chama módulo de validação e curadoria"""
        try:
            url = f"{self.service_urls['validation_curation']}/validate"
            
            response = await self.client.post(url, json=semantic_result)
            response.raise_for_status()
            
            return response.json()
            
        except Exception as e:
            logger.error(f"❌ Erro na validação e curadoria: {e}")
            return {
                "success": False,
                "error": str(e),
                "module": "validation_curation"
            }
    
    async def check_services_health(self) -> Dict[str, bool]:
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
    
    async def get_service_stats(self) -> Dict[str, Any]:
        """Obtém estatísticas dos serviços"""
        stats = {}
        
        for service_name, service_url in self.service_urls.items():
            try:
                response = await self.client.get(f"{service_url}/stats", timeout=5.0)
                if response.status_code == 200:
                    stats[service_name] = response.json()
                else:
                    stats[service_name] = {"error": "Service not responding"}
            except Exception as e:
                stats[service_name] = {"error": str(e)}
        
        return stats

class QueueManager:
    """Gerenciador de filas e processamento"""
    
    def __init__(self):
        self.message_queue = MessageQueue()
        self.processor = RealAsyncProcessor(self.message_queue)
        self.is_running = False
        
    async def start_processing(self):
        """Inicia processamento assíncrono"""
        if self.is_running:
            logger.warning("⚠️ Processamento já está rodando")
            return
        
        self.is_running = True
        logger.info("🚀 Iniciando processamento assíncrono")
        
        # Iniciar processador
        await self.processor.start_processing()
        
    async def stop_processing(self):
        """Para processamento assíncrono"""
        if not self.is_running:
            return
        
        self.is_running = False
        logger.info("🛑 Parando processamento assíncrono")
        
        # Parar processador
        await self.processor.stop_processing()
    
    def add_job(self, filename: str, file_content: bytes, processing_id: str) -> bool:
        """Adiciona job à fila"""
        return self.message_queue.add_processing_job(filename, file_content, processing_id)
    
    def get_job_status(self, processing_id: str) -> Optional[Dict[str, Any]]:
        """Obtém status de um job"""
        return self.message_queue.get_processing_status(processing_id)
    
    def get_job_result(self, processing_id: str) -> Optional[Dict[str, Any]]:
        """Obtém resultado de um job"""
        return self.message_queue.get_processing_result(processing_id)
    
    def get_queue_stats(self) -> Dict[str, Any]:
        """Obtém estatísticas da fila"""
        return self.message_queue.get_queue_stats()
    
    async def get_services_health(self) -> Dict[str, bool]:
        """Obtém saúde dos serviços"""
        return await self.processor.check_services_health()
    
    async def get_services_stats(self) -> Dict[str, Any]:
        """Obtém estatísticas dos serviços"""
        return await self.processor.get_service_stats()

# Instância global
queue_manager = QueueManager()
