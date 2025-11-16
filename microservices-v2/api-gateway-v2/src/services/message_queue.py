"""
Sistema de Filas de Mensagens para API Gateway V2
Implementa processamento assíncrono com Redis e Celery
"""

import redis
import json
import logging
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
import uuid
import asyncio
from enum import Enum

logger = logging.getLogger(__name__)

class ProcessingStatus(Enum):
    """Status de processamento"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

class MessageQueue:
    """Sistema de filas de mensagens com Redis"""
    
    def __init__(self, redis_url: str = "redis://localhost:6379"):
        self.redis_client = redis.from_url(redis_url, decode_responses=True)
        self.processing_queue = "pdfxy:processing_queue"
        self.status_prefix = "pdfxy:status:"
        self.results_prefix = "pdfxy:results:"
        
        # Configurar expiração de dados (24 horas)
        self.data_expiry = 86400
        
        logger.info("📨 Sistema de filas inicializado")
    
    def add_processing_job(self, 
                          filename: str, 
                          file_content: bytes, 
                          processing_id: str) -> bool:
        """Adiciona job de processamento à fila"""
        try:
            job_data = {
                "processing_id": processing_id,
                "filename": filename,
                "file_content": file_content.hex(),  # Converter bytes para hex
                "created_at": datetime.now().isoformat(),
                "status": ProcessingStatus.PENDING.value,
                "retry_count": 0,
                "max_retries": 3
            }
            
            # Adicionar à fila
            self.redis_client.lpush(self.processing_queue, json.dumps(job_data))
            
            # Salvar status inicial
            self.update_processing_status(processing_id, ProcessingStatus.PENDING)
            
            logger.info(f"📤 Job adicionado à fila: {processing_id}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Erro ao adicionar job à fila: {e}")
            return False
    
    def get_next_job(self) -> Optional[Dict[str, Any]]:
        """Recupera próximo job da fila"""
        try:
            # Usar BLPOP para operação bloqueante
            result = self.redis_client.brpop(self.processing_queue, timeout=1)
            
            if result:
                _, job_json = result
                job_data = json.loads(job_json)
                
                # Converter hex de volta para bytes
                job_data["file_content"] = bytes.fromhex(job_data["file_content"])
                
                logger.info(f"📥 Job recuperado da fila: {job_data['processing_id']}")
                return job_data
            
            return None
            
        except Exception as e:
            logger.error(f"❌ Erro ao recuperar job da fila: {e}")
            return None
    
    def update_processing_status(self, 
                                processing_id: str, 
                                status: ProcessingStatus,
                                error_message: Optional[str] = None,
                                progress: Optional[int] = None):
        """Atualiza status de processamento"""
        try:
            status_data = {
                "status": status.value,
                "updated_at": datetime.now().isoformat(),
                "progress": progress or 0
            }
            
            if error_message:
                status_data["error_message"] = error_message
            
            # Salvar status
            status_key = f"{self.status_prefix}{processing_id}"
            self.redis_client.setex(
                status_key, 
                self.data_expiry, 
                json.dumps(status_data)
            )
            
            logger.info(f"📊 Status atualizado: {processing_id} -> {status.value}")
            
        except Exception as e:
            logger.error(f"❌ Erro ao atualizar status: {e}")
    
    def get_processing_status(self, processing_id: str) -> Optional[Dict[str, Any]]:
        """Recupera status de processamento"""
        try:
            status_key = f"{self.status_prefix}{processing_id}"
            status_json = self.redis_client.get(status_key)
            
            if status_json:
                return json.loads(status_json)
            
            return None
            
        except Exception as e:
            logger.error(f"❌ Erro ao recuperar status: {e}")
            return None
    
    def save_processing_result(self, 
                              processing_id: str, 
                              result: Dict[str, Any]):
        """Salva resultado do processamento"""
        try:
            result_data = {
                "result": result,
                "completed_at": datetime.now().isoformat()
            }
            
            # Salvar resultado
            result_key = f"{self.results_prefix}{processing_id}"
            self.redis_client.setex(
                result_key, 
                self.data_expiry, 
                json.dumps(result_data)
            )
            
            logger.info(f"💾 Resultado salvo: {processing_id}")
            
        except Exception as e:
            logger.error(f"❌ Erro ao salvar resultado: {e}")
    
    def get_processing_result(self, processing_id: str) -> Optional[Dict[str, Any]]:
        """Recupera resultado do processamento"""
        try:
            result_key = f"{self.results_prefix}{processing_id}"
            result_json = self.redis_client.get(result_key)
            
            if result_json:
                return json.loads(result_json)
            
            return None
            
        except Exception as e:
            logger.error(f"❌ Erro ao recuperar resultado: {e}")
            return None
    
    def get_queue_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas da fila"""
        try:
            queue_length = self.redis_client.llen(self.processing_queue)
            
            # Contar status por tipo
            status_keys = self.redis_client.keys(f"{self.status_prefix}*")
            status_counts = {}
            
            for key in status_keys:
                status_data = self.redis_client.get(key)
                if status_data:
                    status_info = json.loads(status_data)
                    status = status_info.get("status", "unknown")
                    status_counts[status] = status_counts.get(status, 0) + 1
            
            return {
                "queue_length": queue_length,
                "status_counts": status_counts,
                "total_jobs": len(status_keys),
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"❌ Erro ao obter estatísticas da fila: {e}")
            return {}

class AsyncProcessor:
    """Processador assíncrono de jobs"""
    
    def __init__(self, message_queue: MessageQueue):
        self.message_queue = message_queue
        self.is_running = False
        self.processor_task = None
        
    async def start_processing(self):
        """Inicia processamento assíncrono"""
        if self.is_running:
            logger.warning("⚠️ Processador já está rodando")
            return
        
        self.is_running = True
        self.processor_task = asyncio.create_task(self._process_loop())
        logger.info("🚀 Processador assíncrono iniciado")
    
    async def stop_processing(self):
        """Para processamento assíncrono"""
        if not self.is_running:
            return
        
        self.is_running = False
        if self.processor_task:
            self.processor_task.cancel()
            try:
                await self.processor_task
            except asyncio.CancelledError:
                pass
        
        logger.info("🛑 Processador assíncrono parado")
    
    async def _process_loop(self):
        """Loop principal de processamento"""
        while self.is_running:
            try:
                # Recuperar próximo job
                job = self.message_queue.get_next_job()
                
                if job:
                    await self._process_job(job)
                else:
                    # Aguardar um pouco se não há jobs
                    await asyncio.sleep(1)
                    
            except Exception as e:
                logger.error(f"❌ Erro no loop de processamento: {e}")
                await asyncio.sleep(5)  # Aguardar antes de tentar novamente
    
    async def _process_job(self, job: Dict[str, Any]):
        """Processa um job individual"""
        processing_id = job["processing_id"]
        filename = job["filename"]
        
        try:
            logger.info(f"🔄 Processando job: {processing_id}")
            
            # Atualizar status para processando
            self.message_queue.update_processing_status(
                processing_id, 
                ProcessingStatus.PROCESSING,
                progress=10
            )
            
            # Simular processamento (aqui seria a integração real com os módulos)
            await self._simulate_processing(job)
            
            # Marcar como concluído
            self.message_queue.update_processing_status(
                processing_id, 
                ProcessingStatus.COMPLETED,
                progress=100
            )
            
            logger.info(f"✅ Job concluído: {processing_id}")
            
        except Exception as e:
            logger.error(f"❌ Erro ao processar job {processing_id}: {e}")
            
            # Marcar como falhado
            self.message_queue.update_processing_status(
                processing_id, 
                ProcessingStatus.FAILED,
                error_message=str(e)
            )
    
    async def _simulate_processing(self, job: Dict[str, Any]):
        """Simula processamento (placeholder para integração real)"""
        processing_id = job["processing_id"]
        
        # Simular etapas de processamento
        steps = [
            ("Pré-processamento", 20),
            ("Extração", 40),
            ("Mapeamento Semântico", 60),
            ("Validação e Curadoria", 80),
            ("Finalização", 100)
        ]
        
        for step_name, progress in steps:
            await asyncio.sleep(2)  # Simular tempo de processamento
            
            self.message_queue.update_processing_status(
                processing_id, 
                ProcessingStatus.PROCESSING,
                progress=progress
            )
            
            logger.info(f"📊 {step_name} concluído para {processing_id}")
        
        # Simular resultado
        result = {
            "processing_id": processing_id,
            "filename": job["filename"],
            "success": True,
            "processing_time": 10.0,
            "fields_extracted": 15,
            "quality_score": 0.95
        }
        
        self.message_queue.save_processing_result(processing_id, result)

# Instâncias globais
message_queue = MessageQueue()
async_processor = AsyncProcessor(message_queue)
