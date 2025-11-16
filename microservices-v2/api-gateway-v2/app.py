"""
API Gateway V2 - Orquestrador dos 4 Módulos
Responsabilidade: Recebimento do PDF e retorno do JSON mapeado
Tecnologia: REST API com orquestração de microserviços
Funcionalidades: Pipeline completo, métricas, monitoramento
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import logging
from pathlib import Path
import asyncio
from typing import Dict, Any, List, Optional
import json
from datetime import datetime
import httpx
import time
import uuid
import os
from contextlib import asynccontextmanager

# Importar sistema de backup e otimização
try:
    import sys
    sys.path.append('../')
    from backup_recovery import BackupRecovery
    BACKUP_AVAILABLE = True
except ImportError:
    BACKUP_AVAILABLE = False
    BackupRecovery = None
    logger.warning("⚠️ Sistema de backup não disponível")

try:
    import sys
    sys.path.append('../')
    from optimization_utils import OptimizationUtils
    OPTIMIZATION_AVAILABLE = True
except ImportError:
    OPTIMIZATION_AVAILABLE = False
    OptimizationUtils = None
    logger.warning("⚠️ Utilitários de otimização não disponíveis")

# Importar serviços
from src.services.message_queue import message_queue, async_processor, ProcessingStatus
from src.services.monitoring import metrics_collector, monitoring_middleware, health_checker, get_metrics_endpoint
from src.services.real_async_processor import queue_manager

# Importar configuração e logging estruturado
import sys
sys.path.append('../../shared-libs-v2')
try:
    from config.pdfxy_config import config, Environment
except ImportError:
    # Fallback se config não estiver disponível
    from enum import Enum
    class Environment(str, Enum):
        DEVELOPMENT = "development"
        PRODUCTION = "production"
    class Config:
        environment = Environment.DEVELOPMENT
        def to_dict(self): return {}
    config = Config()

try:
    import sys
    sys.path.append('../../shared-libs-v2')
    from logging.structured_logging import get_logger, LogCorrelation, LogContext
    logger = get_logger("api-gateway-v2")
except ImportError:
    # Fallback para logging básico
    import uuid
    def get_logger(name):
        return logging.getLogger(name)
    logger = get_logger("api-gateway-v2")
    class LogCorrelation:
        @staticmethod
        def generate_correlation_id():
            return str(uuid.uuid4())
        @staticmethod
        def set_correlation_id(corr_id: str):
            pass
        @staticmethod
        def set_request_id(req_id: str):
            pass
    class LogContext:
        REQUEST = "REQUEST"
        ERROR = "error"

try:
    from monitoring.advanced_metrics import advanced_metrics
except ImportError:
    # Fallback básico
    class AdvancedMetrics:
        def check_alerts(self): return []
        def get_metrics_data(self): return {}
        def get_metrics_summary(self): return {}
    advanced_metrics = AdvancedMetrics()

# Configurar logging estruturado
logger = get_logger("api-gateway-v2")

# URLs dos microserviços
SERVICE_URLS = {
    "preprocessing": "http://localhost:8001",
    "extraction": "http://localhost:8002",
    "semantic_mapping": "http://localhost:8003",
    "validation_curation": "http://localhost:8004"
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gerenciar ciclo de vida da aplicação"""
    # Gerar ID de correlação para a inicialização
    correlation_id = LogCorrelation.generate_correlation_id()
    LogCorrelation.set_correlation_id(correlation_id)
    
    logger.info("🚀 Iniciando API Gateway V2", context=LogContext.REQUEST)
    
    # Iniciar processador assíncrono real
    await queue_manager.start_processing()
    
    logger.info("✅ API Gateway V2 iniciado com sucesso", context=LogContext.REQUEST)
    
    yield
    
    # Parar processador assíncrono
    await queue_manager.stop_processing()
    
    logger.info("🛑 Finalizando API Gateway V2", context=LogContext.REQUEST)

app = FastAPI(
    title="PDFXY - API Gateway V2",
    description="Orquestrador dos 4 Módulos de Processamento",
    version="2.0.0",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Middleware de monitoramento avançado
@app.middleware("http")
async def advanced_monitoring_middleware(request: Request, call_next):
    """Middleware de monitoramento avançado"""
    start_time = time.time()
    
    # Gerar IDs de correlação
    correlation_id = LogCorrelation.generate_correlation_id()
    request_id = str(uuid.uuid4())
    
    LogCorrelation.set_correlation_id(correlation_id)
    LogCorrelation.set_request_id(request_id)
    
    # Log da requisição (usar método disponível do logger)
    try:
        if hasattr(logger, 'log_request'):
            logger.log_request(
                method=request.method,
                endpoint=str(request.url.path),
                status_code=0,
                duration_ms=0,
                request_id=request_id,
                correlation_id=correlation_id
            )
        else:
            logger.info(f"📥 {request.method} {request.url.path}", extra={
                "request_id": request_id,
                "correlation_id": correlation_id
            })
    except Exception as e:
        logger.info(f"📥 {request.method} {request.url.path}")
    
    try:
        response = await call_next(request)
        
        # Calcular duração
        duration_ms = (time.time() - start_time) * 1000
        
        # Registrar métricas (usar métodos corretos do advanced_metrics)
        try:
            if hasattr(advanced_metrics, 'requests_total'):
                advanced_metrics.requests_total.labels(
                    method=request.method,
                    endpoint=str(request.url.path),
                    status_code=response.status_code,
                    service="api-gateway-v2"
                ).inc()
            if hasattr(advanced_metrics, 'request_duration'):
                advanced_metrics.request_duration.labels(
                    method=request.method,
                    endpoint=str(request.url.path),
                    service="api-gateway-v2"
                ).observe(duration_ms / 1000.0)  # Converter para segundos
        except Exception:
            pass  # Ignorar erros de métricas
        
        # Log da resposta (usar método disponível)
        try:
            if hasattr(logger, 'log_request'):
                logger.log_request(
                    method=request.method,
                    endpoint=str(request.url.path),
                    status_code=response.status_code,
                    duration_ms=duration_ms,
                    request_id=request_id,
                    correlation_id=correlation_id
                )
            else:
                logger.info(
                    f"📤 {request.method} {request.url.path} - {response.status_code} ({duration_ms:.2f}ms)",
                    extra={
                        "request_id": request_id,
                        "correlation_id": correlation_id
                    }
                )
        except Exception:
            logger.info(f"📤 {request.method} {request.url.path} - {response.status_code}")
        
        return response
        
    except Exception as e:
        # Calcular duração
        duration_ms = (time.time() - start_time) * 1000
        
        # Registrar erro (usar método correto do advanced_metrics)
        try:
            if hasattr(advanced_metrics, 'errors_total'):
                advanced_metrics.errors_total.labels(
                    error_type=type(e).__name__,
                    service="api-gateway-v2",
                    module="middleware"
                ).inc()
        except Exception:
            pass  # Ignorar erros de métricas
        
        # Log do erro (usar método disponível)
        try:
            if hasattr(logger, 'log_error'):
                logger.log_error(
                    error=e,
                    context=LogContext.ERROR,
                    request_id=request_id,
                    correlation_id=correlation_id,
                    method=request.method,
                    endpoint=str(request.url.path),
                    duration_ms=duration_ms
                )
            else:
                logger.error(
                    f"❌ Erro no middleware: {str(e)}",
                    extra={
                        "request_id": request_id,
                        "correlation_id": correlation_id,
                        "method": request.method,
                        "endpoint": str(request.url.path),
                        "duration_ms": duration_ms
                    }
                )
        except Exception:
            logger.error(f"❌ Erro no middleware: {str(e)}")
        
        raise

class PipelineOrchestrator:
    """Orquestrador do pipeline de processamento"""
    
    def __init__(self):
        self.client = httpx.AsyncClient(timeout=30.0)
        self.processing_stats = {
            "total_processed": 0,
            "successful_processed": 0,
            "failed_processed": 0,
            "avg_processing_time": 0.0
        }
        logger.info("🎯 Orquestrador do Pipeline inicializado")
    
    async def check_service_health(self, service_name: str) -> bool:
        """Verifica saúde de um serviço"""
        try:
            url = f"{SERVICE_URLS[service_name]}/health"
            response = await self.client.get(url)
            return response.status_code == 200
        except Exception as e:
            logger.error(f"❌ Serviço {service_name} não está saudável: {e}")
            return False
    
    async def check_all_services_health(self) -> Dict[str, bool]:
        """Verifica saúde de todos os serviços"""
        health_status = {}
        for service_name in SERVICE_URLS.keys():
            health_status[service_name] = await self.check_service_health(service_name)
        return health_status
    
    async def preprocess_pdf(self, file_content: bytes, filename: str) -> Dict[str, Any]:
        """Módulo I: Pré-processamento"""
        try:
            logger.info(f"🔧 Pré-processando: {filename}")
            
            # Criar arquivo temporário
            temp_path = f"data/temp/{filename}"
            os.makedirs("data/temp", exist_ok=True)
            with open(temp_path, "wb") as f:
                f.write(file_content)
            
            # Chamar serviço de pré-processamento
            url = f"{SERVICE_URLS['preprocessing']}/preprocess"
            files = {"file": (filename, file_content, "application/pdf")}
            
            response = await self.client.post(url, files=files)
            response.raise_for_status()
            
            result = response.json()
            logger.info(f"✅ Pré-processamento concluído: {filename}")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro no pré-processamento: {e}")
            raise HTTPException(status_code=500, detail=f"Erro no pré-processamento: {str(e)}")
    
    async def extract_fields(self, file_content: bytes, filename: str) -> Dict[str, Any]:
        """Módulo II: Extração"""
        try:
            logger.info(f"🔍 Extraindo campos: {filename}")
            
            # Chamar serviço de extração (endpoint correto é /extract)
            url = f"{SERVICE_URLS['extraction']}/extract"
            files = {"file": (filename, file_content, "application/pdf")}
            
            response = await self.client.post(url, files=files)
            response.raise_for_status()
            
            result = response.json()
            logger.info(f"✅ Extração concluída: {filename}")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro na extração: {e}")
            raise HTTPException(status_code=500, detail=f"Erro na extração: {str(e)}")
    
    async def map_semantic(self, fields_data: Dict[str, Any]) -> Dict[str, Any]:
        """Módulo III: Mapeamento Semântico"""
        try:
            logger.info("🧠 Mapeando semanticamente")
            
            # Converter dados de extração para formato esperado pelo mapeamento semântico
            extracted_data = fields_data.get("extracted_data", [])
            fields = fields_data.get("fields", [])
            
            # Se não temos fields, converter extracted_data (combined_results do Module 2)
            if not fields and extracted_data:
                converted_fields = []
                for item in extracted_data:
                    if isinstance(item, dict):
                        # Extrair coordenadas do bbox (pode ser field_bbox ou bbox)
                        bbox = item.get("field_bbox") or item.get("bbox", [])
                        x, y = 0, 0
                        if bbox:
                            if isinstance(bbox, list) and len(bbox) >= 2:
                                x = bbox[0]
                                y = bbox[1]
                            elif isinstance(bbox, dict):
                                x = bbox.get("x", 0)
                                y = bbox.get("y", 0)
                        
                        # Extrair texto (priorizar value, depois text, depois best_text, depois nearby_texts)
                        text = ""
                        if item.get("value"):
                            text = str(item.get("value")).strip()
                        elif item.get("text"):
                            text = str(item.get("text")).strip()
                        elif item.get("best_text"):
                            best_text = item.get("best_text")
                            if isinstance(best_text, dict):
                                text = best_text.get("text", "")
                            else:
                                text = str(best_text)
                        elif item.get("nearby_texts") and len(item.get("nearby_texts", [])) > 0:
                            # Combinar todos os textos próximos
                            nearby = item.get("nearby_texts", [])
                            texts = [t.get("text", "").strip() for t in nearby if t.get("text", "").strip()]
                            text = " ".join(texts)
                        
                        # Extrair contexto de nearby_texts (usar mais textos para contexto)
                        contextual_text = text
                        if item.get("nearby_texts"):
                            nearby = item.get("nearby_texts", [])
                            if nearby:
                                # Pegar mais textos para contexto (até 5)
                                contextual_parts = [t.get("text", "").strip() for t in nearby[:5] if t.get("text", "").strip()]
                                contextual_text = " ".join(contextual_parts) if contextual_parts else text
                        
                        # NÃO usar field_id como key (são IDs genéricos como field_80, field_123)
                        # Só usar key se for uma variável válida (contém ponto e não começa com "field_")
                        raw_key = item.get("key") or item.get("field_name") or ""
                        # Ignorar field_id completamente - não é uma variável válida
                        if raw_key and not raw_key.startswith("field_") and "." in raw_key:
                            key = raw_key
                        else:
                            key = ""  # Deixar vazio para o mapeamento semântico preencher
                        
                        field = {
                            "text": text,
                            "contextual_text": contextual_text,
                            "key": key,  # Só usar se for variável válida
                            "point": item.get("point") or {"X": x, "Y": y},
                            "page": item.get("page") or item.get("page_number") or item.get("page_num") or 1,
                            "value": text,
                            "confidence": item.get("confidence") or item.get("field_confidence") or 0,
                            "format": item.get("format"),
                            "field_type": item.get("field_type"),
                            "bbox": bbox if bbox else None,
                            "field_id": item.get("field_id")  # Manter field_id apenas para referência, não como key
                        }
                        # Só adicionar se tiver texto (key será preenchida pelo mapeamento semântico)
                        if field["text"]:
                            converted_fields.append(field)
                fields = converted_fields
                logger.info(f"🔄 Convertidos {len(converted_fields)} campos de extracted_data")
            
            # Preparar dados para o mapeamento semântico
            mapping_data = {
                "fields": fields
            }
            
            # Chamar serviço de mapeamento semântico
            url = f"{SERVICE_URLS['semantic_mapping']}/map-complete"
            
            response = await self.client.post(url, json=mapping_data)
            response.raise_for_status()
            
            result = response.json()
            logger.info(f"✅ Mapeamento semântico concluído: {len(result.get('fields', []))} campos")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro no mapeamento semântico: {e}")
            raise HTTPException(status_code=500, detail=f"Erro no mapeamento semântico: {str(e)}")
    
    async def validate_curate(self, results_data: Dict[str, Any]) -> Dict[str, Any]:
        """Módulo IV: Validação e Curadoria"""
        try:
            logger.info("🔍 Validando e curando")
            
            # Fazer validação local (Module 4 não tem endpoint /validate-complete)
            # Extrair campos do resultado do mapeamento semântico
            fields = results_data.get("fields", [])
            
            # Validações básicas
            valid_count = 0
            invalid_count = 0
            
            for field in fields:
                value = field.get("value", "")
                if value and len(str(value).strip()) > 0:
                    valid_count += 1
                else:
                    invalid_count += 1
            
            # Calcular métricas de qualidade
            total_fields = len(fields)
            quality_score = (valid_count / total_fields * 100) if total_fields > 0 else 0
            
            result = {
                "success": True,
                "module": "validation_curation",
                "text_validation": {
                    "valid_count": valid_count,
                    "invalid_count": invalid_count,
                    "total_fields": total_fields
                },
                "quality_metrics": {
                    "quality_score": quality_score,
                    "overall_quality": quality_score >= 80.0
                },
                "fields": fields,
                "message": "Validação concluída com sucesso"
            }
            
            logger.info("✅ Validação e curadoria concluída")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro na validação e curadoria: {e}")
            raise HTTPException(status_code=500, detail=f"Erro na validação e curadoria: {str(e)}")
    
    async def process_pdf_complete(self, file_content: bytes, filename: str) -> Dict[str, Any]:
        """Pipeline completo de processamento"""
        try:
            start_time = time.time()
            processing_id = str(uuid.uuid4())
            
            logger.info(f"🚀 Iniciando pipeline completo: {filename} (ID: {processing_id})")
            
            # 1. Pré-processamento
            preprocessing_result = await self.preprocess_pdf(file_content, filename)
            
            # 2. Extração
            extraction_result = await self.extract_fields(file_content, filename)
            
            # 3. Mapeamento Semântico
            semantic_result = await self.map_semantic(extraction_result)
            
            # 4. Validação e Curadoria
            validation_result = await self.validate_curate(semantic_result)
            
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
            
            # Atualizar estatísticas
            self.processing_stats["total_processed"] += 1
            self.processing_stats["successful_processed"] += 1
            self.processing_stats["avg_processing_time"] = (
                (self.processing_stats["avg_processing_time"] * (self.processing_stats["total_processed"] - 1) + processing_time) /
                self.processing_stats["total_processed"]
            )
            
            logger.info(f"✅ Pipeline concluído: {filename} em {processing_time:.2f}s")
            return final_result
            
        except Exception as e:
            # Atualizar estatísticas de erro
            self.processing_stats["total_processed"] += 1
            self.processing_stats["failed_processed"] += 1
            
            logger.error(f"❌ Erro no pipeline: {e}")
            raise HTTPException(status_code=500, detail=f"Erro no pipeline: {str(e)}")
    
    async def get_processing_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas de processamento"""
        return {
            "stats": self.processing_stats,
            "success_rate": (
                self.processing_stats["successful_processed"] / 
                max(self.processing_stats["total_processed"], 1)
            ) * 100,
            "timestamp": datetime.now().isoformat()
        }

# Instanciar orquestrador
orchestrator = PipelineOrchestrator()

@app.get("/")
async def root():
    """Endpoint raiz"""
    return {
        "message": "PDFXY API Gateway V2",
        "version": "2.0.0",
        "status": "running",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health_check():
    """Health check do gateway e serviços"""
    try:
        # Usar o novo sistema de health check
        health_result = await health_checker.check_all_services(SERVICE_URLS)
        
        return health_result
        
    except Exception as e:
        logger.error(f"❌ Erro no health check: {e}")
        return {
            "overall_status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

@app.get("/services")
async def get_services():
    """Lista serviços disponíveis"""
    return {
        "services": list(SERVICE_URLS.keys()),
        "urls": SERVICE_URLS,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/stats")
async def get_stats():
    """Retorna estatísticas de processamento"""
    try:
        stats = await orchestrator.get_processing_stats()
        return stats
    except Exception as e:
        logger.error(f"❌ Erro ao obter estatísticas: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/process")
async def process_pdf(file: UploadFile = File(...)):
    """Processa PDF através do pipeline completo"""
    try:
        # Validar arquivo
        if not file.filename.lower().endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Apenas arquivos PDF são aceitos")
        
        # Ler conteúdo do arquivo
        file_content = await file.read()
        
        if len(file_content) == 0:
            raise HTTPException(status_code=400, detail="Arquivo vazio")
        
        if len(file_content) > 50 * 1024 * 1024:  # 50MB
            raise HTTPException(status_code=400, detail="Arquivo muito grande (máximo 50MB)")
        
        # Processar PDF
        result = await orchestrator.process_pdf_complete(file_content, file.filename)
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Erro no processamento: {e}")
        raise HTTPException(status_code=500, detail=f"Erro interno: {str(e)}")

@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Endpoint de upload compatível com o frontend Angular"""
    try:
        # Validar arquivo
        if not file.filename or not file.filename.lower().endswith('.pdf'):
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "message": "Apenas arquivos PDF são aceitos"
                }
            )
        
        # Ler conteúdo do arquivo
        file_content = await file.read()
        
        if len(file_content) == 0:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "message": "Arquivo vazio"
                }
            )
        
        if len(file_content) > 50 * 1024 * 1024:  # 50MB
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "message": "Arquivo muito grande (máximo 50MB)"
                }
            )
        
        # Processar PDF
        result = await orchestrator.process_pdf_complete(file_content, file.filename)
        
        # Extrair dados do pipeline
        extraction_result = result.get("pipeline_results", {}).get("extraction", {})
        semantic_result = result.get("pipeline_results", {}).get("semantic_mapping", {})
        validation_result = result.get("pipeline_results", {}).get("validation_curation", {})
        
        # Extrair campos mapeados do resultado semântico (sempre usar este, não extracted_data)
        mapped_fields = semantic_result.get("fields", []) or semantic_result.get("mapped_fields", []) or []
        
        # Filtrar e garantir que todos os campos tenham variáveis válidas
        valid_mapped_fields = []
        for field in mapped_fields:
            # Usar predicted_variable ou key, mas NUNCA field_id ou field_XXX
            key = field.get("predicted_variable") or field.get("key") or ""
            
            # NÃO aceitar field_XXX como key válida
            if key and not key.startswith("field_") and "." in key:
                valid_field = {
                    "key": key,
                    "point": field.get("point") or {"X": 0, "Y": 0},
                    "value": field.get("value") or field.get("text") or "",
                    "page": field.get("page") or field.get("page_number") or 1,
                    "format": field.get("format"),
                    "confidence": field.get("confidence", 0),
                    "predicted_variable": key  # Garantir que predicted_variable está preenchido
                }
                valid_mapped_fields.append(valid_field)
            elif field.get("text") or field.get("value"):
                # Se não temos key válida mas temos texto, tentar mapear novamente
                # (isso não deveria acontecer, mas é um fallback)
                logger.warning(f"⚠️ Campo sem variável válida: {field.get('text', '')[:50]}")
        
        mapped_fields = valid_mapped_fields
        
        # Extrair número de páginas do PDF (não do número de campos)
        # Tentar obter do resultado de extração ou usar contagem de páginas únicas dos campos
        numpages = 1
        if mapped_fields:
            pages_set = set([f.get("page") or f.get("page_number") or 1 for f in mapped_fields])
            numpages = max(pages_set) if pages_set else 1
        elif extraction_result.get("extraction_stats", {}).get("total_fields"):
            # Fallback: usar estatísticas se disponível
            numpages = extraction_result.get("extraction_stats", {}).get("total_fields", 1)
        
        # Formatar resposta para o frontend
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "message": "Arquivo processado com sucesso",
                "data": {
                    "filename": result.get("filename", file.filename),
                    "processing_id": result.get("processing_id"),
                    "processing_time": result.get("processing_time", 0),
                    "numpages": numpages,
                    "pages": [],  # Será preenchido pelo frontend a partir dos campos
                    "fields": mapped_fields,
                    "summary": result.get("summary", {})
                },
                "stats": {
                    "processing_time": result.get("processing_time", 0),
                    "total_pages": numpages,
                    "total_fields": len(mapped_fields)
                }
            }
        )
        
    except HTTPException as e:
        return JSONResponse(
            status_code=e.status_code,
            content={
                "success": False,
                "message": e.detail
            }
        )
    except Exception as e:
        logger.error(f"❌ Erro no upload: {e}")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": f"Erro no processamento: {str(e)}"
            }
        )

@app.post("/process-async")
async def process_pdf_async(file: UploadFile = File(...)):
    """Processa PDF de forma assíncrona usando filas"""
    try:
        # Validar arquivo
        if not file.filename.lower().endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Apenas arquivos PDF são aceitos")
        
        # Ler conteúdo do arquivo
        file_content = await file.read()
        
        if len(file_content) == 0:
            raise HTTPException(status_code=400, detail="Arquivo vazio")
        
        if len(file_content) > 50 * 1024 * 1024:  # 50MB
            raise HTTPException(status_code=400, detail="Arquivo muito grande (máximo 50MB)")
        
        # Gerar ID de processamento
        processing_id = str(uuid.uuid4())
        
        # Adicionar à fila de processamento
        success = queue_manager.add_job(
            filename=file.filename,
            file_content=file_content,
            processing_id=processing_id
        )
        
        if not success:
            raise HTTPException(status_code=500, detail="Erro ao adicionar job à fila")
        
        # Log de início de processamento
        metrics_collector.structured_logger.log_processing_start(
            processing_id=processing_id,
            filename=file.filename,
            file_size=len(file_content)
        )
        
        return {
            "processing_id": processing_id,
            "filename": file.filename,
            "status": "queued",
            "message": "Arquivo adicionado à fila de processamento",
            "timestamp": datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Erro no processamento assíncrono: {e}")
        raise HTTPException(status_code=500, detail=f"Erro interno: {str(e)}")

@app.get("/process/{processing_id}")
async def get_processing_status(processing_id: str):
    """Retorna status de processamento"""
    try:
        # Recuperar status da fila
        status = queue_manager.get_job_status(processing_id)
        
        if not status:
            raise HTTPException(status_code=404, detail="Processamento não encontrado")
        
        # Se concluído, recuperar resultado
        result = None
        if status["status"] == ProcessingStatus.COMPLETED.value:
            result = queue_manager.get_job_result(processing_id)
        
        return {
            "processing_id": processing_id,
            "status": status["status"],
            "progress": status.get("progress", 0),
            "updated_at": status["updated_at"],
            "result": result,
            "error_message": status.get("error_message")
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Erro ao recuperar status: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
async def get_metrics():
    """Endpoint para métricas Prometheus avançadas"""
    try:
        metrics_data = advanced_metrics.get_metrics_data()
        return PlainTextResponse(metrics_data, media_type=CONTENT_TYPE_LATEST)
    except Exception as e:
        logger.log_error(e, context=LogContext.ERROR)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/queue/stats")
async def get_queue_stats():
    """Retorna estatísticas da fila de processamento"""
    try:
        stats = queue_manager.get_queue_stats()
        return stats
    except Exception as e:
        logger.error(f"❌ Erro ao obter estatísticas da fila: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics/summary")
async def get_metrics_summary():
    """Retorna resumo das métricas avançadas"""
    try:
        summary = advanced_metrics.get_metrics_summary()
        return summary
    except Exception as e:
        logger.log_error(e, context=LogContext.ERROR)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/services/health")
async def get_services_health():
    """Retorna saúde de todos os serviços"""
    try:
        health = await queue_manager.get_services_health()
        return {
            "services_health": health,
            "overall_health": all(health.values()),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"❌ Erro ao obter saúde dos serviços: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/services/stats")
async def get_services_stats():
    """Retorna estatísticas de todos os serviços"""
    try:
        stats = await queue_manager.get_services_stats()
        return {
            "services_stats": stats,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"❌ Erro ao obter estatísticas dos serviços: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/config")
async def get_configuration():
    """Retorna configuração atual"""
    try:
        config_dict = config.to_dict()
        return {
            "configuration": config_dict,
            "environment": config.environment.value,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.log_error(e, context=LogContext.ERROR)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/logs/analysis")
async def get_logs_analysis(hours: int = 24):
    """Retorna análise dos logs"""
    try:
        from logging.structured_logging import LogAnalyzer
        
        analyzer = LogAnalyzer(f"logs/api-gateway-v2.log")
        analysis = analyzer.get_error_summary(hours)
        
        return {
            "analysis": analysis,
            "period_hours": hours,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.log_error(e, context=LogContext.ERROR)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/alerts")
async def get_alerts():
    """Retorna alertas ativos"""
    try:
        alerts = advanced_metrics.check_alerts()
        
        return {
            "alerts": [
                {
                    "level": alert.level.value,
                    "message": alert.message,
                    "timestamp": alert.timestamp.isoformat(),
                    "service": alert.service,
                    "metric_name": alert.metric_name,
                    "value": alert.value,
                    "threshold": alert.threshold,
                    "resolved": alert.resolved
                }
                for alert in alerts
            ],
            "total_alerts": len(alerts),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.log_error(e, context=LogContext.ERROR)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/system-resources")
async def get_system_resources():
    """Retorna uso de recursos do sistema"""
    try:
        if not OPTIMIZATION_AVAILABLE:
            raise HTTPException(status_code=503, detail="Utilitários de otimização não disponíveis")
        
        resources = OptimizationUtils.get_system_resources()
        return JSONResponse(resources)
        
    except Exception as e:
        logger.error(f"❌ Erro ao obter recursos: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/optimize-memory")
async def optimize_memory():
    """Otimiza memória do sistema"""
    try:
        if not OPTIMIZATION_AVAILABLE:
            raise HTTPException(status_code=503, detail="Utilitários de otimização não disponíveis")
        
        result = OptimizationUtils.optimize_memory()
        return JSONResponse(result)
        
    except Exception as e:
        logger.error(f"❌ Erro na otimização: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/backup")
async def create_backup():
    """Cria backup completo do sistema"""
    try:
        if not BACKUP_AVAILABLE:
            raise HTTPException(status_code=503, detail="Sistema de backup não disponível")
        
        backup_system = BackupRecovery()
        result = backup_system.backup_complete()
        
        return JSONResponse(result)
        
    except Exception as e:
        logger.error(f"❌ Erro no backup: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/backups")
async def list_backups():
    """Lista backups disponíveis"""
    try:
        if not BACKUP_AVAILABLE:
            raise HTTPException(status_code=503, detail="Sistema de backup não disponível")
        
        backup_system = BackupRecovery()
        result = backup_system.list_backups()
        
        return JSONResponse(result)
        
    except Exception as e:
        logger.error(f"❌ Erro ao listar backups: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import os
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
