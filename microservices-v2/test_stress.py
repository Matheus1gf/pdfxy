"""
Testes de Stress para PDFXY V2
Testa o sistema com milhares de documentos
"""

import logging
import asyncio
import time
from typing import Dict, List, Any
from pathlib import Path
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import httpx

logger = logging.getLogger(__name__)

class StressTester:
    """Sistema de testes de stress"""
    
    def __init__(self, api_url: str = "http://localhost:8000"):
        self.api_url = api_url
        self.results = []
    
    def run_stress_test(self, num_documents: int = 1000,
                       concurrent_requests: int = 10,
                       pdf_path: Optional[str] = None) -> Dict[str, Any]:
        """Executa teste de stress"""
        try:
            logger.info(f"🚀 Iniciando teste de stress: {num_documents} documentos, {concurrent_requests} concorrentes")
            
            start_time = time.time()
            successful = 0
            failed = 0
            total_latency = 0.0
            
            # Criar pool de threads
            with ThreadPoolExecutor(max_workers=concurrent_requests) as executor:
                futures = []
                
                for i in range(num_documents):
                    future = executor.submit(self._process_single_document, pdf_path, i)
                    futures.append(future)
                
                # Coletar resultados
                for future in as_completed(futures):
                    try:
                        result = future.result()
                        if result["success"]:
                            successful += 1
                            total_latency += result.get("latency", 0.0)
                        else:
                            failed += 1
                    except Exception as e:
                        logger.error(f"❌ Erro no processamento: {e}")
                        failed += 1
            
            total_time = time.time() - start_time
            avg_latency = total_latency / successful if successful > 0 else 0.0
            throughput = num_documents / total_time if total_time > 0 else 0.0
            
            return {
                "success": True,
                "total_documents": num_documents,
                "successful": successful,
                "failed": failed,
                "success_rate": (successful / num_documents) * 100 if num_documents > 0 else 0,
                "total_time_seconds": total_time,
                "average_latency_seconds": avg_latency,
                "throughput_documents_per_second": throughput,
                "concurrent_requests": concurrent_requests
            }
            
        except Exception as e:
            logger.error(f"❌ Erro no teste de stress: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def _process_single_document(self, pdf_path: str, doc_id: int) -> Dict[str, Any]:
        """Processa um único documento"""
        try:
            start_time = time.time()
            
            # Simular processamento (em produção, fazer requisição real)
            # Por enquanto, simular latência
            time.sleep(0.1)  # Simular 100ms de processamento
            
            latency = time.time() - start_time
            
            return {
                "success": True,
                "doc_id": doc_id,
                "latency": latency
            }
            
        except Exception as e:
            return {
                "success": False,
                "doc_id": doc_id,
                "error": str(e)
            }
    
    async def run_async_stress_test(self, num_documents: int = 1000,
                                   concurrent_requests: int = 10) -> Dict[str, Any]:
        """Executa teste de stress assíncrono"""
        try:
            logger.info(f"🚀 Iniciando teste de stress assíncrono: {num_documents} documentos")
            
            start_time = time.time()
            successful = 0
            failed = 0
            
            async with httpx.AsyncClient(timeout=30.0) as client:
                tasks = []
                
                for i in range(num_documents):
                    task = self._async_process_document(client, i)
                    tasks.append(task)
                
                # Processar em lotes concorrentes
                batch_size = concurrent_requests
                for i in range(0, len(tasks), batch_size):
                    batch = tasks[i:i + batch_size]
                    results = await asyncio.gather(*batch, return_exceptions=True)
                    
                    for result in results:
                        if isinstance(result, dict) and result.get("success"):
                            successful += 1
                        else:
                            failed += 1
            
            total_time = time.time() - start_time
            throughput = num_documents / total_time if total_time > 0 else 0.0
            
            return {
                "success": True,
                "total_documents": num_documents,
                "successful": successful,
                "failed": failed,
                "success_rate": (successful / num_documents) * 100 if num_documents > 0 else 0,
                "total_time_seconds": total_time,
                "throughput_documents_per_second": throughput
            }
            
        except Exception as e:
            logger.error(f"❌ Erro no teste assíncrono: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    async def _async_process_document(self, client: httpx.AsyncClient, doc_id: int) -> Dict[str, Any]:
        """Processa documento de forma assíncrona"""
        try:
            # Simular requisição (em produção, fazer requisição real)
            await asyncio.sleep(0.1)
            
            return {
                "success": True,
                "doc_id": doc_id
            }
        except Exception as e:
            return {
                "success": False,
                "doc_id": doc_id,
                "error": str(e)
            }

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando stress tester...")
    
    tester = StressTester()
    result = tester.run_stress_test(num_documents=10, concurrent_requests=2)
    print(f"✅ Teste de stress: {result.get('success', False)}")
    print(f"Taxa de sucesso: {result.get('success_rate', 0):.2f}%")
