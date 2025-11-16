"""
Utilitários de Otimização para PDFXY V2
Otimização de queries, memória, CPU
"""

import logging
import psutil
import gc
from typing import Dict, Any, Optional
import time

logger = logging.getLogger(__name__)

class OptimizationUtils:
    """Utilitários de otimização"""
    
    @staticmethod
    def optimize_memory():
        """Força coleta de lixo para liberar memória"""
        try:
            collected = gc.collect()
            logger.info(f"✅ Memória otimizada: {collected} objetos coletados")
            return {
                "success": True,
                "objects_collected": collected
            }
        except Exception as e:
            logger.error(f"❌ Erro na otimização de memória: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    @staticmethod
    def get_system_resources() -> Dict[str, Any]:
        """Retorna uso atual de recursos do sistema"""
        try:
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage('/')
            
            return {
                "success": True,
                "cpu": {
                    "percent": cpu_percent,
                    "count": psutil.cpu_count()
                },
                "memory": {
                    "total_gb": memory.total / (1024**3),
                    "used_gb": memory.used / (1024**3),
                    "available_gb": memory.available / (1024**3),
                    "percent": memory.percent
                },
                "disk": {
                    "total_gb": disk.total / (1024**3),
                    "used_gb": disk.used / (1024**3),
                    "free_gb": disk.free / (1024**3),
                    "percent": (disk.used / disk.total) * 100
                }
            }
        except Exception as e:
            logger.error(f"❌ Erro ao obter recursos: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    @staticmethod
    def profile_function(func, *args, **kwargs):
        """Profila execução de uma função"""
        try:
            start_time = time.time()
            start_memory = psutil.Process().memory_info().rss / (1024**2)  # MB
            
            result = func(*args, **kwargs)
            
            end_time = time.time()
            end_memory = psutil.Process().memory_info().rss / (1024**2)  # MB
            
            return {
                "result": result,
                "execution_time": end_time - start_time,
                "memory_delta_mb": end_memory - start_memory,
                "peak_memory_mb": end_memory
            }
        except Exception as e:
            logger.error(f"❌ Erro no profiling: {e}")
            return {
                "result": None,
                "error": str(e)
            }

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando utilitários de otimização...")
    
    utils = OptimizationUtils()
    resources = utils.get_system_resources()
    print(f"✅ Recursos do sistema: CPU {resources.get('cpu', {}).get('percent', 0)}%")
    
    memory_result = utils.optimize_memory()
    print(f"✅ Otimização de memória: {memory_result.get('success', False)}")
