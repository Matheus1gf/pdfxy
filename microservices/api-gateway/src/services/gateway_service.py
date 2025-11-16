#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Serviço de Gateway para roteamento entre microsserviços
"""

import os
import requests
import time
import sys
from pathlib import Path
from typing import Dict, Any, Optional


def _configure_shared_libs():
    """Adiciona shared-libs ao sys.path para execução local."""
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
from models.pdf_models import ServiceHealth, ServiceStatus
from utils.logger import get_logger

class GatewayService:
    """Serviço principal do API Gateway"""
    
    def __init__(self):
        self.logger = get_logger("api-gateway")
        
        # URLs dos microsserviços
        self.services = {
            'pdf-service': os.getenv('PDF_SERVICE_URL', 'http://localhost:8002'),
            'ai-service': os.getenv('AI_SERVICE_URL', 'http://localhost:8001'),
            'frontend': os.getenv('FRONTEND_URL', 'http://localhost:4200')
        }
        
        self.logger.info("✅ API Gateway inicializado com sucesso")
    
    def route_request(self, service_name: str, endpoint: str, method: str = 'GET', 
                     data: Optional[Dict] = None, files: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Roteia requisição para o microsserviço apropriado
        
        Args:
            service_name: Nome do serviço de destino
            endpoint: Endpoint específico
            method: Método HTTP
            data: Dados da requisição
            files: Arquivos da requisição
            
        Returns:
            Dict com resposta do serviço
        """
        try:
            if service_name not in self.services:
                return {
                    "success": False,
                    "message": f"Serviço '{service_name}' não encontrado",
                    "status_code": 404
                }
            
            service_url = self.services[service_name]
            full_url = f"{service_url}{endpoint}"
            
            self.logger.info(f"🔄 Roteando {method} {full_url}")
            
            # Fazer requisição para o serviço
            if method.upper() == 'GET':
                response = requests.get(full_url, timeout=30)
            elif method.upper() == 'POST':
                if files:
                    response = requests.post(full_url, files=files, timeout=300)
                else:
                    response = requests.post(full_url, json=data, timeout=30)
            elif method.upper() == 'PUT':
                response = requests.put(full_url, json=data, timeout=30)
            elif method.upper() == 'DELETE':
                response = requests.delete(full_url, timeout=30)
            else:
                return {
                    "success": False,
                    "message": f"Método '{method}' não suportado",
                    "status_code": 405
                }
            
            return {
                "success": response.status_code < 400,
                "data": response.json() if response.headers.get('content-type', '').startswith('application/json') else response.text,
                "status_code": response.status_code
            }
            
        except requests.exceptions.Timeout:
            self.logger.error(f"⏰ Timeout ao rotear para {service_name}")
            return {
                "success": False,
                "message": "Timeout na comunicação com o serviço",
                "status_code": 504
            }
        except requests.exceptions.ConnectionError:
            self.logger.error(f"🔌 Erro de conexão com {service_name}")
            return {
                "success": False,
                "message": "Serviço indisponível",
                "status_code": 503
            }
        except Exception as e:
            self.logger.error(f"❌ Erro ao rotear requisição: {e}")
            return {
                "success": False,
                "message": f"Erro interno do gateway: {str(e)}",
                "status_code": 500
            }
    
    def get_services_health(self) -> Dict[str, ServiceHealth]:
        """Obtém status de saúde de todos os serviços"""
        services_health = {}
        
        for service_name, service_url in self.services.items():
            try:
                response = requests.get(f"{service_url}/health", timeout=5)
                
                if response.status_code == 200:
                    health_data = response.json()
                    services_health[service_name] = ServiceHealth(
                        service_name=service_name,
                        status=ServiceStatus.HEALTHY,
                        version=health_data.get('version', '1.0.0'),
                        dependencies=health_data.get('dependencies', {})
                    )
                else:
                    services_health[service_name] = ServiceHealth(
                        service_name=service_name,
                        status=ServiceStatus.UNHEALTHY,
                        version='1.0.0'
                    )
                    
            except Exception as e:
                self.logger.error(f"Erro ao verificar saúde de {service_name}: {e}")
                services_health[service_name] = ServiceHealth(
                    service_name=service_name,
                    status=ServiceStatus.UNHEALTHY,
                    version='1.0.0'
                )
        
        return services_health
    
    def get_gateway_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas do gateway"""
        try:
            services_health = self.get_services_health()
            
            total_services = len(services_health)
            healthy_services = len([s for s in services_health.values() if s.status == ServiceStatus.HEALTHY])
            
            return {
                "service_name": "api-gateway",
                "total_services": total_services,
                "healthy_services": healthy_services,
                "services_status": {name: health.status.value for name, health in services_health.items()},
                "uptime": time.time()  # Simplificado - em produção usar tempo real
            }
        except Exception as e:
            self.logger.error(f"Erro ao obter estatísticas do gateway: {e}")
            return {
                "service_name": "api-gateway",
                "error": str(e)
            }
