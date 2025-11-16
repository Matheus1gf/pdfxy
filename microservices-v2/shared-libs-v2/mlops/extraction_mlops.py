"""
MLOps Utilities para Módulo II - Extração
Utilitários específicos para tracking de experimentos de extração
"""

import logging
from typing import Dict, Any, List, Optional
import time
import json
from datetime import datetime

from mlops_config import experiment_tracker, model_registry, data_versioning

logger = logging.getLogger(__name__)

class ExtractionMLOps:
    """MLOps específico para extração de documentos"""
    
    def __init__(self):
        self.current_run_id = None
    
    def start_extraction_experiment(self, 
                                  pdf_filename: str,
                                  extraction_method: str,
                                  ocr_engines: List[str],
                                  additional_params: Optional[Dict] = None) -> str:
        """Inicia experimento de extração"""
        try:
            run_name = f"extraction_{pdf_filename}_{datetime.now().strftime('%H%M%S')}"
            tags = ["extraction", "ocr", extraction_method] + ocr_engines
            
            self.current_run_id = experiment_tracker.start_run(run_name, tags)
            
            # Log parâmetros
            params = {
                "pdf_filename": pdf_filename,
                "extraction_method": extraction_method,
                "ocr_engines": json.dumps(ocr_engines),
                "timestamp": datetime.now().isoformat()
            }
            
            if additional_params:
                params.update(additional_params)
            
            experiment_tracker.log_params(params)
            
            logger.info(f"🧪 Experimento de extração iniciado: {run_name}")
            return self.current_run_id
            
        except Exception as e:
            logger.error(f"❌ Erro ao iniciar experimento de extração: {e}")
            return "error"
    
    def log_extraction_metrics(self, 
                              total_fields: int,
                              total_text_elements: int,
                              processing_time: float,
                              ocr_results: Dict[str, Any],
                              field_detection_results: Dict[str, Any]):
        """Registra métricas de extração"""
        try:
            # Métricas básicas
            experiment_tracker.log_metric("total_fields", total_fields)
            experiment_tracker.log_metric("total_text_elements", total_text_elements)
            experiment_tracker.log_metric("processing_time_seconds", processing_time)
            
            # Métricas de OCR por engine
            for engine, results in ocr_results.items():
                if isinstance(results, list):
                    experiment_tracker.log_metric(f"ocr_{engine}_elements", len(results))
                    if results:
                        avg_confidence = sum(r.get('confidence', 0) for r in results) / len(results)
                        experiment_tracker.log_metric(f"ocr_{engine}_avg_confidence", avg_confidence)
            
            # Métricas de detecção de campos
            experiment_tracker.log_metric("detected_fields", field_detection_results.get('count', 0))
            
            # Métricas de qualidade
            if field_detection_results.get('fields'):
                fields = field_detection_results['fields']
                avg_field_confidence = sum(f.get('confidence', 0) for f in fields) / len(fields)
                experiment_tracker.log_metric("avg_field_confidence", avg_field_confidence)
                
                # Distribuição de tipos de campo
                field_types = {}
                for field in fields:
                    field_type = field.get('type', 'unknown')
                    field_types[field_type] = field_types.get(field_type, 0) + 1
                
                for field_type, count in field_types.items():
                    experiment_tracker.log_metric(f"field_type_{field_type}", count)
            
            logger.info("📊 Métricas de extração registradas")
            
        except Exception as e:
            logger.error(f"❌ Erro ao registrar métricas de extração: {e}")
    
    def log_model_performance(self, 
                             model_name: str,
                             model_type: str,
                             accuracy: float,
                             precision: float,
                             recall: float,
                             f1_score: float):
        """Registra performance do modelo"""
        try:
            experiment_tracker.log_metric(f"{model_name}_accuracy", accuracy)
            experiment_tracker.log_metric(f"{model_name}_precision", precision)
            experiment_tracker.log_metric(f"{model_name}_recall", recall)
            experiment_tracker.log_metric(f"{model_name}_f1_score", f1_score)
            
            logger.info(f"📈 Performance do modelo {model_name} registrada")
            
        except Exception as e:
            logger.error(f"❌ Erro ao registrar performance do modelo: {e}")
    
    def log_extraction_artifacts(self, 
                                extracted_data: Dict[str, Any],
                                raw_results: Dict[str, Any],
                                output_path: str):
        """Registra artefatos da extração"""
        try:
            # Salvar dados extraídos
            extracted_file = f"{output_path}/extracted_data.json"
            with open(extracted_file, 'w') as f:
                json.dump(extracted_data, f, indent=2)
            experiment_tracker.log_artifact(extracted_file, "extracted_data")
            
            # Salvar resultados brutos
            raw_file = f"{output_path}/raw_results.json"
            with open(raw_file, 'w') as f:
                json.dump(raw_results, f, indent=2)
            experiment_tracker.log_artifact(raw_file, "raw_results")
            
            logger.info("📦 Artefatos de extração registrados")
            
        except Exception as e:
            logger.error(f"❌ Erro ao registrar artefatos: {e}")
    
    def register_extraction_model(self, 
                                model,
                                model_name: str,
                                model_type: str = "sklearn",
                                stage: str = "None"):
        """Registra modelo de extração"""
        try:
            experiment_tracker.log_model(model, model_name, model_type)
            
            if self.current_run_id:
                version = model_registry.register_model(model_name, self.current_run_id, stage)
                logger.info(f"📋 Modelo de extração registrado: {model_name} v{version}")
                return version
            
        except Exception as e:
            logger.error(f"❌ Erro ao registrar modelo de extração: {e}")
            return None
    
    def end_extraction_experiment(self):
        """Finaliza experimento de extração"""
        try:
            experiment_tracker.end_run()
            self.current_run_id = None
            logger.info("🏁 Experimento de extração finalizado")
            
        except Exception as e:
            logger.error(f"❌ Erro ao finalizar experimento: {e}")

class LayoutLMMLOps:
    """MLOps específico para LayoutLM"""
    
    def __init__(self):
        self.extraction_mlops = ExtractionMLOps()
    
    def log_layoutlm_metrics(self, 
                            layout_result: Dict[str, Any],
                            processing_time: float):
        """Registra métricas específicas do LayoutLM"""
        try:
            if layout_result.get("success"):
                layout_info = layout_result.get("layout_info", {})
                
                experiment_tracker.log_metric("layoutlm_confidence", layout_result.get("confidence", 0))
                experiment_tracker.log_metric("layoutlm_processing_time", processing_time)
                experiment_tracker.log_metric("layoutlm_total_elements", layout_info.get("total_elements", 0))
                experiment_tracker.log_metric("layoutlm_text_blocks", len(layout_info.get("text_blocks", [])))
                experiment_tracker.log_metric("layoutlm_fields", len(layout_info.get("fields", [])))
                
                logger.info("📊 Métricas LayoutLM registradas")
            
        except Exception as e:
            logger.error(f"❌ Erro ao registrar métricas LayoutLM: {e}")

class DonutMLOps:
    """MLOps específico para Donut"""
    
    def __init__(self):
        self.extraction_mlops = ExtractionMLOps()
    
    def log_donut_metrics(self, 
                         donut_result: Dict[str, Any],
                         task: str,
                         processing_time: float):
        """Registra métricas específicas do Donut"""
        try:
            if donut_result.get("success"):
                extracted_data = donut_result.get("extracted_data", {})
                
                experiment_tracker.log_metric("donut_confidence", donut_result.get("confidence", 0))
                experiment_tracker.log_metric("donut_processing_time", processing_time)
                experiment_tracker.log_metric("donut_task", task)
                
                if task == "form_extraction":
                    experiment_tracker.log_metric("donut_form_fields", extracted_data.get("field_count", 0))
                elif task == "field_detection":
                    experiment_tracker.log_metric("donut_detected_fields", extracted_data.get("field_count", 0))
                
                logger.info("📊 Métricas Donut registradas")
            
        except Exception as e:
            logger.error(f"❌ Erro ao registrar métricas Donut: {e}")

# Instâncias globais
extraction_mlops = ExtractionMLOps()
layoutlm_mlops = LayoutLMMLOps()
donut_mlops = DonutMLOps()
