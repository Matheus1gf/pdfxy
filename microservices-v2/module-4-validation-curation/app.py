"""
Módulo IV: Validação e Curadoria
Responsabilidade: Validação final, detecção de outliers, curadoria de dados
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
import json
from datetime import datetime

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="PDFXY - Módulo IV: Validação e Curadoria",
    description="Validação final, detecção de outliers, curadoria de dados",
    version="2.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Importar módulos
try:
    from outlier_detector import OutlierDetector
    OUTLIER_DETECTION_AVAILABLE = True
except ImportError:
    OUTLIER_DETECTION_AVAILABLE = False
    OutlierDetector = None
    logger.warning("⚠️ Detecção de outliers não disponível")

class ValidationCurationService:
    """Serviço de validação e curadoria"""
    
    def __init__(self):
        # Inicializar detector de outliers se disponível
        if OUTLIER_DETECTION_AVAILABLE:
            try:
                self.outlier_detector = OutlierDetector()
                logger.info("✅ Detector de Outliers inicializado")
            except Exception as e:
                logger.warning(f"⚠️ Erro ao inicializar detector de outliers: {e}")
                self.outlier_detector = None
        else:
            self.outlier_detector = None
        
        self.golden_samples = []
        self.feedback_records = []
        self.quality_metrics = {
            "total_processed": 0,
            "total_valid": 0,
            "total_outliers": 0,
            "false_positive_rate": 0.0,
            "accuracy": 0.0
        }
        
        logger.info("✅ Serviço de Validação e Curadoria inicializado")
    
    async def detect_outliers(self, training_samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Detecta outliers nos dados de treinamento"""
        if not self.outlier_detector:
            return {
                "success": False,
                "error": "Detector de outliers não disponível"
            }
        
        return self.outlier_detector.detect_outliers_in_training_data(training_samples)
    
    def validate_hitl(self, field_data: Dict[str, Any], human_feedback: Dict[str, Any]) -> Dict[str, Any]:
        """Validação dupla Human-in-the-Loop"""
        try:
            # Comparar predição do sistema com feedback humano
            system_prediction = field_data.get("predicted_variable")
            human_correction = human_feedback.get("correct_variable")
            
            is_correct = system_prediction == human_correction
            
            # Atualizar métricas
            self.quality_metrics["total_processed"] += 1
            if is_correct:
                self.quality_metrics["total_valid"] += 1
            else:
                self.quality_metrics["false_positive_rate"] = (
                    (self.quality_metrics["total_processed"] - self.quality_metrics["total_valid"]) /
                    self.quality_metrics["total_processed"]
                )
            
            # Registrar feedback
            feedback_record = {
                "timestamp": datetime.now().isoformat(),
                "field_data": field_data,
                "human_feedback": human_feedback,
                "is_correct": is_correct
            }
            self.feedback_records.append(feedback_record)
            
            return {
                "success": True,
                "is_correct": is_correct,
                "system_prediction": system_prediction,
                "human_correction": human_correction,
                "metrics": self.quality_metrics
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na validação HITL: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def add_golden_sample(self, sample: Dict[str, Any], consensus: int = 1) -> Dict[str, Any]:
        """Adiciona Golden Sample (consenso manual)"""
        try:
            golden_sample = {
                "sample": sample,
                "consensus": consensus,
                "timestamp": datetime.now().isoformat(),
                "validated": consensus >= 2  # Pelo menos 2 validações
            }
            
            self.golden_samples.append(golden_sample)
            
            return {
                "success": True,
                "golden_sample": golden_sample,
                "total_golden_samples": len(self.golden_samples)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro ao adicionar golden sample: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def detect_anomalies(self, field_data: Dict[str, Any]) -> Dict[str, Any]:
        """Detecta anomalias em produção"""
        try:
            anomalies = []
            
            # Verificar valores inconsistentes
            value = field_data.get("value", "")
            variable = field_data.get("predicted_variable", "")
            
            if variable and value:
                # Verificar formato
                if "cpf" in variable.lower():
                    import re
                    cpf_clean = re.sub(r'\D', '', str(value))
                    if len(cpf_clean) != 11:
                        anomalies.append({
                            "type": "format_error",
                            "field": variable,
                            "message": f"CPF deve ter 11 dígitos, encontrado {len(cpf_clean)}"
                        })
                
                if "cnpj" in variable.lower():
                    import re
                    cnpj_clean = re.sub(r'\D', '', str(value))
                    if len(cnpj_clean) != 14:
                        anomalies.append({
                            "type": "format_error",
                            "field": variable,
                            "message": f"CNPJ deve ter 14 dígitos, encontrado {len(cnpj_clean)}"
                        })
            
            # Verificar confiança baixa
            confidence = field_data.get("confidence", 0.0)
            if confidence < 0.5:
                anomalies.append({
                    "type": "low_confidence",
                    "field": variable,
                    "message": f"Confiança muito baixa: {confidence:.2f}"
                })
            
            return {
                "success": True,
                "anomalies": anomalies,
                "has_anomalies": len(anomalies) > 0
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de anomalias: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def get_quality_metrics(self) -> Dict[str, Any]:
        """Retorna métricas de qualidade em tempo real"""
        try:
            accuracy = 0.0
            if self.quality_metrics["total_processed"] > 0:
                accuracy = self.quality_metrics["total_valid"] / self.quality_metrics["total_processed"]
            
            return {
                "metrics": self.quality_metrics,
                "accuracy": accuracy,
                "false_positive_rate": self.quality_metrics["false_positive_rate"],
                "total_golden_samples": len(self.golden_samples),
                "total_feedback_records": len(self.feedback_records)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro ao obter métricas: {e}")
            return {
                "metrics": self.quality_metrics,
                "error": str(e)
            }
    
    def check_quality_alerts(self) -> List[Dict[str, Any]]:
        """Verifica alertas de qualidade"""
        alerts = []
        
        # Alerta de Falso Positivo > 5%
        if self.quality_metrics["false_positive_rate"] > 0.05:
            alerts.append({
                "type": "high_false_positive_rate",
                "severity": "high",
                "message": f"Taxa de Falso Positivo acima de 5%: {self.quality_metrics['false_positive_rate']*100:.2f}%",
                "threshold": 0.05,
                "current_value": self.quality_metrics["false_positive_rate"]
            })
        
        # Alerta de baixa precisão
        accuracy = 0.0
        if self.quality_metrics["total_processed"] > 0:
            accuracy = self.quality_metrics["total_valid"] / self.quality_metrics["total_processed"]
        
        if accuracy < 0.95:
            alerts.append({
                "type": "low_accuracy",
                "severity": "medium",
                "message": f"Precisão abaixo de 95%: {accuracy*100:.2f}%",
                "threshold": 0.95,
                "current_value": accuracy
            })
        
        return alerts

# Instanciar serviço
validation_service = ValidationCurationService()

@app.get("/health")
async def health_check():
    """Health check do módulo"""
    return {
        "status": "healthy",
        "module": "validation_curation",
        "version": "2.0.0",
        "timestamp": datetime.now().isoformat()
    }

@app.post("/detect-outliers")
async def detect_outliers(training_data: Dict[str, Any]):
    """Detecta outliers nos dados de treinamento"""
    try:
        samples = training_data.get("samples", [])
        
        result = await validation_service.detect_outliers(samples)
        
        return JSONResponse(result)
        
    except Exception as e:
        logger.error(f"❌ Erro na detecção de outliers: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/validate-hitl")
async def validate_hitl(request_data: Dict[str, Any]):
    """Validação dupla Human-in-the-Loop"""
    try:
        field_data = request_data.get("field_data", {})
        human_feedback = request_data.get("human_feedback", {})
        
        result = validation_service.validate_hitl(field_data, human_feedback)
        
        return JSONResponse(result)
        
    except Exception as e:
        logger.error(f"❌ Erro na validação HITL: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/add-golden-sample")
async def add_golden_sample(request_data: Dict[str, Any]):
    """Adiciona Golden Sample"""
    try:
        sample = request_data.get("sample", {})
        consensus = request_data.get("consensus", 1)
        
        result = validation_service.add_golden_sample(sample, consensus)
        
        return JSONResponse(result)
        
    except Exception as e:
        logger.error(f"❌ Erro ao adicionar golden sample: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/detect-anomalies")
async def detect_anomalies(field_data: Dict[str, Any]):
    """Detecta anomalias em produção"""
    try:
        result = validation_service.detect_anomalies(field_data)
        
        return JSONResponse(result)
        
    except Exception as e:
        logger.error(f"❌ Erro na detecção de anomalias: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/quality-metrics")
async def get_quality_metrics():
    """Retorna métricas de qualidade em tempo real"""
    result = validation_service.get_quality_metrics()
    return JSONResponse(result)

@app.get("/quality-alerts")
async def get_quality_alerts():
    """Retorna alertas de qualidade"""
    alerts = validation_service.check_quality_alerts()
    return JSONResponse({
        "success": True,
        "alerts": alerts,
        "total_alerts": len(alerts),
        "has_critical_alerts": any(a["severity"] == "high" for a in alerts)
    })

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8004,
        reload=True,
        log_level="info"
    )