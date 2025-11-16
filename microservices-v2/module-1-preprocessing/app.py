"""
Módulo I: Pré-processamento e Limpeza
Responsabilidade: Normalização de imagem, reparo de PDF, e OCR
Tecnologia: Ferramentas de manipulação de PDF/Imagem
Funcionalidades: Detecção de Rotação (Skew) e Qualidade de Imagem
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import logging
from pathlib import Path
import asyncio
from typing import Dict, Any, List, Optional
import json
from datetime import datetime
import os
import tempfile
from skew_detector import SkewDetector, detect_and_correct_skew
from image_quality_assessor import ImageQualityAssessor, assess_image_quality
from pdf_normalizer import PDFNormalizer, normalize_pdf
from pdf_repairer import PDFRepairer, repair_pdf
from image_ocr_optimizer import ImageOCROptimizer, optimize_image_for_ocr, optimize_pdf_for_ocr
from input_validator import InputValidator, validate_input_file

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="PDFXY - Módulo I: Pré-processamento",
    description="Normalização de imagem, reparo de PDF, e OCR",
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

class PreprocessingService:
    """Serviço de pré-processamento de PDFs"""
    
    def __init__(self):
        self.supported_formats = ['.pdf', '.png', '.jpg', '.jpeg', '.tiff']
        self.max_file_size = 50 * 1024 * 1024  # 50MB
        self.skew_detector = SkewDetector()
        self.quality_assessor = ImageQualityAssessor()
        self.pdf_normalizer = PDFNormalizer()
        self.pdf_repairer = PDFRepairer()
        self.ocr_optimizer = ImageOCROptimizer()
        self.input_validator = InputValidator()
        logger.info("🔧 Serviço de Pré-processamento inicializado")
    
    async def validate_input(self, file: UploadFile) -> Dict[str, Any]:
        """Valida arquivo de entrada usando o sistema avançado"""
        try:
            logger.info(f"🔍 Validando arquivo: {file.filename}")
            
            # Salvar arquivo temporário para validação
            temp_path = f"data/temp/{file.filename}"
            os.makedirs("data/temp", exist_ok=True)
            
            content = await file.read()
            with open(temp_path, "wb") as f:
                f.write(content)
            
            # Usar o sistema avançado de validação
            validation_result = self.input_validator.validate_file_complete(temp_path)
            
            # Limpar arquivo temporário
            os.remove(temp_path)
            
            # Adicionar informações do arquivo original
            validation_result["filename"] = file.filename
            validation_result["content_type"] = file.content_type
            validation_result["file_size"] = len(content)
            
            logger.info(f"✅ Validação concluída: {validation_result['validation_score']}")
            return validation_result
            
        except Exception as e:
            logger.error(f"❌ Erro na validação: {e}")
            return {
                "is_valid": False,
                "error": str(e),
                "filename": file.filename,
                "validation_score": 0.0
            }
    
    async def detect_skew(self, file_path: str) -> Dict[str, Any]:
        """Detecta rotação (skew) do documento"""
        try:
            logger.info(f"🔍 Detectando skew em: {file_path}")
            
            # Usar o sistema real de detecção de skew
            result = detect_and_correct_skew(file_path)
            
            if result["success"]:
                if "single_image" in result:
                    # Imagem única
                    skew_data = result["skew_detection"]
                    return {
                        "skew_angle": skew_data["final_angle"],
                        "confidence": skew_data["final_confidence"],
                        "needs_correction": skew_data["needs_correction"],
                        "methods_used": list(skew_data["methods"].keys()),
                        "single_image": True
                    }
                else:
                    # PDF com múltiplas páginas
                    return {
                        "skew_angle": result["average_angle"],
                        "confidence": result["average_confidence"],
                        "needs_correction": result["pages_needing_correction"] > 0,
                        "total_pages": result["total_pages"],
                        "pages_needing_correction": result["pages_needing_correction"],
                        "pages_details": result["pages"],
                        "single_image": False
                    }
            else:
                return {
                    "skew_angle": 0.0,
                    "confidence": 0.0,
                    "needs_correction": False,
                    "error": result.get("error", "Erro desconhecido")
                }
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de skew: {e}")
            return {
                "skew_angle": 0.0,
                "confidence": 0.0,
                "needs_correction": False,
                "error": str(e)
            }
    
    async def assess_image_quality(self, file_path: str) -> Dict[str, Any]:
        """Avalia qualidade da imagem"""
        try:
            logger.info(f"📊 Avaliando qualidade da imagem: {file_path}")
            
            # Usar o sistema real de avaliação de qualidade
            result = assess_image_quality(file_path)
            
            if result["success"]:
                if "single_image" in result:
                    # Imagem única
                    quality_data = result["quality_assessment"]
                    return {
                        "quality_score": quality_data["overall_score"],
                        "quality_level": quality_data["quality_level"],
                        "is_good_quality": quality_data["is_good_quality"],
                        "issues": quality_data.get("issues", []),
                        "recommendations": quality_data.get("recommendations", []),
                        "detailed_metrics": quality_data.get("detailed_metrics", {}),
                        "single_image": True
                    }
                else:
                    # PDF com múltiplas páginas
                    return {
                        "quality_score": result["average_quality_score"],
                        "quality_level": "mixed",  # PDFs podem ter páginas com qualidades diferentes
                        "is_good_quality": result["average_quality_score"] >= 0.6,
                        "total_pages": result["total_pages"],
                        "quality_distribution": result["quality_distribution"],
                        "min_quality_score": result["min_quality_score"],
                        "max_quality_score": result["max_quality_score"],
                        "pages_details": result["pages"],
                        "single_image": False
                    }
            else:
                return {
                    "quality_score": 0.0,
                    "quality_level": "unknown",
                    "is_good_quality": False,
                    "error": result.get("error", "Erro desconhecido")
                }
            
        except Exception as e:
            logger.error(f"❌ Erro na avaliação de qualidade: {e}")
            return {
                "quality_score": 0.0,
                "quality_level": "unknown",
                "is_good_quality": False,
                "error": str(e)
            }
    
    async def normalize_pdf(self, file_path: str) -> Dict[str, Any]:
        """Normaliza PDF para formato padrão"""
        try:
            logger.info(f"🔄 Normalizando PDF: {file_path}")
            
            # Usar o sistema real de normalização
            result = normalize_pdf(file_path)
            
            if result["success"]:
                return {
                    "original_path": file_path,
                    "normalized_path": result["output_path"],
                    "success": True,
                    "pages_processed": result["normalization_results"]["pages_processed"],
                    "pages_normalized": result["normalization_results"]["pages_normalized"],
                    "issues_fixed": result["normalization_results"]["issues_fixed"],
                    "size_change_percentage": result["size_change_percentage"],
                    "normalization_settings": result["normalization_settings"],
                    "original_analysis": result["original_analysis"]
                }
            else:
                return {
                    "original_path": file_path,
                    "normalized_path": None,
                    "success": False,
                    "error": result.get("error", "Erro desconhecido")
                }
            
        except Exception as e:
            logger.error(f"❌ Erro na normalização: {e}")
            return {
                "original_path": file_path,
                "normalized_path": None,
                "success": False,
                "error": str(e)
            }
    
    async def repair_pdf(self, file_path: str) -> Dict[str, Any]:
        """Repara PDFs corrompidos"""
        try:
            logger.info(f"🔧 Reparando PDF: {file_path}")
            
            # Usar o sistema real de reparo
            result = repair_pdf(file_path)
            
            if result["success"]:
                return {
                    "original_path": file_path,
                    "repaired_path": result["output_path"],
                    "success": True,
                    "repair_methods": result["repair_methods"],
                    "issues_fixed": result["issues_fixed"],
                    "pages_repaired": result["pages_repaired"],
                    "file_size_original": result["file_size_original"],
                    "file_size_repaired": result["file_size_repaired"],
                    "repair_summary": result["repair_summary"],
                    "corruption_report": result["corruption_report"]
                }
            else:
                return {
                    "original_path": file_path,
                    "repaired_path": None,
                    "success": False,
                    "error": result.get("error", "Erro desconhecido"),
                    "corruption_report": result.get("corruption_report", {})
                }
            
        except Exception as e:
            logger.error(f"❌ Erro no reparo: {e}")
            return {
                "original_path": file_path,
                "repaired_path": None,
                "success": False,
                "error": str(e)
            }
    
    async def optimize_for_ocr(self, file_path: str, target_dpi: int = 300, 
                              binarization_method: str = 'otsu') -> Dict[str, Any]:
        """Otimiza imagem/PDF para OCR"""
        try:
            logger.info(f"🔧 Otimizando para OCR: {file_path}")
            
            # Usar o sistema real de otimização
            result = optimize_pdf_for_ocr(file_path, target_dpi=target_dpi, 
                                        binarization_method=binarization_method)
            
            if result["success"]:
                return {
                    "original_path": file_path,
                    "optimized_path": result["output_path"],
                    "success": True,
                    "pages_processed": result["optimization_results"]["pages_processed"],
                    "pages_optimized": result["optimization_results"]["pages_optimized"],
                    "optimizations_applied": result["optimization_results"]["optimizations_applied"],
                    "improvement_scores": result["optimization_results"]["improvement_scores"],
                    "average_improvement": result["average_improvement"],
                    "file_size_original": result["file_size_original"],
                    "file_size_optimized": result["file_size_optimized"],
                    "size_change_percentage": result["size_change_percentage"],
                    "optimization_settings": result["optimization_settings"]
                }
            else:
                return {
                    "original_path": file_path,
                    "optimized_path": None,
                    "success": False,
                    "error": result.get("error", "Erro desconhecido")
                }
            
        except Exception as e:
            logger.error(f"❌ Erro na otimização: {e}")
            return {
                "original_path": file_path,
                "optimized_path": None,
                "success": False,
                "error": str(e)
            }

# Instanciar serviço
preprocessing_service = PreprocessingService()

@app.get("/health")
async def health_check():
    """Health check do módulo"""
    return {
        "status": "healthy",
        "module": "preprocessing",
        "version": "2.0.0",
        "timestamp": datetime.now().isoformat()
    }

@app.post("/validate")
async def validate_file(file: UploadFile = File(...)):
    """Valida arquivo de entrada com sistema avançado"""
    try:
        result = await preprocessing_service.validate_input(file)
        logger.info(f"✅ Arquivo validado: {file.filename}")
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Erro na validação: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/validate-detailed")
async def validate_file_detailed(file: UploadFile = File(...)):
    """Validação detalhada de arquivo de entrada"""
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Usar validador diretamente para controle total
        validator = preprocessing_service.input_validator
        
        # Executar validações individuais
        format_validation = validator.validate_file_format(temp_path)
        size_validation = validator.validate_file_size(temp_path)
        security_validation = validator.validate_file_security(temp_path)
        
        # Validações específicas por tipo
        file_type = format_validation.get("file_type", "unknown")
        
        if file_type == "image":
            dimensions_validation = validator.validate_image_dimensions(temp_path)
            quality_validation = validator.validate_file_quality(temp_path)
        elif file_type == "pdf":
            dimensions_validation = validator.validate_pdf_structure(temp_path)
            quality_validation = validator.validate_file_quality(temp_path)
        else:
            dimensions_validation = {"is_valid": False, "issues": ["Tipo não suportado"]}
            quality_validation = {"is_valid": False, "issues": ["Tipo não suportado"]}
        
        # Consolidar resultados
        all_validations = [
            format_validation,
            size_validation,
            security_validation,
            dimensions_validation,
            quality_validation
        ]
        
        is_valid = all(v.get("is_valid", False) for v in all_validations)
        
        # Consolidar issues e recomendações
        all_issues = []
        all_recommendations = []
        
        for validation in all_validations:
            all_issues.extend(validation.get("issues", []))
            all_recommendations.extend(validation.get("recommendations", []))
        
        # Calcular score geral
        total_checks = len(all_validations)
        passed_checks = sum(1 for v in all_validations if v.get("is_valid", False))
        validation_score = round(passed_checks / total_checks, 2)
        
        result = {
            "is_valid": is_valid,
            "validation_score": validation_score,
            "filename": file.filename,
            "file_type": file_type,
            "file_size": len(content),
            "validations": {
                "format": format_validation,
                "size": size_validation,
                "security": security_validation,
                "dimensions": dimensions_validation,
                "quality": quality_validation
            },
            "issues": all_issues,
            "recommendations": all_recommendations,
            "summary": {
                "total_issues": len(all_issues),
                "total_recommendations": len(all_recommendations),
                "passed_checks": passed_checks,
                "total_checks": total_checks
            }
        }
        
        # Limpar arquivo temporário
        os.remove(temp_path)
        
        return result
        
    except Exception as e:
        logger.error(f"❌ Erro na validação detalhada: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/validate-batch")
async def validate_files_batch(files: List[UploadFile] = File(...)):
    """Validação em lote de múltiplos arquivos"""
    try:
        logger.info(f"📁 Validando {len(files)} arquivos em lote")
        
        # Salvar arquivos temporários
        temp_paths = []
        for file in files:
            temp_path = f"data/temp/{file.filename}"
            os.makedirs("data/temp", exist_ok=True)
            
            content = await file.read()
            with open(temp_path, "wb") as f:
                f.write(content)
            temp_paths.append(temp_path)
        
        # Usar validador para lote
        validator = preprocessing_service.input_validator
        result = validator.batch_validate(temp_paths)
        
        # Limpar arquivos temporários
        for temp_path in temp_paths:
            os.remove(temp_path)
        
        return result
        
    except Exception as e:
        logger.error(f"❌ Erro na validação em lote: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/detect-skew")
async def detect_skew(file: UploadFile = File(...)):
    """Detecta rotação do documento"""
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        result = await preprocessing_service.detect_skew(temp_path)
        
        # Limpar arquivo temporário
        os.remove(temp_path)
        
        return result
        
    except Exception as e:
        logger.error(f"❌ Erro na detecção de skew: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/correct-skew")
async def correct_skew(file: UploadFile = File(...)):
    """Detecta e corrige rotação do documento"""
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Detectar skew
        skew_result = await preprocessing_service.detect_skew(temp_path)
        
        # Se precisa de correção, aplicar
        if skew_result.get("needs_correction", False):
            # Gerar nome do arquivo corrigido
            file_ext = Path(file.filename).suffix
            corrected_filename = f"{Path(file.filename).stem}_corrected{file_ext}"
            corrected_path = f"data/temp/{corrected_filename}"
            
            # Aplicar correção
            correction_result = detect_and_correct_skew(temp_path, corrected_path)
            
            if correction_result["success"]:
                # Ler arquivo corrigido
                with open(corrected_path, "rb") as f:
                    corrected_content = f.read()
                
                # Limpar arquivos temporários
                os.remove(temp_path)
                os.remove(corrected_path)
                
                return {
                    "skew_detection": skew_result,
                    "correction_applied": True,
                    "corrected_filename": corrected_filename,
                    "corrected_content": corrected_content,
                    "success": True
                }
            else:
                os.remove(temp_path)
                return {
                    "skew_detection": skew_result,
                    "correction_applied": False,
                    "error": correction_result.get("error", "Erro na correção"),
                    "success": False
                }
        else:
            # Não precisa de correção
            os.remove(temp_path)
            return {
                "skew_detection": skew_result,
                "correction_applied": False,
                "message": "Documento não precisa de correção de rotação",
                "success": True
            }
        
    except Exception as e:
        logger.error(f"❌ Erro na correção de skew: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/assess-quality")
async def assess_quality(file: UploadFile = File(...)):
    """Avalia qualidade da imagem"""
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        result = await preprocessing_service.assess_image_quality(temp_path)
        
        # Limpar arquivo temporário
        os.remove(temp_path)
        
        return result
        
    except Exception as e:
        logger.error(f"❌ Erro na avaliação de qualidade: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/assess-quality-detailed")
async def assess_quality_detailed(file: UploadFile = File(...)):
    """Avalia qualidade da imagem com métricas detalhadas"""
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Usar o assessor diretamente para métricas detalhadas
        assessor = preprocessing_service.quality_assessor
        
        # Verificar tipo de arquivo
        file_ext = Path(file.filename).suffix.lower()
        
        if file_ext == '.pdf':
            result = assessor.process_pdf(temp_path)
        else:
            # Processar como imagem
            image = cv2.imread(temp_path)
            if image is None:
                raise HTTPException(status_code=400, detail="Não foi possível carregar a imagem")
            
            quality_result = assessor.assess_overall_quality(image)
            result = {
                "success": True,
                "single_image": True,
                "quality_assessment": quality_result
            }
        
        # Limpar arquivo temporário
        os.remove(temp_path)
        
        return result
        
    except Exception as e:
        logger.error(f"❌ Erro na avaliação detalhada de qualidade: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/assess-quality-metrics")
async def assess_quality_metrics(file: UploadFile = File(...)):
    """Avalia métricas específicas de qualidade"""
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Converter para imagem se necessário
        file_ext = Path(file.filename).suffix.lower()
        
        if file_ext == '.pdf':
            # Converter primeira página do PDF
            images = preprocessing_service.quality_assessor.pdf_to_images(temp_path)
            if not images:
                raise HTTPException(status_code=400, detail="Não foi possível converter PDF")
            image = images[0]  # Usar primeira página
        else:
            image = cv2.imread(temp_path)
            if image is None:
                raise HTTPException(status_code=400, detail="Não foi possível carregar a imagem")
        
        # Avaliar métricas específicas
        assessor = preprocessing_service.quality_assessor
        
        resolution = assessor.assess_resolution(image)
        contrast = assessor.assess_contrast(image)
        noise = assessor.assess_noise(image)
        sharpness = assessor.assess_sharpness(image)
        brightness = assessor.assess_brightness(image)
        color_balance = assessor.assess_color_balance(image)
        
        result = {
            "filename": file.filename,
            "metrics": {
                "resolution": resolution,
                "contrast": contrast,
                "noise": noise,
                "sharpness": sharpness,
                "brightness": brightness,
                "color_balance": color_balance
            }
        }
        
        # Limpar arquivo temporário
        os.remove(temp_path)
        
        return result
        
    except Exception as e:
        logger.error(f"❌ Erro na avaliação de métricas: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/normalize")
async def normalize_pdf(file: UploadFile = File(...)):
    """Normaliza PDF para formato padrão"""
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        result = await preprocessing_service.normalize_pdf(temp_path)
        
        # Se normalização foi bem-sucedida, ler arquivo normalizado
        if result["success"]:
            normalized_path = result["normalized_path"]
            with open(normalized_path, "rb") as f:
                normalized_content = f.read()
            
            # Limpar arquivos temporários
            os.remove(temp_path)
            os.remove(normalized_path)
            
            return {
                **result,
                "normalized_content": normalized_content,
                "normalized_filename": f"{Path(file.filename).stem}_normalized{Path(file.filename).suffix}"
            }
        else:
            os.remove(temp_path)
            return result
        
    except Exception as e:
        logger.error(f"❌ Erro na normalização: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/normalize-detailed")
async def normalize_pdf_detailed(file: UploadFile = File(...)):
    """Normaliza PDF com configurações detalhadas"""
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Usar o normalizador diretamente para controle total
        normalizer = preprocessing_service.pdf_normalizer
        
        # Gerar nome do arquivo de saída
        output_filename = f"{Path(file.filename).stem}_normalized{Path(file.filename).suffix}"
        output_path = f"data/temp/{output_filename}"
        
        # Normalizar PDF
        result = normalizer.normalize_pdf(temp_path, output_path)
        
        if result["success"]:
            # Ler arquivo normalizado
            with open(output_path, "rb") as f:
                normalized_content = f.read()
            
            # Limpar arquivos temporários
            os.remove(temp_path)
            os.remove(output_path)
            
            return {
                **result,
                "normalized_content": normalized_content,
                "normalized_filename": output_filename
            }
        else:
            os.remove(temp_path)
            return result
        
    except Exception as e:
        logger.error(f"❌ Erro na normalização detalhada: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze-pdf-structure")
async def analyze_pdf_structure(file: UploadFile = File(...)):
    """Analisa a estrutura do PDF"""
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Analisar estrutura do PDF
        normalizer = preprocessing_service.pdf_normalizer
        analysis = normalizer.analyze_pdf_structure(temp_path)
        
        # Limpar arquivo temporário
        os.remove(temp_path)
        
        return {
            "filename": file.filename,
            "analysis": analysis
        }
        
    except Exception as e:
        logger.error(f"❌ Erro na análise de estrutura: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/repair")
async def repair_pdf(file: UploadFile = File(...)):
    """Repara PDFs corrompidos"""
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        result = await preprocessing_service.repair_pdf(temp_path)
        
        # Se reparo foi bem-sucedido, ler arquivo reparado
        if result["success"]:
            repaired_path = result["repaired_path"]
            with open(repaired_path, "rb") as f:
                repaired_content = f.read()
            
            # Limpar arquivos temporários
            os.remove(temp_path)
            os.remove(repaired_path)
            
            return {
                **result,
                "repaired_content": repaired_content,
                "repaired_filename": f"{Path(file.filename).stem}_repaired{Path(file.filename).suffix}"
            }
        else:
            os.remove(temp_path)
            return result
        
    except Exception as e:
        logger.error(f"❌ Erro no reparo: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/detect-corruption")
async def detect_corruption(file: UploadFile = File(...)):
    """Detecta corrupção em PDFs"""
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Detectar corrupção
        repairer = preprocessing_service.pdf_repairer
        corruption_report = repairer.detect_corruption(temp_path)
        
        # Limpar arquivo temporário
        os.remove(temp_path)
        
        return {
            "filename": file.filename,
            "corruption_report": corruption_report
        }
        
    except Exception as e:
        logger.error(f"❌ Erro na detecção de corrupção: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/repair-detailed")
async def repair_pdf_detailed(file: UploadFile = File(...)):
    """Repara PDF com análise detalhada"""
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Usar o reparador diretamente para controle total
        repairer = preprocessing_service.pdf_repairer
        
        # Gerar nome do arquivo de saída
        output_filename = f"{Path(file.filename).stem}_repaired{Path(file.filename).suffix}"
        output_path = f"data/temp/{output_filename}"
        
        # Reparar PDF
        result = repairer.repair_pdf(temp_path, output_path)
        
        if result["success"]:
            # Ler arquivo reparado
            with open(output_path, "rb") as f:
                repaired_content = f.read()
            
            # Limpar arquivos temporários
            os.remove(temp_path)
            os.remove(output_path)
            
            return {
                **result,
                "repaired_content": repaired_content,
                "repaired_filename": output_filename
            }
        else:
            os.remove(temp_path)
            return result
        
    except Exception as e:
        logger.error(f"❌ Erro no reparo detalhado: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/optimize-ocr")
async def optimize_ocr(file: UploadFile = File(...), target_dpi: int = 300, 
                      binarization_method: str = 'otsu'):
    """Otimiza PDF/imagem para OCR"""
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        result = await preprocessing_service.optimize_for_ocr(temp_path, target_dpi, binarization_method)
        
        # Se otimização foi bem-sucedida, ler arquivo otimizado
        if result["success"]:
            optimized_path = result["optimized_path"]
            with open(optimized_path, "rb") as f:
                optimized_content = f.read()
            
            # Limpar arquivos temporários
            os.remove(temp_path)
            os.remove(optimized_path)
            
            return {
                **result,
                "optimized_content": optimized_content,
                "optimized_filename": f"{Path(file.filename).stem}_ocr_optimized{Path(file.filename).suffix}"
            }
        else:
            os.remove(temp_path)
            return result
        
    except Exception as e:
        logger.error(f"❌ Erro na otimização OCR: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze-ocr-readiness")
async def analyze_ocr_readiness(file: UploadFile = File(...)):
    """Analisa prontidão da imagem para OCR"""
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Usar o otimizador para análise
        optimizer = preprocessing_service.image_optimizer
        
        # Converter PDF para imagem se necessário
        if temp_path.lower().endswith('.pdf'):
            import fitz
            doc = fitz.open(temp_path)
            page = doc.load_page(0)  # Primeira página
            pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
            img_data = pix.tobytes("png")
            
            import numpy as np
            nparr = np.frombuffer(img_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            doc.close()
        else:
            import cv2
            image = cv2.imread(temp_path)
        
        # Analisar imagem
        analysis = optimizer.analyze_image_for_ocr(image)
        
        # Limpar arquivo temporário
        os.remove(temp_path)
        
        return {
            "filename": file.filename,
            "analysis": analysis
        }
        
    except Exception as e:
        logger.error(f"❌ Erro na análise de prontidão OCR: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/optimize-ocr-detailed")
async def optimize_ocr_detailed(file: UploadFile = File(...)):
    """Otimiza PDF/imagem para OCR com controle detalhado"""
    try:
        # Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Usar o otimizador diretamente para controle total
        optimizer = preprocessing_service.image_optimizer
        
        # Gerar nome do arquivo de saída
        output_filename = f"{Path(file.filename).stem}_ocr_optimized{Path(file.filename).suffix}"
        output_path = f"data/temp/{output_filename}"
        
        # Otimizar PDF/imagem
        if temp_path.lower().endswith('.pdf'):
            result = optimizer.optimize_pdf_for_ocr(temp_path, output_path)
        else:
            # Para imagens, usar otimização de imagem
            import cv2
            image = cv2.imread(temp_path)
            analysis = optimizer.analyze_image_for_ocr(image)
            optimization_result = optimizer.optimize_for_ocr(image, analysis.get("optimization_recommendations", []))
            
            if optimization_result["success"]:
                # Salvar imagem otimizada
                cv2.imwrite(output_path, optimization_result["optimized_image"])
                result = {
                    "success": True,
                    "output_path": output_path,
                    "optimization_results": {
                        "pages_processed": 1,
                        "pages_optimized": 1,
                        "optimizations_applied": optimization_result["applied_optimizations"],
                        "ocr_readiness_scores": [{"page": 1, "score": optimizer._calculate_ocr_readiness_score(optimization_result["optimized_image"])}]
                    },
                    "file_size_original": os.path.getsize(temp_path),
                    "file_size_optimized": os.path.getsize(output_path),
                    "average_ocr_readiness_score": optimizer._calculate_ocr_readiness_score(optimization_result["optimized_image"])
                }
            else:
                result = optimization_result
        
        if result["success"]:
            # Ler arquivo otimizado
            with open(output_path, "rb") as f:
                optimized_content = f.read()
            
            # Limpar arquivos temporários
            os.remove(temp_path)
            os.remove(output_path)
            
            return {
                **result,
                "optimized_content": optimized_content,
                "optimized_filename": output_filename
            }
        else:
            os.remove(temp_path)
            return result
        
    except Exception as e:
        logger.error(f"❌ Erro na otimização OCR detalhada: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/preprocess")
async def preprocess_complete(file: UploadFile = File(...)):
    """Pipeline completo de pré-processamento"""
    try:
        logger.info(f"🚀 Iniciando pré-processamento completo: {file.filename}")
        
        # 1. Validar entrada
        validation = await preprocessing_service.validate_input(file)
        
        # 2. Salvar arquivo temporário
        temp_path = f"data/temp/{file.filename}"
        os.makedirs("data/temp", exist_ok=True)
        
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # 3. Detectar skew
        skew_result = await preprocessing_service.detect_skew(temp_path)
        
        # 4. Avaliar qualidade
        quality_result = await preprocessing_service.assess_image_quality(temp_path)
        
        # 5. Normalizar PDF
        normalize_result = await preprocessing_service.normalize_pdf(temp_path)
        
        # 6. Reparar se necessário
        repair_result = await preprocessing_service.repair_pdf(temp_path)
        
        # Resultado completo
        result = {
            "filename": file.filename,
            "validation": validation,
            "skew_detection": skew_result,
            "quality_assessment": quality_result,
            "normalization": normalize_result,
            "repair": repair_result,
            "processing_time": datetime.now().isoformat(),
            "success": True
        }
        
        logger.info(f"✅ Pré-processamento concluído: {file.filename}")
        return result
        
    except Exception as e:
        logger.error(f"❌ Erro no pré-processamento: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import os
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8001,
        reload=True,
        log_level="info"
    )
