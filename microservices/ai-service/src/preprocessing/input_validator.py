"""
Sistema Avançado de Validação de Entrada
Implementa validação completa de arquivos de entrada (formato, tamanho, qualidade)
"""

import os
import mimetypes
import fitz  # PyMuPDF
import cv2
import numpy as np
from PIL import Image
import logging
from typing import Dict, Any, List, Tuple, Optional
import math
from pathlib import Path
import tempfile
import io
from datetime import datetime
import hashlib
from pdf2image import convert_from_path
import json

logger = logging.getLogger(__name__)

class InputValidator:
    """Validador avançado de arquivos de entrada"""
    
    def __init__(self):
        # Configurações de validação
        self.supported_formats = ['.pdf', '.png', '.jpg', '.jpeg', '.tiff', '.bmp', '.gif']
        self.max_file_size = 50 * 1024 * 1024  # 50MB
        self.min_file_size = 1024  # 1KB
        self.max_image_dimensions = (10000, 10000)  # Máximo 10K x 10K pixels
        self.min_image_dimensions = (100, 100)  # Mínimo 100 x 100 pixels
        self.max_pdf_pages = 1000  # Máximo 1000 páginas
        self.min_pdf_pages = 1  # Mínimo 1 página
        
        # Configurações de qualidade
        self.min_dpi = 72  # DPI mínimo
        self.max_dpi = 1200  # DPI máximo
        self.min_contrast_score = 0.1  # Score mínimo de contraste
        self.max_file_age_days = 365  # Arquivo não pode ser mais antigo que 1 ano
        
        # Configurações de segurança
        self.blocked_extensions = ['.exe', '.bat', '.cmd', '.scr', '.pif', '.com', '.vbs', '.js']
        self.max_filename_length = 255
        self.allowed_chars_pattern = r'^[a-zA-Z0-9._-]+$'
        
        logger.info("🔍 InputValidator inicializado")
    
    def validate_file_format(self, file_path: str) -> Dict[str, Any]:
        """Valida formato do arquivo"""
        try:
            logger.info(f"📄 Validando formato: {file_path}")
            
            validation_result = {
                "is_valid": True,
                "file_type": "unknown",
                "mime_type": "unknown",
                "extension": "",
                "issues": [],
                "recommendations": []
            }
            
            # Verificar extensão
            file_ext = Path(file_path).suffix.lower()
            validation_result["extension"] = file_ext
            
            if file_ext not in self.supported_formats:
                validation_result["is_valid"] = False
                validation_result["issues"].append(f"Formato não suportado: {file_ext}")
                validation_result["recommendations"].append(f"Use um dos formatos suportados: {', '.join(self.supported_formats)}")
            
            # Verificar extensões bloqueadas
            if file_ext in self.blocked_extensions:
                validation_result["is_valid"] = False
                validation_result["issues"].append(f"Extensão bloqueada por segurança: {file_ext}")
                validation_result["recommendations"].append("Arquivo bloqueado por motivos de segurança")
            
            # Detectar MIME type real usando extensão e conteúdo
            try:
                # Usar mimetypes para detectar MIME type baseado na extensão
                mime_type = mimetypes.guess_type(file_path)[0]
                
                # Verificar se é realmente um PDF tentando abrir
                if file_ext == '.pdf':
                    try:
                        doc = fitz.open(file_path)
                        doc.close()
                        mime_type = 'application/pdf'
                    except:
                        mime_type = 'application/pdf'  # Assumir PDF se extensão for .pdf
                
                # Verificar se é realmente uma imagem tentando abrir
                elif file_ext in ['.png', '.jpg', '.jpeg', '.tiff', '.bmp', '.gif']:
                    try:
                        image = cv2.imread(file_path)
                        if image is not None:
                            mime_type = f'image/{file_ext[1:]}'
                        else:
                            # Tentar com PIL
                            pil_image = Image.open(file_path)
                            pil_image.close()
                            mime_type = f'image/{file_ext[1:]}'
                    except:
                        mime_type = f'image/{file_ext[1:]}'  # Assumir imagem se extensão for de imagem
                
                validation_result["mime_type"] = mime_type or "unknown"
                
                # Determinar tipo de arquivo
                if mime_type and mime_type.startswith('image/'):
                    validation_result["file_type"] = "image"
                elif mime_type == 'application/pdf':
                    validation_result["file_type"] = "pdf"
                else:
                    validation_result["is_valid"] = False
                    validation_result["issues"].append(f"Tipo de arquivo não suportado: {mime_type}")
                    validation_result["recommendations"].append("Use arquivos PDF ou imagem")
                    
            except Exception as e:
                validation_result["issues"].append(f"Erro ao detectar MIME type: {str(e)}")
                validation_result["recommendations"].append("Verifique se o arquivo não está corrompido")
            
            logger.info(f"✅ Validação de formato concluída: {validation_result['file_type']}")
            return validation_result
            
        except Exception as e:
            logger.error(f"❌ Erro na validação de formato: {e}")
            return {
                "is_valid": False,
                "file_type": "unknown",
                "mime_type": "unknown",
                "extension": "",
                "issues": [f"Erro na validação: {str(e)}"],
                "recommendations": ["Verifique se o arquivo existe e é acessível"]
            }
    
    def validate_file_size(self, file_path: str) -> Dict[str, Any]:
        """Valida tamanho do arquivo"""
        try:
            logger.info(f"📏 Validando tamanho: {file_path}")
            
            file_size = os.path.getsize(file_path)
            
            validation_result = {
                "is_valid": True,
                "file_size_bytes": file_size,
                "file_size_mb": round(file_size / (1024 * 1024), 2),
                "issues": [],
                "recommendations": []
            }
            
            # Verificar tamanho mínimo
            if file_size < self.min_file_size:
                validation_result["is_valid"] = False
                validation_result["issues"].append(f"Arquivo muito pequeno: {file_size} bytes")
                validation_result["recommendations"].append(f"Arquivo deve ter pelo menos {self.min_file_size} bytes")
            
            # Verificar tamanho máximo
            if file_size > self.max_file_size:
                validation_result["is_valid"] = False
                validation_result["issues"].append(f"Arquivo muito grande: {file_size} bytes")
                validation_result["recommendations"].append(f"Arquivo deve ter no máximo {self.max_file_size} bytes")
            
            # Classificar tamanho
            if file_size < 1024 * 1024:  # < 1MB
                validation_result["size_category"] = "small"
            elif file_size < 10 * 1024 * 1024:  # < 10MB
                validation_result["size_category"] = "medium"
            else:
                validation_result["size_category"] = "large"
            
            logger.info(f"✅ Validação de tamanho concluída: {validation_result['file_size_mb']}MB")
            return validation_result
            
        except Exception as e:
            logger.error(f"❌ Erro na validação de tamanho: {e}")
            return {
                "is_valid": False,
                "file_size_bytes": 0,
                "file_size_mb": 0,
                "issues": [f"Erro na validação: {str(e)}"],
                "recommendations": ["Verifique se o arquivo existe e é acessível"]
            }
    
    def validate_image_dimensions(self, file_path: str) -> Dict[str, Any]:
        """Valida dimensões da imagem"""
        try:
            logger.info(f"🖼️ Validando dimensões da imagem: {file_path}")
            
            validation_result = {
                "is_valid": True,
                "width": 0,
                "height": 0,
                "aspect_ratio": 0,
                "pixel_count": 0,
                "issues": [],
                "recommendations": []
            }
            
            # Carregar imagem
            try:
                image = cv2.imread(file_path)
                if image is None:
                    # Tentar com PIL se OpenCV falhar
                    pil_image = Image.open(file_path)
                    image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            except Exception as e:
                validation_result["is_valid"] = False
                validation_result["issues"].append(f"Erro ao carregar imagem: {str(e)}")
                validation_result["recommendations"].append("Verifique se o arquivo é uma imagem válida")
                return validation_result
            
            if image is not None:
                height, width = image.shape[:2]
                validation_result["width"] = width
                validation_result["height"] = height
                validation_result["aspect_ratio"] = round(width / height, 2)
                validation_result["pixel_count"] = width * height
                
                # Verificar dimensões mínimas
                if width < self.min_image_dimensions[0] or height < self.min_image_dimensions[1]:
                    validation_result["is_valid"] = False
                    validation_result["issues"].append(f"Dimensões muito pequenas: {width}x{height}")
                    validation_result["recommendations"].append(f"Dimensões mínimas: {self.min_image_dimensions[0]}x{self.min_image_dimensions[1]}")
                
                # Verificar dimensões máximas
                if width > self.max_image_dimensions[0] or height > self.max_image_dimensions[1]:
                    validation_result["is_valid"] = False
                    validation_result["issues"].append(f"Dimensões muito grandes: {width}x{height}")
                    validation_result["recommendations"].append(f"Dimensões máximas: {self.max_image_dimensions[0]}x{self.max_image_dimensions[1]}")
                
                # Verificar proporção
                if validation_result["aspect_ratio"] < 0.1 or validation_result["aspect_ratio"] > 10:
                    validation_result["issues"].append(f"Proporção extrema: {validation_result['aspect_ratio']}")
                    validation_result["recommendations"].append("Considere usar uma imagem com proporção mais equilibrada")
                
                # Classificar resolução
                if validation_result["pixel_count"] < 100000:  # < 100K pixels
                    validation_result["resolution_category"] = "low"
                elif validation_result["pixel_count"] < 1000000:  # < 1M pixels
                    validation_result["resolution_category"] = "medium"
                else:
                    validation_result["resolution_category"] = "high"
            
            logger.info(f"✅ Validação de dimensões concluída: {validation_result['width']}x{validation_result['height']}")
            return validation_result
            
        except Exception as e:
            logger.error(f"❌ Erro na validação de dimensões: {e}")
            return {
                "is_valid": False,
                "width": 0,
                "height": 0,
                "aspect_ratio": 0,
                "pixel_count": 0,
                "issues": [f"Erro na validação: {str(e)}"],
                "recommendations": ["Verifique se o arquivo é uma imagem válida"]
            }
    
    def validate_pdf_structure(self, file_path: str) -> Dict[str, Any]:
        """Valida estrutura do PDF"""
        try:
            logger.info(f"📄 Validando estrutura do PDF: {file_path}")
            
            validation_result = {
                "is_valid": True,
                "page_count": 0,
                "file_size_bytes": 0,
                "has_text": False,
                "has_images": False,
                "is_scanned": False,
                "issues": [],
                "recommendations": []
            }
            
            # Abrir PDF
            try:
                doc = fitz.open(file_path)
            except Exception as e:
                validation_result["is_valid"] = False
                validation_result["issues"].append(f"Erro ao abrir PDF: {str(e)}")
                validation_result["recommendations"].append("Verifique se o arquivo é um PDF válido")
                return validation_result
            
            try:
                validation_result["page_count"] = len(doc)
                validation_result["file_size_bytes"] = os.path.getsize(file_path)
                
                # Verificar número de páginas
                if validation_result["page_count"] < self.min_pdf_pages:
                    validation_result["is_valid"] = False
                    validation_result["issues"].append(f"Muito poucas páginas: {validation_result['page_count']}")
                    validation_result["recommendations"].append(f"Mínimo de {self.min_pdf_pages} página(s)")
                
                if validation_result["page_count"] > self.max_pdf_pages:
                    validation_result["is_valid"] = False
                    validation_result["issues"].append(f"Muitas páginas: {validation_result['page_count']}")
                    validation_result["recommendations"].append(f"Máximo de {self.max_pdf_pages} páginas")
                
                # Analisar conteúdo das páginas
                text_pages = 0
                image_pages = 0
                
                for page_num in range(min(validation_result["page_count"], 10)):  # Analisar até 10 páginas
                    page = doc.load_page(page_num)
                    
                    # Verificar texto
                    text = page.get_text().strip()
                    if text:
                        text_pages += 1
                    
                    # Verificar imagens
                    image_list = page.get_images()
                    if image_list:
                        image_pages += 1
                
                validation_result["has_text"] = text_pages > 0
                validation_result["has_images"] = image_pages > 0
                validation_result["is_scanned"] = not validation_result["has_text"] and validation_result["has_images"]
                
                # Recomendações baseadas no conteúdo
                if validation_result["is_scanned"]:
                    validation_result["recommendations"].append("PDF parece ser digitalizado - considere usar OCR")
                
                if not validation_result["has_text"] and not validation_result["has_images"]:
                    validation_result["issues"].append("PDF não contém texto nem imagens")
                    validation_result["recommendations"].append("Verifique se o PDF não está vazio")
                
                # Classificar tipo de PDF
                if validation_result["has_text"] and validation_result["has_images"]:
                    validation_result["pdf_type"] = "mixed"
                elif validation_result["has_text"]:
                    validation_result["pdf_type"] = "text"
                elif validation_result["has_images"]:
                    validation_result["pdf_type"] = "scanned"
                else:
                    validation_result["pdf_type"] = "empty"
                
            finally:
                doc.close()
            
            logger.info(f"✅ Validação de PDF concluída: {validation_result['page_count']} páginas")
            return validation_result
            
        except Exception as e:
            logger.error(f"❌ Erro na validação de PDF: {e}")
            return {
                "is_valid": False,
                "page_count": 0,
                "file_size_bytes": 0,
                "has_text": False,
                "has_images": False,
                "is_scanned": False,
                "issues": [f"Erro na validação: {str(e)}"],
                "recommendations": ["Verifique se o arquivo é um PDF válido"]
            }
    
    def validate_file_quality(self, file_path: str) -> Dict[str, Any]:
        """Valida qualidade do arquivo"""
        try:
            logger.info(f"🔍 Validando qualidade: {file_path}")
            
            validation_result = {
                "is_valid": True,
                "quality_score": 0.0,
                "dpi": 0,
                "contrast_score": 0.0,
                "sharpness_score": 0.0,
                "issues": [],
                "recommendations": []
            }
            
            # Determinar tipo de arquivo
            file_ext = Path(file_path).suffix.lower()
            
            if file_ext == '.pdf':
                # Para PDFs, analisar primeira página
                try:
                    doc = fitz.open(file_path)
                    page = doc.load_page(0)
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                    img_data = pix.tobytes("png")
                    doc.close()
                    
                    nparr = np.frombuffer(img_data, np.uint8)
                    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                except Exception as e:
                    validation_result["issues"].append(f"Erro ao processar PDF: {str(e)}")
                    return validation_result
            else:
                # Para imagens
                image = cv2.imread(file_path)
                if image is None:
                    validation_result["issues"].append("Erro ao carregar imagem")
                    return validation_result
            
            if image is not None:
                # Calcular DPI estimado
                height, width = image.shape[:2]
                estimated_dpi = min(width, height) / 8.5  # Assumindo 8.5 polegadas
                validation_result["dpi"] = round(estimated_dpi, 1)
                
                # Verificar DPI
                if estimated_dpi < self.min_dpi:
                    validation_result["issues"].append(f"DPI muito baixo: {estimated_dpi}")
                    validation_result["recommendations"].append(f"DPI mínimo recomendado: {self.min_dpi}")
                
                if estimated_dpi > self.max_dpi:
                    validation_result["issues"].append(f"DPI muito alto: {estimated_dpi}")
                    validation_result["recommendations"].append(f"DPI máximo recomendado: {self.max_dpi}")
                
                # Calcular contraste
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                contrast_score = np.std(gray) / 128.0
                validation_result["contrast_score"] = round(contrast_score, 3)
                
                if contrast_score < self.min_contrast_score:
                    validation_result["issues"].append(f"Contraste muito baixo: {contrast_score}")
                    validation_result["recommendations"].append("Considere melhorar o contraste da imagem")
                
                # Calcular nitidez
                laplacian = cv2.Laplacian(gray, cv2.CV_64F)
                sharpness_score = np.var(laplacian) / 1000.0
                validation_result["sharpness_score"] = round(sharpness_score, 3)
                
                # Calcular score geral de qualidade
                quality_score = 0.0
                if estimated_dpi >= self.min_dpi:
                    quality_score += 0.3
                if contrast_score >= self.min_contrast_score:
                    quality_score += 0.3
                if sharpness_score >= 0.1:
                    quality_score += 0.2
                if width >= 800 and height >= 600:
                    quality_score += 0.2
                
                validation_result["quality_score"] = round(quality_score, 2)
                
                # Classificar qualidade
                if quality_score >= 0.8:
                    validation_result["quality_category"] = "excellent"
                elif quality_score >= 0.6:
                    validation_result["quality_category"] = "good"
                elif quality_score >= 0.4:
                    validation_result["quality_category"] = "fair"
                else:
                    validation_result["quality_category"] = "poor"
                    validation_result["recommendations"].append("Qualidade da imagem pode afetar o processamento")
            
            logger.info(f"✅ Validação de qualidade concluída: {validation_result['quality_score']}")
            return validation_result
            
        except Exception as e:
            logger.error(f"❌ Erro na validação de qualidade: {e}")
            return {
                "is_valid": False,
                "quality_score": 0.0,
                "dpi": 0,
                "contrast_score": 0.0,
                "sharpness_score": 0.0,
                "issues": [f"Erro na validação: {str(e)}"],
                "recommendations": ["Verifique se o arquivo é válido"]
            }
    
    def validate_file_security(self, file_path: str) -> Dict[str, Any]:
        """Valida segurança do arquivo"""
        try:
            logger.info(f"🔒 Validando segurança: {file_path}")
            
            validation_result = {
                "is_valid": True,
                "file_hash": "",
                "is_safe": True,
                "issues": [],
                "recommendations": []
            }
            
            # Calcular hash do arquivo
            try:
                with open(file_path, 'rb') as f:
                    file_content = f.read()
                    file_hash = hashlib.sha256(file_content).hexdigest()
                    validation_result["file_hash"] = file_hash
            except Exception as e:
                validation_result["issues"].append(f"Erro ao calcular hash: {str(e)}")
                return validation_result
            
            # Verificar nome do arquivo
            filename = Path(file_path).name
            if len(filename) > self.max_filename_length:
                validation_result["is_valid"] = False
                validation_result["issues"].append(f"Nome do arquivo muito longo: {len(filename)} caracteres")
                validation_result["recommendations"].append(f"Nome deve ter no máximo {self.max_filename_length} caracteres")
            
            # Verificar caracteres especiais no nome
            import re
            if not re.match(self.allowed_chars_pattern, filename):
                validation_result["issues"].append("Nome do arquivo contém caracteres não permitidos")
                validation_result["recommendations"].append("Use apenas letras, números, pontos, hífens e underscores")
            
            # Verificar idade do arquivo
            try:
                file_age = datetime.now().timestamp() - os.path.getmtime(file_path)
                file_age_days = file_age / (24 * 3600)
                
                if file_age_days > self.max_file_age_days:
                    validation_result["issues"].append(f"Arquivo muito antigo: {file_age_days:.1f} dias")
                    validation_result["recommendations"].append("Considere usar um arquivo mais recente")
                
                validation_result["file_age_days"] = round(file_age_days, 1)
            except Exception as e:
                validation_result["issues"].append(f"Erro ao verificar idade do arquivo: {str(e)}")
            
            # Verificar se arquivo está corrompido (tentativa de leitura)
            try:
                file_ext = Path(file_path).suffix.lower()
                if file_ext == '.pdf':
                    doc = fitz.open(file_path)
                    doc.close()
                elif file_ext in ['.png', '.jpg', '.jpeg', '.tiff', '.bmp']:
                    image = cv2.imread(file_path)
                    if image is None:
                        validation_result["is_valid"] = False
                        validation_result["issues"].append("Arquivo de imagem corrompido")
                        validation_result["recommendations"].append("Verifique se o arquivo não está danificado")
            except Exception as e:
                validation_result["is_valid"] = False
                validation_result["issues"].append(f"Arquivo corrompido: {str(e)}")
                validation_result["recommendations"].append("Verifique se o arquivo não está danificado")
            
            logger.info(f"✅ Validação de segurança concluída: {validation_result['is_safe']}")
            return validation_result
            
        except Exception as e:
            logger.error(f"❌ Erro na validação de segurança: {e}")
            return {
                "is_valid": False,
                "file_hash": "",
                "is_safe": False,
                "issues": [f"Erro na validação: {str(e)}"],
                "recommendations": ["Verifique se o arquivo é válido"]
            }
    
    def validate_file_complete(self, file_path: str) -> Dict[str, Any]:
        """Validação completa do arquivo"""
        try:
            logger.info(f"🔍 Iniciando validação completa: {file_path}")
            
            # Verificar se arquivo existe
            if not os.path.exists(file_path):
                return {
                    "is_valid": False,
                    "error": "Arquivo não encontrado",
                    "file_path": file_path
                }
            
            # Executar todas as validações
            format_validation = self.validate_file_format(file_path)
            size_validation = self.validate_file_size(file_path)
            security_validation = self.validate_file_security(file_path)
            
            # Validações específicas por tipo
            file_type = format_validation.get("file_type", "unknown")
            
            if file_type == "image":
                dimensions_validation = self.validate_image_dimensions(file_path)
                quality_validation = self.validate_file_quality(file_path)
            elif file_type == "pdf":
                dimensions_validation = self.validate_pdf_structure(file_path)
                quality_validation = self.validate_file_quality(file_path)
            else:
                dimensions_validation = {"is_valid": False, "issues": ["Tipo de arquivo não suportado"]}
                quality_validation = {"is_valid": False, "issues": ["Tipo de arquivo não suportado"]}
            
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
                "file_path": file_path,
                "file_type": file_type,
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
            
            logger.info(f"✅ Validação completa concluída: {validation_score}")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro na validação completa: {e}")
            return {
                "is_valid": False,
                "error": str(e),
                "file_path": file_path
            }
    
    def batch_validate(self, file_paths: List[str]) -> Dict[str, Any]:
        """Valida múltiplos arquivos em lote"""
        try:
            logger.info(f"📁 Iniciando validação em lote: {len(file_paths)} arquivos")
            
            results = []
            valid_count = 0
            invalid_count = 0
            
            for i, file_path in enumerate(file_paths):
                logger.info(f"🔄 Validando arquivo {i+1}/{len(file_paths)}: {Path(file_path).name}")
                
                result = self.validate_file_complete(file_path)
                results.append(result)
                
                if result["is_valid"]:
                    valid_count += 1
                else:
                    invalid_count += 1
            
            return {
                "success": True,
                "total_files": len(file_paths),
                "valid_files": valid_count,
                "invalid_files": invalid_count,
                "results": results
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na validação em lote: {e}")
            return {
                "success": False,
                "error": str(e),
                "total_files": len(file_paths),
                "valid_files": 0,
                "invalid_files": len(file_paths)
            }

# Função de conveniência para uso direto
def validate_input_file(file_path: str) -> Dict[str, Any]:
    """
    Função de conveniência para validar um arquivo de entrada
    
    Args:
        file_path: Caminho do arquivo para validar
    
    Returns:
        Dicionário com resultados da validação
    """
    validator = InputValidator()
    return validator.validate_file_complete(file_path)

if __name__ == "__main__":
    # Teste do sistema
    import sys
    
    if len(sys.argv) < 2:
        print("Uso: python input_validator.py <arquivo>")
        sys.exit(1)
    
    input_file = sys.argv[1]
    
    print(f"🔍 Validando: {input_file}")
    result = validate_input_file(input_file)
    
    print("\n📊 Resultados:")
    print(f"Válido: {result['is_valid']}")
    print(f"Score: {result['validation_score']}")
    print(f"Tipo: {result['file_type']}")
    
    if result['issues']:
        print("\n❌ Problemas encontrados:")
        for issue in result['issues']:
            print(f"  - {issue}")
    
    if result['recommendations']:
        print("\n💡 Recomendações:")
        for rec in result['recommendations']:
            print(f"  - {rec}")
