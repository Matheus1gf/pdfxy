"""
Sistema Avançado de Otimização de Imagem para OCR
Implementa técnicas específicas para melhorar a precisão do OCR
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import fitz  # PyMuPDF
import logging
from typing import Dict, Any, List, Tuple, Optional
import math
from pathlib import Path
import tempfile
import os
import io
from datetime import datetime
from pdf2image import convert_from_path
import pytesseract
from skimage import filters, morphology, measure
from skimage.filters import threshold_otsu, threshold_local
from skimage.morphology import disk, opening, closing
from skimage.restoration import denoise_bilateral, denoise_tv_chambolle
from skimage.segmentation import clear_border
from skimage.measure import label, regionprops
from skimage.transform import rotate

logger = logging.getLogger(__name__)

class ImageOCROptimizer:
    """Otimizador avançado de imagens para OCR"""
    
    def __init__(self):
        # Configurações de otimização
        self.target_dpi = 300  # DPI ideal para OCR
        self.min_resolution = 150  # DPI mínimo
        self.max_resolution = 600  # DPI máximo
        
        # Configurações de pré-processamento
        self.denoise_enabled = True
        self.contrast_enhancement = True
        self.binarization_enabled = True
        self.morphology_enabled = True
        self.deskew_enabled = True
        
        # Configurações de binarização
        self.binarization_methods = ['otsu', 'adaptive', 'local', 'sauvola']
        self.adaptive_block_size = 11
        self.adaptive_c = 2
        
        # Configurações de morfologia
        self.kernel_size = 2
        self.iterations = 1
        
        logger.info("🔍 ImageOCROptimizer inicializado")
    
    def analyze_image_for_ocr(self, image: np.ndarray) -> Dict[str, Any]:
        """Analisa imagem para determinar otimizações necessárias para OCR"""
        try:
            logger.info("📊 Analisando imagem para OCR...")
            
            analysis = {
                "resolution": self._get_image_resolution(image),
                "size": image.shape,
                "color_channels": len(image.shape),
                "is_grayscale": len(image.shape) == 2,
                "needs_optimization": False,
                "optimization_suggestions": [],
                "ocr_readiness_score": 0.0
            }
            
            # Analisar resolução
            if analysis["resolution"] < self.min_resolution:
                analysis["optimization_suggestions"].append("increase_resolution")
                analysis["needs_optimization"] = True
            
            if analysis["resolution"] > self.max_resolution:
                analysis["optimization_suggestions"].append("reduce_resolution")
                analysis["needs_optimization"] = True
            
            # Analisar contraste
            contrast_score = self._calculate_contrast_score(image)
            analysis["contrast_score"] = contrast_score
            
            if contrast_score < 0.3:
                analysis["optimization_suggestions"].append("enhance_contrast")
                analysis["needs_optimization"] = True
            
            # Analisar ruído
            noise_score = self._calculate_noise_score(image)
            analysis["noise_score"] = noise_score
            
            if noise_score > 0.1:
                analysis["optimization_suggestions"].append("denoise")
                analysis["needs_optimization"] = True
            
            # Analisar nitidez
            sharpness_score = self._calculate_sharpness_score(image)
            analysis["sharpness_score"] = sharpness_score
            
            if sharpness_score < 0.2:
                analysis["optimization_suggestions"].append("enhance_sharpness")
                analysis["needs_optimization"] = True
            
            # Analisar se precisa de binarização
            if not analysis["is_grayscale"]:
                analysis["optimization_suggestions"].append("convert_to_grayscale")
                analysis["needs_optimization"] = True
            
            # Calcular score de prontidão para OCR
            ocr_score = self._calculate_ocr_readiness_score(analysis)
            analysis["ocr_readiness_score"] = ocr_score
            
            logger.info(f"📊 Análise concluída - Score OCR: {ocr_score:.2f}")
            return analysis
            
        except Exception as e:
            logger.error(f"❌ Erro na análise para OCR: {e}")
            return {
                "error": str(e),
                "needs_optimization": True,
                "optimization_suggestions": ["general_optimization"]
            }
    
    def _get_image_resolution(self, image: np.ndarray) -> float:
        """Estima a resolução da imagem em DPI"""
        try:
            height, width = image.shape[:2]
            # Estimativa baseada no tamanho da imagem
            # Assumindo tamanho padrão de documento
            estimated_dpi = min(width, height) / 8.5  # 8.5 polegadas padrão
            return estimated_dpi
        except:
            return 150.0  # DPI padrão
    
    def _calculate_contrast_score(self, image: np.ndarray) -> float:
        """Calcula score de contraste da imagem"""
        try:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Calcular contraste usando RMS
            mean_intensity = np.mean(gray)
            contrast = np.sqrt(np.mean((gray - mean_intensity) ** 2))
            return min(contrast / 128.0, 1.0)  # Normalizar para 0-1
        except:
            return 0.5
    
    def _calculate_noise_score(self, image: np.ndarray) -> float:
        """Calcula score de ruído da imagem"""
        try:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Usar Laplaciano para detectar ruído
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            noise_score = np.var(laplacian)
            return min(noise_score / 1000.0, 1.0)  # Normalizar
        except:
            return 0.1
    
    def _calculate_sharpness_score(self, image: np.ndarray) -> float:
        """Calcula score de nitidez da imagem"""
        try:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Usar Sobel para detectar bordas
            sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            sharpness = np.sqrt(sobel_x**2 + sobel_y**2)
            return min(np.mean(sharpness) / 100.0, 1.0)  # Normalizar
        except:
            return 0.3
    
    def _calculate_ocr_readiness_score(self, analysis: Dict[str, Any]) -> float:
        """Calcula score geral de prontidão para OCR"""
        try:
            score = 1.0
            
            # Penalizar por resolução inadequada
            if analysis["resolution"] < self.min_resolution or analysis["resolution"] > self.max_resolution:
                score -= 0.3
            
            # Penalizar por baixo contraste
            if analysis.get("contrast_score", 0.5) < 0.3:
                score -= 0.2
            
            # Penalizar por alto ruído
            if analysis.get("noise_score", 0.1) > 0.1:
                score -= 0.2
            
            # Penalizar por baixa nitidez
            if analysis.get("sharpness_score", 0.3) < 0.2:
                score -= 0.2
            
            # Penalizar por não ser escala de cinza
            if not analysis["is_grayscale"]:
                score -= 0.1
            
            return max(score, 0.0)
        except:
            return 0.5
    
    def enhance_resolution(self, image: np.ndarray, target_dpi: int = 300) -> np.ndarray:
        """Melhora a resolução da imagem para OCR"""
        try:
            logger.info(f"📈 Melhorando resolução para {target_dpi} DPI...")
            
            current_dpi = self._get_image_resolution(image)
            scale_factor = target_dpi / current_dpi
            
            if scale_factor > 1.0:
                # Aumentar resolução usando interpolação cúbica
                height, width = image.shape[:2]
                new_height = int(height * scale_factor)
                new_width = int(width * scale_factor)
                
                enhanced = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
                logger.info(f"✅ Resolução aumentada: {image.shape} → {enhanced.shape}")
            else:
                enhanced = image.copy()
                logger.info("✅ Resolução já adequada")
            
            return enhanced
            
        except Exception as e:
            logger.error(f"❌ Erro na melhoria de resolução: {e}")
            return image
    
    def denoise_image(self, image: np.ndarray) -> np.ndarray:
        """Remove ruído da imagem"""
        try:
            logger.info("🔇 Removendo ruído...")
            
            if len(image.shape) == 3:
                # Imagem colorida - usar filtro bilateral
                denoised = cv2.bilateralFilter(image, 9, 75, 75)
            else:
                # Imagem em escala de cinza - usar filtro bilateral
                denoised = cv2.bilateralFilter(image, 9, 75, 75)
            
            logger.info("✅ Ruído removido com sucesso")
            return denoised
            
        except Exception as e:
            logger.error(f"❌ Erro na remoção de ruído: {e}")
            return image
    
    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Melhora o contraste da imagem"""
        try:
            logger.info("📈 Melhorando contraste...")
            
            if len(image.shape) == 3:
                # Imagem colorida - converter para LAB
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                
                # Aplicar CLAHE no canal L
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                l = clahe.apply(l)
                
                enhanced = cv2.merge([l, a, b])
                enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
            else:
                # Imagem em escala de cinza
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                enhanced = clahe.apply(image)
            
            logger.info("✅ Contraste melhorado com sucesso")
            return enhanced
            
        except Exception as e:
            logger.error(f"❌ Erro na melhoria de contraste: {e}")
            return image
    
    def enhance_sharpness(self, image: np.ndarray) -> np.ndarray:
        """Melhora a nitidez da imagem"""
        try:
            logger.info("🔍 Melhorando nitidez...")
            
            # Kernel de nitidez
            kernel = np.array([[-1, -1, -1],
                             [-1,  9, -1],
                             [-1, -1, -1]])
            
            enhanced = cv2.filter2D(image, -1, kernel)
            enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
            
            logger.info("✅ Nitidez melhorada com sucesso")
            return enhanced
            
        except Exception as e:
            logger.error(f"❌ Erro na melhoria de nitidez: {e}")
            return image
    
    def convert_to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Converte imagem para escala de cinza"""
        try:
            logger.info("🎨 Convertendo para escala de cinza...")
            
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                logger.info("✅ Conversão para escala de cinza concluída")
                return gray
            else:
                logger.info("✅ Imagem já está em escala de cinza")
                return image
                
        except Exception as e:
            logger.error(f"❌ Erro na conversão para escala de cinza: {e}")
            return image
    
    def binarize_image(self, image: np.ndarray, method: str = 'otsu') -> np.ndarray:
        """Binariza a imagem usando diferentes métodos"""
        try:
            logger.info(f"⚫ Binarizando imagem usando método: {method}")
            
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()
            
            if method == 'otsu':
                # Método de Otsu
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            elif method == 'adaptive':
                # Threshold adaptativo
                binary = cv2.adaptiveThreshold(
                    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                    self.adaptive_block_size, self.adaptive_c
                )
            elif method == 'local':
                # Threshold local
                binary = threshold_local(gray, block_size=self.adaptive_block_size, offset=self.adaptive_c)
                binary = (gray > binary).astype(np.uint8) * 255
            else:
                # Método padrão (Otsu)
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            logger.info(f"✅ Binarização concluída usando {method}")
            return binary
            
        except Exception as e:
            logger.error(f"❌ Erro na binarização: {e}")
            return image
    
    def apply_morphology(self, image: np.ndarray) -> np.ndarray:
        """Aplica operações morfológicas para limpar a imagem"""
        try:
            logger.info("🧹 Aplicando operações morfológicas...")
            
            # Kernel morfológico
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.kernel_size, self.kernel_size))
            
            # Aplicar abertura para remover ruído
            opened = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel, iterations=self.iterations)
            
            # Aplicar fechamento para conectar componentes
            closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=self.iterations)
            
            logger.info("✅ Operações morfológicas aplicadas")
            return closed
            
        except Exception as e:
            logger.error(f"❌ Erro nas operações morfológicas: {e}")
            return image
    
    def deskew_image(self, image: np.ndarray) -> np.ndarray:
        """Corrige rotação da imagem"""
        try:
            logger.info("🔄 Corrigindo rotação...")
            
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()
            
            # Detectar linhas usando Hough
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
            
            if lines is not None and len(lines) > 0:
                # Calcular ângulo médio das linhas
                angles = []
                for line in lines:
                    rho, theta = line[0]
                    angle = theta - np.pi/2
                    angles.append(angle)
                
                if angles:
                    # Calcular ângulo médio
                    mean_angle = np.mean(angles)
                    
                    # Aplicar rotação se necessário
                    if abs(mean_angle) > 0.1:  # Limiar de 0.1 radianos
                        height, width = image.shape[:2]
                        center = (width // 2, height // 2)
                        
                        # Matriz de rotação
                        rotation_matrix = cv2.getRotationMatrix2D(center, np.degrees(mean_angle), 1.0)
                        
                        # Aplicar rotação
                        deskewed = cv2.warpAffine(image, rotation_matrix, (width, height), 
                                                flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                        
                        logger.info(f"✅ Rotação corrigida: {np.degrees(mean_angle):.2f}°")
                        return deskewed
            
            logger.info("✅ Imagem já está alinhada")
            return image
            
        except Exception as e:
            logger.error(f"❌ Erro na correção de rotação: {e}")
            return image
    
    def optimize_for_ocr(self, image: np.ndarray, 
                        target_dpi: int = 300,
                        binarization_method: str = 'otsu') -> Dict[str, Any]:
        """Otimiza imagem completa para OCR"""
        try:
            logger.info("🔍 Iniciando otimização completa para OCR...")
            
            # Analisar imagem original
            analysis = self.analyze_image_for_ocr(image)
            
            optimized_image = image.copy()
            optimizations_applied = []
            
            # 1. Melhorar resolução se necessário
            if "increase_resolution" in analysis["optimization_suggestions"]:
                optimized_image = self.enhance_resolution(optimized_image, target_dpi)
                optimizations_applied.append("resolution_enhancement")
            
            # 2. Converter para escala de cinza se necessário
            if "convert_to_grayscale" in analysis["optimization_suggestions"]:
                optimized_image = self.convert_to_grayscale(optimized_image)
                optimizations_applied.append("grayscale_conversion")
            
            # 3. Remover ruído se necessário
            if "denoise" in analysis["optimization_suggestions"]:
                optimized_image = self.denoise_image(optimized_image)
                optimizations_applied.append("denoising")
            
            # 4. Melhorar contraste se necessário
            if "enhance_contrast" in analysis["optimization_suggestions"]:
                optimized_image = self.enhance_contrast(optimized_image)
                optimizations_applied.append("contrast_enhancement")
            
            # 5. Melhorar nitidez se necessário
            if "enhance_sharpness" in analysis["optimization_suggestions"]:
                optimized_image = self.enhance_sharpness(optimized_image)
                optimizations_applied.append("sharpness_enhancement")
            
            # 6. Corrigir rotação se habilitado
            if self.deskew_enabled:
                optimized_image = self.deskew_image(optimized_image)
                optimizations_applied.append("deskewing")
            
            # 7. Binarizar se habilitado
            if self.binarization_enabled:
                optimized_image = self.binarize_image(optimized_image, binarization_method)
                optimizations_applied.append(f"binarization_{binarization_method}")
            
            # 8. Aplicar morfologia se habilitado
            if self.morphology_enabled:
                optimized_image = self.apply_morphology(optimized_image)
                optimizations_applied.append("morphology")
            
            # Analisar imagem otimizada
            final_analysis = self.analyze_image_for_ocr(optimized_image)
            
            result = {
                "success": True,
                "original_analysis": analysis,
                "final_analysis": final_analysis,
                "optimizations_applied": optimizations_applied,
                "improvement_score": final_analysis["ocr_readiness_score"] - analysis["ocr_readiness_score"],
                "optimized_image": optimized_image,
                "optimization_settings": {
                    "target_dpi": target_dpi,
                    "binarization_method": binarization_method,
                    "denoise_enabled": self.denoise_enabled,
                    "contrast_enhancement": self.contrast_enhancement,
                    "binarization_enabled": self.binarization_enabled,
                    "morphology_enabled": self.morphology_enabled,
                    "deskew_enabled": self.deskew_enabled
                }
            }
            
            logger.info(f"✅ Otimização concluída - Melhoria: {result['improvement_score']:.2f}")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro na otimização para OCR: {e}")
            return {
                "success": False,
                "error": str(e),
                "original_analysis": analysis if 'analysis' in locals() else {},
                "optimizations_applied": []
            }
    
    def optimize_pdf_for_ocr(self, pdf_path: str, output_path: str = None,
                           target_dpi: int = 300,
                           binarization_method: str = 'otsu') -> Dict[str, Any]:
        """Otimiza PDF completo para OCR"""
        try:
            logger.info(f"📄 Otimizando PDF para OCR: {pdf_path}")
            
            if output_path is None:
                input_file = Path(pdf_path)
                output_path = str(input_file.parent / f"{input_file.stem}_ocr_optimized{input_file.suffix}")
            
            # Abrir PDF
            doc = fitz.open(pdf_path)
            
            # Criar novo documento otimizado
            optimized_doc = fitz.open()
            
            optimization_results = {
                "pages_processed": 0,
                "pages_optimized": 0,
                "optimizations_applied": [],
                "improvement_scores": [],
                "processing_times": []
            }
            
            for page_num in range(len(doc)):
                logger.info(f"🔄 Otimizando página {page_num + 1}/{len(doc)}")
                
                start_time = datetime.now()
                
                page = doc.load_page(page_num)
                
                # Converter página para imagem
                matrix = fitz.Matrix(target_dpi/72, target_dpi/72)
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                img_data = pix.tobytes("png")
                
                # Converter para OpenCV
                nparr = np.frombuffer(img_data, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                # Otimizar imagem para OCR
                optimization_result = self.optimize_for_ocr(image, target_dpi, binarization_method)
                
                if optimization_result["success"]:
                    optimized_image = optimization_result["optimized_image"]
                    
                    # Criar nova página no documento otimizado
                    new_page = optimized_doc.new_page(
                        width=optimized_image.shape[1],
                        height=optimized_image.shape[0]
                    )
                    
                    # Converter imagem para bytes
                    if len(optimized_image.shape) == 3:
                        pil_image = Image.fromarray(cv2.cvtColor(optimized_image, cv2.COLOR_BGR2RGB))
                    else:
                        pil_image = Image.fromarray(optimized_image)
                    
                    # Salvar como PNG temporário
                    temp_buffer = io.BytesIO()
                    pil_image.save(temp_buffer, format="PNG", quality=95)
                    temp_buffer.seek(0)
                    
                    # Inserir imagem na página
                    new_page.insert_image(
                        fitz.Rect(0, 0, optimized_image.shape[1], optimized_image.shape[0]),
                        stream=temp_buffer.getvalue()
                    )
                    
                    optimization_results["pages_optimized"] += 1
                    optimization_results["optimizations_applied"].extend(optimization_result["optimizations_applied"])
                    optimization_results["improvement_scores"].append(optimization_result["improvement_score"])
                
                end_time = datetime.now()
                processing_time = (end_time - start_time).total_seconds()
                optimization_results["processing_times"].append(processing_time)
                optimization_results["pages_processed"] += 1
            
            # Salvar PDF otimizado
            optimized_doc.save(output_path)
            optimized_doc.close()
            doc.close()
            
            # Calcular estatísticas finais
            file_size_original = os.path.getsize(pdf_path)
            file_size_optimized = os.path.getsize(output_path)
            
            result = {
                "success": True,
                "input_path": pdf_path,
                "output_path": output_path,
                "optimization_results": optimization_results,
                "file_size_original": file_size_original,
                "file_size_optimized": file_size_optimized,
                "size_change_percentage": round(
                    ((file_size_optimized - file_size_original) / file_size_original) * 100, 2
                ),
                "average_improvement": np.mean(optimization_results["improvement_scores"]) if optimization_results["improvement_scores"] else 0,
                "average_processing_time": np.mean(optimization_results["processing_times"]) if optimization_results["processing_times"] else 0,
                "optimization_settings": {
                    "target_dpi": target_dpi,
                    "binarization_method": binarization_method
                }
            }
            
            logger.info(f"✅ PDF otimizado para OCR: {output_path}")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro na otimização do PDF: {e}")
            return {
                "success": False,
                "error": str(e),
                "input_path": pdf_path,
                "output_path": output_path
            }
    
    def batch_optimize(self, input_files: List[str], output_dir: str,
                      target_dpi: int = 300,
                      binarization_method: str = 'otsu') -> Dict[str, Any]:
        """Otimiza múltiplos PDFs em lote"""
        try:
            logger.info(f"📁 Iniciando otimização em lote: {len(input_files)} arquivos")
            
            results = []
            successful = 0
            failed = 0
            
            for i, input_file in enumerate(input_files):
                logger.info(f"🔄 Processando arquivo {i+1}/{len(input_files)}: {Path(input_file).name}")
                
                # Gerar nome do arquivo de saída
                input_path = Path(input_file)
                output_filename = f"{input_path.stem}_ocr_optimized{input_path.suffix}"
                output_path = os.path.join(output_dir, output_filename)
                
                # Otimizar PDF
                result = self.optimize_pdf_for_ocr(input_file, output_path, target_dpi, binarization_method)
                results.append(result)
                
                if result["success"]:
                    successful += 1
                else:
                    failed += 1
            
            return {
                "success": True,
                "total_files": len(input_files),
                "successful": successful,
                "failed": failed,
                "results": results,
                "output_directory": output_dir
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na otimização em lote: {e}")
            return {
                "success": False,
                "error": str(e),
                "total_files": len(input_files),
                "successful": 0,
                "failed": len(input_files)
            }

# Função de conveniência para uso direto
def optimize_image_for_ocr(image: np.ndarray, target_dpi: int = 300,
                          binarization_method: str = 'otsu') -> Dict[str, Any]:
    """
    Função de conveniência para otimizar uma imagem para OCR
    
    Args:
        image: Imagem para otimizar
        target_dpi: DPI alvo
        binarization_method: Método de binarização
    
    Returns:
        Dicionário com resultados da otimização
    """
    optimizer = ImageOCROptimizer()
    return optimizer.optimize_for_ocr(image, target_dpi, binarization_method)

def optimize_pdf_for_ocr(input_path: str, output_path: str = None,
                        target_dpi: int = 300,
                        binarization_method: str = 'otsu') -> Dict[str, Any]:
    """
    Função de conveniência para otimizar um PDF para OCR
    
    Args:
        input_path: Caminho do PDF de entrada
        output_path: Caminho do PDF de saída (opcional)
        target_dpi: DPI alvo
        binarization_method: Método de binarização
    
    Returns:
        Dicionário com resultados da otimização
    """
    optimizer = ImageOCROptimizer()
    return optimizer.optimize_pdf_for_ocr(input_path, output_path, target_dpi, binarization_method)

if __name__ == "__main__":
    # Teste do sistema
    import sys
    
    if len(sys.argv) < 2:
        print("Uso: python image_ocr_optimizer.py <arquivo_pdf> [arquivo_saida]")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    print(f"🔍 Otimizando para OCR: {input_file}")
    result = optimize_pdf_for_ocr(input_file, output_file)
    
    print("\n📊 Resultados:")
    print(f"Sucesso: {result['success']}")
    
    if result["success"]:
        print(f"Arquivo original: {result['input_path']}")
        print(f"Arquivo otimizado: {result['output_path']}")
        print(f"Páginas processadas: {result['optimization_results']['pages_processed']}")
        print(f"Páginas otimizadas: {result['optimization_results']['pages_optimized']}")
        print(f"Melhoria média: {result['average_improvement']:.2f}")
        print(f"Tempo médio: {result['average_processing_time']:.2f}s")
    else:
        print(f"Erro: {result.get('error', 'Erro desconhecido')}")
