"""
Sistema Avançado de Otimização de Imagens para OCR
Implementa técnicas especializadas para melhorar a precisão do OCR
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import logging
from typing import Dict, Any, List, Tuple, Optional
import math
from pathlib import Path
import tempfile
import os
import io
from datetime import datetime
import fitz  # PyMuPDF
from pdf2image import convert_from_path
import pytesseract
from skimage import filters, morphology, measure
from skimage.restoration import denoise_tv_chambolle, denoise_bilateral
from skimage.filters import threshold_otsu, threshold_local
from skimage.morphology import disk, opening, closing
from skimage.segmentation import clear_border
from skimage.measure import label, regionprops
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class ImageOptimizer:
    """Otimizador avançado de imagens para OCR"""
    
    def __init__(self):
        # Configurações de otimização
        self.target_dpi = 300  # DPI alvo para OCR
        self.min_resolution = 150  # DPI mínimo
        self.max_resolution = 600  # DPI máximo
        
        # Configurações de pré-processamento
        self.denoise_enabled = True
        self.contrast_enhancement = True
        self.binarization_enabled = True
        self.morphology_enabled = True
        self.deskew_enabled = True
        
        # Configurações de binarização
        self.binarization_method = "adaptive"  # adaptive, otsu, local
        self.adaptive_block_size = 11
        self.adaptive_c = 2
        
        # Configurações de morfologia
        self.morphology_kernel_size = 2
        self.opening_iterations = 1
        self.closing_iterations = 1
        
        logger.info("🔧 ImageOptimizer inicializado")
    
    def analyze_image_for_ocr(self, image: np.ndarray) -> Dict[str, Any]:
        """Analisa imagem para determinar necessidades de otimização para OCR"""
        try:
            logger.info("🔍 Analisando imagem para OCR")
            
            analysis = {
                "image_shape": image.shape,
                "image_type": "color" if len(image.shape) == 3 else "grayscale",
                "resolution_analysis": {},
                "contrast_analysis": {},
                "noise_analysis": {},
                "text_density": {},
                "optimization_recommendations": []
            }
            
            # Converter para escala de cinza se necessário
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()
            
            # Análise de resolução
            height, width = gray.shape
            analysis["resolution_analysis"] = {
                "width": width,
                "height": height,
                "total_pixels": width * height,
                "aspect_ratio": width / height,
                "estimated_dpi": self._estimate_dpi(gray)
            }
            
            # Análise de contraste
            analysis["contrast_analysis"] = self._analyze_contrast(gray)
            
            # Análise de ruído
            analysis["noise_analysis"] = self._analyze_noise(gray)
            
            # Análise de densidade de texto
            analysis["text_density"] = self._analyze_text_density(gray)
            
            # Gerar recomendações
            analysis["optimization_recommendations"] = self._generate_recommendations(analysis)
            
            logger.info(f"📊 Análise concluída: {len(analysis['optimization_recommendations'])} recomendações")
            return analysis
            
        except Exception as e:
            logger.error(f"❌ Erro na análise da imagem: {e}")
            return {
                "error": str(e),
                "image_shape": image.shape if hasattr(image, 'shape') else None,
                "optimization_recommendations": ["error_analysis"]
            }
    
    def _estimate_dpi(self, image: np.ndarray) -> float:
        """Estima DPI da imagem baseado no tamanho e conteúdo"""
        try:
            height, width = image.shape
            
            # Usar análise de frequência para estimar DPI
            # Imagens com texto geralmente têm frequências específicas
            f_transform = np.fft.fft2(image)
            f_shift = np.fft.fftshift(f_transform)
            magnitude_spectrum = np.log(np.abs(f_shift) + 1)
            
            # Calcular densidade de frequências altas (texto)
            high_freq_density = np.sum(magnitude_spectrum > np.mean(magnitude_spectrum) * 2)
            total_pixels = width * height
            
            # Estimativa baseada na densidade de frequências altas
            estimated_dpi = 72 + (high_freq_density / total_pixels) * 300
            
            return min(max(estimated_dpi, 72), 600)
            
        except Exception as e:
            logger.warning(f"⚠️ Erro na estimativa de DPI: {e}")
            return 150  # DPI padrão
    
    def _analyze_contrast(self, image: np.ndarray) -> Dict[str, Any]:
        """Analisa contraste da imagem"""
        try:
            # Calcular métricas de contraste
            mean_intensity = np.mean(image)
            std_intensity = np.std(image)
            
            # Contraste RMS
            rms_contrast = np.sqrt(np.mean((image - mean_intensity) ** 2))
            
            # Contraste Michelson
            min_intensity = np.min(image)
            max_intensity = np.max(image)
            michelson_contrast = (max_intensity - min_intensity) / (max_intensity + min_intensity) if (max_intensity + min_intensity) > 0 else 0
            
            # Análise de histograma
            hist, bins = np.histogram(image, bins=256, range=(0, 256))
            hist_normalized = hist / np.sum(hist)
            
            # Entropia do histograma (medida de distribuição)
            entropy = -np.sum(hist_normalized * np.log2(hist_normalized + 1e-10))
            
            return {
                "mean_intensity": float(mean_intensity),
                "std_intensity": float(std_intensity),
                "rms_contrast": float(rms_contrast),
                "michelson_contrast": float(michelson_contrast),
                "entropy": float(entropy),
                "contrast_level": "low" if michelson_contrast < 0.3 else "medium" if michelson_contrast < 0.6 else "high"
            }
            
        except Exception as e:
            logger.warning(f"⚠️ Erro na análise de contraste: {e}")
            return {"error": str(e)}
    
    def _analyze_noise(self, image: np.ndarray) -> Dict[str, Any]:
        """Analisa ruído na imagem"""
        try:
            # Estimar ruído usando diferenças entre pixels adjacentes
            diff_x = np.abs(np.diff(image, axis=1))
            diff_y = np.abs(np.diff(image, axis=0))
            
            noise_x = np.mean(diff_x)
            noise_y = np.mean(diff_y)
            total_noise = (noise_x + noise_y) / 2
            
            # Análise de frequências espaciais
            f_transform = np.fft.fft2(image)
            f_shift = np.fft.fftshift(f_transform)
            magnitude_spectrum = np.abs(f_shift)
            
            # Calcular energia em diferentes faixas de frequência
            center_y, center_x = image.shape[0] // 2, image.shape[1] // 2
            
            # Frequências baixas (0-25% do centro)
            low_freq_mask = np.zeros_like(magnitude_spectrum)
            low_freq_mask[center_y-25:center_y+25, center_x-25:center_x+25] = 1
            low_freq_energy = np.sum(magnitude_spectrum * low_freq_mask)
            
            # Frequências altas (75-100% das bordas)
            high_freq_mask = np.ones_like(magnitude_spectrum)
            high_freq_mask[center_y-75:center_y+75, center_x-75:center_x+75] = 0
            high_freq_energy = np.sum(magnitude_spectrum * high_freq_mask)
            
            noise_ratio = high_freq_energy / (low_freq_energy + 1e-10)
            
            return {
                "noise_level": float(total_noise),
                "noise_x": float(noise_x),
                "noise_y": float(noise_y),
                "noise_ratio": float(noise_ratio),
                "noise_category": "low" if total_noise < 10 else "medium" if total_noise < 25 else "high"
            }
            
        except Exception as e:
            logger.warning(f"⚠️ Erro na análise de ruído: {e}")
            return {"error": str(e)}
    
    def _analyze_text_density(self, image: np.ndarray) -> Dict[str, Any]:
        """Analisa densidade de texto na imagem"""
        try:
            # Usar detecção de bordas para identificar texto
            edges = cv2.Canny(image, 50, 150)
            
            # Calcular densidade de bordas
            edge_density = np.sum(edges > 0) / (image.shape[0] * image.shape[1])
            
            # Análise de componentes conectados
            num_labels, labels = cv2.connectedComponents(edges)
            
            # Calcular propriedades dos componentes
            component_sizes = []
            for i in range(1, num_labels):
                component_size = np.sum(labels == i)
                if component_size > 10:  # Filtrar componentes muito pequenos
                    component_sizes.append(component_size)
            
            avg_component_size = np.mean(component_sizes) if component_sizes else 0
            num_text_components = len(component_sizes)
            
            # Análise de orientação usando momentos
            orientations = []
            for i in range(1, num_labels):
                component_mask = (labels == i).astype(np.uint8)
                if np.sum(component_mask) > 50:  # Componentes maiores
                    moments = cv2.moments(component_mask)
                    if moments['mu02'] > 0:
                        orientation = 0.5 * np.arctan2(2 * moments['mu11'], moments['mu20'] - moments['mu02'])
                        orientations.append(orientation)
            
            orientation_variance = np.var(orientations) if orientations else 0
            
            return {
                "edge_density": float(edge_density),
                "num_text_components": int(num_text_components),
                "avg_component_size": float(avg_component_size),
                "orientation_variance": float(orientation_variance),
                "text_density": "low" if edge_density < 0.05 else "medium" if edge_density < 0.15 else "high"
            }
            
        except Exception as e:
            logger.warning(f"⚠️ Erro na análise de densidade de texto: {e}")
            return {"error": str(e)}
    
    def _generate_recommendations(self, analysis: Dict[str, Any]) -> List[str]:
        """Gera recomendações de otimização baseadas na análise"""
        recommendations = []
        
        try:
            # Recomendações baseadas na resolução
            if "resolution_analysis" in analysis:
                estimated_dpi = analysis["resolution_analysis"].get("estimated_dpi", 150)
                if estimated_dpi < self.min_resolution:
                    recommendations.append("increase_resolution")
                elif estimated_dpi > self.max_resolution:
                    recommendations.append("decrease_resolution")
            
            # Recomendações baseadas no contraste
            if "contrast_analysis" in analysis:
                contrast_level = analysis["contrast_analysis"].get("contrast_level", "medium")
                if contrast_level == "low":
                    recommendations.append("enhance_contrast")
                elif contrast_level == "high":
                    recommendations.append("reduce_contrast")
            
            # Recomendações baseadas no ruído
            if "noise_analysis" in analysis:
                noise_category = analysis["noise_analysis"].get("noise_category", "medium")
                if noise_category == "high":
                    recommendations.append("denoise")
            
            # Recomendações baseadas na densidade de texto
            if "text_density" in analysis:
                text_density = analysis["text_density"].get("text_density", "medium")
                if text_density == "low":
                    recommendations.append("enhance_text")
                elif text_density == "high":
                    recommendations.append("binarize")
            
            # Recomendações gerais
            recommendations.extend([
                "deskew",
                "morphology_cleanup",
                "adaptive_threshold"
            ])
            
        except Exception as e:
            logger.warning(f"⚠️ Erro na geração de recomendações: {e}")
            recommendations.append("basic_optimization")
        
        return recommendations
    
    def optimize_for_ocr(self, image: np.ndarray, recommendations: List[str] = None) -> Dict[str, Any]:
        """Otimiza imagem para OCR baseado nas recomendações"""
        try:
            logger.info(f"🔧 Otimizando imagem para OCR")
            
            if recommendations is None:
                recommendations = ["basic_optimization"]
            
            optimized_image = image.copy()
            applied_optimizations = []
            
            # Converter para escala de cinza se necessário
            if len(optimized_image.shape) == 3:
                optimized_image = cv2.cvtColor(optimized_image, cv2.COLOR_BGR2GRAY)
                applied_optimizations.append("convert_to_grayscale")
            
            # Aplicar otimizações baseadas nas recomendações
            for recommendation in recommendations:
                try:
                    if recommendation == "increase_resolution":
                        optimized_image = self._increase_resolution(optimized_image)
                        applied_optimizations.append("increase_resolution")
                    
                    elif recommendation == "decrease_resolution":
                        optimized_image = self._decrease_resolution(optimized_image)
                        applied_optimizations.append("decrease_resolution")
                    
                    elif recommendation == "enhance_contrast":
                        optimized_image = self._enhance_contrast(optimized_image)
                        applied_optimizations.append("enhance_contrast")
                    
                    elif recommendation == "reduce_contrast":
                        optimized_image = self._reduce_contrast(optimized_image)
                        applied_optimizations.append("reduce_contrast")
                    
                    elif recommendation == "denoise":
                        optimized_image = self._denoise_image(optimized_image)
                        applied_optimizations.append("denoise")
                    
                    elif recommendation == "enhance_text":
                        optimized_image = self._enhance_text(optimized_image)
                        applied_optimizations.append("enhance_text")
                    
                    elif recommendation == "binarize":
                        optimized_image = self._binarize_image(optimized_image)
                        applied_optimizations.append("binarize")
                    
                    elif recommendation == "deskew":
                        optimized_image = self._deskew_image(optimized_image)
                        applied_optimizations.append("deskew")
                    
                    elif recommendation == "morphology_cleanup":
                        optimized_image = self._morphology_cleanup(optimized_image)
                        applied_optimizations.append("morphology_cleanup")
                    
                    elif recommendation == "adaptive_threshold":
                        optimized_image = self._adaptive_threshold(optimized_image)
                        applied_optimizations.append("adaptive_threshold")
                    
                    elif recommendation == "basic_optimization":
                        optimized_image = self._basic_optimization(optimized_image)
                        applied_optimizations.append("basic_optimization")
                
                except Exception as e:
                    logger.warning(f"⚠️ Erro ao aplicar {recommendation}: {e}")
            
            # Garantir que a imagem está no formato correto
            if len(optimized_image.shape) == 2:
                optimized_image = cv2.cvtColor(optimized_image, cv2.COLOR_GRAY2BGR)
            
            return {
                "success": True,
                "optimized_image": optimized_image,
                "applied_optimizations": applied_optimizations,
                "original_shape": image.shape,
                "optimized_shape": optimized_image.shape
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na otimização: {e}")
            return {
                "success": False,
                "error": str(e),
                "original_image": image
            }
    
    def _increase_resolution(self, image: np.ndarray) -> np.ndarray:
        """Aumenta resolução da imagem"""
        try:
            height, width = image.shape[:2]
            scale_factor = self.target_dpi / 150  # Assumir DPI atual de 150
            
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)
            
            # Usar interpolação cúbica para melhor qualidade
            resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
            
            logger.info(f"✅ Resolução aumentada: {width}x{height} -> {new_width}x{new_height}")
            return resized
            
        except Exception as e:
            logger.warning(f"⚠️ Erro no aumento de resolução: {e}")
            return image
    
    def _decrease_resolution(self, image: np.ndarray) -> np.ndarray:
        """Diminui resolução da imagem"""
        try:
            height, width = image.shape[:2]
            scale_factor = self.target_dpi / 600  # Assumir DPI atual de 600
            
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)
            
            # Usar interpolação de área para melhor qualidade ao reduzir
            resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
            
            logger.info(f"✅ Resolução diminuída: {width}x{height} -> {new_width}x{new_height}")
            return resized
            
        except Exception as e:
            logger.warning(f"⚠️ Erro na diminuição de resolução: {e}")
            return image
    
    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Melhora contraste da imagem"""
        try:
            # Usar CLAHE (Contrast Limited Adaptive Histogram Equalization)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(image)
            
            logger.info("✅ Contraste melhorado com CLAHE")
            return enhanced
            
        except Exception as e:
            logger.warning(f"⚠️ Erro na melhoria de contraste: {e}")
            return image
    
    def _reduce_contrast(self, image: np.ndarray) -> np.ndarray:
        """Reduz contraste da imagem"""
        try:
            # Aplicar equalização de histograma global
            equalized = cv2.equalizeHist(image)
            
            # Misturar com imagem original para reduzir contraste excessivo
            alpha = 0.7  # Peso da imagem equalizada
            reduced = cv2.addWeighted(image, 1-alpha, equalized, alpha, 0)
            
            logger.info("✅ Contraste reduzido")
            return reduced
            
        except Exception as e:
            logger.warning(f"⚠️ Erro na redução de contraste: {e}")
            return image
    
    def _denoise_image(self, image: np.ndarray) -> np.ndarray:
        """Remove ruído da imagem"""
        try:
            # Usar filtro bilateral para preservar bordas
            denoised = cv2.bilateralFilter(image, 9, 75, 75)
            
            logger.info("✅ Ruído removido com filtro bilateral")
            return denoised
            
        except Exception as e:
            logger.warning(f"⚠️ Erro na remoção de ruído: {e}")
            return image
    
    def _enhance_text(self, image: np.ndarray) -> np.ndarray:
        """Melhora texto na imagem"""
        try:
            # Aplicar filtro de nitidez
            kernel = np.array([[-1, -1, -1],
                             [-1,  9, -1],
                             [-1, -1, -1]])
            sharpened = cv2.filter2D(image, -1, kernel)
            sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
            
            # Aplicar filtro de realce de bordas
            edges = cv2.Canny(image, 50, 150)
            enhanced = cv2.addWeighted(image, 0.8, edges, 0.2, 0)
            
            logger.info("✅ Texto melhorado")
            return enhanced
            
        except Exception as e:
            logger.warning(f"⚠️ Erro na melhoria de texto: {e}")
            return image
    
    def _binarize_image(self, image: np.ndarray) -> np.ndarray:
        """Binariza imagem para OCR"""
        try:
            if self.binarization_method == "adaptive":
                # Threshold adaptativo
                binary = cv2.adaptiveThreshold(
                    image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                    cv2.THRESH_BINARY, self.adaptive_block_size, self.adaptive_c
                )
            elif self.binarization_method == "otsu":
                # Threshold de Otsu
                _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            else:
                # Threshold local
                binary = cv2.adaptiveThreshold(
                    image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, 
                    cv2.THRESH_BINARY, self.adaptive_block_size, self.adaptive_c
                )
            
            logger.info(f"✅ Imagem binarizada com método {self.binarization_method}")
            return binary
            
        except Exception as e:
            logger.warning(f"⚠️ Erro na binarização: {e}")
            return image
    
    def _deskew_image(self, image: np.ndarray) -> np.ndarray:
        """Corrige rotação da imagem"""
        try:
            # Detectar linhas usando transformada de Hough
            edges = cv2.Canny(image, 50, 150, apertureSize=3)
            lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
            
            if lines is not None:
                angles = []
                for line in lines:
                    rho, theta = line[0]
                    angle = theta - np.pi/2
                    angles.append(angle)
                
                if angles:
                    # Calcular ângulo médio
                    median_angle = np.median(angles)
                    
                    # Aplicar rotação se ângulo for significativo
                    if abs(median_angle) > 0.1:  # Mais de ~6 graus
                        height, width = image.shape[:2]
                        center = (width // 2, height // 2)
                        
                        # Criar matriz de rotação
                        rotation_matrix = cv2.getRotationMatrix2D(center, np.degrees(median_angle), 1.0)
                        
                        # Aplicar rotação
                        deskewed = cv2.warpAffine(image, rotation_matrix, (width, height), 
                                                flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                        
                        logger.info(f"✅ Rotação corrigida: {np.degrees(median_angle):.2f}°")
                        return deskewed
            
            logger.info("✅ Nenhuma rotação detectada")
            return image
            
        except Exception as e:
            logger.warning(f"⚠️ Erro na correção de rotação: {e}")
            return image
    
    def _morphology_cleanup(self, image: np.ndarray) -> np.ndarray:
        """Limpa imagem usando operações morfológicas"""
        try:
            # Criar kernel morfológico
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, 
                                             (self.morphology_kernel_size, self.morphology_kernel_size))
            
            # Aplicar abertura para remover ruído
            opened = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel, iterations=self.opening_iterations)
            
            # Aplicar fechamento para conectar componentes
            closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=self.closing_iterations)
            
            logger.info("✅ Limpeza morfológica aplicada")
            return closed
            
        except Exception as e:
            logger.warning(f"⚠️ Erro na limpeza morfológica: {e}")
            return image
    
    def _adaptive_threshold(self, image: np.ndarray) -> np.ndarray:
        """Aplica threshold adaptativo"""
        try:
            # Threshold adaptativo com diferentes métodos
            adaptive_mean = cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2
            )
            
            adaptive_gaussian = cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )
            
            # Combinar resultados
            combined = cv2.addWeighted(adaptive_mean, 0.5, adaptive_gaussian, 0.5, 0)
            
            logger.info("✅ Threshold adaptativo aplicado")
            return combined
            
        except Exception as e:
            logger.warning(f"⚠️ Erro no threshold adaptativo: {e}")
            return image
    
    def _basic_optimization(self, image: np.ndarray) -> np.ndarray:
        """Aplica otimizações básicas"""
        try:
            optimized = image.copy()
            
            # Melhorar contraste
            if self.contrast_enhancement:
                optimized = self._enhance_contrast(optimized)
            
            # Remover ruído
            if self.denoise_enabled:
                optimized = self._denoise_image(optimized)
            
            # Aplicar threshold adaptativo
            if self.binarization_enabled:
                optimized = self._adaptive_threshold(optimized)
            
            # Limpeza morfológica
            if self.morphology_enabled:
                optimized = self._morphology_cleanup(optimized)
            
            logger.info("✅ Otimizações básicas aplicadas")
            return optimized
            
        except Exception as e:
            logger.warning(f"⚠️ Erro nas otimizações básicas: {e}")
            return image
    
    def optimize_pdf_for_ocr(self, pdf_path: str, output_path: str = None) -> Dict[str, Any]:
        """Otimiza PDF completo para OCR"""
        try:
            logger.info(f"🔧 Otimizando PDF para OCR: {pdf_path}")
            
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
                "ocr_readiness_scores": []
            }
            
            for page_num in range(len(doc)):
                logger.info(f"🔄 Otimizando página {page_num + 1}/{len(doc)}")
                
                page = doc.load_page(page_num)
                
                # Converter página para imagem
                pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))  # 2x zoom para melhor qualidade
                img_data = pix.tobytes("png")
                
                # Converter para OpenCV
                nparr = np.frombuffer(img_data, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if image is not None:
                    # Analisar imagem para OCR
                    analysis = self.analyze_image_for_ocr(image)
                    
                    # Otimizar imagem
                    optimization_result = self.optimize_for_ocr(image, analysis.get("optimization_recommendations", []))
                    
                    if optimization_result["success"]:
                        optimized_image = optimization_result["optimized_image"]
                        
                        # Converter imagem otimizada para bytes
                        if len(optimized_image.shape) == 3:
                            pil_image = Image.fromarray(cv2.cvtColor(optimized_image, cv2.COLOR_BGR2RGB))
                        else:
                            pil_image = Image.fromarray(optimized_image)
                        
                        # Salvar como PNG temporário
                        temp_buffer = io.BytesIO()
                        pil_image.save(temp_buffer, format="PNG", quality=95)
                        temp_buffer.seek(0)
                        
                        # Criar nova página no documento otimizado
                        new_page = optimized_doc.new_page(
                            width=optimized_image.shape[1],
                            height=optimized_image.shape[0]
                        )
                        
                        # Inserir imagem otimizada na página
                        new_page.insert_image(
                            fitz.Rect(0, 0, optimized_image.shape[1], optimized_image.shape[0]),
                            stream=temp_buffer.getvalue()
                        )
                        
                        optimization_results["pages_optimized"] += 1
                        optimization_results["optimizations_applied"].extend(optimization_result["applied_optimizations"])
                        
                        # Calcular score de prontidão para OCR
                        ocr_score = self._calculate_ocr_readiness_score(optimized_image)
                        optimization_results["ocr_readiness_scores"].append({
                            "page": page_num + 1,
                            "score": ocr_score
                        })
                
                optimization_results["pages_processed"] += 1
                pix = None  # Liberar memória
            
            # Salvar PDF otimizado
            optimized_doc.save(output_path)
            optimized_doc.close()
            doc.close()
            
            # Calcular estatísticas finais
            file_size_original = os.path.getsize(pdf_path)
            file_size_optimized = os.path.getsize(output_path)
            
            avg_ocr_score = np.mean([score["score"] for score in optimization_results["ocr_readiness_scores"]])
            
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
                "average_ocr_readiness_score": float(avg_ocr_score),
                "optimization_settings": {
                    "target_dpi": self.target_dpi,
                    "binarization_method": self.binarization_method,
                    "morphology_enabled": self.morphology_enabled,
                    "denoise_enabled": self.denoise_enabled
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
    
    def _calculate_ocr_readiness_score(self, image: np.ndarray) -> float:
        """Calcula score de prontidão para OCR"""
        try:
            # Converter para escala de cinza se necessário
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()
            
            score = 0.0
            
            # Score baseado na resolução
            height, width = gray.shape
            resolution_score = min(width * height / (1000 * 1000), 1.0)  # Normalizar para 1MP
            score += resolution_score * 0.3
            
            # Score baseado no contraste
            contrast = np.std(gray) / 255.0
            score += contrast * 0.3
            
            # Score baseado na nitidez (usando Laplaciano)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            sharpness_score = min(laplacian_var / 1000, 1.0)
            score += sharpness_score * 0.2
            
            # Score baseado na binarização
            if len(np.unique(gray)) == 2:  # Imagem binarizada
                score += 0.2
            
            return min(score, 1.0)
            
        except Exception as e:
            logger.warning(f"⚠️ Erro no cálculo do score OCR: {e}")
            return 0.5  # Score padrão
    
    def batch_optimize(self, input_files: List[str], output_dir: str) -> Dict[str, Any]:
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
                result = self.optimize_pdf_for_ocr(input_file, output_path)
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
def optimize_image_for_ocr(image: np.ndarray, recommendations: List[str] = None) -> Dict[str, Any]:
    """
    Função de conveniência para otimizar uma imagem para OCR
    
    Args:
        image: Imagem como array numpy
        recommendations: Lista de recomendações de otimização
    
    Returns:
        Dicionário com resultados da otimização
    """
    optimizer = ImageOptimizer()
    return optimizer.optimize_for_ocr(image, recommendations)

def optimize_pdf_for_ocr(input_path: str, output_path: str = None) -> Dict[str, Any]:
    """
    Função de conveniência para otimizar um PDF para OCR
    
    Args:
        input_path: Caminho do PDF de entrada
        output_path: Caminho do PDF de saída (opcional)
    
    Returns:
        Dicionário com resultados da otimização
    """
    optimizer = ImageOptimizer()
    return optimizer.optimize_pdf_for_ocr(input_path, output_path)

if __name__ == "__main__":
    # Teste do sistema
    import sys
    
    if len(sys.argv) < 2:
        print("Uso: python image_optimizer.py <arquivo_pdf> [arquivo_saida]")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    print(f"🔧 Otimizando para OCR: {input_file}")
    result = optimize_pdf_for_ocr(input_file, output_file)
    
    print("\n📊 Resultados:")
    print(f"Sucesso: {result['success']}")
    
    if result["success"]:
        print(f"Arquivo original: {result['input_path']}")
        print(f"Arquivo otimizado: {result['output_path']}")
        print(f"Páginas processadas: {result['optimization_results']['pages_processed']}")
        print(f"Páginas otimizadas: {result['optimization_results']['pages_optimized']}")
        print(f"Score médio OCR: {result['average_ocr_readiness_score']:.2f}")
        print(f"Mudança no tamanho: {result['size_change_percentage']}%")
    else:
        print(f"Erro: {result.get('error', 'Erro desconhecido')}")
