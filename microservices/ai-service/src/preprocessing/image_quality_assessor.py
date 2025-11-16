"""
Sistema Avançado de Avaliação de Qualidade de Imagem
Implementa múltiplas métricas para avaliação completa da qualidade de imagens e PDFs
"""

import cv2
import numpy as np
import fitz  # PyMuPDF
from PIL import Image, ImageStat
import logging
from typing import Dict, Any, List, Tuple, Optional
import math
from pathlib import Path
import tempfile
import os
from skimage import metrics
from skimage.filters import gaussian
from skimage.restoration import estimate_sigma
import scipy.stats as stats

logger = logging.getLogger(__name__)

class ImageQualityAssessor:
    """Avaliador avançado de qualidade de imagem"""
    
    def __init__(self):
        # Thresholds para avaliação de qualidade
        self.min_resolution = (800, 600)  # Resolução mínima aceitável
        self.min_dpi = 150  # DPI mínimo recomendado
        self.min_contrast = 0.3  # Contraste mínimo (0-1)
        self.max_noise_level = 0.2  # Nível máximo de ruído aceitável
        self.min_sharpness = 100  # Nitidez mínima (Laplacian variance)
        self.min_brightness = 0.2  # Brilho mínimo (0-1)
        self.max_brightness = 0.8  # Brilho máximo (0-1)
        
        logger.info("📊 ImageQualityAssessor inicializado")
    
    def pdf_to_images(self, pdf_path: str) -> List[np.ndarray]:
        """Converte PDF para imagens para análise"""
        try:
            doc = fitz.open(pdf_path)
            images = []
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                # Converter para imagem com alta resolução
                mat = fitz.Matrix(2.0, 2.0)  # 2x zoom para melhor qualidade
                pix = page.get_pixmap(matrix=mat)
                img_data = pix.tobytes("png")
                
                # Converter bytes para OpenCV
                nparr = np.frombuffer(img_data, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                images.append(img)
            
            doc.close()
            logger.info(f"📄 PDF convertido para {len(images)} imagens")
            return images
            
        except Exception as e:
            logger.error(f"❌ Erro na conversão PDF: {e}")
            return []
    
    def assess_resolution(self, image: np.ndarray) -> Dict[str, Any]:
        """Avalia resolução da imagem"""
        try:
            height, width = image.shape[:2]
            total_pixels = height * width
            megapixels = total_pixels / 1_000_000
            
            # Calcular DPI estimado (assumindo tamanho padrão A4)
            # A4 = 210x297mm = 8.27x11.69 inches
            estimated_dpi_x = width / 8.27
            estimated_dpi_y = height / 11.69
            estimated_dpi = min(estimated_dpi_x, estimated_dpi_y)
            
            # Avaliar qualidade da resolução
            resolution_score = min(1.0, estimated_dpi / 300)  # Normalizar para 300 DPI
            is_good_resolution = estimated_dpi >= self.min_dpi
            
            return {
                "width": width,
                "height": height,
                "total_pixels": total_pixels,
                "megapixels": round(megapixels, 2),
                "estimated_dpi": round(estimated_dpi, 1),
                "resolution_score": round(resolution_score, 3),
                "is_good_resolution": is_good_resolution,
                "meets_minimum": width >= self.min_resolution[0] and height >= self.min_resolution[1]
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na avaliação de resolução: {e}")
            return {
                "width": 0,
                "height": 0,
                "total_pixels": 0,
                "megapixels": 0,
                "estimated_dpi": 0,
                "resolution_score": 0,
                "is_good_resolution": False,
                "meets_minimum": False,
                "error": str(e)
            }
    
    def assess_contrast(self, image: np.ndarray) -> Dict[str, Any]:
        """Avalia contraste da imagem"""
        try:
            # Converter para escala de cinza
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()
            
            # Calcular estatísticas de contraste
            mean_intensity = np.mean(gray)
            std_intensity = np.std(gray)
            
            # Contraste RMS (Root Mean Square)
            rms_contrast = np.sqrt(np.mean((gray - mean_intensity) ** 2)) / 255.0
            
            # Contraste de Michelson
            min_intensity = np.min(gray)
            max_intensity = np.max(gray)
            michelson_contrast = (max_intensity - min_intensity) / (max_intensity + min_intensity) if (max_intensity + min_intensity) > 0 else 0
            
            # Contraste baseado em histograma
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            hist_normalized = hist.ravel() / hist.sum()
            
            # Calcular entropia do histograma (medida de distribuição)
            entropy = -np.sum(hist_normalized * np.log2(hist_normalized + 1e-10))
            
            # Score de contraste combinado
            contrast_score = (rms_contrast + michelson_contrast) / 2
            is_good_contrast = contrast_score >= self.min_contrast
            
            return {
                "mean_intensity": round(mean_intensity, 2),
                "std_intensity": round(std_intensity, 2),
                "rms_contrast": round(rms_contrast, 3),
                "michelson_contrast": round(michelson_contrast, 3),
                "contrast_score": round(contrast_score, 3),
                "entropy": round(entropy, 3),
                "is_good_contrast": is_good_contrast,
                "min_intensity": int(min_intensity),
                "max_intensity": int(max_intensity)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na avaliação de contraste: {e}")
            return {
                "mean_intensity": 0,
                "std_intensity": 0,
                "rms_contrast": 0,
                "michelson_contrast": 0,
                "contrast_score": 0,
                "entropy": 0,
                "is_good_contrast": False,
                "error": str(e)
            }
    
    def assess_noise(self, image: np.ndarray) -> Dict[str, Any]:
        """Avalia nível de ruído da imagem"""
        try:
            # Converter para escala de cinza
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()
            
            # Método 1: Estimativa de sigma usando filtro gaussiano
            try:
                sigma_estimate = estimate_sigma(gray)
            except TypeError:
                # Fallback para versões mais antigas do scikit-image
                sigma_estimate = estimate_sigma(gray, multichannel=False)
            
            # Método 2: Análise de variância local
            # Aplicar filtro Laplaciano para detectar bordas
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            local_variance = np.var(laplacian)
            
            # Método 3: Análise de ruído usando diferenças
            # Calcular diferenças entre pixels adjacentes
            diff_h = np.diff(gray, axis=1)
            diff_v = np.diff(gray, axis=0)
            noise_estimate = np.sqrt(np.mean(diff_h**2) + np.mean(diff_v**2))
            
            # Método 4: Análise de frequência (FFT)
            f_transform = np.fft.fft2(gray)
            f_shift = np.fft.fftshift(f_transform)
            magnitude_spectrum = np.log(np.abs(f_shift) + 1)
            
            # Calcular energia em altas frequências (indicativo de ruído)
            h, w = magnitude_spectrum.shape
            center_h, center_w = h // 2, w // 2
            
            # Região central (baixas frequências)
            center_region = magnitude_spectrum[center_h-h//4:center_h+h//4, center_w-w//4:center_w+w//4]
            center_energy = np.mean(center_region)
            
            # Região periférica (altas frequências)
            mask = np.ones((h, w), dtype=bool)
            mask[center_h-h//4:center_h+h//4, center_w-w//4:center_w+w//4] = False
            peripheral_region = magnitude_spectrum[mask]
            peripheral_energy = np.mean(peripheral_region)
            
            # Razão de energia (alta = mais ruído)
            energy_ratio = peripheral_energy / (center_energy + 1e-10)
            
            # Score de ruído combinado
            noise_score = min(1.0, (sigma_estimate / 50.0 + energy_ratio / 2.0) / 2.0)
            is_low_noise = noise_score <= self.max_noise_level
            
            return {
                "sigma_estimate": round(sigma_estimate, 3),
                "local_variance": round(local_variance, 2),
                "noise_estimate": round(noise_estimate, 2),
                "energy_ratio": round(energy_ratio, 3),
                "noise_score": round(noise_score, 3),
                "is_low_noise": is_low_noise,
                "noise_level": "low" if is_low_noise else "high"
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na avaliação de ruído: {e}")
            return {
                "sigma_estimate": 0,
                "local_variance": 0,
                "noise_estimate": 0,
                "energy_ratio": 0,
                "noise_score": 0,
                "is_low_noise": False,
                "noise_level": "unknown",
                "error": str(e)
            }
    
    def assess_sharpness(self, image: np.ndarray) -> Dict[str, Any]:
        """Avalia nitidez da imagem"""
        try:
            # Converter para escala de cinza
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()
            
            # Método 1: Variância do Laplaciano
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            laplacian_variance = np.var(laplacian)
            
            # Método 2: Gradiente Sobel
            sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
            sobel_mean = np.mean(sobel_magnitude)
            
            # Método 3: Gradiente de Roberts
            roberts_x = cv2.filter2D(gray, cv2.CV_64F, np.array([[1, 0], [0, -1]]))
            roberts_y = cv2.filter2D(gray, cv2.CV_64F, np.array([[0, 1], [-1, 0]]))
            roberts_magnitude = np.sqrt(roberts_x**2 + roberts_y**2)
            roberts_mean = np.mean(roberts_magnitude)
            
            # Método 4: Análise de bordas Canny
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / edges.size
            
            # Score de nitidez combinado
            sharpness_score = min(1.0, (laplacian_variance / 1000.0 + sobel_mean / 100.0 + roberts_mean / 50.0) / 3.0)
            is_sharp = laplacian_variance >= self.min_sharpness
            
            return {
                "laplacian_variance": round(laplacian_variance, 2),
                "sobel_mean": round(sobel_mean, 2),
                "roberts_mean": round(roberts_mean, 2),
                "edge_density": round(edge_density, 3),
                "sharpness_score": round(sharpness_score, 3),
                "is_sharp": is_sharp,
                "sharpness_level": "sharp" if is_sharp else "blurry"
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na avaliação de nitidez: {e}")
            return {
                "laplacian_variance": 0,
                "sobel_mean": 0,
                "roberts_mean": 0,
                "edge_density": 0,
                "sharpness_score": 0,
                "is_sharp": False,
                "sharpness_level": "unknown",
                "error": str(e)
            }
    
    def assess_brightness(self, image: np.ndarray) -> Dict[str, Any]:
        """Avalia brilho da imagem"""
        try:
            # Converter para escala de cinza
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()
            
            # Brilho médio
            mean_brightness = np.mean(gray) / 255.0
            
            # Análise de histograma
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            hist_normalized = hist.ravel() / hist.sum()
            
            # Calcular percentis
            cumulative_hist = np.cumsum(hist_normalized)
            percentile_25 = np.argmax(cumulative_hist >= 0.25)
            percentile_50 = np.argmax(cumulative_hist >= 0.50)
            percentile_75 = np.argmax(cumulative_hist >= 0.75)
            
            # Análise de distribuição
            # Imagens muito escuras ou muito claras são problemáticas
            dark_pixels = np.sum(gray < 50) / gray.size
            bright_pixels = np.sum(gray > 200) / gray.size
            
            # Score de brilho
            brightness_score = 1.0 - abs(mean_brightness - 0.5) * 2  # Ideal = 0.5
            is_good_brightness = self.min_brightness <= mean_brightness <= self.max_brightness
            
            return {
                "mean_brightness": round(mean_brightness, 3),
                "percentile_25": int(percentile_25),
                "percentile_50": int(percentile_50),
                "percentile_75": int(percentile_75),
                "dark_pixels_ratio": round(dark_pixels, 3),
                "bright_pixels_ratio": round(bright_pixels, 3),
                "brightness_score": round(brightness_score, 3),
                "is_good_brightness": is_good_brightness,
                "brightness_level": "good" if is_good_brightness else ("too_dark" if mean_brightness < self.min_brightness else "too_bright")
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na avaliação de brilho: {e}")
            return {
                "mean_brightness": 0,
                "percentile_25": 0,
                "percentile_50": 0,
                "percentile_75": 0,
                "dark_pixels_ratio": 0,
                "bright_pixels_ratio": 0,
                "brightness_score": 0,
                "is_good_brightness": False,
                "brightness_level": "unknown",
                "error": str(e)
            }
    
    def assess_color_balance(self, image: np.ndarray) -> Dict[str, Any]:
        """Avalia balanço de cores (apenas para imagens coloridas)"""
        try:
            if len(image.shape) != 3:
                return {
                    "is_color": False,
                    "message": "Imagem em escala de cinza"
                }
            
            # Separar canais
            b, g, r = cv2.split(image)
            
            # Calcular médias por canal
            mean_b = np.mean(b)
            mean_g = np.mean(g)
            mean_r = np.mean(r)
            
            # Calcular desvio padrão por canal
            std_b = np.std(b)
            std_g = np.std(g)
            std_r = np.std(r)
            
            # Análise de dominância de cor
            total_mean = (mean_b + mean_g + mean_r) / 3
            b_ratio = mean_b / total_mean
            g_ratio = mean_g / total_mean
            r_ratio = mean_r / total_mean
            
            # Detectar dominância de cor
            max_ratio = max(b_ratio, g_ratio, r_ratio)
            dominant_channel = "blue" if b_ratio == max_ratio else ("green" if g_ratio == max_ratio else "red")
            
            # Score de balanço (ideal = todos os canais equilibrados)
            balance_score = 1.0 - (abs(b_ratio - 1.0) + abs(g_ratio - 1.0) + abs(r_ratio - 1.0)) / 3.0
            is_balanced = balance_score >= 0.8
            
            return {
                "is_color": True,
                "mean_blue": round(mean_b, 2),
                "mean_green": round(mean_g, 2),
                "mean_red": round(mean_r, 2),
                "std_blue": round(std_b, 2),
                "std_green": round(std_g, 2),
                "std_red": round(std_r, 2),
                "blue_ratio": round(b_ratio, 3),
                "green_ratio": round(g_ratio, 3),
                "red_ratio": round(r_ratio, 3),
                "dominant_channel": dominant_channel,
                "balance_score": round(balance_score, 3),
                "is_balanced": is_balanced
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na avaliação de balanço de cores: {e}")
            return {
                "is_color": False,
                "error": str(e)
            }
    
    def assess_overall_quality(self, image: np.ndarray) -> Dict[str, Any]:
        """Avalia qualidade geral da imagem combinando todas as métricas"""
        try:
            logger.info("📊 Avaliando qualidade geral da imagem")
            
            # Executar todas as avaliações
            resolution = self.assess_resolution(image)
            contrast = self.assess_contrast(image)
            noise = self.assess_noise(image)
            sharpness = self.assess_sharpness(image)
            brightness = self.assess_brightness(image)
            color_balance = self.assess_color_balance(image)
            
            # Calcular score geral
            scores = [
                resolution.get("resolution_score", 0),
                contrast.get("contrast_score", 0),
                1.0 - noise.get("noise_score", 1.0),  # Inverter (menos ruído = melhor)
                sharpness.get("sharpness_score", 0),
                brightness.get("brightness_score", 0)
            ]
            
            # Adicionar score de cor se aplicável
            if color_balance.get("is_color", False):
                scores.append(color_balance.get("balance_score", 0))
            
            overall_score = np.mean(scores)
            
            # Determinar qualidade geral
            if overall_score >= 0.8:
                quality_level = "excellent"
            elif overall_score >= 0.6:
                quality_level = "good"
            elif overall_score >= 0.4:
                quality_level = "fair"
            else:
                quality_level = "poor"
            
            # Identificar problemas principais
            issues = []
            if not resolution.get("is_good_resolution", False):
                issues.append("low_resolution")
            if not contrast.get("is_good_contrast", False):
                issues.append("low_contrast")
            if not noise.get("is_low_noise", False):
                issues.append("high_noise")
            if not sharpness.get("is_sharp", False):
                issues.append("blurry")
            if not brightness.get("is_good_brightness", False):
                issues.append("brightness_issue")
            if color_balance.get("is_color", False) and not color_balance.get("is_balanced", False):
                issues.append("color_imbalance")
            
            return {
                "overall_score": round(overall_score, 3),
                "quality_level": quality_level,
                "is_good_quality": overall_score >= 0.6,
                "issues": issues,
                "recommendations": self._generate_recommendations(issues),
                "detailed_metrics": {
                    "resolution": resolution,
                    "contrast": contrast,
                    "noise": noise,
                    "sharpness": sharpness,
                    "brightness": brightness,
                    "color_balance": color_balance
                }
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na avaliação geral: {e}")
            return {
                "overall_score": 0,
                "quality_level": "unknown",
                "is_good_quality": False,
                "issues": ["assessment_error"],
                "recommendations": ["Erro na avaliação - verificar arquivo"],
                "error": str(e)
            }
    
    def _generate_recommendations(self, issues: List[str]) -> List[str]:
        """Gera recomendações baseadas nos problemas identificados"""
        recommendations = []
        
        if "low_resolution" in issues:
            recommendations.append("Aumentar resolução da imagem (mínimo 150 DPI)")
        
        if "low_contrast" in issues:
            recommendations.append("Melhorar contraste da imagem")
        
        if "high_noise" in issues:
            recommendations.append("Aplicar filtro de redução de ruído")
        
        if "blurry" in issues:
            recommendations.append("Melhorar foco/nitidez da imagem")
        
        if "brightness_issue" in issues:
            recommendations.append("Ajustar brilho da imagem")
        
        if "color_imbalance" in issues:
            recommendations.append("Corrigir balanço de cores")
        
        if not recommendations:
            recommendations.append("Qualidade da imagem está adequada")
        
        return recommendations
    
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF completo para avaliação de qualidade"""
        try:
            logger.info(f"📄 Processando PDF para avaliação de qualidade: {pdf_path}")
            
            # Converter PDF para imagens
            images = self.pdf_to_images(pdf_path)
            
            if not images:
                return {
                    "success": False,
                    "error": "Não foi possível converter PDF para imagens",
                    "pages": []
                }
            
            results = []
            overall_scores = []
            
            for i, image in enumerate(images):
                logger.info(f"📊 Avaliando qualidade da página {i+1}/{len(images)}")
                
                # Avaliar qualidade da página
                quality_result = self.assess_overall_quality(image)
                
                page_result = {
                    "page_number": i + 1,
                    "quality_assessment": quality_result
                }
                
                results.append(page_result)
                overall_scores.append(quality_result.get("overall_score", 0))
            
            # Calcular estatísticas gerais
            avg_score = np.mean(overall_scores)
            min_score = np.min(overall_scores)
            max_score = np.max(overall_scores)
            
            # Contar páginas por nível de qualidade
            quality_counts = {"excellent": 0, "good": 0, "fair": 0, "poor": 0}
            for result in results:
                quality_level = result["quality_assessment"].get("quality_level", "unknown")
                if quality_level in quality_counts:
                    quality_counts[quality_level] += 1
            
            return {
                "success": True,
                "total_pages": len(images),
                "average_quality_score": round(avg_score, 3),
                "min_quality_score": round(min_score, 3),
                "max_quality_score": round(max_score, 3),
                "quality_distribution": quality_counts,
                "pages": results
            }
            
        except Exception as e:
            logger.error(f"❌ Erro no processamento do PDF: {e}")
            return {
                "success": False,
                "error": str(e),
                "pages": []
            }

# Função de conveniência para uso direto
def assess_image_quality(input_path: str) -> Dict[str, Any]:
    """
    Função de conveniência para avaliar qualidade de um arquivo
    
    Args:
        input_path: Caminho do arquivo de entrada (PDF ou imagem)
    
    Returns:
        Dicionário com resultados da avaliação de qualidade
    """
    assessor = ImageQualityAssessor()
    
    # Verificar tipo de arquivo
    file_ext = Path(input_path).suffix.lower()
    
    if file_ext == '.pdf':
        return assessor.process_pdf(input_path)
    
    else:
        # Processar como imagem
        image = cv2.imread(input_path)
        if image is None:
            return {"success": False, "error": "Não foi possível carregar a imagem"}
        
        quality_result = assessor.assess_overall_quality(image)
        
        return {
            "success": True,
            "single_image": True,
            "quality_assessment": quality_result
        }

if __name__ == "__main__":
    # Teste do sistema
    import sys
    
    if len(sys.argv) < 2:
        print("Uso: python image_quality_assessor.py <arquivo_pdf_ou_imagem>")
        sys.exit(1)
    
    input_file = sys.argv[1]
    
    print(f"📊 Avaliando qualidade: {input_file}")
    result = assess_image_quality(input_file)
    
    print("\n📊 Resultados:")
    print(f"Sucesso: {result['success']}")
    
    if result["success"]:
        if "single_image" in result:
            quality = result["quality_assessment"]
            print(f"Score geral: {quality['overall_score']}")
            print(f"Nível de qualidade: {quality['quality_level']}")
            print(f"Problemas: {', '.join(quality.get('issues', []))}")
            print(f"Recomendações: {', '.join(quality.get('recommendations', []))}")
        else:
            print(f"Páginas analisadas: {result['total_pages']}")
            print(f"Score médio: {result['average_quality_score']}")
            print(f"Distribuição: {result['quality_distribution']}")
    else:
        print(f"Erro: {result.get('error', 'Erro desconhecido')}")
