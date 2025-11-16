"""
Sistema Avançado de Detecção e Correção de Rotação (Skew Detection)
Implementa múltiplos algoritmos para detecção precisa de rotação em documentos
"""

import cv2
import numpy as np
import fitz  # PyMuPDF
from PIL import Image
import logging
from typing import Dict, Any, List, Tuple, Optional
import math
from pathlib import Path
import tempfile
import os

logger = logging.getLogger(__name__)

class SkewDetector:
    """Detector avançado de rotação (skew) em documentos"""
    
    def __init__(self):
        self.min_angle = -45.0  # Ângulo mínimo para detecção
        self.max_angle = 45.0   # Ângulo máximo para detecção
        self.angle_precision = 0.1  # Precisão em graus
        self.min_confidence = 0.7   # Confiança mínima para correção
        
        logger.info("🔍 SkewDetector inicializado")
    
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
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Pré-processa imagem para melhor detecção de skew"""
        try:
            # Converter para escala de cinza
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()
            
            # Aplicar filtro gaussiano para reduzir ruído
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # Aplicar threshold adaptativo
            thresh = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 11, 2
            )
            
            # Morfologia para limpar a imagem
            kernel = np.ones((3, 3), np.uint8)
            cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            
            return cleaned
            
        except Exception as e:
            logger.error(f"❌ Erro no pré-processamento: {e}")
            return image
    
    def detect_skew_hough_lines(self, image: np.ndarray) -> Tuple[float, float]:
        """Detecta skew usando transformada de Hough"""
        try:
            # Detectar bordas
            edges = cv2.Canny(image, 50, 150, apertureSize=3)
            
            # Detectar linhas usando Hough
            lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
            
            if lines is None:
                return 0.0, 0.0
            
            angles = []
            for line in lines:
                rho, theta = line[0]
                angle = math.degrees(theta) - 90
                
                # Normalizar ângulo para -45 a +45 graus
                if angle > 45:
                    angle -= 90
                elif angle < -45:
                    angle += 90
                
                angles.append(angle)
            
            if not angles:
                return 0.0, 0.0
            
            # Calcular ângulo médio e desvio padrão
            mean_angle = np.mean(angles)
            std_angle = np.std(angles)
            
            # Filtrar outliers (ângulos muito diferentes da média)
            filtered_angles = [a for a in angles if abs(a - mean_angle) < 2 * std_angle]
            
            if filtered_angles:
                final_angle = np.mean(filtered_angles)
                confidence = min(1.0, len(filtered_angles) / len(angles))
            else:
                final_angle = mean_angle
                confidence = 0.5
            
            return final_angle, confidence
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção Hough: {e}")
            return 0.0, 0.0
    
    def detect_skew_projection_profile(self, image: np.ndarray) -> Tuple[float, float]:
        """Detecta skew usando análise de perfil de projeção"""
        try:
            best_angle = 0.0
            best_variance = 0.0
            
            # Testar diferentes ângulos
            angles_to_test = np.arange(self.min_angle, self.max_angle + 0.5, 0.5)
            
            for angle in angles_to_test:
                # Rotacionar imagem
                h, w = image.shape
                center = (w // 2, h // 2)
                rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(image, rotation_matrix, (w, h))
                
                # Calcular projeção horizontal
                horizontal_projection = np.sum(rotated, axis=1)
                
                # Calcular variância da projeção
                variance = np.var(horizontal_projection)
                
                if variance > best_variance:
                    best_variance = variance
                    best_angle = angle
            
            # Calcular confiança baseada na diferença de variância
            confidence = min(1.0, best_variance / 1000000)  # Normalizar
            
            return best_angle, confidence
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção por projeção: {e}")
            return 0.0, 0.0
    
    def detect_skew_contours(self, image: np.ndarray) -> Tuple[float, float]:
        """Detecta skew usando análise de contornos"""
        try:
            # Encontrar contornos
            contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return 0.0, 0.0
            
            angles = []
            areas = []
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 100:  # Filtrar contornos muito pequenos
                    continue
                
                # Ajustar retângulo mínimo
                rect = cv2.minAreaRect(contour)
                angle = rect[2]
                
                # Normalizar ângulo
                if angle < -45:
                    angle += 90
                elif angle > 45:
                    angle -= 90
                
                angles.append(angle)
                areas.append(area)
            
            if not angles:
                return 0.0, 0.0
            
            # Calcular ângulo ponderado por área
            total_area = sum(areas)
            weighted_angle = sum(angle * area for angle, area in zip(angles, areas)) / total_area
            
            # Calcular confiança baseada no número de contornos válidos
            confidence = min(1.0, len(angles) / 50)  # Normalizar
            
            return weighted_angle, confidence
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção por contornos: {e}")
            return 0.0, 0.0
    
    def detect_skew_combined(self, image: np.ndarray) -> Dict[str, Any]:
        """Combina múltiplos métodos para detecção robusta de skew"""
        try:
            # Pré-processar imagem
            processed = self.preprocess_image(image)
            
            # Aplicar diferentes métodos
            hough_angle, hough_conf = self.detect_skew_hough_lines(processed)
            proj_angle, proj_conf = self.detect_skew_projection_profile(processed)
            cont_angle, cont_conf = self.detect_skew_contours(processed)
            
            # Resultados dos métodos
            methods = {
                "hough_lines": {"angle": hough_angle, "confidence": hough_conf},
                "projection_profile": {"angle": proj_angle, "confidence": proj_conf},
                "contours": {"angle": cont_angle, "confidence": cont_conf}
            }
            
            # Calcular ângulo final ponderado por confiança
            total_weight = 0
            weighted_angle = 0
            
            for method, result in methods.items():
                if result["confidence"] > 0.1:  # Ignorar métodos com baixa confiança
                    weight = result["confidence"]
                    weighted_angle += result["angle"] * weight
                    total_weight += weight
            
            if total_weight > 0:
                final_angle = weighted_angle / total_weight
                final_confidence = min(1.0, total_weight / 3.0)  # Normalizar
            else:
                final_angle = 0.0
                final_confidence = 0.0
            
            # Determinar se precisa de correção
            needs_correction = abs(final_angle) > 0.5 and final_confidence > self.min_confidence
            
            return {
                "final_angle": round(final_angle, 2),
                "final_confidence": round(final_confidence, 3),
                "needs_correction": needs_correction,
                "methods": methods,
                "threshold": self.min_confidence
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção combinada: {e}")
            return {
                "final_angle": 0.0,
                "final_confidence": 0.0,
                "needs_correction": False,
                "error": str(e)
            }
    
    def correct_skew(self, image: np.ndarray, angle: float) -> np.ndarray:
        """Corrige rotação da imagem"""
        try:
            if abs(angle) < 0.1:  # Não corrigir se ângulo muito pequeno
                return image
            
            h, w = image.shape[:2]
            center = (w // 2, h // 2)
            
            # Criar matriz de rotação
            rotation_matrix = cv2.getRotationMatrix2D(center, -angle, 1.0)
            
            # Calcular novas dimensões para evitar corte
            cos_val = abs(rotation_matrix[0, 0])
            sin_val = abs(rotation_matrix[0, 1])
            new_w = int((h * sin_val) + (w * cos_val))
            new_h = int((h * cos_val) + (w * sin_val))
            
            # Ajustar matriz de rotação para o centro da nova imagem
            rotation_matrix[0, 2] += (new_w / 2) - center[0]
            rotation_matrix[1, 2] += (new_h / 2) - center[1]
            
            # Aplicar rotação
            corrected = cv2.warpAffine(image, rotation_matrix, (new_w, new_h), 
                                     flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            
            logger.info(f"🔄 Imagem corrigida: ângulo {angle:.2f}°")
            return corrected
            
        except Exception as e:
            logger.error(f"❌ Erro na correção de skew: {e}")
            return image
    
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """Processa PDF completo para detecção e correção de skew"""
        try:
            logger.info(f"📄 Processando PDF para skew: {pdf_path}")
            
            # Converter PDF para imagens
            images = self.pdf_to_images(pdf_path)
            
            if not images:
                return {
                    "success": False,
                    "error": "Não foi possível converter PDF para imagens",
                    "pages": []
                }
            
            results = []
            corrected_images = []
            
            for i, image in enumerate(images):
                logger.info(f"🔍 Analisando página {i+1}/{len(images)}")
                
                # Detectar skew
                skew_result = self.detect_skew_combined(image)
                
                # Corrigir se necessário
                corrected_image = None
                if skew_result["needs_correction"]:
                    corrected_image = self.correct_skew(image, skew_result["final_angle"])
                    corrected_images.append(corrected_image)
                else:
                    corrected_images.append(image)
                
                page_result = {
                    "page_number": i + 1,
                    "skew_detection": skew_result,
                    "corrected": skew_result["needs_correction"]
                }
                
                results.append(page_result)
            
            # Calcular estatísticas gerais
            total_pages = len(images)
            pages_needing_correction = sum(1 for r in results if r["corrected"])
            avg_angle = np.mean([r["skew_detection"]["final_angle"] for r in results])
            avg_confidence = np.mean([r["skew_detection"]["final_confidence"] for r in results])
            
            return {
                "success": True,
                "total_pages": total_pages,
                "pages_needing_correction": pages_needing_correction,
                "average_angle": round(avg_angle, 2),
                "average_confidence": round(avg_confidence, 3),
                "pages": results,
                "corrected_images": corrected_images
            }
            
        except Exception as e:
            logger.error(f"❌ Erro no processamento do PDF: {e}")
            return {
                "success": False,
                "error": str(e),
                "pages": []
            }
    
    def save_corrected_pdf(self, corrected_images: List[np.ndarray], output_path: str) -> bool:
        """Salva imagens corrigidas como PDF"""
        try:
            if not corrected_images:
                return False
            
            # Criar novo documento PDF
            doc = fitz.open()
            
            for i, image in enumerate(corrected_images):
                # Converter OpenCV para PIL
                if len(image.shape) == 3:
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                else:
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                
                pil_image = Image.fromarray(image_rgb)
                
                # Converter PIL para bytes
                img_bytes = pil_image.tobytes("png")
                
                # Criar página no PDF
                page = doc.new_page(width=pil_image.width, height=pil_image.height)
                page.insert_image(fitz.Rect(0, 0, pil_image.width, pil_image.height), 
                                stream=img_bytes)
            
            # Salvar PDF
            doc.save(output_path)
            doc.close()
            
            logger.info(f"💾 PDF corrigido salvo: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Erro ao salvar PDF corrigido: {e}")
            return False

# Função de conveniência para uso direto
def detect_and_correct_skew(input_path: str, output_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Função de conveniência para detectar e corrigir skew em um arquivo
    
    Args:
        input_path: Caminho do arquivo de entrada (PDF ou imagem)
        output_path: Caminho do arquivo de saída (opcional)
    
    Returns:
        Dicionário com resultados da detecção e correção
    """
    detector = SkewDetector()
    
    # Verificar tipo de arquivo
    file_ext = Path(input_path).suffix.lower()
    
    if file_ext == '.pdf':
        result = detector.process_pdf(input_path)
        
        # Salvar PDF corrigido se especificado
        if output_path and result["success"] and result["corrected_images"]:
            detector.save_corrected_pdf(result["corrected_images"], output_path)
            result["output_path"] = output_path
        
        return result
    
    else:
        # Processar como imagem
        image = cv2.imread(input_path)
        if image is None:
            return {"success": False, "error": "Não foi possível carregar a imagem"}
        
        skew_result = detector.detect_skew_combined(image)
        
        if skew_result["needs_correction"]:
            corrected_image = detector.correct_skew(image, skew_result["final_angle"])
            
            if output_path:
                cv2.imwrite(output_path, corrected_image)
                skew_result["output_path"] = output_path
            
            skew_result["corrected_image"] = corrected_image
        
        return {
            "success": True,
            "single_image": True,
            "skew_detection": skew_result
        }

if __name__ == "__main__":
    # Teste do sistema
    import sys
    
    if len(sys.argv) < 2:
        print("Uso: python skew_detector.py <arquivo_pdf> [arquivo_saida]")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    print(f"🔍 Analisando: {input_file}")
    result = detect_and_correct_skew(input_file, output_file)
    
    print("\n📊 Resultados:")
    print(f"Sucesso: {result['success']}")
    
    if result["success"]:
        if "single_image" in result:
            skew = result["skew_detection"]
            print(f"Ângulo detectado: {skew['final_angle']}°")
            print(f"Confiança: {skew['final_confidence']}")
            print(f"Precisa correção: {skew['needs_correction']}")
        else:
            print(f"Páginas analisadas: {result['total_pages']}")
            print(f"Páginas corrigidas: {result['pages_needing_correction']}")
            print(f"Ângulo médio: {result['average_angle']}°")
            print(f"Confiança média: {result['average_confidence']}")
    else:
        print(f"Erro: {result.get('error', 'Erro desconhecido')}")
