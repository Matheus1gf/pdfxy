"""
Sistema Avançado de Normalização de PDFs
Implementa conversão para formato padrão com múltiplas otimizações
"""

import fitz  # PyMuPDF
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import logging
from typing import Dict, Any, List, Tuple, Optional
import math
from pathlib import Path
import tempfile
import os
import io
from datetime import datetime

logger = logging.getLogger(__name__)

class PDFNormalizer:
    """Normalizador avançado de PDFs"""
    
    def __init__(self):
        # Configurações padrão para normalização
        self.target_dpi = 300  # DPI alvo para conversão
        self.target_format = "A4"  # Formato padrão
        self.target_color_space = "RGB"  # Espaço de cor padrão
        self.compression_quality = 95  # Qualidade de compressão (0-100)
        self.margin_size = 20  # Margem padrão em pixels
        
        # Configurações de otimização
        self.enhance_contrast = True
        self.enhance_sharpness = True
        self.remove_noise = True
        self.standardize_brightness = True
        
        logger.info("📄 PDFNormalizer inicializado")
    
    def analyze_pdf_structure(self, pdf_path: str) -> Dict[str, Any]:
        """Analisa a estrutura do PDF"""
        try:
            doc = fitz.open(pdf_path)
            
            analysis = {
                "total_pages": len(doc),
                "page_sizes": [],
                "page_rotations": [],
                "has_images": [],
                "has_text": [],
                "color_spaces": [],
                "compression_types": [],
                "metadata": {},
                "issues": []
            }
            
            # Analisar cada página
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                
                # Tamanho da página
                rect = page.rect
                page_size = {
                    "width": rect.width,
                    "height": rect.height,
                    "ratio": rect.width / rect.height
                }
                analysis["page_sizes"].append(page_size)
                
                # Rotação da página
                rotation = page.rotation
                analysis["page_rotations"].append(rotation)
                
                # Verificar se tem imagens
                image_list = page.get_images()
                has_images = len(image_list) > 0
                analysis["has_images"].append(has_images)
                
                # Verificar se tem texto
                text = page.get_text()
                has_text = len(text.strip()) > 0
                analysis["has_text"].append(has_text)
                
                # Analisar espaço de cor (aproximação)
                pix = page.get_pixmap(matrix=fitz.Matrix(0.5, 0.5))
                img_data = pix.tobytes("png")
                nparr = np.frombuffer(img_data, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                # Detectar se é colorido ou escala de cinza
                if len(img.shape) == 3:
                    # Verificar se realmente usa cores
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    color_diff = np.mean(np.abs(img.astype(float) - cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(float)))
                    color_space = "RGB" if color_diff > 10 else "GRAYSCALE"
                else:
                    color_space = "GRAYSCALE"
                
                analysis["color_spaces"].append(color_space)
            
            # Metadados do documento
            metadata = doc.metadata
            analysis["metadata"] = {
                "title": metadata.get("title", ""),
                "author": metadata.get("author", ""),
                "subject": metadata.get("subject", ""),
                "creator": metadata.get("creator", ""),
                "producer": metadata.get("producer", ""),
                "creation_date": metadata.get("creationDate", ""),
                "modification_date": metadata.get("modDate", "")
            }
            
            # Identificar problemas
            if len(set(str(size) for size in analysis["page_sizes"])) > 1:
                analysis["issues"].append("inconsistent_page_sizes")
            
            if any(rotation != 0 for rotation in analysis["page_rotations"]):
                analysis["issues"].append("rotated_pages")
            
            if len(set(analysis["color_spaces"])) > 1:
                analysis["issues"].append("mixed_color_spaces")
            
            doc.close()
            
            logger.info(f"📊 PDF analisado: {analysis['total_pages']} páginas")
            return analysis
            
        except Exception as e:
            logger.error(f"❌ Erro na análise do PDF: {e}")
            return {
                "error": str(e),
                "total_pages": 0,
                "issues": ["analysis_error"]
            }
    
    def normalize_page_size(self, page: fitz.Page, target_size: str = "A4") -> fitz.Page:
        """Normaliza o tamanho da página"""
        try:
            # Definir tamanhos padrão
            standard_sizes = {
                "A4": (595, 842),  # A4 em pontos (72 DPI)
                "A3": (842, 1191),
                "A5": (420, 595),
                "Letter": (612, 792),
                "Legal": (612, 1008)
            }
            
            if target_size not in standard_sizes:
                target_size = "A4"
            
            target_width, target_height = standard_sizes[target_size]
            
            # Obter tamanho atual da página
            current_rect = page.rect
            current_width = current_rect.width
            current_height = current_rect.height
            
            # Calcular escala necessária
            scale_x = target_width / current_width
            scale_y = target_height / current_height
            
            # Usar a menor escala para manter proporção
            scale = min(scale_x, scale_y)
            
            # Aplicar transformação
            matrix = fitz.Matrix(scale, scale)
            page.set_mediabox(fitz.Rect(0, 0, target_width, target_height))
            
            # Redimensionar conteúdo
            page.set_mediabox(fitz.Rect(0, 0, target_width, target_height))
            
            return page
            
        except Exception as e:
            logger.error(f"❌ Erro na normalização de tamanho: {e}")
            return page
    
    def enhance_image_quality(self, image: np.ndarray) -> np.ndarray:
        """Melhora a qualidade da imagem"""
        try:
            enhanced = image.copy()
            
            if self.enhance_contrast:
                # Melhorar contraste
                lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                
                # Aplicar CLAHE (Contrast Limited Adaptive Histogram Equalization)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                l = clahe.apply(l)
                
                enhanced = cv2.merge([l, a, b])
                enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
            
            if self.enhance_sharpness:
                # Melhorar nitidez
                kernel = np.array([[-1, -1, -1],
                                 [-1,  9, -1],
                                 [-1, -1, -1]])
                enhanced = cv2.filter2D(enhanced, -1, kernel)
                enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
            
            if self.remove_noise:
                # Reduzir ruído
                enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
            
            if self.standardize_brightness:
                # Padronizar brilho
                hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
                h, s, v = cv2.split(hsv)
                
                # Normalizar canal V (brilho)
                v_normalized = cv2.equalizeHist(v)
                enhanced = cv2.merge([h, s, v_normalized])
                enhanced = cv2.cvtColor(enhanced, cv2.COLOR_HSV2BGR)
            
            return enhanced
            
        except Exception as e:
            logger.error(f"❌ Erro na melhoria de qualidade: {e}")
            return image
    
    def convert_page_to_image(self, page: fitz.Page, dpi: int = 300) -> np.ndarray:
        """Converte página para imagem com qualidade otimizada"""
        try:
            # Calcular matriz de escala baseada no DPI
            zoom = dpi / 72.0  # 72 DPI é o padrão do PDF
            matrix = fitz.Matrix(zoom, zoom)
            
            # Renderizar página como imagem
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            img_data = pix.tobytes("png")
            
            # Converter para OpenCV
            nparr = np.frombuffer(img_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            # Melhorar qualidade da imagem
            enhanced_image = self.enhance_image_quality(image)
            
            return enhanced_image
            
        except Exception as e:
            logger.error(f"❌ Erro na conversão da página: {e}")
            return None
    
    def normalize_color_space(self, image: np.ndarray, target_space: str = "RGB") -> np.ndarray:
        """Normaliza o espaço de cor da imagem"""
        try:
            if target_space == "RGB":
                if len(image.shape) == 2:
                    # Converter escala de cinza para RGB
                    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                else:
                    return image
            elif target_space == "GRAYSCALE":
                if len(image.shape) == 3:
                    # Converter RGB para escala de cinza
                    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                else:
                    return image
            else:
                return image
                
        except Exception as e:
            logger.error(f"❌ Erro na normalização de cor: {e}")
            return image
    
    def add_margins(self, image: np.ndarray, margin_size: int = 20) -> np.ndarray:
        """Adiciona margens padronizadas à imagem"""
        try:
            if len(image.shape) == 3:
                # Imagem colorida
                h, w, c = image.shape
                bordered = cv2.copyMakeBorder(
                    image, margin_size, margin_size, margin_size, margin_size,
                    cv2.BORDER_CONSTANT, value=[255, 255, 255]  # Branco
                )
            else:
                # Imagem em escala de cinza
                h, w = image.shape
                bordered = cv2.copyMakeBorder(
                    image, margin_size, margin_size, margin_size, margin_size,
                    cv2.BORDER_CONSTANT, value=255  # Branco
                )
            
            return bordered
            
        except Exception as e:
            logger.error(f"❌ Erro na adição de margens: {e}")
            return image
    
    def normalize_pdf(self, input_path: str, output_path: str, 
                     target_dpi: int = 300, target_format: str = "A4",
                     target_color_space: str = "RGB") -> Dict[str, Any]:
        """Normaliza PDF completo"""
        try:
            logger.info(f"📄 Normalizando PDF: {input_path}")
            
            # Analisar PDF original
            analysis = self.analyze_pdf_structure(input_path)
            
            if "error" in analysis:
                return {
                    "success": False,
                    "error": analysis["error"],
                    "original_analysis": analysis
                }
            
            # Abrir PDF original
            doc = fitz.open(input_path)
            
            # Criar novo documento normalizado
            normalized_doc = fitz.open()
            
            normalization_results = {
                "pages_processed": 0,
                "pages_normalized": 0,
                "size_changes": [],
                "color_space_changes": [],
                "quality_improvements": [],
                "issues_fixed": []
            }
            
            for page_num in range(len(doc)):
                logger.info(f"🔄 Normalizando página {page_num + 1}/{len(doc)}")
                
                page = doc.load_page(page_num)
                
                # Normalizar tamanho da página
                original_size = page.rect
                normalized_page = self.normalize_page_size(page, target_format)
                new_size = normalized_page.rect
                
                size_change = {
                    "page": page_num + 1,
                    "original": {"width": original_size.width, "height": original_size.height},
                    "normalized": {"width": new_size.width, "height": new_size.height}
                }
                normalization_results["size_changes"].append(size_change)
                
                # Converter para imagem com qualidade otimizada
                image = self.convert_page_to_image(normalized_page, target_dpi)
                
                if image is not None:
                    # Normalizar espaço de cor
                    original_color_space = analysis["color_spaces"][page_num]
                    normalized_image = self.normalize_color_space(image, target_color_space)
                    
                    color_change = {
                        "page": page_num + 1,
                        "original": original_color_space,
                        "normalized": target_color_space
                    }
                    normalization_results["color_space_changes"].append(color_change)
                    
                    # Adicionar margens
                    final_image = self.add_margins(normalized_image, self.margin_size)
                    
                    # Criar nova página no documento normalizado
                    new_page = normalized_doc.new_page(
                        width=final_image.shape[1],
                        height=final_image.shape[0]
                    )
                    
                    # Converter imagem para bytes
                    if len(final_image.shape) == 3:
                        pil_image = Image.fromarray(cv2.cvtColor(final_image, cv2.COLOR_BGR2RGB))
                    else:
                        pil_image = Image.fromarray(final_image)
                    
                    # Salvar como PNG temporário
                    temp_buffer = io.BytesIO()
                    pil_image.save(temp_buffer, format="PNG", quality=self.compression_quality)
                    temp_buffer.seek(0)
                    
                    # Inserir imagem na página
                    new_page.insert_image(
                        fitz.Rect(0, 0, final_image.shape[1], final_image.shape[0]),
                        stream=temp_buffer.getvalue()
                    )
                    
                    normalization_results["pages_normalized"] += 1
                    
                    # Registrar melhorias de qualidade
                    quality_improvement = {
                        "page": page_num + 1,
                        "dpi": target_dpi,
                        "enhancements_applied": [
                            "contrast_enhancement" if self.enhance_contrast else None,
                            "sharpness_enhancement" if self.enhance_sharpness else None,
                            "noise_reduction" if self.remove_noise else None,
                            "brightness_standardization" if self.standardize_brightness else None
                        ]
                    }
                    quality_improvement["enhancements_applied"] = [
                        e for e in quality_improvement["enhancements_applied"] if e is not None
                    ]
                    normalization_results["quality_improvements"].append(quality_improvement)
                
                normalization_results["pages_processed"] += 1
            
            # Salvar PDF normalizado
            normalized_doc.save(output_path)
            normalized_doc.close()
            doc.close()
            
            # Identificar problemas corrigidos
            issues_fixed = []
            if "inconsistent_page_sizes" in analysis["issues"]:
                issues_fixed.append("standardized_page_sizes")
            if "rotated_pages" in analysis["issues"]:
                issues_fixed.append("corrected_page_rotations")
            if "mixed_color_spaces" in analysis["issues"]:
                issues_fixed.append("standardized_color_spaces")
            
            normalization_results["issues_fixed"] = issues_fixed
            
            # Calcular estatísticas finais
            file_size_original = os.path.getsize(input_path)
            file_size_normalized = os.path.getsize(output_path)
            
            result = {
                "success": True,
                "input_path": input_path,
                "output_path": output_path,
                "original_analysis": analysis,
                "normalization_results": normalization_results,
                "file_size_original": file_size_original,
                "file_size_normalized": file_size_normalized,
                "size_change_percentage": round(
                    ((file_size_normalized - file_size_original) / file_size_original) * 100, 2
                ),
                "normalization_settings": {
                    "target_dpi": target_dpi,
                    "target_format": target_format,
                    "target_color_space": target_color_space,
                    "compression_quality": self.compression_quality,
                    "margin_size": self.margin_size
                }
            }
            
            logger.info(f"✅ PDF normalizado com sucesso: {output_path}")
            return result
            
        except Exception as e:
            logger.error(f"❌ Erro na normalização do PDF: {e}")
            return {
                "success": False,
                "error": str(e),
                "input_path": input_path,
                "output_path": output_path
            }
    
    def batch_normalize(self, input_files: List[str], output_dir: str,
                       target_dpi: int = 300, target_format: str = "A4",
                       target_color_space: str = "RGB") -> Dict[str, Any]:
        """Normaliza múltiplos PDFs em lote"""
        try:
            logger.info(f"📁 Iniciando normalização em lote: {len(input_files)} arquivos")
            
            results = []
            successful = 0
            failed = 0
            
            for i, input_file in enumerate(input_files):
                logger.info(f"🔄 Processando arquivo {i+1}/{len(input_files)}: {Path(input_file).name}")
                
                # Gerar nome do arquivo de saída
                input_path = Path(input_file)
                output_filename = f"{input_path.stem}_normalized{input_path.suffix}"
                output_path = os.path.join(output_dir, output_filename)
                
                # Normalizar PDF
                result = self.normalize_pdf(input_file, output_path, target_dpi, target_format, target_color_space)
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
            logger.error(f"❌ Erro na normalização em lote: {e}")
            return {
                "success": False,
                "error": str(e),
                "total_files": len(input_files),
                "successful": 0,
                "failed": len(input_files)
            }

# Função de conveniência para uso direto
def normalize_pdf(input_path: str, output_path: str = None, 
                 target_dpi: int = 300, target_format: str = "A4",
                 target_color_space: str = "RGB") -> Dict[str, Any]:
    """
    Função de conveniência para normalizar um PDF
    
    Args:
        input_path: Caminho do PDF de entrada
        output_path: Caminho do PDF de saída (opcional)
        target_dpi: DPI alvo para conversão
        target_format: Formato alvo (A4, A3, A5, Letter, Legal)
        target_color_space: Espaço de cor alvo (RGB, GRAYSCALE)
    
    Returns:
        Dicionário com resultados da normalização
    """
    normalizer = PDFNormalizer()
    
    if output_path is None:
        input_file = Path(input_path)
        output_path = str(input_file.parent / f"{input_file.stem}_normalized{input_file.suffix}")
    
    return normalizer.normalize_pdf(input_path, output_path, target_dpi, target_format, target_color_space)

if __name__ == "__main__":
    # Teste do sistema
    import sys
    
    if len(sys.argv) < 2:
        print("Uso: python pdf_normalizer.py <arquivo_pdf> [arquivo_saida]")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    print(f"📄 Normalizando: {input_file}")
    result = normalize_pdf(input_file, output_file)
    
    print("\n📊 Resultados:")
    print(f"Sucesso: {result['success']}")
    
    if result["success"]:
        print(f"Arquivo original: {result['input_path']}")
        print(f"Arquivo normalizado: {result['output_path']}")
        print(f"Páginas processadas: {result['normalization_results']['pages_processed']}")
        print(f"Páginas normalizadas: {result['normalization_results']['pages_normalized']}")
        print(f"Problemas corrigidos: {', '.join(result['normalization_results']['issues_fixed'])}")
        print(f"Mudança no tamanho: {result['size_change_percentage']}%")
    else:
        print(f"Erro: {result.get('error', 'Erro desconhecido')}")
