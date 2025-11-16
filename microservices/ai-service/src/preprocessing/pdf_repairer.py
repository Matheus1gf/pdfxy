"""
Sistema Avançado de Reparo de PDFs Corrompidos
Implementa detecção e correção de problemas de integridade em PDFs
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
import struct
import zlib
import re

logger = logging.getLogger(__name__)

class PDFRepairer:
    """Reparador avançado de PDFs corrompidos"""
    
    def __init__(self):
        # Configurações de reparo
        self.max_repair_attempts = 3
        self.backup_original = True
        self.verbose_logging = True
        
        # Configurações de validação
        self.min_file_size = 1024  # 1KB mínimo
        self.max_file_size = 100 * 1024 * 1024  # 100MB máximo
        
        logger.info("🔧 PDFRepairer inicializado")
    
    def detect_corruption(self, pdf_path: str) -> Dict[str, Any]:
        """Detecta problemas de corrupção no PDF"""
        try:
            logger.info(f"🔍 Analisando PDF para corrupção: {pdf_path}")
            
            corruption_report = {
                "file_path": pdf_path,
                "file_size": os.path.getsize(pdf_path),
                "is_corrupted": False,
                "corruption_types": [],
                "severity": "none",
                "repairable": True,
                "issues_found": [],
                "recommendations": []
            }
            
            # Verificar tamanho do arquivo
            if corruption_report["file_size"] < self.min_file_size:
                corruption_report["corruption_types"].append("file_too_small")
                corruption_report["issues_found"].append("Arquivo muito pequeno (menos de 1KB)")
                corruption_report["severity"] = "critical"
                corruption_report["repairable"] = False
            
            if corruption_report["file_size"] > self.max_file_size:
                corruption_report["corruption_types"].append("file_too_large")
                corruption_report["issues_found"].append("Arquivo muito grande (mais de 100MB)")
                corruption_report["severity"] = "warning"
            
            # Tentar abrir o PDF
            try:
                doc = fitz.open(pdf_path)
                total_pages = len(doc)
                
                # Verificar se consegue carregar todas as páginas
                page_issues = []
                for page_num in range(total_pages):
                    try:
                        page = doc.load_page(page_num)
                        # Tentar renderizar a página
                        pix = page.get_pixmap(matrix=fitz.Matrix(0.1, 0.1))
                        pix = None  # Liberar memória
                    except Exception as e:
                        page_issues.append({
                            "page": page_num + 1,
                            "error": str(e)
                        })
                        corruption_report["corruption_types"].append("page_corruption")
                
                if page_issues:
                    corruption_report["issues_found"].append(f"Problemas em {len(page_issues)} páginas")
                    corruption_report["severity"] = "moderate"
                    corruption_report["repairable"] = True
                
                # Verificar metadados
                metadata = doc.metadata
                if not metadata or len(metadata) == 0:
                    corruption_report["corruption_types"].append("missing_metadata")
                    corruption_report["issues_found"].append("Metadados ausentes ou corrompidos")
                
                # Verificar estrutura do documento
                try:
                    # Tentar acessar informações do documento
                    doc.page_count
                    doc.is_pdf
                except Exception as e:
                    corruption_report["corruption_types"].append("document_structure")
                    corruption_report["issues_found"].append("Estrutura do documento corrompida")
                    corruption_report["severity"] = "severe"
                
                doc.close()
                
            except Exception as e:
                # PDF não pode ser aberto - corrupção severa
                corruption_report["is_corrupted"] = True
                corruption_report["corruption_types"].append("cannot_open")
                corruption_report["issues_found"].append(f"Não é possível abrir o PDF: {str(e)}")
                corruption_report["severity"] = "critical"
                corruption_report["repairable"] = False
            
            # Análise de bytes do arquivo
            try:
                with open(pdf_path, 'rb') as f:
                    content = f.read()
                
                # Verificar assinatura PDF
                if not content.startswith(b'%PDF-'):
                    corruption_report["corruption_types"].append("invalid_signature")
                    corruption_report["issues_found"].append("Assinatura PDF inválida")
                    corruption_report["severity"] = "critical"
                    corruption_report["repairable"] = False
                
                # Verificar EOF marker
                if not content.endswith(b'%%EOF'):
                    corruption_report["corruption_types"].append("missing_eof")
                    corruption_report["issues_found"].append("Marcador EOF ausente")
                    corruption_report["severity"] = "moderate"
                
                # Verificar padrões suspeitos
                if b'\x00\x00\x00\x00' in content:
                    corruption_report["corruption_types"].append("null_bytes")
                    corruption_report["issues_found"].append("Bytes nulos encontrados")
                    corruption_report["severity"] = "moderate"
                
                # Verificar compressão
                if b'/FlateDecode' in content:
                    # Verificar se há problemas com streams comprimidos
                    if content.count(b'/FlateDecode') != content.count(b'endstream'):
                        corruption_report["corruption_types"].append("compression_issue")
                        corruption_report["issues_found"].append("Problemas com streams comprimidos")
                        corruption_report["severity"] = "moderate"
                
            except Exception as e:
                corruption_report["corruption_types"].append("file_read_error")
                corruption_report["issues_found"].append(f"Erro ao ler arquivo: {str(e)}")
                corruption_report["severity"] = "critical"
                corruption_report["repairable"] = False
            
            # Determinar severidade geral
            if not corruption_report["severity"] == "none":
                corruption_report["is_corrupted"] = True
            
            # Gerar recomendações
            if corruption_report["is_corrupted"]:
                if "file_too_small" in corruption_report["corruption_types"]:
                    corruption_report["recommendations"].append("Arquivo muito pequeno - pode estar incompleto")
                elif "cannot_open" in corruption_report["corruption_types"]:
                    corruption_report["recommendations"].append("PDF severamente corrompido - reparo pode não ser possível")
                elif "page_corruption" in corruption_report["corruption_types"]:
                    corruption_report["recommendations"].append("Páginas corrompidas - reparo recomendado")
                elif "missing_eof" in corruption_report["corruption_types"]:
                    corruption_report["recommendations"].append("Marcador EOF ausente - reparo simples")
                else:
                    corruption_report["recommendations"].append("Problemas menores detectados - reparo recomendado")
            
            logger.info(f"📊 Análise de corrupção concluída: {corruption_report['severity']}")
            return corruption_report
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de corrupção: {e}")
            return {
                "file_path": pdf_path,
                "is_corrupted": True,
                "corruption_types": ["analysis_error"],
                "severity": "critical",
                "repairable": False,
                "issues_found": [f"Erro na análise: {str(e)}"],
                "recommendations": ["Erro na análise - verificar arquivo manualmente"]
            }
    
    def repair_basic_corruption(self, pdf_path: str, output_path: str) -> Dict[str, Any]:
        """Repara corrupções básicas no PDF"""
        try:
            logger.info(f"🔧 Reparando corrupção básica: {pdf_path}")
            
            repair_result = {
                "success": False,
                "repair_method": "basic",
                "issues_fixed": [],
                "pages_repaired": 0,
                "original_size": os.path.getsize(pdf_path),
                "repaired_size": 0
            }
            
            # Ler conteúdo do arquivo
            with open(pdf_path, 'rb') as f:
                content = f.read()
            
            # Reparos básicos
            repaired_content = content
            
            # 1. Adicionar EOF se ausente
            if not repaired_content.endswith(b'%%EOF'):
                repaired_content += b'\n%%EOF'
                repair_result["issues_fixed"].append("added_eof_marker")
                logger.info("✅ Marcador EOF adicionado")
            
            # 2. Remover bytes nulos
            if b'\x00' in repaired_content:
                repaired_content = repaired_content.replace(b'\x00', b'')
                repair_result["issues_fixed"].append("removed_null_bytes")
                logger.info("✅ Bytes nulos removidos")
            
            # 3. Corrigir quebras de linha
            repaired_content = repaired_content.replace(b'\r\n', b'\n')
            repaired_content = repaired_content.replace(b'\r', b'\n')
            repair_result["issues_fixed"].append("normalized_line_endings")
            logger.info("✅ Quebras de linha normalizadas")
            
            # Salvar arquivo reparado
            with open(output_path, 'wb') as f:
                f.write(repaired_content)
            
            repair_result["repaired_size"] = os.path.getsize(output_path)
            repair_result["success"] = True
            
            logger.info(f"✅ Reparo básico concluído: {output_path}")
            return repair_result
            
        except Exception as e:
            logger.error(f"❌ Erro no reparo básico: {e}")
            return {
                "success": False,
                "error": str(e),
                "repair_method": "basic"
            }
    
    def repair_page_corruption(self, pdf_path: str, output_path: str) -> Dict[str, Any]:
        """Repara corrupção específica de páginas"""
        try:
            logger.info(f"🔧 Reparando corrupção de páginas: {pdf_path}")
            
            repair_result = {
                "success": False,
                "repair_method": "page_reconstruction",
                "issues_fixed": [],
                "pages_repaired": 0,
                "pages_skipped": 0,
                "original_size": os.path.getsize(pdf_path),
                "repaired_size": 0
            }
            
            # Tentar abrir PDF original
            try:
                doc = fitz.open(pdf_path)
            except Exception as e:
                logger.error(f"❌ Não é possível abrir PDF para reparo de páginas: {e}")
                return {
                    "success": False,
                    "error": f"Não é possível abrir PDF: {str(e)}",
                    "repair_method": "page_reconstruction"
                }
            
            # Criar novo documento
            repaired_doc = fitz.open()
            
            total_pages = len(doc)
            pages_repaired = 0
            pages_skipped = 0
            
            for page_num in range(total_pages):
                try:
                    logger.info(f"🔄 Reparando página {page_num + 1}/{total_pages}")
                    
                    page = doc.load_page(page_num)
                    
                    # Tentar renderizar a página
                    try:
                        # Renderizar com baixa resolução primeiro
                        pix = page.get_pixmap(matrix=fitz.Matrix(0.5, 0.5))
                        
                        # Converter para imagem
                        img_data = pix.tobytes("png")
                        nparr = np.frombuffer(img_data, np.uint8)
                        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                        
                        if img is not None:
                            # Melhorar qualidade da imagem
                            enhanced_img = self.enhance_corrupted_image(img)
                            
                            # Criar nova página no documento reparado
                            new_page = repaired_doc.new_page(
                                width=enhanced_img.shape[1],
                                height=enhanced_img.shape[0]
                            )
                            
                            # Converter imagem para bytes
                            pil_image = Image.fromarray(cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2RGB))
                            temp_buffer = io.BytesIO()
                            pil_image.save(temp_buffer, format="PNG", quality=95)
                            temp_buffer.seek(0)
                            
                            # Inserir imagem na página
                            new_page.insert_image(
                                fitz.Rect(0, 0, enhanced_img.shape[1], enhanced_img.shape[0]),
                                stream=temp_buffer.getvalue()
                            )
                            
                            pages_repaired += 1
                            logger.info(f"✅ Página {page_num + 1} reparada com sucesso")
                        else:
                            pages_skipped += 1
                            logger.warning(f"⚠️ Página {page_num + 1} pulada - imagem inválida")
                    
                    except Exception as e:
                        pages_skipped += 1
                        logger.warning(f"⚠️ Página {page_num + 1} pulada - erro: {e}")
                    
                    pix = None  # Liberar memória
                    
                except Exception as e:
                    pages_skipped += 1
                    logger.warning(f"⚠️ Página {page_num + 1} pulada - erro: {e}")
            
            # Salvar documento reparado
            repaired_doc.save(output_path)
            repaired_doc.close()
            doc.close()
            
            repair_result["success"] = True
            repair_result["pages_repaired"] = pages_repaired
            repair_result["pages_skipped"] = pages_skipped
            repair_result["repaired_size"] = os.path.getsize(output_path)
            repair_result["issues_fixed"].append("reconstructed_corrupted_pages")
            
            logger.info(f"✅ Reparo de páginas concluído: {pages_repaired} reparadas, {pages_skipped} puladas")
            return repair_result
            
        except Exception as e:
            logger.error(f"❌ Erro no reparo de páginas: {e}")
            return {
                "success": False,
                "error": str(e),
                "repair_method": "page_reconstruction"
            }
    
    def enhance_corrupted_image(self, image: np.ndarray) -> np.ndarray:
        """Melhora imagens corrompidas"""
        try:
            enhanced = image.copy()
            
            # Reduzir ruído
            enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
            
            # Melhorar contraste
            lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            # Aplicar CLAHE
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            
            enhanced = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
            
            # Melhorar nitidez
            kernel = np.array([[-1, -1, -1],
                             [-1,  9, -1],
                             [-1, -1, -1]])
            enhanced = cv2.filter2D(enhanced, -1, kernel)
            enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
            
            return enhanced
            
        except Exception as e:
            logger.error(f"❌ Erro na melhoria de imagem: {e}")
            return image
    
    def repair_metadata(self, pdf_path: str, output_path: str) -> Dict[str, Any]:
        """Repara metadados corrompidos"""
        try:
            logger.info(f"🔧 Reparando metadados: {pdf_path}")
            
            repair_result = {
                "success": False,
                "repair_method": "metadata_repair",
                "issues_fixed": [],
                "original_size": os.path.getsize(pdf_path),
                "repaired_size": 0
            }
            
            # Abrir PDF
            doc = fitz.open(pdf_path)
            
            # Definir metadados padrão
            default_metadata = {
                "title": "PDF Reparado",
                "author": "PDFXY Repair System",
                "subject": "Documento reparado automaticamente",
                "creator": "PDFXY",
                "producer": "PDFXY Repair System",
                "creationDate": datetime.now().strftime("D:%Y%m%d%H%M%S"),
                "modDate": datetime.now().strftime("D:%Y%m%d%H%M%S")
            }
            
            # Aplicar metadados
            doc.set_metadata(default_metadata)
            
            # Salvar documento
            doc.save(output_path)
            doc.close()
            
            repair_result["success"] = True
            repair_result["repaired_size"] = os.path.getsize(output_path)
            repair_result["issues_fixed"].append("repaired_metadata")
            
            logger.info("✅ Metadados reparados com sucesso")
            return repair_result
            
        except Exception as e:
            logger.error(f"❌ Erro no reparo de metadados: {e}")
            return {
                "success": False,
                "error": str(e),
                "repair_method": "metadata_repair"
            }
    
    def repair_pdf(self, input_path: str, output_path: str = None) -> Dict[str, Any]:
        """Repara PDF corrompido usando múltiplos métodos"""
        try:
            logger.info(f"🔧 Iniciando reparo de PDF: {input_path}")
            
            if output_path is None:
                input_file = Path(input_path)
                output_path = str(input_file.parent / f"{input_file.stem}_repaired{input_file.suffix}")
            
            # Detectar corrupção
            corruption_report = self.detect_corruption(input_path)
            
            if not corruption_report["is_corrupted"]:
                logger.info("✅ PDF não está corrompido")
                return {
                    "success": True,
                    "message": "PDF não está corrompido",
                    "corruption_report": corruption_report,
                    "repair_method": "none_needed"
                }
            
            if not corruption_report["repairable"]:
                logger.error("❌ PDF não pode ser reparado")
                return {
                    "success": False,
                    "error": "PDF não pode ser reparado",
                    "corruption_report": corruption_report,
                    "repair_method": "not_repairable"
                }
            
            # Tentar diferentes métodos de reparo
            repair_methods = []
            last_error = None
            
            # Método 1: Reparo básico
            try:
                logger.info("🔄 Tentando reparo básico...")
                result = self.repair_basic_corruption(input_path, output_path)
                if result["success"]:
                    repair_methods.append("basic")
                    logger.info("✅ Reparo básico bem-sucedido")
                else:
                    last_error = result.get("error", "Erro desconhecido")
            except Exception as e:
                last_error = str(e)
            
            # Método 2: Reparo de páginas
            try:
                logger.info("🔄 Tentando reparo de páginas...")
                result = self.repair_page_corruption(input_path, output_path)
                if result["success"]:
                    repair_methods.append("page_reconstruction")
                    logger.info("✅ Reparo de páginas bem-sucedido")
                else:
                    last_error = result.get("error", "Erro desconhecido")
            except Exception as e:
                last_error = str(e)
            
            # Método 3: Reparo de metadados
            try:
                logger.info("🔄 Tentando reparo de metadados...")
                result = self.repair_metadata(input_path, output_path)
                if result["success"]:
                    repair_methods.append("metadata_repair")
                    logger.info("✅ Reparo de metadados bem-sucedido")
                else:
                    last_error = result.get("error", "Erro desconhecido")
            except Exception as e:
                last_error = str(e)
            
            # Verificar se algum método funcionou
            if repair_methods:
                # Verificar se o arquivo reparado pode ser aberto
                try:
                    test_doc = fitz.open(output_path)
                    test_pages = len(test_doc)
                    test_doc.close()
                    
                    return {
                        "success": True,
                        "input_path": input_path,
                        "output_path": output_path,
                        "corruption_report": corruption_report,
                        "repair_methods": repair_methods,
                        "issues_fixed": corruption_report["corruption_types"],
                        "pages_repaired": test_pages,
                        "file_size_original": corruption_report["file_size"],
                        "file_size_repaired": os.path.getsize(output_path),
                        "repair_summary": {
                            "corruption_severity": corruption_report["severity"],
                            "repair_methods_used": repair_methods,
                            "issues_found": corruption_report["issues_found"],
                            "recommendations": corruption_report["recommendations"]
                        }
                    }
                except Exception as e:
                    logger.error(f"❌ Arquivo reparado não pode ser aberto: {e}")
                    return {
                        "success": False,
                        "error": f"Arquivo reparado não pode ser aberto: {str(e)}",
                        "corruption_report": corruption_report,
                        "repair_methods": repair_methods
                    }
            else:
                logger.error("❌ Nenhum método de reparo funcionou")
                return {
                    "success": False,
                    "error": f"Nenhum método de reparo funcionou. Último erro: {last_error}",
                    "corruption_report": corruption_report,
                    "repair_methods": []
                }
            
        except Exception as e:
            logger.error(f"❌ Erro no reparo do PDF: {e}")
            return {
                "success": False,
                "error": str(e),
                "input_path": input_path,
                "output_path": output_path
            }
    
    def batch_repair(self, input_files: List[str], output_dir: str) -> Dict[str, Any]:
        """Repara múltiplos PDFs em lote"""
        try:
            logger.info(f"📁 Iniciando reparo em lote: {len(input_files)} arquivos")
            
            results = []
            successful = 0
            failed = 0
            
            for i, input_file in enumerate(input_files):
                logger.info(f"🔄 Processando arquivo {i+1}/{len(input_files)}: {Path(input_file).name}")
                
                # Gerar nome do arquivo de saída
                input_path = Path(input_file)
                output_filename = f"{input_path.stem}_repaired{input_path.suffix}"
                output_path = os.path.join(output_dir, output_filename)
                
                # Reparar PDF
                result = self.repair_pdf(input_file, output_path)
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
            logger.error(f"❌ Erro no reparo em lote: {e}")
            return {
                "success": False,
                "error": str(e),
                "total_files": len(input_files),
                "successful": 0,
                "failed": len(input_files)
            }

# Função de conveniência para uso direto
def repair_pdf(input_path: str, output_path: str = None) -> Dict[str, Any]:
    """
    Função de conveniência para reparar um PDF
    
    Args:
        input_path: Caminho do PDF corrompido
        output_path: Caminho do PDF reparado (opcional)
    
    Returns:
        Dicionário com resultados do reparo
    """
    repairer = PDFRepairer()
    return repairer.repair_pdf(input_path, output_path)

if __name__ == "__main__":
    # Teste do sistema
    import sys
    
    if len(sys.argv) < 2:
        print("Uso: python pdf_repairer.py <arquivo_pdf> [arquivo_saida]")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    print(f"🔧 Reparando: {input_file}")
    result = repair_pdf(input_file, output_file)
    
    print("\n📊 Resultados:")
    print(f"Sucesso: {result['success']}")
    
    if result["success"]:
        print(f"Arquivo original: {result['input_path']}")
        print(f"Arquivo reparado: {result['output_path']}")
        print(f"Métodos de reparo: {', '.join(result['repair_methods'])}")
        print(f"Problemas corrigidos: {', '.join(result['issues_fixed'])}")
        print(f"Páginas reparadas: {result['pages_repaired']}")
    else:
        print(f"Erro: {result.get('error', 'Erro desconhecido')}")
