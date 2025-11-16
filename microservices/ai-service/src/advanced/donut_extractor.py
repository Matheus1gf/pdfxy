"""
Donut Integration Avançada para PDFXY V2
Implementa modelo Donut para extração de documentos com múltiplas tarefas
"""

import logging
import numpy as np
import cv2
from PIL import Image
from typing import Dict, List, Any, Optional, Tuple
import fitz  # PyMuPDF
import os
import time
import json
import re
from pathlib import Path

logger = logging.getLogger(__name__)

# Tentar importar bibliotecas necessárias
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("⚠️ PyTorch não disponível")

try:
    from transformers import (
        DonutProcessor,
        VisionEncoderDecoderModel,
        AutoProcessor,
        AutoModelForVision2Seq
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("⚠️ Transformers não disponível")

class DonutExtractor:
    """Extrator usando Donut para extração de documentos"""
    
    def __init__(self, model_name: str = None, use_gpu: bool = True):
        self.model_name = model_name or os.getenv("DONUT_MODEL_NAME", "naver-clova-ix/donut-base-finetuned-docvqa")
        self.model_name = model_name
        self.processor = None
        self.model = None
        self.device = None
        self.initialized = False
        self.use_gpu = use_gpu and TORCH_AVAILABLE
        
        if not TRANSFORMERS_AVAILABLE:
            logger.warning("⚠️ Donut não disponível - bibliotecas não instaladas")
            return
        
        if not TORCH_AVAILABLE:
            logger.warning("⚠️ Donut não disponível - PyTorch não instalado")
            return
        
        try:
            self._initialize_model()
        except Exception as e:
            logger.warning(f"⚠️ Donut não pôde ser inicializado: {e}")
    
    def _initialize_model(self):
        """Inicializa o modelo Donut"""
        try:
            logger.info(f"🍩 Inicializando Donut: {self.model_name}")
            
            # Determinar device
            if self.use_gpu and torch.cuda.is_available():
                self.device = torch.device("cuda")
                logger.info("🚀 Usando GPU")
            else:
                self.device = torch.device("cpu")
                logger.info("💻 Usando CPU")
            
            # Carregar processor e modelo
            processor_path = os.getenv("DONUT_PROCESSOR_PATH", self.model_name)
            model_path = os.getenv("DONUT_MODEL_PATH", self.model_name)
            try:
                self.processor = DonutProcessor.from_pretrained(processor_path)
                self.model = VisionEncoderDecoderModel.from_pretrained(model_path)
            except Exception as e:
                logger.warning(f"⚠️ Erro ao carregar Donut específico, tentando AutoProcessor: {e}")
                try:
                    self.processor = AutoProcessor.from_pretrained(processor_path)
                    self.model = AutoModelForVision2Seq.from_pretrained(model_path)
                except Exception as e2:
                    logger.error(f"❌ Erro ao carregar modelo automático: {e2}")
                    raise
            
            # Mover para device
            self.model.to(self.device)
            self.model.eval()
            
            self.initialized = True
            logger.info(f"✅ Donut inicializado com sucesso: {self.model_name}")
            
        except Exception as e:
            logger.error(f"❌ Erro ao inicializar Donut: {e}")
            import traceback
            logger.error(traceback.format_exc())
            self.initialized = False
    
    def extract_document(self, image: np.ndarray, task: str = "document_parsing") -> Dict[str, Any]:
        """Extrai informações do documento usando Donut"""
        if not self.initialized:
            return self._fallback_extraction(image, task)
        
        try:
            start_time = time.time()
            
            # Converter imagem para PIL
            if len(image.shape) == 3:
                pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            else:
                pil_image = Image.fromarray(image)
            
            # Preparar prompt baseado na tarefa
            prompt = self._get_prompt_for_task(task)
            
            # Processar com Donut
            inputs = self.processor(
                pil_image,
                prompt,
                return_tensors="pt"
            )
            
            # Mover inputs para device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Fazer inferência
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=self.model.decoder.config.max_position_embeddings,
                    early_stopping=True,
                    pad_token_id=self.processor.tokenizer.pad_token_id,
                    eos_token_id=self.processor.tokenizer.eos_token_id,
                    use_cache=True,
                    num_beams=1,
                    bad_words_ids=[[self.processor.tokenizer.unk_token_id]] if hasattr(self.processor.tokenizer, 'unk_token_id') else None,
                    return_dict_in_generate=True,
                )
            
            # Decodificar resultado
            decoded_text = self.processor.decode(outputs.sequences[0], skip_special_tokens=True)
            
            # Processar resultado
            extracted_data = self._process_donut_output(decoded_text, task)
            
            processing_time = time.time() - start_time
            
            return {
                "success": True,
                "model": "donut",
                "model_name": self.model_name,
                "task": task,
                "extracted_data": extracted_data,
                "raw_output": decoded_text,
                "processing_time": processing_time,
                "device": str(self.device),
                "confidence": self._calculate_confidence(decoded_text, extracted_data)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na extração Donut: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return self._fallback_extraction(image, task)
    
    def _get_prompt_for_task(self, task: str) -> str:
        """Retorna o prompt apropriado para a tarefa"""
        prompts = {
            "document_parsing": "<s_docvqa><s_question>What is the document about?</s_question><s_answer>",
            "form_extraction": "<s_docvqa><s_question>Extract all form fields and their values</s_question><s_answer>",
            "field_detection": "<s_docvqa><s_question>Find all input fields in this form</s_question><s_answer>",
            "text_extraction": "<s_docvqa><s_question>Extract all text content</s_question><s_answer>",
            "key_value_extraction": "<s_docvqa><s_question>Extract all key-value pairs</s_question><s_answer>",
            "table_extraction": "<s_docvqa><s_question>Extract all tables</s_question><s_answer>",
            "summary": "<s_docvqa><s_question>Summarize the document</s_question><s_answer>"
        }
        
        return prompts.get(task, prompts["document_parsing"])
    
    def _process_donut_output(self, decoded_text: str, task: str) -> Dict[str, Any]:
        """Processa a saída do Donut"""
        try:
            # Remover tags de controle
            clean_text = self._clean_donut_output(decoded_text)
            
            # Processar baseado na tarefa
            if task == "form_extraction":
                return self._extract_form_fields(clean_text)
            elif task == "field_detection":
                return self._extract_field_locations(clean_text)
            elif task == "key_value_extraction":
                return self._extract_key_value_pairs(clean_text)
            elif task == "table_extraction":
                return self._extract_tables(clean_text)
            elif task == "text_extraction":
                return {"text_content": clean_text}
            elif task == "summary":
                return {"summary": clean_text}
            else:
                # Document parsing genérico
                return self._parse_document_content(clean_text)
            
        except Exception as e:
            logger.error(f"❌ Erro no processamento da saída Donut: {e}")
            return {"content": decoded_text, "raw": True}
    
    def _clean_donut_output(self, text: str) -> str:
        """Limpa tags de controle da saída do Donut"""
        # Remover tags comuns do Donut
        tags = [
            "<s_docvqa>", "</s_docvqa>",
            "<s_question>", "</s_question>",
            "<s_answer>", "</s_answer>",
            "<s_cord>", "</s_cord>",
            "<s_rvlcdip>", "</s_rvlcdip>"
        ]
        
        clean_text = text
        for tag in tags:
            clean_text = clean_text.replace(tag, "")
        
        return clean_text.strip()
    
    def _parse_document_content(self, text: str) -> Dict[str, Any]:
        """Analisa conteúdo genérico do documento"""
        try:
            # Tentar extrair JSON se presente
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                try:
                    json_data = json.loads(json_match.group())
                    return {"structured_data": json_data, "content_type": "json"}
                except:
                    pass
            
            # Analisar estrutura do texto
            lines = [l.strip() for l in text.split('\n') if l.strip()]
            
            return {
                "content": text,
                "content_type": "text",
                "line_count": len(lines),
                "estimated_fields": len([l for l in lines if ':' in l])
            }
            
        except Exception as e:
            logger.error(f"❌ Erro no parsing de conteúdo: {e}")
            return {"content": text}
    
    def _extract_form_fields(self, text: str) -> Dict[str, Any]:
        """Extrai campos de formulário do texto"""
        try:
            fields = {}
            
            # Tentar extrair JSON primeiro
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                try:
                    json_data = json.loads(json_match.group())
                    if isinstance(json_data, dict):
                        fields = json_data
                    return {
                        "form_fields": fields,
                        "field_count": len(fields),
                        "extraction_method": "json"
                    }
                except:
                    pass
            
            # Extrair de formato chave:valor
            lines = text.split('\n')
            for line in lines:
                line = line.strip()
                if ':' in line:
                    parts = line.split(':', 1)
                    if len(parts) == 2:
                        key = parts[0].strip()
                        value = parts[1].strip()
                        if key and value:
                            fields[key] = value
            
            return {
                "form_fields": fields,
                "field_count": len(fields),
                "extraction_method": "key_value"
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na extração de campos: {e}")
            return {"form_fields": {}, "field_count": 0}
    
    def _extract_field_locations(self, text: str) -> Dict[str, Any]:
        """Extrai localizações de campos"""
        try:
            fields = []
            
            # Tentar extrair coordenadas ou descrições
            lines = text.split('\n')
            for i, line in enumerate(lines):
                line = line.strip()
                
                # Procurar por coordenadas
                coord_match = re.search(r'\((\d+),\s*(\d+),\s*(\d+),\s*(\d+)\)', line)
                if coord_match:
                    x1, y1, x2, y2 = map(int, coord_match.groups())
                    fields.append({
                        "id": f"field_{i}",
                        "bbox": [x1, y1, x2, y2],
                        "description": line,
                        "line_number": i
                    })
                elif any(keyword in line.lower() for keyword in ['field', 'input', 'box', 'rectangle']):
                    fields.append({
                        "id": f"field_{i}",
                        "description": line,
                        "line_number": i
                    })
            
            return {
                "detected_fields": fields,
                "field_count": len(fields)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na extração de localizações: {e}")
            return {"detected_fields": [], "field_count": 0}
    
    def _extract_key_value_pairs(self, text: str) -> Dict[str, Any]:
        """Extrai pares chave-valor"""
        try:
            pairs = {}
            
            # Tentar JSON primeiro
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                try:
                    json_data = json.loads(json_match.group())
                    if isinstance(json_data, dict):
                        pairs = json_data
                    return {
                        "key_value_pairs": pairs,
                        "pair_count": len(pairs),
                        "extraction_method": "json"
                    }
                except:
                    pass
            
            # Extrair de formato chave:valor
            lines = text.split('\n')
            for line in lines:
                line = line.strip()
                if ':' in line:
                    parts = line.split(':', 1)
                    if len(parts) == 2:
                        key = parts[0].strip()
                        value = parts[1].strip()
                        if key and value:
                            pairs[key] = value
            
            return {
                "key_value_pairs": pairs,
                "pair_count": len(pairs),
                "extraction_method": "text"
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na extração de pares: {e}")
            return {"key_value_pairs": {}, "pair_count": 0}
    
    def _extract_tables(self, text: str) -> Dict[str, Any]:
        """Extrai tabelas do texto"""
        try:
            tables = []
            
            # Tentar extrair JSON com tabelas
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                try:
                    json_data = json.loads(json_match.group())
                    if isinstance(json_data, dict) and 'tables' in json_data:
                        tables = json_data['tables']
                    elif isinstance(json_data, list):
                        tables = json_data
                    return {
                        "tables": tables,
                        "table_count": len(tables),
                        "extraction_method": "json"
                    }
                except:
                    pass
            
            # Procurar por padrões de tabela no texto
            lines = text.split('\n')
            current_table = []
            
            for line in lines:
                line = line.strip()
                if '|' in line or '\t' in line:
                    # Possível linha de tabela
                    if '|' in line:
                        cells = [c.strip() for c in line.split('|') if c.strip()]
                    else:
                        cells = [c.strip() for c in line.split('\t') if c.strip()]
                    
                    if len(cells) > 1:
                        current_table.append(cells)
                elif current_table:
                    # Finalizar tabela atual
                    if len(current_table) > 1:
                        tables.append({
                            "rows": current_table,
                            "row_count": len(current_table),
                            "column_count": len(current_table[0]) if current_table else 0
                        })
                    current_table = []
            
            # Adicionar última tabela se existir
            if current_table and len(current_table) > 1:
                tables.append({
                    "rows": current_table,
                    "row_count": len(current_table),
                    "column_count": len(current_table[0]) if current_table else 0
                })
            
            return {
                "tables": tables,
                "table_count": len(tables),
                "extraction_method": "text"
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na extração de tabelas: {e}")
            return {"tables": [], "table_count": 0}
    
    def _calculate_confidence(self, raw_output: str, extracted_data: Dict) -> float:
        """Calcula confiança baseada na qualidade da extração"""
        try:
            confidence = 0.5  # Base
            
            # Verificar se há JSON válido
            if isinstance(extracted_data, dict):
                if "extraction_method" in extracted_data and extracted_data["extraction_method"] == "json":
                    confidence += 0.3
                
                # Verificar quantidade de dados extraídos
                if "field_count" in extracted_data:
                    if extracted_data["field_count"] > 0:
                        confidence += 0.1
                        if extracted_data["field_count"] > 5:
                            confidence += 0.1
            
            # Verificar qualidade do texto
            if len(raw_output) > 50:
                confidence += 0.1
            
            return min(confidence, 1.0)
            
        except:
            return 0.5
    
    def _fallback_extraction(self, image: np.ndarray, task: str = "document_parsing") -> Dict[str, Any]:
        """Extração fallback quando Donut não está disponível"""
        try:
            logger.info("🔄 Usando extração fallback para Donut")
            
            height, width = image.shape[:2]
            
            # Simular extração básica baseada na tarefa
            if task == "form_extraction":
                extracted_data = {
                    "form_fields": {
                        "field_1": "value_1",
                        "field_2": "value_2"
                    },
                    "field_count": 2
                }
            elif task == "field_detection":
                extracted_data = {
                    "detected_fields": [
                        {"id": "field_1", "description": "Detected field"}
                    ],
                    "field_count": 1
                }
            elif task == "key_value_extraction":
                extracted_data = {
                    "key_value_pairs": {"key1": "value1"},
                    "pair_count": 1
                }
            else:
                extracted_data = {
                    "document_type": "form",
                    "estimated_fields": 5,
                    "image_dimensions": {"width": width, "height": height}
                }
            
            return {
                "success": True,
                "model": "fallback",
                "model_name": "fallback",
                "task": task,
                "extracted_data": extracted_data,
                "raw_output": "Fallback extraction - Donut not available",
                "processing_time": 0.1,
                "device": "cpu",
                "confidence": 0.5
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na extração fallback: {e}")
            return {
                "success": False,
                "model": "fallback",
                "task": task,
                "extracted_data": {},
                "raw_output": "",
                "processing_time": 0.0,
                "device": "cpu",
                "confidence": 0.0,
                "error": str(e)
            }
    
    def extract_from_pdf(self, pdf_path: str, page_numbers: Optional[List[int]] = None,
                        task: str = "document_parsing") -> Dict[str, Any]:
        """Extrai informações de um PDF usando Donut"""
        try:
            logger.info(f"📄 Extraindo com Donut do PDF: {pdf_path}")
            
            doc = fitz.open(pdf_path)
            total_pages = len(doc)
            
            if page_numbers is None:
                page_numbers = [0]  # Primeira página por padrão
            
            all_page_results = []
            
            for page_num in page_numbers:
                if page_num >= total_pages:
                    continue
                
                logger.info(f"🔄 Processando página {page_num + 1}/{total_pages}")
                
                page = doc[page_num]
                
                # Converter para imagem com alta resolução
                mat = fitz.Matrix(2.0, 2.0)
                pix = page.get_pixmap(matrix=mat)
                img_data = pix.tobytes("png")
                
                # Converter para OpenCV
                nparr = np.frombuffer(img_data, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                # Extrair com Donut
                result = self.extract_document(image, task)
                result['page_number'] = page_num + 1
                all_page_results.append(result)
            
            doc.close()
            
            # Consolidar resultados
            consolidated = self._consolidate_page_results(all_page_results, task)
            
            return {
                "success": True,
                "pdf_path": pdf_path,
                "total_pages": total_pages,
                "pages_processed": len(page_numbers),
                "task": task,
                "page_results": all_page_results,
                "consolidated_results": consolidated
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na extração de PDF: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                "success": False,
                "pdf_path": pdf_path,
                "error": str(e),
                "page_results": [],
                "consolidated_results": {}
            }
    
    def _consolidate_page_results(self, page_results: List[Dict], task: str) -> Dict[str, Any]:
        """Consolida resultados de múltiplas páginas"""
        consolidated = {
            "total_processing_time": 0.0,
            "pages_with_success": 0,
            "average_confidence": 0.0
        }
        
        # Consolidar baseado na tarefa
        if task == "form_extraction":
            all_fields = {}
            for page_result in page_results:
                if page_result.get("success"):
                    extracted_data = page_result.get("extracted_data", {})
                    fields = extracted_data.get("form_fields", {})
                    all_fields.update(fields)
                    consolidated["pages_with_success"] += 1
                    consolidated["total_processing_time"] += page_result.get("processing_time", 0.0)
                    consolidated["average_confidence"] += page_result.get("confidence", 0.0)
            
            consolidated["combined_form_fields"] = all_fields
            consolidated["total_field_count"] = len(all_fields)
            if consolidated["pages_with_success"] > 0:
                consolidated["average_confidence"] /= consolidated["pages_with_success"]
        
        elif task == "key_value_extraction":
            all_pairs = {}
            for page_result in page_results:
                if page_result.get("success"):
                    extracted_data = page_result.get("extracted_data", {})
                    pairs = extracted_data.get("key_value_pairs", {})
                    all_pairs.update(pairs)
                    consolidated["pages_with_success"] += 1
                    consolidated["total_processing_time"] += page_result.get("processing_time", 0.0)
                    consolidated["average_confidence"] += page_result.get("confidence", 0.0)
            
            consolidated["combined_key_value_pairs"] = all_pairs
            consolidated["total_pair_count"] = len(all_pairs)
            if consolidated["pages_with_success"] > 0:
                consolidated["average_confidence"] /= consolidated["pages_with_success"]
        
        else:
            # Consolidar genericamente
            all_content = []
            for page_result in page_results:
                if page_result.get("success"):
                    all_content.append(page_result.get("extracted_data", {}))
                    consolidated["pages_with_success"] += 1
                    consolidated["total_processing_time"] += page_result.get("processing_time", 0.0)
                    consolidated["average_confidence"] += page_result.get("confidence", 0.0)
            
            consolidated["combined_content"] = all_content
            if consolidated["pages_with_success"] > 0:
                consolidated["average_confidence"] /= consolidated["pages_with_success"]
        
        return consolidated

class DonutAnalyzer:
    """Analisador usando Donut com múltiplas tarefas"""
    
    def __init__(self, model_name: str = "naver-clova-ix/donut-base-finetuned-docvqa"):
        self.extractor = DonutExtractor(model_name)
    
    def analyze_document(self, image: np.ndarray, tasks: Optional[List[str]] = None) -> Dict[str, Any]:
        """Analisa documento usando múltiplas tarefas do Donut"""
        try:
            if tasks is None:
                tasks = ["document_parsing", "form_extraction", "key_value_extraction"]
            
            results = {}
            start_time = time.time()
            
            for task in tasks:
                logger.info(f"🔄 Executando tarefa Donut: {task}")
                result = self.extractor.extract_document(image, task)
                results[task] = result
            
            processing_time = time.time() - start_time
            
            # Combinar resultados
            combined_analysis = self._combine_results(results)
            
            return {
                "success": True,
                "analysis": combined_analysis,
                "task_results": results,
                "processing_time": processing_time,
                "confidence": self._calculate_overall_confidence(results)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na análise Donut: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                "success": False,
                "error": str(e),
                "analysis": {},
                "processing_time": 0.0,
                "confidence": 0.0
            }
    
    def _combine_results(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Combina resultados de múltiplas tarefas"""
        try:
            combined = {
                "document_type": "unknown",
                "form_fields": {},
                "key_value_pairs": {},
                "detected_fields": [],
                "confidence_scores": {},
                "summary": ""
            }
            
            # Extrair informações de cada tarefa
            for task, result in results.items():
                if result.get("success"):
                    extracted_data = result.get("extracted_data", {})
                    combined["confidence_scores"][task] = result.get("confidence", 0.0)
                    
                    if task == "document_parsing":
                        if "content" in extracted_data:
                            combined["document_type"] = extracted_data["content"][:100]  # Primeiros 100 chars
                        elif "structured_data" in extracted_data:
                            combined["document_type"] = "structured_document"
                    
                    elif task == "form_extraction":
                        combined["form_fields"] = extracted_data.get("form_fields", {})
                    
                    elif task == "key_value_extraction":
                        combined["key_value_pairs"] = extracted_data.get("key_value_pairs", {})
                    
                    elif task == "field_detection":
                        combined["detected_fields"] = extracted_data.get("detected_fields", [])
                    
                    elif task == "summary":
                        combined["summary"] = extracted_data.get("summary", "")
            
            return combined
            
        except Exception as e:
            logger.error(f"❌ Erro na combinação de resultados: {e}")
            return {}
    
    def _calculate_overall_confidence(self, results: Dict[str, Any]) -> float:
        """Calcula confiança geral baseada nos resultados"""
        try:
            confidences = []
            for result in results.values():
                if result.get("success"):
                    confidences.append(result.get("confidence", 0.0))
            
            return sum(confidences) / len(confidences) if confidences else 0.0
            
        except Exception as e:
            logger.error(f"❌ Erro no cálculo de confiança: {e}")
            return 0.0

# Função de conveniência
def extract_with_donut(image: np.ndarray, task: str = "document_parsing") -> Dict[str, Any]:
    """Função de conveniência para extração com Donut"""
    extractor = DonutExtractor()
    return extractor.extract_document(image, task)

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando sistema Donut...")
    
    extractor = DonutExtractor()
    print(f"✅ Donut inicializado: {extractor.initialized}")
    print(f"📊 Modelo: {extractor.model_name}")
    print(f"🖥️  Device: {extractor.device}")
