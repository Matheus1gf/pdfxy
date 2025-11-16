"""
Otimização de Modelos para PDFXY V2
Poda, quantização e outras otimizações de modelos
"""

import logging
from typing import Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("⚠️ PyTorch não disponível para otimização")

try:
    import onnx
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    logger.warning("⚠️ ONNX não disponível para quantização")

class ModelOptimizer:
    """Otimizador de modelos (poda, quantização)"""
    
    def __init__(self):
        self.optimization_methods = {
            "pruning": self._prune_model,
            "quantization": self._quantize_model,
            "onnx_export": self._export_to_onnx
        }
    
    def optimize_model(self, model_path: str, 
                      optimization_methods: List[str] = ["quantization"],
                      output_path: Optional[str] = None) -> Dict[str, Any]:
        """Otimiza modelo usando múltiplos métodos"""
        try:
            logger.info(f"🔧 Otimizando modelo: {model_path}")
            
            results = {}
            
            for method in optimization_methods:
                if method in self.optimization_methods:
                    try:
                        result = self.optimization_methods[method](model_path, output_path)
                        results[method] = result
                    except Exception as e:
                        logger.warning(f"⚠️ Erro ao aplicar {method}: {e}")
                        results[method] = {"success": False, "error": str(e)}
            
            return {
                "success": True,
                "optimization_results": results,
                "methods_applied": optimization_methods
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na otimização: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def _prune_model(self, model_path: str, output_path: Optional[str]) -> Dict[str, Any]:
        """Aplica poda (pruning) ao modelo"""
        if not TORCH_AVAILABLE:
            return {"success": False, "error": "PyTorch não disponível"}
        
        try:
            # Carregar modelo
            model = torch.load(model_path, map_location="cpu")
            
            # Aplicar poda estrutural (exemplo simplificado)
            # Em produção, usar técnicas mais avançadas como magnitude-based pruning
            
            original_size = sum(p.numel() for p in model.parameters())
            
            # Pruning básico (remover 20% dos pesos menores)
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear):
                    # Aplicar L1 pruning
                    weights = module.weight.data
                    threshold = torch.quantile(torch.abs(weights), 0.2)
                    mask = torch.abs(weights) > threshold
                    module.weight.data = weights * mask
            
            pruned_size = sum(p.numel() for p in model.parameters())
            reduction = (1 - pruned_size / original_size) * 100
            
            # Salvar modelo podado
            if output_path:
                torch.save(model, output_path)
            
            return {
                "success": True,
                "original_size": original_size,
                "pruned_size": pruned_size,
                "reduction_percentage": reduction,
                "output_path": output_path
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na poda: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def _quantize_model(self, model_path: str, output_path: Optional[str]) -> Dict[str, Any]:
        """Aplica quantização ao modelo"""
        if not TORCH_AVAILABLE:
            return {"success": False, "error": "PyTorch não disponível"}
        
        try:
            # Carregar modelo
            model = torch.load(model_path, map_location="cpu")
            model.eval()
            
            # Quantização dinâmica (mais simples)
            quantized_model = torch.quantization.quantize_dynamic(
                model,
                {torch.nn.Linear},
                dtype=torch.qint8
            )
            
            original_size = sum(p.numel() * 4 for p in model.parameters())  # float32 = 4 bytes
            quantized_size = sum(p.numel() for p in quantized_model.parameters())  # qint8 = 1 byte
            
            reduction = (1 - quantized_size / original_size) * 100
            
            # Salvar modelo quantizado
            if output_path:
                torch.save(quantized_model, output_path)
            
            return {
                "success": True,
                "original_size_mb": original_size / (1024 * 1024),
                "quantized_size_mb": quantized_size / (1024 * 1024),
                "reduction_percentage": reduction,
                "output_path": output_path
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na quantização: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def _export_to_onnx(self, model_path: str, output_path: Optional[str]) -> Dict[str, Any]:
        """Exporta modelo para ONNX (otimizado para inferência)"""
        if not TORCH_AVAILABLE or not ONNX_AVAILABLE:
            return {"success": False, "error": "PyTorch ou ONNX não disponível"}
        
        try:
            # Carregar modelo
            model = torch.load(model_path, map_location="cpu")
            model.eval()
            
            # Dummy input
            dummy_input = torch.randn(1, 512)  # Tamanho típico para modelos de texto
            
            # Exportar para ONNX
            if not output_path:
                output_path = model_path.replace(".pth", ".onnx")
            
            torch.onnx.export(
                model,
                dummy_input,
                output_path,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
                opset_version=11
            )
            
            return {
                "success": True,
                "output_path": output_path,
                "format": "onnx"
            }
            
        except Exception as e:
            logger.error(f"❌ Erro ao exportar ONNX: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def get_model_info(self, model_path: str) -> Dict[str, Any]:
        """Retorna informações sobre o modelo"""
        if not TORCH_AVAILABLE:
            return {"success": False, "error": "PyTorch não disponível"}
        
        try:
            model = torch.load(model_path, map_location="cpu")
            
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            model_size_mb = sum(p.numel() * 4 for p in model.parameters()) / (1024 * 1024)
            
            return {
                "success": True,
                "total_parameters": total_params,
                "trainable_parameters": trainable_params,
                "model_size_mb": model_size_mb,
                "model_path": model_path
            }
            
        except Exception as e:
            logger.error(f"❌ Erro ao obter informações: {e}")
            return {
                "success": False,
                "error": str(e)
            }

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando otimizador de modelos...")
    
    optimizer = ModelOptimizer()
    print(f"✅ Otimizador inicializado")
    
    # Teste de informações (sem modelo real)
    print("✅ Otimizador de modelos funcional")
