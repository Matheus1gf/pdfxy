"""
Testes A/B para PDFXY V2
Compara diferentes modelos/configurações
"""

import logging
from typing import Dict, List, Any, Optional
from collections import defaultdict
import numpy as np
import time

logger = logging.getLogger(__name__)

class ABTester:
    """Sistema de testes A/B"""
    
    def __init__(self):
        self.experiments = {}
        self.results = []
    
    def create_experiment(self, experiment_name: str,
                         variant_a: Dict[str, Any],
                         variant_b: Dict[str, Any]) -> Dict[str, Any]:
        """Cria experimento A/B"""
        try:
            experiment = {
                "name": experiment_name,
                "variant_a": variant_a,
                "variant_b": variant_b,
                "results_a": [],
                "results_b": [],
                "created_at": time.time()
            }
            
            self.experiments[experiment_name] = experiment
            
            logger.info(f"✅ Experimento A/B criado: {experiment_name}")
            
            return {
                "success": True,
                "experiment_name": experiment_name,
                "experiment": experiment
            }
            
        except Exception as e:
            logger.error(f"❌ Erro ao criar experimento: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def run_ab_test(self, experiment_name: str,
                   test_samples: List[Dict[str, Any]],
                   split_ratio: float = 0.5) -> Dict[str, Any]:
        """Executa teste A/B"""
        try:
            if experiment_name not in self.experiments:
                return {
                    "success": False,
                    "error": f"Experimento {experiment_name} não encontrado"
                }
            
            experiment = self.experiments[experiment_name]
            
            # Dividir amostras
            split_idx = int(len(test_samples) * split_ratio)
            samples_a = test_samples[:split_idx]
            samples_b = test_samples[split_idx:]
            
            # Testar variante A
            results_a = self._test_variant(experiment["variant_a"], samples_a)
            experiment["results_a"].extend(results_a)
            
            # Testar variante B
            results_b = self._test_variant(experiment["variant_b"], samples_b)
            experiment["results_b"].extend(results_b)
            
            # Comparar resultados
            comparison = self._compare_results(results_a, results_b)
            
            return {
                "success": True,
                "experiment_name": experiment_name,
                "variant_a_results": {
                    "num_samples": len(samples_a),
                    "metrics": self._calculate_metrics(results_a)
                },
                "variant_b_results": {
                    "num_samples": len(samples_b),
                    "metrics": self._calculate_metrics(results_b)
                },
                "comparison": comparison,
                "winner": comparison.get("winner", "inconclusive")
            }
            
        except Exception as e:
            logger.error(f"❌ Erro no teste A/B: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def _test_variant(self, variant: Dict[str, Any], samples: List[Dict]) -> List[Dict]:
        """Testa uma variante"""
        results = []
        
        for sample in samples:
            # Simular processamento com variante
            # Em produção, usar a variante real (modelo/configuração)
            result = {
                "sample": sample,
                "prediction": variant.get("prediction", "default"),
                "confidence": variant.get("confidence", 0.5),
                "latency": variant.get("latency", 0.1),
                "success": True
            }
            results.append(result)
        
        return results
    
    def _calculate_metrics(self, results: List[Dict]) -> Dict[str, float]:
        """Calcula métricas dos resultados"""
        if not results:
            return {}
        
        accuracies = [r.get("confidence", 0.0) for r in results]
        latencies = [r.get("latency", 0.0) for r in results]
        
        return {
            "average_confidence": np.mean(accuracies),
            "std_confidence": np.std(accuracies),
            "average_latency": np.mean(latencies),
            "std_latency": np.std(latencies),
            "total_samples": len(results),
            "success_rate": sum(1 for r in results if r.get("success", False)) / len(results) * 100
        }
    
    def _compare_results(self, results_a: List[Dict], results_b: List[Dict]) -> Dict[str, Any]:
        """Compara resultados de duas variantes"""
        metrics_a = self._calculate_metrics(results_a)
        metrics_b = self._calculate_metrics(results_b)
        
        # Determinar vencedor
        winner = None
        if metrics_a.get("average_confidence", 0) > metrics_b.get("average_confidence", 0):
            winner = "variant_a"
        elif metrics_b.get("average_confidence", 0) > metrics_a.get("average_confidence", 0):
            winner = "variant_b"
        else:
            winner = "inconclusive"
        
        # Calcular diferenças
        confidence_diff = metrics_a.get("average_confidence", 0) - metrics_b.get("average_confidence", 0)
        latency_diff = metrics_a.get("average_latency", 0) - metrics_b.get("average_latency", 0)
        
        return {
            "winner": winner,
            "confidence_difference": confidence_diff,
            "latency_difference": latency_diff,
            "significant_difference": abs(confidence_diff) > 0.05  # 5% de diferença
        }
    
    def get_experiment_results(self, experiment_name: str) -> Dict[str, Any]:
        """Retorna resultados de um experimento"""
        if experiment_name not in self.experiments:
            return {
                "success": False,
                "error": f"Experimento {experiment_name} não encontrado"
            }
        
        experiment = self.experiments[experiment_name]
        
        return {
            "success": True,
            "experiment": experiment,
            "summary": {
                "total_tests_a": len(experiment["results_a"]),
                "total_tests_b": len(experiment["results_b"]),
                "metrics_a": self._calculate_metrics(experiment["results_a"]),
                "metrics_b": self._calculate_metrics(experiment["results_b"])
            }
        }

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando A/B tester...")
    
    tester = ABTester()
    
    # Criar experimento
    experiment = tester.create_experiment(
        "model_comparison",
        {"model": "model_a", "confidence": 0.9, "latency": 0.1},
        {"model": "model_b", "confidence": 0.85, "latency": 0.08}
    )
    
    print(f"✅ A/B tester funciona: {experiment.get('success', False)}")
