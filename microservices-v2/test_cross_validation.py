"""
Validação Cruzada para PDFXY V2
Validação cruzada com dados reais
"""

import logging
from typing import Dict, List, Any, Optional
from pathlib import Path
import json
import numpy as np
from collections import defaultdict

logger = logging.getLogger(__name__)

class CrossValidator:
    """Sistema de validação cruzada"""
    
    def __init__(self, k_folds: int = 5):
        self.k_folds = k_folds
        self.fold_results = []
    
    def cross_validate(self, dataset: List[Dict[str, Any]],
                      validation_function: callable) -> Dict[str, Any]:
        """Executa validação cruzada k-fold"""
        try:
            logger.info(f"🔍 Iniciando validação cruzada {self.k_folds}-fold")
            
            # Dividir dataset em k folds
            fold_size = len(dataset) // self.k_folds
            folds = []
            
            for i in range(self.k_folds):
                start_idx = i * fold_size
                end_idx = (i + 1) * fold_size if i < self.k_folds - 1 else len(dataset)
                folds.append(dataset[start_idx:end_idx])
            
            # Executar validação para cada fold
            fold_results = []
            
            for fold_idx, test_fold in enumerate(folds):
                logger.info(f"📊 Processando fold {fold_idx + 1}/{self.k_folds}")
                
                # Criar train set (todos os outros folds)
                train_folds = []
                for j, fold in enumerate(folds):
                    if j != fold_idx:
                        train_folds.extend(fold)
                
                # Validar
                result = validation_function(train_folds, test_fold)
                result["fold"] = fold_idx + 1
                fold_results.append(result)
            
            # Calcular métricas agregadas
            metrics = self._aggregate_metrics(fold_results)
            
            return {
                "success": True,
                "k_folds": self.k_folds,
                "fold_results": fold_results,
                "aggregated_metrics": metrics,
                "total_samples": len(dataset)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na validação cruzada: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def _aggregate_metrics(self, fold_results: List[Dict]) -> Dict[str, float]:
        """Agrega métricas de todos os folds"""
        metrics = defaultdict(list)
        
        for result in fold_results:
            if "metrics" in result:
                for key, value in result["metrics"].items():
                    if isinstance(value, (int, float)):
                        metrics[key].append(value)
        
        aggregated = {}
        for key, values in metrics.items():
            if values:
                aggregated[f"{key}_mean"] = np.mean(values)
                aggregated[f"{key}_std"] = np.std(values)
                aggregated[f"{key}_min"] = np.min(values)
                aggregated[f"{key}_max"] = np.max(values)
        
        return aggregated
    
    def stratified_cross_validate(self, dataset: List[Dict[str, Any]],
                                  label_key: str,
                                  validation_function: callable) -> Dict[str, Any]:
        """Validação cruzada estratificada (mantém proporção de classes)"""
        try:
            logger.info(f"🔍 Iniciando validação cruzada estratificada {self.k_folds}-fold")
            
            # Agrupar por label
            label_groups = defaultdict(list)
            for sample in dataset:
                label = sample.get(label_key, "unknown")
                label_groups[label].append(sample)
            
            # Dividir cada grupo em k folds
            stratified_folds = [[] for _ in range(self.k_folds)]
            
            for label, samples in label_groups.items():
                fold_size = len(samples) // self.k_folds
                for i in range(self.k_folds):
                    start_idx = i * fold_size
                    end_idx = (i + 1) * fold_size if i < self.k_folds - 1 else len(samples)
                    stratified_folds[i].extend(samples[start_idx:end_idx])
            
            # Executar validação
            fold_results = []
            for fold_idx, test_fold in enumerate(stratified_folds):
                train_folds = []
                for j, fold in enumerate(stratified_folds):
                    if j != fold_idx:
                        train_folds.extend(fold)
                
                result = validation_function(train_folds, test_fold)
                result["fold"] = fold_idx + 1
                fold_results.append(result)
            
            metrics = self._aggregate_metrics(fold_results)
            
            return {
                "success": True,
                "k_folds": self.k_folds,
                "fold_results": fold_results,
                "aggregated_metrics": metrics,
                "total_samples": len(dataset),
                "stratified": True
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na validação estratificada: {e}")
            return {
                "success": False,
                "error": str(e)
            }

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando validação cruzada...")
    
    validator = CrossValidator(k_folds=5)
    
    # Dataset de exemplo
    dataset = [
        {"field_text": f"campo_{i}", "label": "A" if i % 2 == 0 else "B"}
        for i in range(100)
    ]
    
    def dummy_validation(train, test):
        return {
            "accuracy": 0.95,
            "metrics": {"accuracy": 0.95, "precision": 0.93, "recall": 0.97}
        }
    
    result = validator.cross_validate(dataset, dummy_validation)
    print(f"✅ Validação cruzada: {result.get('success', False)}")
    print(f"Métricas: {result.get('aggregated_metrics', {})}")
