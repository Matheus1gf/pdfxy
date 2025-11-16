"""
Ensemble de Modelos para PDFXY V2
Combina múltiplos modelos para maior robustez
"""

import logging
from typing import Dict, List, Any, Optional
from collections import Counter
import numpy as np

logger = logging.getLogger(__name__)

class ModelEnsemble:
    """Sistema de ensemble de modelos"""
    
    def __init__(self):
        self.models = []
        self.model_weights = []
        self.voting_strategy = "weighted"  # weighted, majority, average
    
    def add_model(self, model: Any, weight: float = 1.0, name: str = ""):
        """Adiciona modelo ao ensemble"""
        self.models.append({
            "model": model,
            "weight": weight,
            "name": name or f"model_{len(self.models)}"
        })
        self.model_weights.append(weight)
        
        logger.info(f"✅ Modelo adicionado ao ensemble: {name or f'model_{len(self.models)}'}")
    
    def predict(self, input_data: Any, voting_strategy: Optional[str] = None) -> Dict[str, Any]:
        """Combina predições de múltiplos modelos"""
        if not self.models:
            return {
                "success": False,
                "error": "Nenhum modelo no ensemble"
            }
        
        strategy = voting_strategy or self.voting_strategy
        
        try:
            predictions = []
            confidences = []
            
            for model_info in self.models:
                model = model_info["model"]
                weight = model_info["weight"]
                
                # Obter predição do modelo
                if hasattr(model, "predict"):
                    prediction = model.predict(input_data)
                elif hasattr(model, "__call__"):
                    prediction = model(input_data)
                else:
                    continue
                
                predictions.append(prediction)
                confidences.append(weight)
            
            if not predictions:
                return {
                    "success": False,
                    "error": "Nenhuma predição válida"
                }
            
            # Combinar predições baseado na estratégia
            if strategy == "weighted":
                final_prediction = self._weighted_voting(predictions, confidences)
            elif strategy == "majority":
                final_prediction = self._majority_voting(predictions)
            elif strategy == "average":
                final_prediction = self._average_voting(predictions, confidences)
            else:
                final_prediction = self._weighted_voting(predictions, confidences)
            
            # Calcular confiança combinada
            combined_confidence = np.mean(confidences) if confidences else 0.0
            
            return {
                "success": True,
                "prediction": final_prediction,
                "confidence": combined_confidence,
                "individual_predictions": [
                    {"model": model_info["name"], "prediction": pred, "confidence": conf}
                    for model_info, pred, conf in zip(self.models, predictions, confidences)
                ],
                "strategy": strategy,
                "num_models": len(self.models)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro no ensemble: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def _weighted_voting(self, predictions: List, weights: List[float]) -> Any:
        """Votação ponderada"""
        if isinstance(predictions[0], (int, float)):
            # Predições numéricas
            return np.average(predictions, weights=weights)
        elif isinstance(predictions[0], str):
            # Predições categóricas
            weighted_votes = {}
            for pred, weight in zip(predictions, weights):
                weighted_votes[pred] = weighted_votes.get(pred, 0) + weight
            return max(weighted_votes, key=weighted_votes.get)
        else:
            # Predições complexas (dict)
            return self._combine_dict_predictions(predictions, weights)
    
    def _majority_voting(self, predictions: List) -> Any:
        """Votação por maioria"""
        if isinstance(predictions[0], (int, float)):
            return np.median(predictions)
        elif isinstance(predictions[0], str):
            return Counter(predictions).most_common(1)[0][0]
        else:
            return self._combine_dict_predictions(predictions, [1.0] * len(predictions))
    
    def _average_voting(self, predictions: List, weights: List[float]) -> Any:
        """Média ponderada"""
        if isinstance(predictions[0], (int, float)):
            return np.average(predictions, weights=weights)
        else:
            return self._combine_dict_predictions(predictions, weights)
    
    def _combine_dict_predictions(self, predictions: List[Dict], weights: List[float]) -> Dict:
        """Combina predições em formato dict"""
        combined = {}
        
        for pred, weight in zip(predictions, weights):
            if isinstance(pred, dict):
                for key, value in pred.items():
                    if key not in combined:
                        combined[key] = []
                    combined[key].append((value, weight))
        
        # Calcular médias ponderadas
        final = {}
        for key, values in combined.items():
            if isinstance(values[0][0], (int, float)):
                final[key] = np.average([v[0] for v in values], weights=[v[1] for v in values])
            else:
                # Para strings, usar votação ponderada
                weighted_votes = {}
                for value, weight in values:
                    weighted_votes[value] = weighted_votes.get(value, 0) + weight
                final[key] = max(weighted_votes, key=weighted_votes.get)
        
        return final
    
    def get_ensemble_info(self) -> Dict[str, Any]:
        """Retorna informações sobre o ensemble"""
        return {
            "num_models": len(self.models),
            "models": [
                {
                    "name": model_info["name"],
                    "weight": model_info["weight"]
                }
                for model_info in self.models
            ],
            "voting_strategy": self.voting_strategy,
            "total_weight": sum(self.model_weights)
        }

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando ensemble de modelos...")
    
    ensemble = ModelEnsemble()
    
    # Adicionar modelos fictícios
    ensemble.add_model(lambda x: "tit.nome", weight=1.0, name="model1")
    ensemble.add_model(lambda x: "tit.nome", weight=0.8, name="model2")
    
    result = ensemble.predict("nome do titular")
    print(f"✅ Ensemble funciona: {result.get('success', False)}")
    print(f"Predição: {result.get('prediction', 'N/A')}")
