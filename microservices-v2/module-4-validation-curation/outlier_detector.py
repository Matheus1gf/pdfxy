"""
Sistema de Detecção de Outliers para PDFXY V2
Detecta outliers nos dados de treinamento usando múltiplas técnicas
"""

import logging
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict, Counter
import json

logger = logging.getLogger(__name__)

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("⚠️ scikit-learn não disponível para detecção de outliers")

class OutlierDetector:
    """Detector de outliers em dados de treinamento"""
    
    def __init__(self):
        self.isolation_forest = None
        self.scaler = None
        if SKLEARN_AVAILABLE:
            try:
                self.isolation_forest = IsolationForest(contamination=0.1, random_state=42)
                self.scaler = StandardScaler()
            except Exception as e:
                logger.warning(f"⚠️ Erro ao inicializar Isolation Forest: {e}")
    
    def detect_outliers_in_training_data(self, training_samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Detecta outliers em dados de treinamento"""
        try:
            logger.info(f"🔍 Detectando outliers em {len(training_samples)} amostras")
            
            outliers = []
            outlier_reasons = defaultdict(list)
            
            # 1. Detecção estatística (método IQR)
            iqr_outliers = self._detect_iqr_outliers(training_samples)
            outliers.extend(iqr_outliers)
            outlier_reasons["iqr"] = iqr_outliers
            
            # 2. Detecção por coordenadas suspeitas
            coordinate_outliers = self._detect_coordinate_outliers(training_samples)
            outliers.extend(coordinate_outliers)
            outlier_reasons["coordinates"] = coordinate_outliers
            
            # 3. Detecção por valores inconsistentes
            value_outliers = self._detect_value_outliers(training_samples)
            outliers.extend(value_outliers)
            outlier_reasons["values"] = value_outliers
            
            # 4. Detecção por padrões anômalos
            pattern_outliers = self._detect_pattern_outliers(training_samples)
            outliers.extend(pattern_outliers)
            outlier_reasons["patterns"] = pattern_outliers
            
            # 5. Detecção usando Isolation Forest (se disponível)
            if SKLEARN_AVAILABLE and self.isolation_forest:
                ml_outliers = self._detect_ml_outliers(training_samples)
                outliers.extend(ml_outliers)
                outlier_reasons["ml_isolation_forest"] = ml_outliers
            
            # Remover duplicatas
            unique_outliers = list(set(outliers))
            
            return {
                "success": True,
                "total_samples": len(training_samples),
                "outlier_count": len(unique_outliers),
                "outlier_percentage": (len(unique_outliers) / len(training_samples)) * 100 if training_samples else 0,
                "outliers": unique_outliers,
                "outlier_reasons": dict(outlier_reasons),
                "outlier_details": self._generate_outlier_details(unique_outliers, training_samples)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro na detecção de outliers: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def _detect_iqr_outliers(self, samples: List[Dict]) -> List[int]:
        """Detecta outliers usando método IQR (Interquartile Range)"""
        outliers = []
        
        try:
            # Extrair coordenadas
            x_coords = []
            y_coords = []
            
            for i, sample in enumerate(samples):
                bbox = sample.get("bbox", [])
                if isinstance(bbox, list) and len(bbox) >= 4:
                    x_coords.append(bbox[0])
                    y_coords.append(bbox[1])
            
            if not x_coords or not y_coords:
                return outliers
            
            # Calcular IQR para X e Y
            for coords, axis_name in [(x_coords, "x"), (y_coords, "y")]:
                q1 = np.percentile(coords, 25)
                q3 = np.percentile(coords, 75)
                iqr = q3 - q1
                
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                
                # Identificar outliers
                for i, coord in enumerate(coords):
                    if coord < lower_bound or coord > upper_bound:
                        outliers.append(i)
        
        except Exception as e:
            logger.warning(f"⚠️ Erro na detecção IQR: {e}")
        
        return outliers
    
    def _detect_coordinate_outliers(self, samples: List[Dict]) -> List[int]:
        """Detecta outliers baseado em coordenadas suspeitas"""
        outliers = []
        
        for i, sample in enumerate(samples):
            bbox = sample.get("bbox", [])
            
            if isinstance(bbox, list) and len(bbox) >= 4:
                x1, y1, x2, y2 = bbox[:4]
                
                # Verificar coordenadas inválidas
                if x1 < 0 or y1 < 0 or x2 < x1 or y2 < y1:
                    outliers.append(i)
                    continue
                
                # Verificar dimensões extremas
                width = x2 - x1
                height = y2 - y1
                
                if width <= 0 or height <= 0:
                    outliers.append(i)
                    continue
                
                # Verificar proporções extremas
                aspect_ratio = width / height if height > 0 else 0
                if aspect_ratio > 100 or aspect_ratio < 0.01:
                    outliers.append(i)
        
        return outliers
    
    def _detect_value_outliers(self, samples: List[Dict]) -> List[int]:
        """Detecta outliers baseado em valores inconsistentes"""
        outliers = []
        
        for i, sample in enumerate(samples):
            value = sample.get("value", "")
            variable = sample.get("variable", "")
            
            # Verificar valores vazios em campos obrigatórios
            if variable and not value:
                if any(mandatory in variable.lower() for mandatory in ["cpf", "cnpj", "nome"]):
                    outliers.append(i)
                    continue
            
            # Verificar valores muito longos
            if isinstance(value, str) and len(value) > 500:
                outliers.append(i)
                continue
            
            # Verificar padrões inválidos
            if variable:
                if "cpf" in variable.lower() and value:
                    if not self._is_valid_cpf_format(value):
                        outliers.append(i)
                        continue
                
                if "cnpj" in variable.lower() and value:
                    if not self._is_valid_cnpj_format(value):
                        outliers.append(i)
                        continue
        
        return outliers
    
    def _detect_pattern_outliers(self, samples: List[Dict]) -> List[int]:
        """Detecta outliers baseado em padrões anômalos"""
        outliers = []
        
        # Agrupar por variável
        variable_groups = defaultdict(list)
        for i, sample in enumerate(samples):
            variable = sample.get("variable", "")
            if variable:
                variable_groups[variable].append((i, sample))
        
        # Verificar padrões inconsistentes dentro de cada grupo
        for variable, group_samples in variable_groups.items():
            if len(group_samples) < 2:
                continue
            
            # Verificar valores muito diferentes
            values = [s[1].get("value", "") for s in group_samples]
            value_lengths = [len(str(v)) for v in values]
            
            if value_lengths:
                avg_length = np.mean(value_lengths)
                std_length = np.std(value_lengths)
                
                for idx, (i, sample) in enumerate(group_samples):
                    value_len = len(str(sample.get("value", "")))
                    if abs(value_len - avg_length) > 3 * std_length:
                        outliers.append(i)
        
        return outliers
    
    def _detect_ml_outliers(self, samples: List[Dict]) -> List[int]:
        """Detecta outliers usando Isolation Forest"""
        outliers = []
        
        if not SKLEARN_AVAILABLE or not self.isolation_forest:
            return outliers
        
        try:
            # Preparar features
            features = []
            valid_indices = []
            
            for i, sample in enumerate(samples):
                bbox = sample.get("bbox", [])
                if isinstance(bbox, list) and len(bbox) >= 4:
                    value = sample.get("value", "")
                    value_len = len(str(value)) if value else 0
                    
                    features.append([
                        bbox[0],  # x1
                        bbox[1],  # y1
                        bbox[2] - bbox[0],  # width
                        bbox[3] - bbox[1],  # height
                        value_len
                    ])
                    valid_indices.append(i)
            
            if not features:
                return outliers
            
            # Normalizar features
            features_array = np.array(features)
            features_scaled = self.scaler.fit_transform(features_array)
            
            # Detectar outliers
            predictions = self.isolation_forest.fit_predict(features_scaled)
            
            # -1 indica outlier
            for idx, pred in enumerate(predictions):
                if pred == -1:
                    outliers.append(valid_indices[idx])
        
        except Exception as e:
            logger.warning(f"⚠️ Erro na detecção ML: {e}")
        
        return outliers
    
    def _is_valid_cpf_format(self, value: str) -> bool:
        """Verifica se CPF tem formato válido"""
        import re
        cpf_clean = re.sub(r'\D', '', value)
        return len(cpf_clean) == 11
    
    def _is_valid_cnpj_format(self, value: str) -> bool:
        """Verifica se CNPJ tem formato válido"""
        import re
        cnpj_clean = re.sub(r'\D', '', value)
        return len(cnpj_clean) == 14
    
    def _generate_outlier_details(self, outlier_indices: List[int], 
                                 samples: List[Dict]) -> List[Dict[str, Any]]:
        """Gera detalhes dos outliers"""
        details = []
        
        for idx in outlier_indices:
            if idx < len(samples):
                sample = samples[idx]
                details.append({
                    "index": idx,
                    "variable": sample.get("variable", ""),
                    "value": str(sample.get("value", ""))[:50],  # Primeiros 50 caracteres
                    "bbox": sample.get("bbox", []),
                    "confidence": sample.get("confidence", 0.0)
                })
        
        return details
    
    def filter_outliers(self, samples: List[Dict], outlier_indices: List[int]) -> List[Dict]:
        """Filtra outliers dos dados"""
        filtered = []
        
        outlier_set = set(outlier_indices)
        
        for i, sample in enumerate(samples):
            if i not in outlier_set:
                filtered.append(sample)
        
        return filtered

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando detecção de outliers...")
    
    detector = OutlierDetector()
    
    # Criar amostras de teste
    samples = [
        {"variable": "tit.nome", "value": "João Silva", "bbox": [100, 100, 300, 120], "confidence": 0.9},
        {"variable": "tit.cpf", "value": "123.456.789-00", "bbox": [100, 150, 300, 170], "confidence": 0.8},
        {"variable": "tit.nome", "value": "", "bbox": [10000, 10000, 30000, 12000], "confidence": 0.5},  # Outlier
        {"variable": "tit.cpf", "value": "123", "bbox": [100, 200, 300, 220], "confidence": 0.7}  # Outlier
    ]
    
    result = detector.detect_outliers_in_training_data(samples)
    print(f"✅ Detecção de outliers: {result['outlier_count']} outliers encontrados de {result['total_samples']} amostras")
