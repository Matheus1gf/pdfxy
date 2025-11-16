"""
Fine-tuning de Modelos para PDFXY V2
Fine-tuning de modelos Transformer com dados específicos do domínio
"""

import logging
import json
from typing import Dict, List, Any, Optional
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)

try:
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        TrainingArguments,
        Trainer,
        DataCollatorWithPadding
    )
    try:
        from datasets import Dataset
        DATASETS_AVAILABLE = True
    except ImportError:
        Dataset = None
        DATASETS_AVAILABLE = False
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    Dataset = None
    DATASETS_AVAILABLE = False
    logger.warning("⚠️ PyTorch/Transformers não disponível para fine-tuning")

class ModelFineTuner:
    """Sistema de fine-tuning de modelos Transformer"""
    
    def __init__(self, base_model: str = "distilbert-base-multilingual-cased"):
        self.base_model = base_model
        self.tokenizer = None
        self.model = None
        self.device = None
        
        if TORCH_AVAILABLE:
            try:
                self._initialize_model()
            except Exception as e:
                logger.warning(f"⚠️ Erro ao inicializar modelo: {e}")
    
    def _initialize_model(self):
        """Inicializa modelo base"""
        try:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.base_model,
                num_labels=2  # Aceitar/rejeitar classificação
            )
            self.model.to(self.device)
            logger.info(f"✅ Modelo base inicializado: {self.base_model}")
        except Exception as e:
            logger.error(f"❌ Erro ao inicializar modelo: {e}")
    
    def prepare_training_data(self, training_samples: List[Dict[str, Any]]) -> Optional[Any]:
        """Prepara dados de treinamento"""
        if not TORCH_AVAILABLE or not DATASETS_AVAILABLE or not self.tokenizer:
            return None
        
        try:
            texts = []
            labels = []
            
            for sample in training_samples:
                field_text = sample.get("field_text", "")
                contextual_text = sample.get("contextual_text", "")
                predicted_variable = sample.get("predicted_variable", "")
                is_correct = sample.get("is_correct", True)
                
                # Combinar texto e contexto
                combined_text = f"{field_text} {contextual_text}".strip()
                
                if combined_text:
                    texts.append(combined_text)
                    # Label: 1 se correto, 0 se incorreto
                    labels.append(1 if is_correct else 0)
            
            if not texts:
                return None
            
            # Tokenizar
            encodings = self.tokenizer(
                texts,
                truncation=True,
                padding=True,
                max_length=512,
                return_tensors="pt"
            )
            
            # Criar dataset
            dataset = Dataset.from_dict({
                "input_ids": encodings["input_ids"].tolist(),
                "attention_mask": encodings["attention_mask"].tolist(),
                "labels": labels
            })
            
            logger.info(f"✅ Dataset preparado: {len(texts)} amostras")
            return dataset
            
        except Exception as e:
            logger.error(f"❌ Erro ao preparar dados: {e}")
            return None
    
    def fine_tune(self, training_dataset: Dataset, 
                  output_dir: str = "./fine_tuned_models",
                  num_epochs: int = 3,
                  batch_size: int = 16,
                  learning_rate: float = 2e-5) -> Dict[str, Any]:
        """Realiza fine-tuning do modelo"""
        if not TORCH_AVAILABLE or not self.model:
            return {
                "success": False,
                "error": "Modelo não disponível para fine-tuning"
            }
        
        try:
            logger.info(f"🚀 Iniciando fine-tuning: {len(training_dataset)} amostras")
            
            # Configurar argumentos de treinamento
            training_args = TrainingArguments(
                output_dir=output_dir,
                num_train_epochs=num_epochs,
                per_device_train_batch_size=batch_size,
                learning_rate=learning_rate,
                weight_decay=0.01,
                logging_dir=f"{output_dir}/logs",
                logging_steps=10,
                save_steps=100,
                eval_steps=100,
                evaluation_strategy="steps" if len(training_dataset) > 100 else "no"
            )
            
            # Data collator
            data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
            
            # Criar trainer
            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=training_dataset,
                data_collator=data_collator
            )
            
            # Treinar
            train_result = trainer.train()
            
            # Salvar modelo
            trainer.save_model()
            self.tokenizer.save_pretrained(output_dir)
            
            logger.info(f"✅ Fine-tuning concluído: {output_dir}")
            
            return {
                "success": True,
                "output_dir": output_dir,
                "training_loss": train_result.training_loss,
                "num_epochs": num_epochs,
                "num_samples": len(training_dataset)
            }
            
        except Exception as e:
            logger.error(f"❌ Erro no fine-tuning: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def load_fine_tuned_model(self, model_path: str) -> bool:
        """Carrega modelo fine-tuned"""
        if not TORCH_AVAILABLE:
            return False
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"✅ Modelo fine-tuned carregado: {model_path}")
            return True
        except Exception as e:
            logger.error(f"❌ Erro ao carregar modelo: {e}")
            return False

if __name__ == "__main__":
    # Teste básico
    print("🔍 Testando fine-tuning...")
    
    tuner = ModelFineTuner()
    print(f"✅ Fine-tuner inicializado: {tuner.model is not None}")
    
    # Exemplo de dados de treinamento
    samples = [
        {"field_text": "nome do titular", "contextual_text": "", "predicted_variable": "tit.nome", "is_correct": True},
        {"field_text": "cpf", "contextual_text": "", "predicted_variable": "tit.cpf", "is_correct": True}
    ]
    
    dataset = tuner.prepare_training_data(samples)
    if dataset:
        print(f"✅ Dataset preparado: {len(dataset)} amostras")
