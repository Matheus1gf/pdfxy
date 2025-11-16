"""
MLOps Configuration para PDFXY V2
Configuração centralizada para experimentos, tracking e deployment de modelos
"""

import os
import logging
from typing import Dict, Any, Optional, List
from datetime import datetime
import json
import yaml

# MLflow
try:
    import mlflow
    import mlflow.sklearn
    import mlflow.pytorch
    import mlflow.tensorflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

# DVC
try:
    import dvc.api
    DVC_AVAILABLE = True
except ImportError:
    DVC_AVAILABLE = False

# Weights & Biases
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

logger = logging.getLogger(__name__)

class MLOpsConfig:
    """Configuração centralizada do MLOps"""
    
    def __init__(self):
        self.config = self._load_config()
        self._setup_mlflow()
        self._setup_wandb()
        self._setup_dvc()
    
    def _load_config(self) -> Dict[str, Any]:
        """Carrega configuração do MLOps"""
        default_config = {
            "mlflow": {
                "tracking_uri": os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
                "experiment_name": "pdfxy-v2",
                "registry_uri": os.getenv("MLFLOW_REGISTRY_URI", "http://localhost:5000"),
                "artifact_root": os.getenv("MLFLOW_ARTIFACT_ROOT", "./mlflow_artifacts"),
                "backend_store_uri": os.getenv("MLFLOW_BACKEND_STORE_URI", "postgresql://mlflow:pdfxy123@localhost:5432/mlflow")
            },
            "wandb": {
                "project": "pdfxy-v2",
                "entity": os.getenv("WANDB_ENTITY", None),
                "api_key": os.getenv("WANDB_API_KEY", None)
            },
            "dvc": {
                "remote_url": os.getenv("DVC_REMOTE_URL", "./dvc_remote"),
                "data_dir": "./data"
            },
            "experiments": {
                "default_tags": ["pdfxy", "v2"],
                "auto_log": True,
                "log_models": True,
                "log_artifacts": True
            }
        }
        
        # Tentar carregar arquivo de configuração
        config_path = os.getenv("MLOPS_CONFIG_PATH", "./config/mlops_config.yaml")
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    file_config = yaml.safe_load(f)
                    default_config.update(file_config)
            except Exception as e:
                logger.warning(f"Erro ao carregar configuração MLOps: {e}")
        
        return default_config
    
    def _setup_mlflow(self):
        """Configura MLflow"""
        if MLFLOW_AVAILABLE:
            try:
                mlflow.set_tracking_uri(self.config["mlflow"]["tracking_uri"])
                mlflow.set_registry_uri(self.config["mlflow"]["registry_uri"])
                
                # Criar experimento se não existir
                try:
                    experiment = mlflow.get_experiment_by_name(self.config["mlflow"]["experiment_name"])
                    if experiment is None:
                        mlflow.create_experiment(self.config["mlflow"]["experiment_name"])
                except Exception as e:
                    logger.warning(f"Erro ao criar experimento MLflow: {e}")
                
                logger.info("✅ MLflow configurado com sucesso")
            except Exception as e:
                logger.error(f"❌ Erro na configuração MLflow: {e}")
        else:
            logger.warning("⚠️ MLflow não está disponível")
    
    def _setup_wandb(self):
        """Configura Weights & Biases"""
        if WANDB_AVAILABLE and self.config["wandb"]["api_key"]:
            try:
                wandb.login(key=self.config["wandb"]["api_key"])
                logger.info("✅ Weights & Biases configurado com sucesso")
            except Exception as e:
                logger.warning(f"⚠️ Erro na configuração W&B: {e}")
        else:
            logger.info("ℹ️ Weights & Biases não configurado (opcional)")
    
    def _setup_dvc(self):
        """Configura DVC"""
        if DVC_AVAILABLE:
            try:
                # Verificar se é um repositório DVC
                if os.path.exists(".dvc"):
                    logger.info("✅ DVC detectado e configurado")
                else:
                    logger.info("ℹ️ DVC não inicializado (opcional)")
            except Exception as e:
                logger.warning(f"⚠️ Erro na configuração DVC: {e}")
        else:
            logger.info("ℹ️ DVC não está disponível")

class ExperimentTracker:
    """Tracker de experimentos unificado"""
    
    def __init__(self, config: MLOpsConfig):
        self.config = config
        self.active_run = None
    
    def start_run(self, run_name: Optional[str] = None, tags: Optional[List[str]] = None) -> str:
        """Inicia um novo experimento"""
        try:
            run_name = run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            tags = tags or self.config.config["experiments"]["default_tags"]
            
            # MLflow
            if MLFLOW_AVAILABLE:
                mlflow.set_experiment(self.config.config["mlflow"]["experiment_name"])
                self.active_run = mlflow.start_run(run_name=run_name, tags=dict(zip(tags, [True] * len(tags))))
                logger.info(f"🧪 Experimento iniciado: {run_name}")
                return self.active_run.info.run_id
            
            return "no_tracking"
            
        except Exception as e:
            logger.error(f"❌ Erro ao iniciar experimento: {e}")
            return "error"
    
    def log_metric(self, key: str, value: float, step: Optional[int] = None):
        """Registra uma métrica"""
        try:
            if MLFLOW_AVAILABLE and self.active_run:
                mlflow.log_metric(key, value, step)
            
            if WANDB_AVAILABLE and wandb.run:
                wandb.log({key: value}, step=step)
                
        except Exception as e:
            logger.error(f"❌ Erro ao registrar métrica {key}: {e}")
    
    def log_params(self, params: Dict[str, Any]):
        """Registra parâmetros"""
        try:
            if MLFLOW_AVAILABLE and self.active_run:
                mlflow.log_params(params)
            
            if WANDB_AVAILABLE and wandb.run:
                wandb.config.update(params)
                
        except Exception as e:
            logger.error(f"❌ Erro ao registrar parâmetros: {e}")
    
    def log_artifact(self, artifact_path: str, artifact_type: str = "file"):
        """Registra um artefato"""
        try:
            if MLFLOW_AVAILABLE and self.active_run:
                mlflow.log_artifact(artifact_path)
            
            if WANDB_AVAILABLE and wandb.run:
                wandb.log_artifact(artifact_path, type=artifact_type)
                
        except Exception as e:
            logger.error(f"❌ Erro ao registrar artefato {artifact_path}: {e}")
    
    def log_model(self, model, model_name: str, model_type: str = "sklearn"):
        """Registra um modelo"""
        try:
            if MLFLOW_AVAILABLE and self.active_run:
                if model_type == "sklearn":
                    mlflow.sklearn.log_model(model, model_name)
                elif model_type == "pytorch":
                    mlflow.pytorch.log_model(model, model_name)
                elif model_type == "tensorflow":
                    mlflow.tensorflow.log_model(model, model_name)
            
            logger.info(f"📦 Modelo registrado: {model_name}")
                
        except Exception as e:
            logger.error(f"❌ Erro ao registrar modelo {model_name}: {e}")
    
    def end_run(self):
        """Finaliza o experimento"""
        try:
            if MLFLOW_AVAILABLE and self.active_run:
                mlflow.end_run()
            
            if WANDB_AVAILABLE and wandb.run:
                wandb.finish()
            
            self.active_run = None
            logger.info("🏁 Experimento finalizado")
                
        except Exception as e:
            logger.error(f"❌ Erro ao finalizar experimento: {e}")

class ModelRegistry:
    """Registry de modelos"""
    
    def __init__(self, config: MLOpsConfig):
        self.config = config
    
    def register_model(self, model_name: str, run_id: str, stage: str = "None") -> str:
        """Registra um modelo no registry"""
        try:
            if MLFLOW_AVAILABLE:
                model_version = mlflow.register_model(
                    f"runs:/{run_id}/model",
                    model_name,
                    tags={"stage": stage, "timestamp": datetime.now().isoformat()}
                )
                logger.info(f"📋 Modelo registrado: {model_name} v{model_version.version}")
                return model_version.version
            else:
                logger.warning("MLflow não disponível para registry")
                return "no_registry"
                
        except Exception as e:
            logger.error(f"❌ Erro ao registrar modelo {model_name}: {e}")
            return "error"
    
    def promote_model(self, model_name: str, version: str, stage: str):
        """Promove um modelo para um stage específico"""
        try:
            if MLFLOW_AVAILABLE:
                client = mlflow.tracking.MlflowClient()
                client.transition_model_version_stage(
                    name=model_name,
                    version=version,
                    stage=stage
                )
                logger.info(f"🚀 Modelo promovido: {model_name} v{version} -> {stage}")
                
        except Exception as e:
            logger.error(f"❌ Erro ao promover modelo {model_name}: {e}")
    
    def get_model(self, model_name: str, stage: str = "Production"):
        """Recupera um modelo do registry"""
        try:
            if MLFLOW_AVAILABLE:
                model_uri = f"models:/{model_name}/{stage}"
                model = mlflow.sklearn.load_model(model_uri)
                logger.info(f"📥 Modelo carregado: {model_name} ({stage})")
                return model
            else:
                logger.warning("MLflow não disponível para carregar modelo")
                return None
                
        except Exception as e:
            logger.error(f"❌ Erro ao carregar modelo {model_name}: {e}")
            return None

class DataVersioning:
    """Versionamento de dados com DVC"""
    
    def __init__(self, config: MLOpsConfig):
        self.config = config
    
    def add_data(self, data_path: str, message: str = "Add data"):
        """Adiciona dados ao versionamento"""
        try:
            if DVC_AVAILABLE and os.path.exists(".dvc"):
                import subprocess
                subprocess.run(["dvc", "add", data_path], check=True)
                subprocess.run(["git", "add", f"{data_path}.dvc"], check=True)
                subprocess.run(["git", "commit", "-m", message], check=True)
                logger.info(f"📊 Dados versionados: {data_path}")
                return True
            else:
                logger.info("DVC não configurado, pulando versionamento")
                return False
                
        except Exception as e:
            logger.error(f"❌ Erro ao versionar dados {data_path}: {e}")
            return False
    
    def push_data(self):
        """Envia dados para o remote"""
        try:
            if DVC_AVAILABLE and os.path.exists(".dvc"):
                import subprocess
                subprocess.run(["dvc", "push"], check=True)
                logger.info("📤 Dados enviados para remote")
                return True
            else:
                logger.info("DVC não configurado, pulando push")
                return False
                
        except Exception as e:
            logger.error(f"❌ Erro ao enviar dados: {e}")
            return False

# Instâncias globais
mlops_config = MLOpsConfig()
experiment_tracker = ExperimentTracker(mlops_config)
model_registry = ModelRegistry(mlops_config)
data_versioning = DataVersioning(mlops_config)
