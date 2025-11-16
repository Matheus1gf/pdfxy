#!/bin/bash
# Script de inicialização do ambiente MLOps para PDFXY V2

echo "🔧 Configurando ambiente MLOps para PDFXY V2"

# Verificar se Docker está rodando
if ! docker info > /dev/null 2>&1; then
    echo "❌ Docker não está rodando. Por favor, inicie o Docker primeiro."
    exit 1
fi

# Criar diretórios necessários
echo "📁 Criando diretórios MLOps..."
mkdir -p mlflow_artifacts
mkdir -p dvc_remote
mkdir -p data/{experiments,models,datasets}
mkdir -p logs/mlops

# Verificar se MLflow está rodando
echo "🔍 Verificando MLflow..."
if curl -f http://localhost:5000/health > /dev/null 2>&1; then
    echo "✅ MLflow está rodando"
else
    echo "⚠️ MLflow não está rodando. Iniciando serviços..."
    docker-compose up -d mlflow postgres
    sleep 10
fi

# Verificar se PostgreSQL está rodando
echo "🔍 Verificando PostgreSQL..."
if docker exec pdfxy-postgres pg_isready -U pdfxy > /dev/null 2>&1; then
    echo "✅ PostgreSQL está rodando"
else
    echo "❌ PostgreSQL não está rodando"
    exit 1
fi

# Inicializar DVC (opcional)
echo "🔍 Verificando DVC..."
if command -v dvc &> /dev/null; then
    if [ ! -d ".dvc" ]; then
        echo "📊 Inicializando DVC..."
        dvc init
        dvc remote add -d storage ./dvc_remote
        echo "✅ DVC inicializado"
    else
        echo "✅ DVC já está inicializado"
    fi
else
    echo "ℹ️ DVC não está instalado (opcional)"
fi

# Configurar variáveis de ambiente
echo "🔧 Configurando variáveis de ambiente..."
export MLFLOW_TRACKING_URI="http://localhost:5000"
export MLFLOW_REGISTRY_URI="http://localhost:5000"
export MLFLOW_ARTIFACT_ROOT="./mlflow_artifacts"

# Criar arquivo .env se não existir
if [ ! -f ".env" ]; then
    echo "📝 Criando arquivo .env..."
    cat > .env << EOF
# MLOps Configuration
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_REGISTRY_URI=http://localhost:5000
MLFLOW_ARTIFACT_ROOT=./mlflow_artifacts

# Weights & Biases (opcional)
# WANDB_API_KEY=your_api_key_here
# WANDB_ENTITY=your_entity_here

# DVC (opcional)
# DVC_REMOTE_URL=./dvc_remote
EOF
    echo "✅ Arquivo .env criado"
fi

# Testar conexão com MLflow
echo "🧪 Testando conexão com MLflow..."
python3 -c "
import mlflow
try:
    mlflow.set_tracking_uri('http://localhost:5000')
    experiments = mlflow.search_experiments()
    print('✅ Conexão com MLflow estabelecida')
    print(f'📊 Experimentos encontrados: {len(experiments)}')
except Exception as e:
    print(f'❌ Erro na conexão com MLflow: {e}')
"

echo ""
echo "🎉 Ambiente MLOps configurado com sucesso!"
echo ""
echo "📊 Serviços disponíveis:"
echo "  - MLflow UI: http://localhost:5000"
echo "  - PostgreSQL: localhost:5432"
echo "  - Grafana: http://localhost:3000 (admin/admin123)"
echo "  - Prometheus: http://localhost:9090"
echo ""
echo "🔧 Comandos úteis:"
echo "  - Ver experimentos: mlflow ui"
echo "  - Listar experimentos: mlflow experiments list"
echo "  - Iniciar run: mlflow run ."
echo ""
echo "📝 Para usar MLOps nos módulos:"
echo "  from shared_libs_v2.mlops.mlops_config import experiment_tracker"
echo "  run_id = experiment_tracker.start_run('meu_experimento')"
echo "  experiment_tracker.log_metric('accuracy', 0.95)"
echo "  experiment_tracker.end_run()"
