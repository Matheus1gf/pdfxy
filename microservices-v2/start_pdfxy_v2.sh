#!/bin/bash
# Script de inicialização do PDFXY V2

echo "🚀 Iniciando PDFXY V2 - Arquitetura de 4 Módulos"

# Verificar se Docker está rodando
if ! docker info > /dev/null 2>&1; then
    echo "❌ Docker não está rodando. Por favor, inicie o Docker primeiro."
    exit 1
fi

# Criar diretórios necessários
echo "📁 Criando diretórios..."
mkdir -p data/{temp,input,output,models,ontology,vocabulary,golden-samples,outliers,metrics}
mkdir -p logs
mkdir -p monitoring/{grafana/{dashboards,datasources},prometheus}

# Parar containers existentes
echo "🛑 Parando containers existentes..."
docker-compose down

# Construir e iniciar serviços
echo "🔨 Construindo e iniciando serviços..."
docker-compose up --build -d

# Aguardar serviços ficarem prontos
echo "⏳ Aguardando serviços ficarem prontos..."
sleep 30

# Verificar saúde dos serviços
echo "🏥 Verificando saúde dos serviços..."
services=("api-gateway-v2:8000" "module-1-preprocessing:8001" "module-2-extraction:8002" "module-3-semantic-mapping:8003" "module-4-validation-curation:8004")

for service in "${services[@]}"; do
    name=$(echo $service | cut -d: -f1)
    port=$(echo $service | cut -d: -f2)
    
    if curl -f http://localhost:$port/health > /dev/null 2>&1; then
        echo "✅ $name está saudável"
    else
        echo "❌ $name não está respondendo"
    fi
done

echo ""
echo "🎉 PDFXY V2 iniciado com sucesso!"
echo ""
echo "📊 Serviços disponíveis:"
echo "  - API Gateway: http://localhost:8000"
echo "  - Módulo I (Pré-processamento): http://localhost:8001"
echo "  - Módulo II (Extração): http://localhost:8002"
echo "  - Módulo III (Mapeamento Semântico): http://localhost:8003"
echo "  - Módulo IV (Validação e Curadoria): http://localhost:8004"
echo ""
echo "🔧 Ferramentas de monitoramento:"
echo "  - Grafana: http://localhost:3000 (admin/admin123)"
echo "  - Prometheus: http://localhost:9090"
echo "  - MLflow: http://localhost:5000"
echo ""
echo "📝 Para testar o sistema:"
echo "  curl -X POST -F 'file=@exemplo.pdf' http://localhost:8000/process"
echo ""
echo "📋 Para ver logs:"
echo "  docker-compose logs -f"
echo ""
echo "🛑 Para parar o sistema:"
echo "  docker-compose down"
