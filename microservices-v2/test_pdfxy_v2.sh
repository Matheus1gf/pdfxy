#!/bin/bash
# Script de teste para PDFXY V2

echo "🧪 Testando PDFXY V2 - Arquitetura de 4 Módulos"

# Cores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Função para testar endpoint
test_endpoint() {
    local name=$1
    local url=$2
    local expected_status=${3:-200}
    
    echo -n "Testando $name... "
    
    response=$(curl -s -o /dev/null -w "%{http_code}" "$url" 2>/dev/null)
    
    if [ "$response" = "$expected_status" ]; then
        echo -e "${GREEN}✅ OK${NC}"
        return 0
    else
        echo -e "${RED}❌ FALHOU (Status: $response)${NC}"
        return 1
    fi
}

# Função para testar processamento
test_processing() {
    local pdf_file=$1
    
    if [ ! -f "$pdf_file" ]; then
        echo -e "${YELLOW}⚠️  Arquivo $pdf_file não encontrado, pulando teste de processamento${NC}"
        return 0
    fi
    
    echo -n "Testando processamento de $pdf_file... "
    
    response=$(curl -s -X POST -F "file=@$pdf_file" http://localhost:8000/process 2>/dev/null)
    
    if echo "$response" | grep -q "success.*true"; then
        echo -e "${GREEN}✅ OK${NC}"
        return 0
    else
        echo -e "${RED}❌ FALHOU${NC}"
        echo "Resposta: $response"
        return 1
    fi
}

echo ""
echo "🔍 Verificando saúde dos serviços..."

# Testar health checks
test_endpoint "API Gateway" "http://localhost:8000/health"
test_endpoint "Módulo I (Pré-processamento)" "http://localhost:8001/health"
test_endpoint "Módulo II (Extração)" "http://localhost:8002/health"
test_endpoint "Módulo III (Mapeamento Semântico)" "http://localhost:8003/health"
test_endpoint "Módulo IV (Validação e Curadoria)" "http://localhost:8004/health"

echo ""
echo "📊 Verificando endpoints de monitoramento..."

test_endpoint "Prometheus" "http://localhost:9090"
test_endpoint "Grafana" "http://localhost:3000"
test_endpoint "MLflow" "http://localhost:5000"

echo ""
echo "🔧 Testando funcionalidades específicas..."

# Testar endpoints específicos
test_endpoint "API Gateway Root" "http://localhost:8000/"
test_endpoint "API Gateway Services" "http://localhost:8000/services"
test_endpoint "API Gateway Stats" "http://localhost:8000/stats"

echo ""
echo "📝 Testando processamento de PDF..."

# Testar processamento com arquivos de exemplo
if [ -f "exemplos/dados_beneficiarios.pdf" ]; then
    test_processing "exemplos/dados_beneficiarios.pdf"
fi

if [ -f "exemplos/dadosproposta1.pdf" ]; then
    test_processing "exemplos/dadosproposta1.pdf"
fi

echo ""
echo "📈 Verificando métricas de qualidade..."

# Testar métricas
stats_response=$(curl -s http://localhost:8000/stats 2>/dev/null)
if echo "$stats_response" | grep -q "total_processed"; then
    echo -e "${GREEN}✅ Estatísticas disponíveis${NC}"
else
    echo -e "${RED}❌ Estatísticas não disponíveis${NC}"
fi

echo ""
echo "🎯 Resumo dos testes:"

# Contar sucessos e falhas
total_tests=0
passed_tests=0

# Health checks
for service in "API Gateway" "Módulo I" "Módulo II" "Módulo III" "Módulo IV"; do
    total_tests=$((total_tests + 1))
    if test_endpoint "$service" "http://localhost:800$((total_tests - 1))/health" >/dev/null 2>&1; then
        passed_tests=$((passed_tests + 1))
    fi
done

# Monitoramento
for service in "Prometheus" "Grafana" "MLflow"; do
    total_tests=$((total_tests + 1))
    if test_endpoint "$service" "http://localhost:9090" >/dev/null 2>&1; then
        passed_tests=$((passed_tests + 1))
    fi
done

echo ""
echo "📊 Resultado: $passed_tests/$total_tests testes passaram"

if [ $passed_tests -eq $total_tests ]; then
    echo -e "${GREEN}🎉 Todos os testes passaram! Sistema funcionando corretamente.${NC}"
    exit 0
else
    echo -e "${RED}⚠️  Alguns testes falharam. Verifique os logs: docker-compose logs${NC}"
    exit 1
fi
