#!/bin/bash
# Script para testar configuração, monitoramento e logging estruturado

echo "🧪 Testando Configuração, Monitoramento e Logging - PDFXY V2"

# Cores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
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

# Função para testar endpoint com dados
test_endpoint_with_data() {
    local name=$1
    local url=$2
    local expected_status=${3:-200}
    
    echo -n "Testando $name... "
    
    response=$(curl -s -w "%{http_code}" "$url" 2>/dev/null)
    status_code=$(echo "$response" | tail -c 4)
    data=$(echo "$response" | head -c -4)
    
    if [ "$status_code" = "$expected_status" ]; then
        echo -e "${GREEN}✅ OK${NC}"
        echo -e "${BLUE}📊 Dados: $(echo "$data" | jq -r '.timestamp // "N/A"' 2>/dev/null || echo "N/A")${NC}"
        return 0
    else
        echo -e "${RED}❌ FALHOU (Status: $status_code)${NC}"
        return 1
    fi
}

echo ""
echo "🔍 Verificando serviços básicos..."

# Testar health checks
test_endpoint "API Gateway" "http://localhost:8000/health"

echo ""
echo "📊 Verificando configuração..."

# Testar configuração
test_endpoint_with_data "Configuração" "http://localhost:8000/config"

echo ""
echo "📈 Verificando métricas avançadas..."

# Testar métricas
test_endpoint "Métricas Prometheus" "http://localhost:8000/metrics"
test_endpoint_with_data "Resumo das Métricas" "http://localhost:8000/metrics/summary"

echo ""
echo "🚨 Verificando alertas..."

# Testar alertas
test_endpoint_with_data "Alertas" "http://localhost:8000/alerts"

echo ""
echo "📋 Verificando análise de logs..."

# Testar análise de logs
test_endpoint_with_data "Análise de Logs" "http://localhost:8000/logs/analysis"

echo ""
echo "🔍 Verificando saúde dos serviços..."

# Verificar saúde dos serviços
test_endpoint_with_data "Saúde dos Serviços" "http://localhost:8000/services/health"

echo ""
echo "📊 Verificando estatísticas dos serviços..."

# Verificar estatísticas dos serviços
test_endpoint_with_data "Estatísticas dos Serviços" "http://localhost:8000/services/stats"

echo ""
echo "📋 Verificando estatísticas da fila..."

# Verificar estatísticas da fila
test_endpoint_with_data "Estatísticas da Fila" "http://localhost:8000/queue/stats"

echo ""
echo "🧪 Testando processamento com logging estruturado..."

# Testar processamento assíncrono
if [ -f "exemplos/dados_beneficiarios.pdf" ]; then
    echo -n "Testando processamento assíncrono com logging... "
    
    response=$(curl -s -X POST -F "file=@exemplos/dados_beneficiarios.pdf" http://localhost:8000/process-async 2>/dev/null)
    
    if echo "$response" | grep -q "processing_id"; then
        processing_id=$(echo "$response" | grep -o '"processing_id":"[^"]*"' | cut -d'"' -f4)
        echo -e "${GREEN}✅ OK${NC}"
        echo -e "${BLUE}📋 Processing ID: $processing_id${NC}"
        
        # Aguardar um pouco e verificar status
        echo "⏳ Aguardando processamento..."
        sleep 5
        
        status_response=$(curl -s "http://localhost:8000/process/$processing_id" 2>/dev/null)
        if echo "$status_response" | grep -q "status"; then
            status=$(echo "$status_response" | grep -o '"status":"[^"]*"' | cut -d'"' -f4)
            echo -e "${BLUE}📊 Status: $status${NC}"
        fi
    else
        echo -e "${RED}❌ FALHOU${NC}"
        echo "Resposta: $response"
    fi
else
    echo -e "${YELLOW}⚠️  Arquivo de exemplo não encontrado, pulando teste de processamento${NC}"
fi

echo ""
echo "📁 Verificando arquivos de log..."

# Verificar se os arquivos de log foram criados
if [ -d "logs" ]; then
    echo -e "${GREEN}✅ Diretório de logs existe${NC}"
    
    if [ -f "logs/api-gateway-v2.log" ]; then
        echo -e "${GREEN}✅ Arquivo de log da API Gateway existe${NC}"
        echo -e "${BLUE}📊 Tamanho: $(wc -l < logs/api-gateway-v2.log) linhas${NC}"
        
        # Mostrar últimas linhas do log
        echo "📋 Últimas 5 linhas do log:"
        tail -5 logs/api-gateway-v2.log | while read line; do
            echo -e "${BLUE}  $line${NC}"
        done
    else
        echo -e "${YELLOW}⚠️  Arquivo de log da API Gateway não encontrado${NC}"
    fi
else
    echo -e "${RED}❌ Diretório de logs não existe${NC}"
fi

echo ""
echo "🎯 Resumo dos testes:"

# Contar sucessos e falhas
total_tests=0
passed_tests=0

# Health checks
for service in "API Gateway"; do
    total_tests=$((total_tests + 1))
    if test_endpoint "$service" "http://localhost:8000/health" >/dev/null 2>&1; then
        passed_tests=$((passed_tests + 1))
    fi
done

# Configuração
total_tests=$((total_tests + 1))
if test_endpoint_with_data "Configuração" "http://localhost:8000/config" >/dev/null 2>&1; then
    passed_tests=$((passed_tests + 1))
fi

# Métricas
total_tests=$((total_tests + 1))
if test_endpoint "Métricas" "http://localhost:8000/metrics" >/dev/null 2>&1; then
    passed_tests=$((passed_tests + 1))
fi

# Alertas
total_tests=$((total_tests + 1))
if test_endpoint_with_data "Alertas" "http://localhost:8000/alerts" >/dev/null 2>&1; then
    passed_tests=$((passed_tests + 1))
fi

echo ""
echo "📊 Resultado: $passed_tests/$total_tests testes passaram"

if [ $passed_tests -eq $total_tests ]; then
    echo -e "${GREEN}🎉 Todos os testes passaram! Sistema de configuração, monitoramento e logging funcionando corretamente.${NC}"
    exit 0
else
    echo -e "${RED}⚠️  Alguns testes falharam. Verifique os logs: docker-compose logs${NC}"
    exit 1
fi
