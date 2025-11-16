#!/bin/bash
# Script para testar filas de mensagens do PDFXY V2

echo "🧪 Testando Filas de Mensagens - PDFXY V2"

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

# Função para testar processamento assíncrono
test_async_processing() {
    local pdf_file=$1
    
    if [ ! -f "$pdf_file" ]; then
        echo -e "${YELLOW}⚠️  Arquivo $pdf_file não encontrado, criando arquivo de teste${NC}"
        # Criar arquivo PDF de teste simples
        echo "%PDF-1.4
1 0 obj
<<
/Type /Catalog
/Pages 2 0 R
>>
endobj
2 0 obj
<<
/Type /Pages
/Kids [3 0 R]
/Count 1
>>
endobj
3 0 obj
<<
/Type /Page
/Parent 2 0 R
/MediaBox [0 0 612 792]
/Contents 4 0 R
>>
endobj
4 0 obj
<<
/Length 44
>>
stream
BT
/F1 12 Tf
100 700 Td
(Teste PDF) Tj
ET
endstream
endobj
xref
0 5
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000206 00000 n 
trailer
<<
/Size 5
/Root 1 0 R
>>
startxref
299
%%EOF" > "$pdf_file"
    fi
    
    echo -n "Testando processamento assíncrono de $pdf_file... "
    
    # Enviar para processamento assíncrono
    response=$(curl -s -X POST -F "file=@$pdf_file" http://localhost:8000/process-async 2>/dev/null)
    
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
        
        return 0
    else
        echo -e "${RED}❌ FALHOU${NC}"
        echo "Resposta: $response"
        return 1
    fi
}

echo ""
echo "🔍 Verificando serviços básicos..."

# Testar health checks
test_endpoint "API Gateway" "http://localhost:8000/health"
test_endpoint "Redis" "http://localhost:8000/queue/stats"

echo ""
echo "📊 Verificando estatísticas da fila..."

# Obter estatísticas da fila
queue_stats=$(curl -s http://localhost:8000/queue/stats 2>/dev/null)
if [ $? -eq 0 ]; then
    echo -e "${GREEN}✅ Estatísticas da fila obtidas${NC}"
    echo "$queue_stats" | jq . 2>/dev/null || echo "$queue_stats"
else
    echo -e "${RED}❌ Erro ao obter estatísticas da fila${NC}"
fi

echo ""
echo "🧪 Testando processamento assíncrono..."

# Testar com arquivo de exemplo
if [ -f "exemplos/dados_beneficiarios.pdf" ]; then
    test_async_processing "exemplos/dados_beneficiarios.pdf"
elif [ -f "exemplos/dadosproposta1.pdf" ]; then
    test_async_processing "exemplos/dadosproposta1.pdf"
else
    test_async_processing "teste.pdf"
fi

echo ""
echo "🔍 Verificando saúde dos serviços..."

# Verificar saúde dos serviços
services_health=$(curl -s http://localhost:8000/services/health 2>/dev/null)
if [ $? -eq 0 ]; then
    echo -e "${GREEN}✅ Saúde dos serviços obtida${NC}"
    echo "$services_health" | jq . 2>/dev/null || echo "$services_health"
else
    echo -e "${RED}❌ Erro ao obter saúde dos serviços${NC}"
fi

echo ""
echo "📈 Verificando métricas..."

# Verificar métricas
metrics_summary=$(curl -s http://localhost:8000/metrics/summary 2>/dev/null)
if [ $? -eq 0 ]; then
    echo -e "${GREEN}✅ Resumo das métricas obtido${NC}"
    echo "$metrics_summary" | jq . 2>/dev/null || echo "$metrics_summary"
else
    echo -e "${RED}❌ Erro ao obter métricas${NC}"
fi

echo ""
echo "🎯 Resumo dos testes:"

# Contar sucessos e falhas
total_tests=0
passed_tests=0

# Health checks
for service in "API Gateway" "Redis"; do
    total_tests=$((total_tests + 1))
    if test_endpoint "$service" "http://localhost:8000/health" >/dev/null 2>&1; then
        passed_tests=$((passed_tests + 1))
    fi
done

# Processamento assíncrono
total_tests=$((total_tests + 1))
if test_async_processing "teste.pdf" >/dev/null 2>&1; then
    passed_tests=$((passed_tests + 1))
fi

echo ""
echo "📊 Resultado: $passed_tests/$total_tests testes passaram"

if [ $passed_tests -eq $total_tests ]; then
    echo -e "${GREEN}🎉 Todos os testes passaram! Filas de mensagens funcionando corretamente.${NC}"
    exit 0
else
    echo -e "${RED}⚠️  Alguns testes falharam. Verifique os logs: docker-compose logs${NC}"
    exit 1
fi
