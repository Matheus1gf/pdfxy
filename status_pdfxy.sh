#!/bin/bash

# =============================================================================
# PDFXY - Script para verificar status do sistema
# =============================================================================

# Cores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Função para verificar se uma porta está em uso
check_port() {
    local port=$1
    if lsof -Pi :$port -sTCP:LISTEN -t >/dev/null 2>&1; then
        return 0  # Porta em uso
    else
        return 1  # Porta livre
    fi
}

# Função para testar endpoint
test_endpoint() {
    local url=$1
    local service_name=$2
    
    if curl -s --connect-timeout 5 "$url" > /dev/null 2>&1; then
        return 0  # Online
    else
        return 1  # Offline
    fi
}

# Função para mostrar status de um serviço
show_service_status() {
    local port=$1
    local service_name=$2
    local url=$3
    
    if check_port $port; then
        if test_endpoint "$url" "$service_name"; then
            print_success "$service_name: ✅ Online (porta $port)"
        else
            print_warning "$service_name: ⚠️ Porta $port em uso mas endpoint não responde"
        fi
    else
        print_error "$service_name: ❌ Offline (porta $port)"
    fi
}

# Função para mostrar informações do sistema
show_system_info() {
    echo -e "${PURPLE}=============================================================================${NC}"
    echo -e "${PURPLE}📊 STATUS DO SISTEMA PDFXY${NC}"
    echo -e "${PURPLE}=============================================================================${NC}"
    
    # Verificar serviços
    show_service_status 8001 "AI Service" "http://localhost:8001/health"
    show_service_status 8002 "PDF Service" "http://localhost:8002/health"
    show_service_status 8000 "API Gateway" "http://localhost:8000/health"
    show_service_status 4200 "Frontend" "http://localhost:4200"
    
    echo ""
    echo -e "${CYAN}🔗 URLs do Sistema:${NC}"
    echo -e "   Frontend:       http://localhost:4200"
    echo -e "   API Gateway:   http://localhost:8000"
    echo -e "   AI Service:     http://localhost:8001"
    echo -e "   PDF Service:    http://localhost:8002"
    
    echo ""
    echo -e "${YELLOW}📁 Logs:${NC}"
    if [ -d "logs" ]; then
        echo -e "   AI Service:    logs/ai-service.log"
        echo -e "   PDF Service:   logs/pdf-service.log"
        echo -e "   API Gateway:   logs/api-gateway.log"
        echo -e "   Frontend:      logs/frontend.log"
    else
        echo -e "   Diretório de logs não encontrado"
    fi
    
    echo ""
    echo -e "${YELLOW}🛠️ Comandos:${NC}"
    echo -e "   Iniciar:        ./start_pdfxy.sh"
    echo -e "   Parar:          ./stop_pdfxy.sh"
    echo -e "   Status:         ./status_pdfxy.sh"
    
    echo -e "${PURPLE}=============================================================================${NC}"
}

# Função para mostrar PIDs se existirem
show_pids() {
    if [ -f .pdfxy_pids ]; then
        echo -e "${CYAN}📋 PIDs Salvos:${NC}"
        source .pdfxy_pids
        [ ! -z "$AI_PID" ] && echo -e "   AI Service:     $AI_PID"
        [ ! -z "$PDF_PID" ] && echo -e "   PDF Service:    $PDF_PID"
        [ ! -z "$GATEWAY_PID" ] && echo -e "   API Gateway:    $GATEWAY_PID"
        [ ! -z "$FRONTEND_PID" ] && echo -e "   Frontend:       $FRONTEND_PID"
        echo ""
    fi
}

# Função para mostrar uso de recursos
show_resource_usage() {
    echo -e "${CYAN}💻 Uso de Recursos:${NC}"
    
    # Mostrar processos Python
    python_processes=$(ps aux | grep -E "python.*app.py" | grep -v grep | wc -l)
    echo -e "   Processos Python: $python_processes"
    
    # Mostrar processos Node.js
    node_processes=$(ps aux | grep -E "node.*ng serve" | grep -v grep | wc -l)
    echo -e "   Processos Node.js: $node_processes"
    
    # Mostrar uso de memória
    memory_usage=$(ps -o pid,rss,comm -A | grep -E "(python|node)" | awk '{sum+=$2} END {print sum/1024 " MB"}')
    echo -e "   Memória total: $memory_usage"
    
    echo ""
}

# Função principal
main() {
    show_system_info
    show_pids
    show_resource_usage
    
    # Contar serviços online
    online_count=0
    total_count=4
    
    check_port 8001 && test_endpoint "http://localhost:8001/health" "AI Service" && ((online_count++))
    check_port 8002 && test_endpoint "http://localhost:8002/health" "PDF Service" && ((online_count++))
    check_port 8000 && test_endpoint "http://localhost:8000/health" "API Gateway" && ((online_count++))
    check_port 4200 && test_endpoint "http://localhost:4200" "Frontend" && ((online_count++))
    
    echo -e "${CYAN}📈 Resumo:${NC} $online_count/$total_count serviços online"
    
    if [ $online_count -eq $total_count ]; then
        print_success "🎉 Todos os serviços estão online!"
    elif [ $online_count -gt 0 ]; then
        print_warning "⚠️ Alguns serviços estão offline"
    else
        print_error "❌ Nenhum serviço está rodando"
    fi
}

# Executar função principal
main "$@"
