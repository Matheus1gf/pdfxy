#!/bin/bash

# =============================================================================
# PDFXY - Script para parar o sistema
# =============================================================================

# Cores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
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

# Função para parar processo por PID
kill_by_pid() {
    local pid=$1
    local service_name=$2
    
    if [ ! -z "$pid" ] && kill -0 $pid 2>/dev/null; then
        print_status "Parando $service_name (PID: $pid)..."
        kill $pid 2>/dev/null || true
        sleep 2
        
        # Se ainda estiver rodando, forçar parada
        if kill -0 $pid 2>/dev/null; then
            print_warning "Forçando parada do $service_name..."
            kill -9 $pid 2>/dev/null || true
        fi
        print_success "$service_name parado"
    fi
}

# Função para parar processo por porta
kill_by_port() {
    local port=$1
    local service_name=$2
    
    if check_port $port; then
        print_status "Parando $service_name na porta $port..."
        lsof -ti:$port | xargs kill -9 2>/dev/null || true
        sleep 2
        print_success "$service_name parado"
    else
        print_status "$service_name já estava parado"
    fi
}

# Função principal
main() {
    echo -e "${BLUE}🛑 Parando sistema PDFXY...${NC}"
    
    # Carregar PIDs se existirem
    if [ -f .pdfxy_pids ]; then
        print_status "Carregando PIDs salvos..."
        source .pdfxy_pids
        
        # Parar processos por PID
        kill_by_pid "$AI_PID" "AI Service"
        kill_by_pid "$PDF_PID" "PDF Service"
        kill_by_pid "$GATEWAY_PID" "API Gateway"
        kill_by_pid "$FRONTEND_PID" "Frontend"
        
        # Remover arquivo de PIDs
        rm -f .pdfxy_pids
    else
        print_warning "Arquivo de PIDs não encontrado, parando por porta..."
    fi
    
    # Parar processos por porta como fallback
    kill_by_port 8001 "AI Service"
    kill_by_port 8002 "PDF Service"
    kill_by_port 8000 "API Gateway"
    kill_by_port 4200 "Frontend"
    
    # Verificar se todos os serviços foram parados
    echo ""
    print_status "Verificando status dos serviços..."
    
    if ! check_port 8001; then
        print_success "AI Service: ✅ Parado"
    else
        print_error "AI Service: ❌ Ainda rodando"
    fi
    
    if ! check_port 8002; then
        print_success "PDF Service: ✅ Parado"
    else
        print_error "PDF Service: ❌ Ainda rodando"
    fi
    
    if ! check_port 8000; then
        print_success "API Gateway: ✅ Parado"
    else
        print_error "API Gateway: ❌ Ainda rodando"
    fi
    
    if ! check_port 4200; then
        print_success "Frontend: ✅ Parado"
    else
        print_error "Frontend: ❌ Ainda rodando"
    fi
    
    print_success "🎉 Sistema PDFXY parado com sucesso!"
}

# Executar função principal
main "$@"
