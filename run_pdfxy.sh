#!/bin/bash

# =============================================================================
# PDFXY - Sistema de Mapeamento Automático de PDFs com IA
# Script de execução contínua do sistema
# =============================================================================

set -e  # Parar em caso de erro

# Cores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Função para imprimir com cores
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

print_header() {
    echo -e "${PURPLE}=============================================================================${NC}"
    echo -e "${PURPLE}🚀 PDFXY - Sistema de Mapeamento Automático de PDFs com IA${NC}"
    echo -e "${PURPLE}=============================================================================${NC}"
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

# Função para matar processos em portas específicas
kill_port() {
    local port=$1
    local service_name=$2
    
    if check_port $port; then
        print_warning "Porta $port já está em uso. Parando processo anterior..."
        lsof -ti:$port | xargs kill -9 2>/dev/null || true
        sleep 2
    fi
}

# Função para verificar dependências
check_dependencies() {
    print_status "Verificando dependências..."
    
    # Verificar Python
    if ! command -v python3 &> /dev/null; then
        print_error "Python3 não encontrado. Instale Python 3.9+"
        exit 1
    fi
    
    # Verificar Node.js
    if ! command -v node &> /dev/null; then
        print_error "Node.js não encontrado. Instale Node.js 16+"
        exit 1
    fi
    
    # Verificar npm
    if ! command -v npm &> /dev/null; then
        print_error "npm não encontrado. Instale npm"
        exit 1
    fi
    
    print_success "Todas as dependências estão instaladas"
}

detect_gpu_profile() {
    if python3 -c "import torch; import os; import sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
        export GPU_PROFILE=${GPU_PROFILE:-gpu}
        export USE_GPU_MODE=${USE_GPU_MODE:-1}
        export USE_YOLO_DETECTOR=${USE_YOLO_DETECTOR:-1}
        export USE_LAYOUTLM=${USE_LAYOUTLM:-1}
        export USE_DONUT=${USE_DONUT:-1}
        print_success "Perfil GPU detectado: modelos avançados ativados"
    else
        export GPU_PROFILE=${GPU_PROFILE:-cpu}
        export USE_GPU_MODE=${USE_GPU_MODE:-0}
        print_warning "GPU não detectada. Executando em modo CPU (heurístico)."
    fi
}

# Função para criar ambiente virtual Python
setup_python_env() {
    print_status "Configurando ambiente Python..."
    
    if [ ! -d "microservices-venv" ]; then
        print_status "Criando ambiente virtual Python..."
        python3 -m venv microservices-venv
    fi
    
    print_status "Ativando ambiente virtual e instalando dependências..."
    source microservices-venv/bin/activate
    
    # Instalar dependências Python centralizadas
    pip install --quiet -r requirements.txt
    
    print_success "Ambiente Python configurado"
}

# Função para configurar frontend
setup_frontend() {
    print_status "Configurando frontend Angular..."
    
    cd frontend/pdfxy-frontend
    
    # Verificar se node_modules existe
    if [ ! -d "node_modules" ]; then
        print_status "Instalando dependências do frontend..."
        npm install --legacy-peer-deps --silent
    fi
    
    # Configurar Node.js para compatibilidade com Angular 11
    export NODE_OPTIONS="--openssl-legacy-provider"
    
    cd ../..
    print_success "Frontend configurado"
}

# Função para iniciar microsserviços
start_microservices() {
    print_status "Iniciando microsserviços..."
    detect_gpu_profile()
    
    # Ativar ambiente virtual
    source microservices-venv/bin/activate
    
    # Matar processos em portas específicas
    kill_port 8001 "AI Service"
    kill_port 8002 "PDF Service"
    kill_port 8000 "API Gateway"
    kill_port 4200 "Frontend"
    
    # Iniciar AI Service
    print_status "Iniciando AI Service (porta 8001)..."
    cd microservices/ai-service
    python3 app.py > ../../logs/ai-service.log 2>&1 &
    AI_PID=$!
    cd ../..
    
    # Aguardar AI Service inicializar
    sleep 3
    
    # Verificar se AI Service está rodando
    if ! check_port 8001; then
        print_error "AI Service falhou ao iniciar"
        exit 1
    fi
    print_success "AI Service iniciado (PID: $AI_PID)"
    
    # Iniciar PDF Service
    print_status "Iniciando PDF Service (porta 8002)..."
    cd microservices/pdf-service
    python3 app.py > ../../logs/pdf-service.log 2>&1 &
    PDF_PID=$!
    cd ../..
    
    # Aguardar PDF Service inicializar
    sleep 3
    
    # Verificar se PDF Service está rodando
    if ! check_port 8002; then
        print_error "PDF Service falhou ao iniciar"
        exit 1
    fi
    print_success "PDF Service iniciado (PID: $PDF_PID)"
    
    # Iniciar API Gateway
    print_status "Iniciando API Gateway (porta 8000)..."
    cd microservices/api-gateway
    python3 app.py > ../../logs/api-gateway.log 2>&1 &
    GATEWAY_PID=$!
    cd ../..
    
    # Aguardar API Gateway inicializar
    sleep 3
    
    # Verificar se API Gateway está rodando
    if ! check_port 8000; then
        print_error "API Gateway falhou ao iniciar"
        exit 1
    fi
    print_success "API Gateway iniciado (PID: $GATEWAY_PID)"
}

# Função para iniciar frontend
start_frontend() {
    print_status "Iniciando frontend Angular (porta 4200)..."
    
    cd frontend/pdfxy-frontend
    
    # Configurar Node.js para compatibilidade
    export NODE_OPTIONS="--openssl-legacy-provider"
    
    # Iniciar frontend
    npm start > ../../logs/frontend.log 2>&1 &
    FRONTEND_PID=$!
    
    cd ../..
    
    # Aguardar frontend inicializar
    print_status "Aguardando frontend inicializar (pode levar até 60 segundos)..."
    
    # Aguardar até 60 segundos
    for i in {1..60}; do
        if check_port 4200; then
            print_success "Frontend iniciado (PID: $FRONTEND_PID)"
            break
        fi
        if [ $i -eq 60 ]; then
            print_warning "Frontend demorou para inicializar, mas pode estar funcionando"
        fi
        sleep 1
    done
}

# Função para testar serviços
test_services() {
    print_status "Testando serviços..."
    
    # Testar AI Service
    if curl -s http://localhost:8001/health > /dev/null; then
        print_success "AI Service: ✅ Online"
    else
        print_error "AI Service: ❌ Offline"
    fi
    
    # Testar PDF Service
    if curl -s http://localhost:8002/health > /dev/null; then
        print_success "PDF Service: ✅ Online"
    else
        print_error "PDF Service: ❌ Offline"
    fi
    
    # Testar API Gateway
    if curl -s http://localhost:8000/health > /dev/null; then
        print_success "API Gateway: ✅ Online"
    else
        print_error "API Gateway: ❌ Offline"
    fi
    
    # Testar Frontend
    if curl -s http://localhost:4200 > /dev/null; then
        print_success "Frontend: ✅ Online"
    else
        print_warning "Frontend: ⚠️ Pode estar inicializando ainda"
    fi
}

# Função para mostrar informações do sistema
show_system_info() {
    echo -e "${CYAN}=============================================================================${NC}"
    echo -e "${CYAN}📊 INFORMAÇÕES DO SISTEMA${NC}"
    echo -e "${CYAN}=============================================================================${NC}"
    echo -e "${GREEN}🤖 AI Service:${NC}     http://localhost:8001"
    echo -e "${GREEN}📄 PDF Service:${NC}    http://localhost:8002"
    echo -e "${GREEN}🌐 API Gateway:${NC}    http://localhost:8000"
    echo -e "${GREEN}🅰️ Frontend:${NC}       http://localhost:4200"
    echo ""
    echo -e "${YELLOW}📁 Logs:${NC}"
    echo -e "   AI Service:    logs/ai-service.log"
    echo -e "   PDF Service:   logs/pdf-service.log"
    echo -e "   API Gateway:   logs/api-gateway.log"
    echo -e "   Frontend:      logs/frontend.log"
    echo ""
    echo -e "${YELLOW}🛑 Para parar o sistema:${NC} ./stop_pdfxy.sh"
    echo -e "${YELLOW}📊 Para verificar status:${NC} ./status_pdfxy.sh"
    echo -e "${CYAN}=============================================================================${NC}"
}

# Função para salvar PIDs
save_pids() {
    echo "AI_PID=$AI_PID" > .pdfxy_pids
    echo "PDF_PID=$PDF_PID" >> .pdfxy_pids
    echo "GATEWAY_PID=$GATEWAY_PID" >> .pdfxy_pids
    echo "FRONTEND_PID=$FRONTEND_PID" >> .pdfxy_pids
}

# Função para manter sistema rodando
keep_running() {
    print_success "🎉 Sistema PDFXY iniciado com sucesso!"
    print_status "Acesse http://localhost:4200 para usar o sistema"
    print_status "Pressione Ctrl+C para parar o sistema"
    
    # Manter script rodando e monitorar serviços
    while true; do
        sleep 30
        
        # Verificar se serviços ainda estão rodando
        if ! check_port 8001; then
            print_error "AI Service parou inesperadamente!"
        fi
        
        if ! check_port 8002; then
            print_error "PDF Service parou inesperadamente!"
        fi
        
        if ! check_port 8000; then
            print_error "API Gateway parou inesperadamente!"
        fi
        
        if ! check_port 4200; then
            print_warning "Frontend pode ter parado"
        fi
    done
}

# Função de limpeza ao sair
cleanup() {
    echo ""
    print_warning "Parando sistema PDFXY..."
    
    # Carregar PIDs se existirem
    if [ -f .pdfxy_pids ]; then
        source .pdfxy_pids
        
        # Parar processos
        [ ! -z "$AI_PID" ] && kill $AI_PID 2>/dev/null || true
        [ ! -z "$PDF_PID" ] && kill $PDF_PID 2>/dev/null || true
        [ ! -z "$GATEWAY_PID" ] && kill $GATEWAY_PID 2>/dev/null || true
        [ ! -z "$FRONTEND_PID" ] && kill $FRONTEND_PID 2>/dev/null || true
        
        # Remover arquivo de PIDs
        rm -f .pdfxy_pids
    fi
    
    # Matar processos por porta como fallback
    kill_port 8001 "AI Service"
    kill_port 8002 "PDF Service"
    kill_port 8000 "API Gateway"
    kill_port 4200 "Frontend"
    
    print_success "Sistema PDFXY parado"
}

# Configurar trap para limpeza ao sair
trap cleanup EXIT INT TERM

# Função principal
main() {
    print_header
    
    # Criar diretório de logs
    mkdir -p logs
    
    # Verificar dependências
    check_dependencies
    
    # Configurar ambiente Python
    setup_python_env
    
    # Configurar frontend
    setup_frontend
    
    # Iniciar microsserviços
    start_microservices
    
    # Iniciar frontend
    start_frontend
    
    # Salvar PIDs
    save_pids
    
    # Testar serviços
    test_services
    
    # Mostrar informações do sistema
    show_system_info
    
    # Manter sistema rodando
    keep_running
}

# Executar função principal
main "$@"
