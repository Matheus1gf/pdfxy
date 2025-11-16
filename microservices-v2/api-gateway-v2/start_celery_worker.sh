#!/bin/bash
# Script para iniciar worker Celery do PDFXY V2

echo "🚀 Iniciando Worker Celery - PDFXY V2"

# Configurações
CELERY_APP="src.services.celery_config:celery_app"
CELERY_BROKER="redis://localhost:6379/0"
CELERY_RESULT_BACKEND="redis://localhost:6379/0"
WORKER_CONCURRENCY=4
WORKER_LOGLEVEL="info"

# Criar diretório de logs se não existir
mkdir -p logs

# Função para verificar se Redis está rodando
check_redis() {
    echo "🔍 Verificando Redis..."
    if redis-cli ping > /dev/null 2>&1; then
        echo "✅ Redis está rodando"
        return 0
    else
        echo "❌ Redis não está rodando. Inicie com: docker-compose up redis"
        return 1
    fi
}

# Função para iniciar worker
start_worker() {
    echo "🚀 Iniciando worker Celery..."
    
    celery -A $CELERY_APP worker \
        --broker=$CELERY_BROKER \
        --result-backend=$CELERY_RESULT_BACKEND \
        --concurrency=$WORKER_CONCURRENCY \
        --loglevel=$WORKER_LOGLEVEL \
        --logfile=logs/celery_worker.log \
        --pidfile=logs/celery_worker.pid \
        --detach \
        --queues=pdfxy_default,pdfxy_processing,pdfxy_preprocessing,pdfxy_extraction,pdfxy_semantic,pdfxy_validation
}

# Função para iniciar beat scheduler
start_beat() {
    echo "⏰ Iniciando beat scheduler..."
    
    celery -A $CELERY_APP beat \
        --broker=$CELERY_BROKER \
        --logfile=logs/celery_beat.log \
        --pidfile=logs/celery_beat.pid \
        --detach
}

# Função para iniciar flower (monitoramento)
start_flower() {
    echo "🌸 Iniciando Flower (monitoramento)..."
    
    celery -A $CELERY_APP flower \
        --broker=$CELERY_BROKER \
        --port=5555 \
        --logfile=logs/celery_flower.log \
        --pidfile=logs/celery_flower.pid \
        --detach
}

# Função para parar workers
stop_workers() {
    echo "🛑 Parando workers Celery..."
    
    # Parar worker
    if [ -f logs/celery_worker.pid ]; then
        kill $(cat logs/celery_worker.pid) 2>/dev/null
        rm logs/celery_worker.pid
    fi
    
    # Parar beat
    if [ -f logs/celery_beat.pid ]; then
        kill $(cat logs/celery_beat.pid) 2>/dev/null
        rm logs/celery_beat.pid
    fi
    
    # Parar flower
    if [ -f logs/celery_flower.pid ]; then
        kill $(cat logs/celery_flower.pid) 2>/dev/null
        rm logs/celery_flower.pid
    fi
    
    echo "✅ Workers parados"
}

# Função para mostrar status
show_status() {
    echo "📊 Status dos workers Celery:"
    
    # Status do worker
    if [ -f logs/celery_worker.pid ]; then
        echo "✅ Worker: Rodando (PID: $(cat logs/celery_worker.pid))"
    else
        echo "❌ Worker: Parado"
    fi
    
    # Status do beat
    if [ -f logs/celery_beat.pid ]; then
        echo "✅ Beat: Rodando (PID: $(cat logs/celery_beat.pid))"
    else
        echo "❌ Beat: Parado"
    fi
    
    # Status do flower
    if [ -f logs/celery_flower.pid ]; then
        echo "✅ Flower: Rodando (PID: $(cat logs/celery_flower.pid))"
        echo "🌐 Flower UI: http://localhost:5555"
    else
        echo "❌ Flower: Parado"
    fi
}

# Função para mostrar logs
show_logs() {
    echo "📋 Logs dos workers:"
    
    if [ -f logs/celery_worker.log ]; then
        echo "--- Worker Log ---"
        tail -20 logs/celery_worker.log
    fi
    
    if [ -f logs/celery_beat.log ]; then
        echo "--- Beat Log ---"
        tail -10 logs/celery_beat.log
    fi
}

# Função para mostrar filas
show_queues() {
    echo "📋 Status das filas:"
    celery -A $CELERY_APP inspect active
    echo ""
    celery -A $CELERY_APP inspect scheduled
    echo ""
    celery -A $CELERY_APP inspect reserved
}

# Função para limpar filas
clear_queues() {
    echo "🧹 Limpando filas..."
    celery -A $CELERY_APP purge
    echo "✅ Filas limpas"
}

# Menu principal
case "$1" in
    start)
        if check_redis; then
            start_worker
            start_beat
            start_flower
            echo "🎉 Workers Celery iniciados!"
            show_status
        fi
        ;;
    stop)
        stop_workers
        ;;
    restart)
        stop_workers
        sleep 2
        if check_redis; then
            start_worker
            start_beat
            start_flower
            echo "🔄 Workers Celery reiniciados!"
            show_status
        fi
        ;;
    status)
        show_status
        ;;
    logs)
        show_logs
        ;;
    queues)
        show_queues
        ;;
    clear)
        clear_queues
        ;;
    *)
        echo "Uso: $0 {start|stop|restart|status|logs|queues|clear}"
        echo ""
        echo "Comandos:"
        echo "  start   - Inicia workers Celery"
        echo "  stop    - Para workers Celery"
        echo "  restart - Reinicia workers Celery"
        echo "  status  - Mostra status dos workers"
        echo "  logs    - Mostra logs dos workers"
        echo "  queues  - Mostra status das filas"
        echo "  clear   - Limpa todas as filas"
        echo ""
        echo "URLs importantes:"
        echo "  Flower UI: http://localhost:5555"
        echo "  API Gateway: http://localhost:8000"
        echo "  Redis: localhost:6379"
        exit 1
        ;;
esac
