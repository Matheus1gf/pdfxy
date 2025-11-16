#!/bin/bash
# Script para parar o PDFXY V2

echo "🛑 Parando PDFXY V2..."

# Parar todos os containers
docker-compose down

# Remover volumes se solicitado
if [ "$1" = "--clean" ]; then
    echo "🧹 Removendo volumes..."
    docker-compose down -v
    docker volume prune -f
fi

echo "✅ PDFXY V2 parado com sucesso!"
