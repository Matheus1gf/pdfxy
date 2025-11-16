# Manual de Operação - PDFXY V2

## 📋 Índice

1. [Início Rápido](#início-rápido)
2. [Configuração](#configuração)
3. [Monitoramento](#monitoramento)
4. [Manutenção](#manutenção)
5. [Troubleshooting](#troubleshooting)

## 🚀 Início Rápido

### Iniciar Sistema Completo

```bash
cd microservices-v2
docker-compose up -d
```

### Verificar Status

```bash
# Verificar containers
docker-compose ps

# Verificar health checks
curl http://localhost:8000/health
curl http://localhost:8001/health
curl http://localhost:8002/health
curl http://localhost:8003/health
curl http://localhost:8004/health
```

## ⚙️ Configuração

### Variáveis de Ambiente

Editar `docker-compose.yml` ou criar `.env`:

```bash
ENVIRONMENT=production
REDIS_URL=redis://redis:6379
POSTGRES_URL=postgresql://pdfxy:pdfxy123@postgres:5432/pdfxy
MLFLOW_TRACKING_URI=http://mlflow:5000
```

### Recursos

Ajustar limites de recursos em `docker-compose.yml`:

```yaml
resources:
  limits:
    memory: "2Gi"
    cpu: "2000m"
```

## 📊 Monitoramento

### Prometheus

- URL: `http://localhost:9090`
- Métricas: `http://localhost:9090/api/v1/query`

### Grafana

- URL: `http://localhost:3000`
- Login padrão: `admin/admin`

### MLflow

- URL: `http://localhost:5000`
- Tracking de experimentos e modelos

### Logs

```bash
# Todos os serviços
docker-compose logs -f

# Serviço específico
docker-compose logs -f api-gateway-v2

# Últimas 100 linhas
docker-compose logs --tail=100 api-gateway-v2
```

## 🔧 Manutenção

### Backup

```bash
# Backup PostgreSQL
docker-compose exec postgres pg_dump -U pdfxy pdfxy > backup_$(date +%Y%m%d).sql

# Backup Redis
docker-compose exec redis redis-cli SAVE
docker cp pdfxy-redis:/data/dump.rdb ./backup_redis_$(date +%Y%m%d).rdb
```

### Atualização

```bash
# Parar serviços
docker-compose down

# Atualizar código
git pull

# Reconstruir imagens
docker-compose build

# Reiniciar
docker-compose up -d
```

### Escalamento

```bash
# Aumentar réplicas
docker-compose up -d --scale module-2-extraction=4

# Ou usar Kubernetes HPA
kubectl apply -f k8s/hpa.yaml
```

## 🚨 Troubleshooting

### Serviço não inicia

1. Verificar logs: `docker-compose logs [service-name]`
2. Verificar portas: `netstat -tulpn | grep 8000`
3. Verificar dependências: Redis, PostgreSQL

### Erro de memória

1. Verificar uso: `docker stats`
2. Aumentar limites no docker-compose
3. Reduzir número de réplicas

### Modelos não carregam

1. Verificar caminho dos modelos
2. Verificar permissões de arquivo
3. Verificar espaço em disco

### Redis não conecta

1. Verificar se Redis está rodando: `docker-compose ps redis`
2. Verificar URL: `redis://redis:6379`
3. Verificar rede: `docker network ls`

## 📈 Métricas Importantes

- **Latência**: < 5 segundos por documento
- **Throughput**: > 10 documentos/segundo
- **Taxa de erro**: < 1%
- **Uso de CPU**: < 80%
- **Uso de memória**: < 80%

## 🔄 Rotinas de Manutenção

### Diário

- Verificar logs de erro
- Verificar métricas de qualidade
- Verificar alertas

### Semanal

- Backup de dados
- Análise de performance
- Revisão de métricas

### Mensal

- Atualização de modelos
- Otimização de performance
- Revisão de segurança

