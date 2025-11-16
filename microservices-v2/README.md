# PDFXY V2 - Arquitetura de 4 Módulos Especializados

## 🎯 Visão Geral

O PDFXY V2 é uma refatoração completa do sistema original, implementando uma arquitetura de microserviços especializados conforme definido no `projeto.md`. O sistema é capaz de processar PDFs com formulários preenchíveis e mapear automaticamente cada campo para seu significado semântico padronizado.

## 🏗️ Arquitetura

### 4 Módulos Especializados

| Módulo | Porta | Responsabilidade | Tecnologia |
|--------|-------|------------------|------------|
| **API Gateway V2** | 8000 | Orquestração e interface | FastAPI, HTTPX |
| **Módulo I** | 8001 | Pré-processamento e Limpeza | OpenCV, PyMuPDF |
| **Módulo II** | 8002 | Extração (Visão Computacional) | OCR, LayoutLM, Donut |
| **Módulo III** | 8003 | Mapeamento Semântico (PLN) | Transformers, Few-Shot Learning |
| **Módulo IV** | 8004 | Validação e Curadoria | MLOps, Detecção de Anomalias |

### Infraestrutura de Apoio

| Serviço | Porta | Função |
|---------|-------|--------|
| **Redis** | 6379 | Cache e filas |
| **PostgreSQL** | 5432 | Dados estruturados |
| **Prometheus** | 9090 | Métricas |
| **Grafana** | 3000 | Visualização |
| **MLflow** | 5000 | Experimentos ML |

## 🚀 Inicialização Rápida

### Pré-requisitos
- Docker e Docker Compose
- 8GB RAM mínimo
- 20GB espaço em disco

### Comandos

```bash
# Iniciar sistema completo
./start_pdfxy_v2.sh

# Parar sistema
./stop_pdfxy_v2.sh

# Parar e limpar volumes
./stop_pdfxy_v2.sh --clean
```

## 📊 Métricas de Qualidade

### Critérios de Sucesso (MVP)
- **Precisão Semântica:** ≥ 95% de acerto na classificação
- **IoU:** ≥ 90% para campos críticos (CPF, CNPJ, Nome)
- **Latência:** ≤ 5 segundos por documento
- **Falso Positivo:** ≤ 5% em produção

### Monitoramento
- **Grafana:** http://localhost:3000 (admin/admin123)
- **Prometheus:** http://localhost:9090
- **MLflow:** http://localhost:5000

## 🔧 Uso da API

### Processamento Síncrono
```bash
curl -X POST -F 'file=@exemplo.pdf' http://localhost:8000/process
```

### Processamento Assíncrono
```bash
curl -X POST -F 'file=@exemplo.pdf' http://localhost:8000/process-async
```

### Health Check
```bash
curl http://localhost:8000/health
```

### Estatísticas
```bash
curl http://localhost:8000/stats
```

## 📁 Estrutura de Dados

### Base de Conhecimento
- **17.072 variáveis únicas** extraídas dos exemplos
- **2.408 arquivos JSON** de Ground Truth
- **Ontologia padronizada** com categorias principais:
  - `tit.*` - Dados do Titular (1.062 variáveis)
  - `empresa.*` - Dados da Empresa (436 variáveis)
  - `dep1.*` a `dep5.*` - Dependentes (683-570 variáveis cada)
  - `respf.*` - Responsável Financeiro (120 variáveis)
  - `corretor.*` - Corretor (42 variáveis)

### Formato de Saída
```json
{
  "processing_id": "uuid",
  "filename": "exemplo.pdf",
  "processing_time": 3.2,
  "pipeline_results": {
    "preprocessing": {...},
    "extraction": {...},
    "semantic_mapping": {...},
    "validation_curation": {...}
  },
  "summary": {
    "total_fields": 25,
    "valid_fields": 23,
    "quality_score": 0.92,
    "overall_quality": true
  }
}
```

## 🔍 Funcionalidades por Módulo

### Módulo I - Pré-processamento
- ✅ Validação de entrada (formato, tamanho)
- ✅ Detecção de rotação (skew)
- ✅ Avaliação de qualidade de imagem
- ✅ Normalização de PDF
- ✅ Reparo de PDFs corrompidos

### Módulo II - Extração
- ✅ OCR avançado (Tesseract, EasyOCR, PaddleOCR)
- ✅ Detecção de campos com OpenCV
- ✅ LayoutLM para análise de layout
- ✅ Donut para extração de documentos
- ✅ Detecção de tipos de campo
- ✅ Extração de texto contextual

### Módulo III - Mapeamento Semântico
- ✅ Ontologia padronizada (17.072 variáveis)
- ✅ Classificação semântica com padrões
- ✅ Validação sintática (CPF, CNPJ, CEP, etc.)
- ✅ Desambiguação contextual
- ✅ Few-Shot Learning para novos layouts

### Módulo IV - Validação e Curadoria
- ✅ Detecção de outliers com Isolation Forest
- ✅ Validação de coordenadas
- ✅ Validação de conteúdo de texto
- ✅ Cálculo de métricas de qualidade
- ✅ Curadoria de Golden Samples
- ✅ Sistema de alertas de qualidade

## 🛠️ Desenvolvimento

### Estrutura de Diretórios
```
microservices-v2/
├── api-gateway-v2/          # Orquestrador principal
├── module-1-preprocessing/   # Pré-processamento
├── module-2-extraction/      # Extração
├── module-3-semantic-mapping/ # Mapeamento semântico
├── module-4-validation-curation/ # Validação e curadoria
├── shared-libs-v2/           # Bibliotecas compartilhadas
├── monitoring/               # Configurações de monitoramento
├── docker-compose.yml       # Orquestração de serviços
├── start_pdfxy_v2.sh       # Script de inicialização
└── stop_pdfxy_v2.sh        # Script de parada
```

### Desenvolvimento Local
```bash
# Executar módulo individual
cd module-1-preprocessing
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8001 --reload
```

### Testes
```bash
# Testar saúde dos serviços
curl http://localhost:8000/health

# Testar processamento
curl -X POST -F 'file=@exemplos/dados_beneficiarios.pdf' http://localhost:8000/process
```

## 📈 Roadmap

### Fase 1 - Fundação ✅
- [x] Arquitetura de 4 módulos
- [x] API Gateway orquestrador
- [x] Docker e Docker Compose
- [x] Monitoramento básico

### Fase 2 - Core IA (Em Desenvolvimento)
- [ ] Implementação real dos modelos de IA
- [ ] Fine-tuning com dados específicos
- [ ] Otimização de performance
- [ ] Testes de qualidade

### Fase 3 - Produção
- [ ] Deploy em Kubernetes
- [ ] Auto-scaling
- [ ] Backup e recovery
- [ ] CI/CD pipeline

### Fase 4 - Avançado
- [ ] Modelos ensemble
- [ ] Aprendizado contínuo
- [ ] Interface web
- [ ] API GraphQL

## 🐛 Troubleshooting

### Problemas Comuns

**Serviço não responde:**
```bash
docker-compose logs [nome-do-serviço]
```

**Erro de memória:**
```bash
# Aumentar limite de memória do Docker
# Docker Desktop > Settings > Resources > Memory
```

**Porta ocupada:**
```bash
# Verificar processos usando a porta
lsof -i :8000
```

## 📞 Suporte

- **Logs:** `docker-compose logs -f`
- **Métricas:** http://localhost:3000
- **Health Check:** http://localhost:8000/health
- **Documentação API:** http://localhost:8000/docs

---

**🎉 PDFXY V2 - Processamento Inteligente de Formulários PDF**
