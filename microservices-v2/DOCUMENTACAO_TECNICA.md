# Documentação Técnica - PDFXY V2

## 📚 Visão Geral

PDFXY V2 é um sistema de mapeamento semântico automático de formulários PDF usando IA. O sistema processa PDFs e extrai campos preenchíveis, mapeando-os para variáveis de negócio padronizadas.

## 🏗️ Arquitetura

### Microserviços

O sistema é composto por 4 módulos especializados:

1. **Módulo I - Pré-processamento** (Porta 8001)
   - Detecção e correção de rotação
   - Avaliação de qualidade de imagem
   - Normalização de PDFs
   - Reparo de PDFs corrompidos
   - Otimização para OCR
   - Validação de entrada

2. **Módulo II - Extração** (Porta 8002)
   - OCR avançado (Tesseract, EasyOCR, PaddleOCR)
   - LayoutLM para detecção de layout
   - Donut para extração de documentos
   - Detecção de objetos (YOLO)
   - Sistema de coordenadas precisas
   - Extração contextual
   - Detecção de tipos de campo

3. **Módulo III - Mapeamento Semântico** (Porta 8003)
   - Ontologia padronizada (17.072 variáveis)
   - Modelos Transformer para classificação
   - Few-Shot Learning
   - Classificação contextual
   - Desambiguação semântica
   - Mapeamento de códigos
   - Validação sintática

4. **Módulo IV - Validação e Curadoria** (Porta 8004)
   - Detecção de outliers
   - Validação HITL (Human-in-the-Loop)
   - Golden Samples
   - Detecção de anomalias
   - Sistema de feedback
   - Métricas de qualidade
   - Alertas de qualidade

### API Gateway (Porta 8000)

Orquestra todos os módulos e fornece interface única para clientes.

## 🚀 Instalação

### Pré-requisitos

- Python 3.9+
- Docker e Docker Compose
- Redis
- PostgreSQL

### Instalação Local

```bash
# Clonar repositório
git clone <repository-url>
cd PDFXY

# Instalar dependências
cd microservices-v2/module-1-preprocessing
pip install -r requirements.txt

cd ../module-2-extraction
pip install -r requirements.txt

cd ../module-3-semantic-mapping
pip install -r requirements.txt

cd ../module-4-validation-curation
pip install -r requirements.txt

cd ../api-gateway-v2
pip install -r requirements.txt
```

### Instalação com Docker

```bash
cd microservices-v2
docker-compose up -d
```

## 📖 Guia de Uso

### Processar PDF

```bash
curl -X POST http://localhost:8000/process \
  -F "file=@documento.pdf"
```

### Processamento Assíncrono

```bash
# Iniciar processamento
curl -X POST http://localhost:8000/process-async \
  -F "file=@documento.pdf"

# Verificar status
curl http://localhost:8000/process/{processing_id}

# Obter resultado
curl http://localhost:8000/process/{processing_id}/result
```

### Endpoints Principais

#### API Gateway
- `POST /process` - Processamento síncrono
- `POST /process-async` - Processamento assíncrono
- `GET /process/{id}` - Status do processamento
- `GET /health` - Health check
- `GET /metrics` - Métricas do sistema

#### Módulo I - Pré-processamento
- `POST /detect-skew` - Detectar rotação
- `POST /assess-quality` - Avaliar qualidade
- `POST /normalize` - Normalizar PDF
- `POST /repair` - Reparar PDF
- `POST /optimize-ocr` - Otimizar para OCR
- `POST /validate` - Validar entrada

#### Módulo II - Extração
- `POST /extract-ocr-advanced` - OCR avançado
- `POST /extract-layoutlm` - Extração com LayoutLM
- `POST /extract-donut` - Extração com Donut
- `POST /detect-objects` - Detectar objetos
- `POST /extract-contextual` - Extração contextual
- `POST /detect-field-types` - Detectar tipos de campo

#### Módulo III - Mapeamento Semântico
- `POST /classify-field` - Classificar campo
- `POST /map-complete` - Pipeline completo
- `POST /learn-from-example` - Few-Shot Learning
- `POST /map-code` - Mapear código
- `POST /fine-tune-model` - Fine-tuning
- `POST /ensemble-predict` - Ensemble

#### Módulo IV - Validação e Curadoria
- `POST /detect-outliers` - Detectar outliers
- `POST /validate-hitl` - Validação HITL
- `POST /add-golden-sample` - Adicionar Golden Sample
- `POST /detect-anomalies` - Detectar anomalias
- `GET /quality-metrics` - Métricas de qualidade
- `GET /quality-alerts` - Alertas de qualidade

## 🔧 Configuração

### Variáveis de Ambiente

```bash
# API Gateway
ENVIRONMENT=production
REDIS_URL=redis://localhost:6379
POSTGRES_URL=postgresql://pdfxy:pdfxy123@localhost:5432/pdfxy

# MLflow
MLFLOW_TRACKING_URI=http://localhost:5000
```

### Arquivos de Configuração

- `microservices-v2/config/pdfxy_config_development.yaml`
- `microservices-v2/config/pdfxy_config_production.yaml`

## 📊 Monitoramento

### Prometheus

Métricas disponíveis em: `http://localhost:9090`

### Grafana

Dashboard em: `http://localhost:3000`

### MLflow

Interface em: `http://localhost:5000`

## 🧪 Testes

### Testes Unitários

```bash
pytest microservices-v2/tests/ -v
```

### Testes de Stress

```bash
python microservices-v2/test_stress.py
```

### Validação Cruzada

```bash
python microservices-v2/test_cross_validation.py
```

## 📝 Estrutura de Dados

### Ontologia

A ontologia padronizada está em `microservices-v2/module-3-semantic-mapping/ontology.json` e contém 17.072 variáveis organizadas em categorias.

### Formato de Resposta

```json
{
  "fields": [
    {
      "field_text": "nome do titular",
      "predicted_variable": "tit.nome",
      "confidence": 0.95,
      "value": "João Silva",
      "bbox": [100, 200, 300, 220],
      "validation": {
        "is_valid": true,
        "validation_type": "text"
      }
    }
  ],
  "processing_time": "2024-01-01T12:00:00",
  "success": true
}
```

## 🔒 Segurança

- Validação de entrada de arquivos
- Limites de tamanho de arquivo
- Sanitização de dados
- Logging estruturado para auditoria

## 🚨 Troubleshooting

### Problemas Comuns

1. **Serviço não inicia**: Verificar portas e dependências
2. **Erro de memória**: Aumentar limites no docker-compose
3. **Modelos não carregam**: Verificar caminho dos modelos
4. **Redis não conecta**: Verificar URL e porta

## 📞 Suporte

Para mais informações, consulte a documentação completa em `/docs` de cada serviço.
