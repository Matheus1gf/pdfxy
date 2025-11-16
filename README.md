# 📄 PDFXY - Sistema de Mapeamento Automático de PDFs com IA

## 🏗️ Arquitetura de Microsserviços (v3.0.0)

Sistema completo de mapeamento automático de coordenadas X e Y em PDFs de planos de saúde utilizando Inteligência Artificial, Machine Learning e Deep Learning, implementado com arquitetura de microsserviços.

### 📁 Estrutura do Projeto

```
PDFXY/
├── microservices/                    # Microsserviços
│   ├── ai-service/                   # Microsserviço de IA
│   │   ├── src/
│   │   │   ├── core/                 # Motor de IA
│   │   │   │   └── ai_engine.py      # Engine principal de IA
│   │   │   ├── services/             # Serviços de negócio
│   │   │   │   └── ai_service.py     # Serviço principal de IA
│   │   │   ├── controllers/          # Controladores REST
│   │   │   │   └── ai_controller.py  # Endpoints de IA
│   │   │   └── models/               # Modelos específicos
│   │   ├── data/                     # Dados da IA
│   │   │   ├── models/               # Modelos treinados
│   │   │   ├── outputs/              # JSONs gerados
│   │   │   ├── uploads/              # PDFs processados
│   │   │   ├── learned_patterns.json # Padrões aprendidos
│   │   │   └── pattern_learner.py     # Aprendizado de padrões
│   │   ├── app.py                    # Aplicação Flask
│   │   ├── Dockerfile                # Container da IA
│   │   └── requirements.txt          # Dependências IA
│   ├── pdf-service/                  # Microsserviço de PDF
│   │   ├── src/
│   │   │   ├── services/             # Serviços de PDF
│   │   │   └── controllers/          # Controladores PDF
│   │   ├── app.py                    # Aplicação Flask
│   │   ├── Dockerfile                # Container PDF
│   │   └── requirements.txt          # Dependências PDF
│   ├── api-gateway/                  # API Gateway
│   │   ├── src/
│   │   │   ├── services/             # Serviços de Gateway
│   │   │   └── middleware/           # Middleware
│   │   ├── app.py                    # Aplicação Gateway
│   │   ├── Dockerfile                # Container Gateway
│   │   └── requirements.txt          # Dependências Gateway
│   └── shared-libs/                  # Bibliotecas Compartilhadas
│       ├── common/                   # Configurações comuns
│       │   └── config.py             # Gerenciador de config
│       ├── models/                   # Modelos compartilhados
│       │   └── pdf_models.py        # Modelos de dados
│       └── utils/                    # Utilitários
│           └── logger.py             # Sistema de logging
├── frontend/pdfxy-frontend/          # Frontend Angular 11
│   ├── src/
│   │   ├── app/
│   │   │   ├── components/           # Componentes Angular
│   │   │   ├── services/             # Serviços Angular
│   │   │   ├── models/               # Interfaces TypeScript
│   │   │   └── guards/               # Guards de rota
│   │   ├── assets/                   # Recursos estáticos
│   │   └── environments/             # Configurações de ambiente
│   ├── package.json                  # Dependências Angular
│   ├── angular.json                  # Configuração Angular
│   └── Dockerfile                    # Container Frontend
├── infrastructure/                    # Infraestrutura
│   ├── docker/                       # Docker e Orquestração
│   │   ├── docker-compose.yml        # Orquestração completa
│   │   └── nginx.conf                # Load Balancer
│   ├── kubernetes/                   # Kubernetes (futuro)
│   └── monitoring/                   # Monitoramento (futuro)
├── exemplos/                         # Dados de treinamento
│   ├── *.pdf                         # PDFs de exemplo
│   └── *.json                        # JSONs de referência
└── README.md                         # Este arquivo
```

## 🚀 Tecnologias Utilizadas

### Arquitetura
- **Microsserviços** - Arquitetura distribuída
- **API Gateway** - Roteamento centralizado
- **Docker** - Containerização
- **Docker Compose** - Orquestração local
- **PostgreSQL** - Banco de dados principal
- **Redis** - Cache e filas

### Microsserviços
- **AI Service** - Processamento de IA
- **PDF Service** - Operações com PDFs
- **API Gateway** - Roteamento e load balancing
- **Frontend** - Interface Angular

### IA/ML
- **PyTorch 2.0.1** - Deep Learning
- **Transformers 4.33.2** - NLP com BERT Português
- **OpenCV 4.8.1** - Computer Vision
- **scikit-learn 1.3.0** - Machine Learning
- **PyMuPDF 1.23.8** - Processamento de PDFs

### Frontend
- **Angular 11** - Framework frontend
- **TypeScript** - Linguagem tipada
- **SCSS** - Pré-processador CSS
- **RxJS** - Programação reativa

## 🛠️ Instalação e Configuração

### 1. Pré-requisitos
```bash
# Docker e Docker Compose
docker --version
docker-compose --version

# Node.js (para desenvolvimento frontend)
node --version
npm --version
```

### 2. Execução com Docker Compose

```bash
# Clonar repositório
git clone <repository-url>
cd PDFXY

# Executar todos os serviços
cd infrastructure/docker
docker-compose up -d

# Verificar status dos serviços
docker-compose ps
```

### 3. Desenvolvimento Local

Configure o ambiente Python compartilhado antes de iniciar os serviços:
```bash
python3 -m venv microservices-venv
source microservices-venv/bin/activate
pip install -r requirements.txt

# Execução híbrida (detecção automática GPU/CPU)
./tools/run_hybrid.sh
```

#### AI Service
```bash
cd microservices/ai-service
pip install -r requirements.txt
python app.py
```

#### PDF Service
```bash
cd microservices/pdf-service
pip install -r requirements.txt
python app.py
```

#### API Gateway
```bash
cd microservices/api-gateway
pip install -r requirements.txt
python app.py
```

#### Frontend
```bash
cd frontend/pdfxy-frontend
npm install --legacy-peer-deps
npm start
```

## 📋 Funcionalidades

### Microsserviços

#### AI Service (Porta 8001)
- ✅ **POST /api/process** - Processamento de PDF com IA
- ✅ **GET /api/stats** - Estatísticas do serviço de IA
- ✅ **GET /api/health** - Health check da IA
- ✅ **GET /api/jobs/{job_id}** - Status de jobs
- ✅ **GET /download/{filename}** - Download de resultados

#### PDF Service (Porta 8002)
- ✅ **POST /api/upload** - Upload e delegação para IA
- ✅ **GET /api/stats** - Estatísticas do serviço de PDF
- ✅ **GET /api/health** - Health check do PDF

#### API Gateway (Porta 8000)
- ✅ **POST /api/upload** - Upload centralizado
- ✅ **GET /api/health** - Health check de todos os serviços
- ✅ **GET /api/stats** - Estatísticas do gateway
- ✅ **GET /api/services/{service}/{endpoint}** - Roteamento genérico

#### Frontend (Porta 4200)
- ✅ **Interface Angular** - Upload com drag & drop
- ✅ **Dashboard** - Estatísticas dos microsserviços
- ✅ **Download Automático** - Resultados JSON
- ✅ **Design Responsivo** - Mobile-friendly

### Sistema de IA
- ✅ **Detecção Automática de Campos** - OpenCV + NLP
- ✅ **Mapeamento de Coordenadas** - X,Y precisas
- ✅ **Geração de Chaves** - Padrões aprendidos
- ✅ **Classificação de Campos** - Tipos específicos
- ✅ **Aprendizado de Padrões** - Baseado em exemplos
- ✅ **Classificador Semântico** - TF-IDF + ontologia para desambiguação

### Ontologia de Variáveis
- `estatisticas_variaveis.txt` e `todas_variaveis.json` concentram as 17.072 variáveis do domínio.
- A biblioteca `microservices/shared-libs/variables` expõe `VariablesRepository` para carregar/validar labels em qualquer serviço.
- Para regenerar o catálogo completo utilize:
  1. `python extract_all_variables.py` para atualizar `estatisticas_variaveis.txt` a partir de `exemplos/`.
  2. `python tools/build_variables_json.py` para converter o TXT no JSON consumido pela aplicação.

### Aprendizado de Padrões
- Execute `./tools/build_pattern_artifacts.py` sempre que novos exemplos forem adicionados; o script percorre `exemplos/`, aprende as estruturas e salva os artefatos em `data/learned_patterns/`.
- O serviço de IA usa os arquivos `learned_patterns.json` e `patterns_summary.json` através do `PatternRepository`, refinando a geração de chaves com base nos dados reais.

### Classificação Semântica
- O módulo `microservices/shared-libs/semantic` fornece `SemanticClassifier`, um classificador TF-IDF treinado com todas as variáveis da ontologia.
- Durante o processamento, o `FieldDetector` usa esse classificador (além dos padrões aprendidos) para resolver contextos ambíguos e atribuir chaves válidas automaticamente.

## 🔧 Configuração

### Variáveis de Ambiente

#### Docker Compose
```yaml
environment:
  - FLASK_ENV=production
  - DB_HOST=postgres
  - DB_PASSWORD=password
  - REDIS_HOST=redis
  - AI_SERVICE_URL=http://ai-service:8001
  - PDF_SERVICE_URL=http://pdf-service:8002
```

#### Desenvolvimento Local
```bash
# AI Service
export AI_SERVICE_URL=http://localhost:8001
export DB_HOST=localhost
export REDIS_HOST=localhost
# Ativar modelos avançados (opcional)
# export USE_YOLO_DETECTOR=1
# export USE_LAYOUTLM=1
# export USE_DONUT=1

# PDF Service
export PDF_SERVICE_URL=http://localhost:8002
export AI_SERVICE_URL=http://localhost:8001

# API Gateway
export PDF_SERVICE_URL=http://localhost:8002
export AI_SERVICE_URL=http://localhost:8001

# Perfil avançado (opcional)
# export GPU_PROFILE=gpu
# export USE_YOLO_DETECTOR=1
# export USE_LAYOUTLM=1
# export USE_DONUT=1
# export USE_GPU_MODE=1  # força ativação mesmo sem GPU detectada
```

## 📊 Fluxo de Processamento

1. **Upload** - Usuário seleciona PDF no frontend
2. **Gateway** - API Gateway recebe requisição
3. **Roteamento** - Gateway roteia para PDF Service
4. **Delegação** - PDF Service delega para AI Service
5. **Processamento** - IA analisa PDF e detecta campos
6. **Mapeamento** - Gera coordenadas X,Y para cada campo
7. **Resposta** - Resposta retorna via Gateway
8. **Download** - Frontend permite download do resultado

## 🎯 Benefícios da Arquitetura de Microsserviços

### Escalabilidade
- ⚡ **Escala Independente** - Cada serviço escala conforme necessidade
- 🔄 **Load Balancing** - Distribuição de carga automática
- 📈 **Alta Disponibilidade** - Falha de um serviço não afeta outros

### Manutenibilidade
- 🛠️ **Desenvolvimento Independente** - Equipes podem trabalhar separadamente
- 🔧 **Deploy Independente** - Atualizações sem downtime total
- 🧪 **Testes Isolados** - Testes específicos por serviço

### Tecnologia
- 🎯 **Tecnologia Específica** - Cada serviço usa tecnologia adequada
- 🔄 **Reutilização** - Bibliotecas compartilhadas
- 📊 **Monitoramento** - Observabilidade granular

## 🚀 Deploy em Produção

### Docker Swarm
```bash
# Inicializar swarm
docker swarm init

# Deploy stack
docker stack deploy -c docker-compose.yml pdfxy
```

### Kubernetes (Futuro)
```bash
# Aplicar manifests
kubectl apply -f infrastructure/kubernetes/
```

## 📈 Monitoramento

### Health Checks
- ✅ **Serviços Individuais** - `/health` em cada serviço
- ✅ **Gateway Centralizado** - Status de todos os serviços
- ✅ **Dependências** - Verificação de conectividade

### Logs Centralizados
- 📝 **Logs Estruturados** - Formato padronizado
- 🔍 **Correlação** - IDs de requisição únicos
- 📊 **Métricas** - Estatísticas de performance

## 📝 Licença

MIT License - Veja arquivo LICENSE para detalhes.

## 👥 Equipe

Desenvolvido pela equipe PDFXY para automação inteligente de processos de mapeamento de PDFs com arquitetura de microsserviços.

---

## 🔄 Migração da Arquitetura Anterior

### O que mudou:
- ❌ **Pasta `ia/` removida** - Código migrado para microsserviços
- ❌ **Backend monolítico removido** - Substituído por microsserviços
- ✅ **Arquitetura distribuída** - Serviços independentes
- ✅ **Containerização completa** - Docker para todos os serviços
- ✅ **Bibliotecas compartilhadas** - Código reutilizável
- ✅ **API Gateway** - Roteamento centralizado
