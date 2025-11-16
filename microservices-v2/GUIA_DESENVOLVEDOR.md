# Guia de Uso para Desenvolvedores - PDFXY V2

## 🚀 Início Rápido

### 1. Configurar Ambiente

```bash
# Criar ambiente virtual
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# Instalar dependências
pip install -r requirements.txt
```

### 2. Iniciar Serviços

```bash
# Iniciar todos os serviços com Docker
cd microservices-v2
docker-compose up -d

# Ou iniciar individualmente
cd module-1-preprocessing
python app.py

cd ../module-2-extraction
python app.py

cd ../module-3-semantic-mapping
python app.py

cd ../module-4-validation-curation
python app.py

cd ../api-gateway-v2
python app.py
```

### 3. Testar API

```bash
# Health check
curl http://localhost:8000/health

# Processar PDF
curl -X POST http://localhost:8000/process \
  -F "file=@exemplo.pdf"
```

## 📚 Estrutura do Projeto

```
microservices-v2/
├── api-gateway-v2/          # API Gateway
├── module-1-preprocessing/   # Pré-processamento
├── module-2-extraction/      # Extração
├── module-3-semantic-mapping/ # Mapeamento Semântico
├── module-4-validation-curation/ # Validação
├── shared-libs-v2/          # Bibliotecas compartilhadas
├── config/                  # Configurações
├── k8s/                     # Manifests Kubernetes
└── tests/                   # Testes
```

## 🔌 Integração

### Python Client

```python
import requests

# Processar PDF
response = requests.post(
    "http://localhost:8000/process",
    files={"file": open("documento.pdf", "rb")}
)

result = response.json()
print(result["fields"])
```

### JavaScript/TypeScript

```typescript
const formData = new FormData();
formData.append('file', fileInput.files[0]);

const response = await fetch('http://localhost:8000/process', {
  method: 'POST',
  body: formData
});

const result = await response.json();
```

## 🧪 Desenvolvimento

### Adicionar Novo Endpoint

1. Editar `app.py` do módulo correspondente
2. Adicionar endpoint FastAPI
3. Testar com curl ou Postman
4. Documentar no Swagger (`/docs`)

### Adicionar Nova Funcionalidade

1. Criar arquivo Python na pasta do módulo
2. Implementar classe/função
3. Integrar em `app.py`
4. Adicionar testes
5. Atualizar documentação

## 📊 Debugging

### Logs

```bash
# Ver logs do Docker
docker-compose logs -f [service-name]

# Ver logs locais
tail -f logs/app.log
```

### Métricas

```bash
# Prometheus
curl http://localhost:9090/api/v1/query?query=pdfxy_requests_total

# API Gateway
curl http://localhost:8000/metrics
```

## 🛠️ Ferramentas Úteis

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`
- **Grafana**: `http://localhost:3000`
- **MLflow**: `http://localhost:5000`

## 📝 Convenções

- **Nomes de arquivos**: snake_case
- **Nomes de classes**: PascalCase
- **Nomes de funções**: snake_case
- **Docstrings**: Google style
- **Type hints**: Sempre usar

## 🔄 Workflow de Desenvolvimento

1. Criar branch: `git checkout -b feature/nova-funcionalidade`
2. Desenvolver e testar localmente
3. Commitar: `git commit -m "feat: adiciona nova funcionalidade"`
4. Push: `git push origin feature/nova-funcionalidade`
5. Criar Pull Request
6. CI/CD executa testes automaticamente

