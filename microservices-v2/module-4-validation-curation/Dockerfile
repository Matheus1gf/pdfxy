# Dockerfile para Módulo IV - Validação e Curadoria
FROM python:3.9-slim

# Instalar dependências do sistema
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Definir diretório de trabalho
WORKDIR /app

# Copiar requirements
COPY requirements.txt .

# Instalar dependências Python
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código
COPY . .

# Criar diretórios necessários
RUN mkdir -p data/golden-samples data/outliers data/metrics logs

# Expor porta
EXPOSE 8004

# Comando de execução
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8004"]
