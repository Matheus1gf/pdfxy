# Dockerfile para API Gateway V2
FROM python:3.9-slim

# Instalar dependências do sistema
RUN apt-get update && apt-get install -y \
    curl \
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
RUN mkdir -p logs

# Expor porta
EXPOSE 8000

# Comando de execução
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
