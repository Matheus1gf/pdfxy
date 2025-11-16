FROM python:3.9-slim

# Definir variáveis de ambiente
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Definir diretório de trabalho
WORKDIR /app

# Copiar requirements e instalar dependências Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código da aplicação
COPY . .

# Criar diretórios necessários
RUN mkdir -p /app/data/{uploads,outputs,logs}
RUN mkdir -p /app/shared-libs

# Copiar bibliotecas compartilhadas
COPY ../shared-libs /app/shared-libs

# Expor porta
EXPOSE 8002

# Comando de inicialização
CMD ["python", "app.py"]
