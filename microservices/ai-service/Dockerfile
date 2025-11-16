FROM python:3.9-slim

# Definir variáveis de ambiente
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Instalar dependências do sistema
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgcc-s1 \
    && rm -rf /var/lib/apt/lists/*

# Definir diretório de trabalho
WORKDIR /app

# Copiar requirements e instalar dependências Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código da aplicação
COPY . .

# Criar diretórios necessários
RUN mkdir -p /app/data/{uploads,outputs,models,logs}
RUN mkdir -p /app/shared-libs

# Copiar bibliotecas compartilhadas
COPY ../shared-libs /app/shared-libs

# Copiar dados da IA
COPY ../../ia/models /app/data/models
COPY ../../ia/learned_patterns.json /app/data/
COPY ../../ia/pattern_learner.py /app/data/

# Expor porta
EXPOSE 8001

# Comando de inicialização
CMD ["python", "app.py"]
