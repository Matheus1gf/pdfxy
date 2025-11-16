-- Script de inicialização do banco de dados para MLflow
-- Executado automaticamente pelo PostgreSQL no primeiro startup

-- Criar database para MLflow se não existir
SELECT 'CREATE DATABASE mlflow'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'mlflow')\gexec

-- Conectar ao database mlflow
\c mlflow;

-- Criar usuário mlflow se não existir
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'mlflow') THEN
        CREATE ROLE mlflow WITH LOGIN PASSWORD 'pdfxy123';
    END IF;
END
$$;

-- Conceder privilégios
GRANT ALL PRIVILEGES ON DATABASE mlflow TO mlflow;
GRANT ALL PRIVILEGES ON SCHEMA public TO mlflow;

-- Criar tabelas básicas do MLflow (serão criadas automaticamente pelo MLflow)
-- Mas podemos criar algumas tabelas de configuração

CREATE TABLE IF NOT EXISTS mlflow_config (
    id SERIAL PRIMARY KEY,
    config_key VARCHAR(255) UNIQUE NOT NULL,
    config_value TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Inserir configurações padrão
INSERT INTO mlflow_config (config_key, config_value) VALUES
('experiment_name', 'pdfxy-v2'),
('default_stage', 'None'),
('quality_threshold', '0.95'),
('created_at', CURRENT_TIMESTAMP)
ON CONFLICT (config_key) DO NOTHING;

-- Criar tabela para métricas customizadas
CREATE TABLE IF NOT EXISTS custom_metrics (
    id SERIAL PRIMARY KEY,
    experiment_id VARCHAR(255),
    run_id VARCHAR(255),
    metric_name VARCHAR(255),
    metric_value FLOAT,
    step INTEGER,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Criar índices para performance
CREATE INDEX IF NOT EXISTS idx_custom_metrics_experiment ON custom_metrics(experiment_id);
CREATE INDEX IF NOT EXISTS idx_custom_metrics_run ON custom_metrics(run_id);
CREATE INDEX IF NOT EXISTS idx_custom_metrics_name ON custom_metrics(metric_name);

-- Criar tabela para alertas de qualidade
CREATE TABLE IF NOT EXISTS quality_alerts (
    id SERIAL PRIMARY KEY,
    experiment_id VARCHAR(255),
    run_id VARCHAR(255),
    alert_type VARCHAR(100),
    alert_message TEXT,
    threshold_value FLOAT,
    actual_value FLOAT,
    severity VARCHAR(20) DEFAULT 'WARNING',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    resolved_at TIMESTAMP,
    resolved_by VARCHAR(255)
);

-- Criar índices para alertas
CREATE INDEX IF NOT EXISTS idx_quality_alerts_experiment ON quality_alerts(experiment_id);
CREATE INDEX IF NOT EXISTS idx_quality_alerts_type ON quality_alerts(alert_type);
CREATE INDEX IF NOT EXISTS idx_quality_alerts_severity ON quality_alerts(severity);

-- Criar função para atualizar timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Criar trigger para atualizar timestamp automaticamente
DROP TRIGGER IF EXISTS update_mlflow_config_updated_at ON mlflow_config;
CREATE TRIGGER update_mlflow_config_updated_at
    BEFORE UPDATE ON mlflow_config
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- Conceder privilégios finais
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO mlflow;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO mlflow;
GRANT ALL PRIVILEGES ON ALL FUNCTIONS IN SCHEMA public TO mlflow;

-- Voltar para o database principal
\c pdfxy;