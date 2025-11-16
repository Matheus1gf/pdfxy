# Arquitetura Atual (v3) e Pontos de Integração com v2

## Serviços Ativos (v3)

| Serviço          | Função principal                                              | Dependências diretas                              |
|------------------|--------------------------------------------------------------|---------------------------------------------------|
| AI Service       | Processamento IA (heurísticas + padrões + semantic)          | `microservices/shared-libs`, PyMuPDF, OpenCV, torch|
| PDF Service      | Recebe upload, repassa para AI Service                        | Requests, shared-libs                              |
| API Gateway      | Roteia `/api/upload`, health/stats                            | Requests, shared-libs                              |
| Frontend Angular | UI de upload, dashboard e download de JSON                    | API Gateway (HTTP)                                 |
| Shared libs      | ConfigManager, models, utils, variables, patterns             | N/A                                               |

## Dependências Internas

- **AI Service**
  - `FieldDetector` → heurísticas, semantic classifier, pattern repository.
  - Scripts de setup (`run_pdfxy.sh`, `start_pdfxy.sh`) ativam o serviço.
  - Data folders: `data/outputs`, `data/learned_patterns`.

- **PDF Service**
  - Depende apenas do AI Service (`AI_SERVICE_URL` configurável).

- **API Gateway**
  - Depende de PDF Service e AI Service (rota `/api/services`).

## Pontos da v2 a integrar

| Componente v2                               | Destino em v3                              | Observações                                                            |
|--------------------------------------------|--------------------------------------------|------------------------------------------------------------------------|
| `module-1-preprocessing` (skew, quality)   | Pipeline de entrada do AI Service          | Reaproveitar normalização e validações antes de chamar FieldDetector.  |
| `module-2-extraction` (YOLO, LayoutLM, Donut) | `FieldDetector` (advanced pipeline)         | Já iniciamos importações via `advanced_pipeline.py`; falta portar utilitários. |
| `module-3-semantic-mapping` (ontologia)    | já incorporada (VariablesRepository, SemanticClassifier) | Validar se há regras extras que merecem ser trazidas.                  |
| `module-4-validation-curation`            | Pós-processamento do AI Service (stats)    | Podemos integrar validações/outliers no retorno `/api/process`.       |
| `api-gateway-v2`                           | Não será mantido; apenas reaproveitar ideias de filas/async se necessário. |                                                                         |

## Próximos passos imediatos

1. Migrar as classes de pré-processamento (skew detector, image quality, normalizer) para um módulo `ai-service/src/core/preprocessing`.
2. Integrar o `LayoutLMExtractor`, `DonutExtractor` e `ObjectDetector` diretamente no `advanced_pipeline.py` (sem depender da pasta v2).
3. Marcar a pasta `microservices-v2/` como legado, deixando apenas scripts/dados necessários até finalizar a migração.
