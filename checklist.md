# Checklist PDFXY - Caminho para IA de Mapeamento 100%

## 1. Higienização do Código
- [x] Mapear todos os arquivos/projetos ativos (v3 e v2) e definir o baseline oficial
- [x] Remover scripts/arquivos temporários ou duplicados (ex.: `simple_app.py`, detectores experimentais não utilizados)
- [x] Centralizar configurações e dependências em requirements/poetry/nvm para ambos serviços
- [x] Revisar logs e garantir ausência de dados sensíveis ou ruído
- [x] Atualizar README/COMO_USAR para refletir apenas o fluxo suportado

## 2. Padronização de Dados e Ontologia
- [x] Converter `estatisticas_variaveis.txt` em formato estruturado (JSON/Parquet) acessível por todos os serviços
- [x] Criar módulo compartilhado para carregamento, validação e busca das 17.072 variáveis
- [x] Definir políticas para novas variáveis (naming, categorias, versionamento)

## 3. Aprendizado a partir de `exemplos/`
- [x] Automatizar a execução do `PatternLearner` sobre toda a pasta `exemplos/`
- [x] Versionar os artefatos aprendidos (templates de posição, contexto, frequências)
- [x] Construir pipeline para reexecutar o aprendizado sempre que novos exemplos forem adicionados

## 4. Motor de Extração de Campos
- [x] Implementar detecção híbrida que correlaciona caixas de preenchimento e labels (esquerda/acima) com PyMuPDF + OpenCV
- [x] Armazenar bounding boxes com página, largura e altura reais
- [ ] Avaliar uso de LayoutLM/Donut/YOLO para melhorar recall em PDFs complexos
  - [ ] Preparar ambiente (GPU opcional, dependências `torch`, `transformers`, `ultralytics`, `opencv-python`, `pillow`)
  - [ ] Converter PDF de `exemplos/` em imagens e gerar labels automáticas a partir dos JSONs ground-truth
  - [ ] Treinar/finalizar YOLO/DETR e salvar pesos em `data/models/yolo/`
  - [x] Integração estrutural no AI Service (flag `USE_YOLO_DETECTOR`, fusão com heurísticas existentes)
  - [x] Implementar suporte a LayoutLM no AI Service (flag `USE_LAYOUTLM`)
  - [x] Preparar conexão com Donut (flag `USE_DONUT` e fallback no `FieldDetector`)
  - [ ] Disponibilizar modelos/pesos (YOLO/DETR, LayoutLM, Donut) nos ambientes de execução
  - [ ] Criar suíte de avaliação comparando recall e latência por pipeline
  - [ ] Automatizar comandos/scripts para atualização dos modelos (Makefile/tools)
  - [x] Definir perfis GPU/CPU (`GPU_PROFILE`, `USE_GPU_MODE`) e fallback automático no AI Service
    - [x] Detectar `torch.cuda.is_available()` e ajustar variáveis automaticamente
    - [x] Ativar/desativar módulos avançados conforme perfil e registrar fallback em logs
  - [x] Documentar fluxo de deploy e requisitos para cada perfil (README e scripts de start)
  - [ ] Preparar dataset de imagens/labels a partir de `exemplos/` para treino (YOLO/DETR)
  - [ ] Treinar YOLO/DETR em ambiente GPU e versionar pesos em `data/models`
  - [ ] Baixar/cachear modelos LayoutLM/Donut e documentar localizações (`data/models/layoutlm`, `data/models/donut`)
  - [ ] Disponibilizar script de setup do ambiente GPU (`tools/prepare_gpu_environment.md`)

## 5. Mapas Semânticos e Classificação
- [x] Integrar ontologia de variáveis ao `AIPDFMapper` (ou módulo III da V2)
- [x] Treinar classificador (transformer + few-shot) para etiquetar cada campo com as labels padrão
- [x] Implementar desambiguação contextual (seção do formulário, heading, tipo de documento)

## 6. Pipeline Completo (Arquitetura V2)
- [ ] Finalizar módulos independentes (pré-processamento, extração, mapeamento semântico, validação)
- [ ] Consolidar API Gateway V2 com filas Redis e processamento assíncrono
- [ ] Criar testes de integração end-to-end via docker-compose V2

## 7. Validação, Qualidade e Métricas
- [ ] Calcular métricas (IoU, precisão semântica, recall) comparando outputs com JSONs ground-truth
- [ ] Implementar módulo de validação/HITL para correções humanas e retroalimentação
- [ ] Acompanhar KPIs no Grafana/Prometheus (tempo de processamento, sucesso por documento, qualidade)

## 8. Deploy e Observabilidade
- [ ] Automatizar build e distribuição (CI/CD) para microsserviços e modelos
- [ ] Configurar monitoramento centralizado de logs, métricas e alertas
- [ ] Documentar procedimentos de rollback, backup e recovery

## 9. Roadmap de Melhoria Contínua
- [ ] Planejar sprints focadas em novas categorias de documentos (contratos, declarações de saúde, etc.)
- [ ] Adicionar testes regressivos sempre que novos exemplos forem incluídos
- [ ] Manter checklist atualizado com status de cada etapa
