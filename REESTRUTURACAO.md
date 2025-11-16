# Checklist de Reestruturação PDFXY

## 1. Arquitetura Base (v3)
- [x] Revisar AI Service, PDF Service, API Gateway e frontend para mapear dependências
- [x] Definir quais pontos da v2 precisam ser trazidos para cada serviço

## 2. Integração de módulos v2
- [x] Portar componentes críticos (pré-processamento, extração avançada) para `microservices/ai-service`
  - [x] Migrar módulo de pré-processamento (skew/quality/normalizer) para pipeline v3
  - [x] Integrar detectores YOLO/DETR e LayoutLM/Donut no FieldDetector v3
  - [x] Revisar `microservices-v2/module-2-extraction` e trazer utilitários necessários
- [x] Eliminar código duplicado na pasta `microservices-v2` após migração
- [x] Consolidar rotas/serviços para não manter duas arquiteturas paralelas

## 3. Modelos avançados (LayoutLM, Donut, YOLO/DETR)
- [x] Configurar estrutura oficial de modelos/pesos em `data/models/`
- [x] Ajustar AI Service para carregar pesos via variáveis (paths e versão)
- [x] Garantir fallback heurístico caso algum modelo não esteja disponível

## 4. Execução híbrida (CPU/GPU)
- [x] Detectar GPU automaticamente e ajustar flags (já implementado nos scripts)
- [x] Criar testes para validar ambos os perfis (GPU e CPU)
- [x] Documentar claramente os dois fluxos no README

## 5. Git LFS e dados grandes
- [x] Configurar Git LFS (`git lfs install`, `.gitattributes` com padrões)
- [ ] Regravar histórico para remover blobs >100 MB (BFG ou filter-repo)
- [ ] Garantir que novos artefatos (PKL, PT, PDFs grandes) usem LFS ou armazenamento externo

## 6. Unificação de serviços
- [ ] Simplificar AI Service como orquestrador principal do pipeline de IA
- [ ] Manter PDF Service + API Gateway focados em upload/roteamento
- [ ] Atualizar docker-compose/scripts para refletir a nova topologia

## 7. CI/CD e qualidade
- [ ] Atualizar pipelines de build/test para lidar com Git LFS e novos modelos
- [ ] Adicionar testes automatizados cobrindo modo CPU e GPU
- [ ] Medir recall/latência pós-refatoração (suite de avaliação)
