# Escopo Completo do Projeto: PDFXY - Mapeamento Semântico Inteligente de Formulários

## 1. Introdução e Contexto

O projeto PDFXY visa resolver o problema de processamento manual de milhares de documentos PDF com formulários preenchíveis (propostas de planos de saúde, contratos, anexos) [context]. O desafio central é a alta variabilidade de layouts, onde a mesma informação (ex: "CPF do Titular") aparece em coordenadas (X, Y) distintas em cada documento [context].

O sistema será treinado com uma base de dados robusta de mais de 500 arquivos JSON contendo mapeamentos de campos (Ground Truth) e mais de 17.000 variáveis únicas, com foco em entidades críticas como Titulares (`tit.`) [context], Empresas (`empresa.`) [context] e Dependentes (`dep1.` a `dep5.`) [context].

## 2. Objetivo e Critérios de Sucesso

### 2.1 Objetivo Principal
Criar um sistema de Inteligência Artificial capaz de receber qualquer PDF com formulário preenchível, identificar a localização precisa (coordenadas X, Y) e mapear automaticamente cada campo para seu significado semântico padronizado (Variável de Negócio) [context].

### 2.2 Metas de Desempenho (MVP)
* **Precisão Semântica (Acurácia de Mapeamento):** $\ge 95\%$ de acerto na classificação do campo extraído para a variável de negócio correta [context].
* **Precisão de Localização (IoU):** $\ge 90\%$ de IOU (Intersection over Union) para as coordenadas (bounding boxes) de campos críticos (CPF, CNPJ, Nome) [context].
* **Desempenho (Latência de Inferência):** Tempo de processamento e retorno do JSON de mapeamento completo (documento $\rightarrow$ dados estruturados) em $\le 5$ segundos por documento [context].
* **Qualidade dos Dados:** Taxa de Falso Positivo (FP) em produção $\le 5\%$ [context].

## 3. Arquitetura e Componentes (Microserviços)

A solução será implementada como uma pipeline de Microserviços [context].

| Componente | Responsabilidade Principal | Tecnologia / Tipo de IA |
| :--- | :--- | :--- |
| **API Gateway (Interface)** | Recebimento do PDF e retorno do JSON mapeado. | REST API [context] |
| **Módulo I: Pré-processamento e Limpeza** | Normalização de imagem, reparo de PDF, e OCR [context]. | Ferramentas de manipulação de PDF/Imagem. Lógica para detecção de **Rotação (Skew)** e **Qualidade de Imagem** [context]. |
| **Módulo II: Extração (Visão Computacional)** | Localização de campos (Coordenadas X, Y) e extração de texto/valores. | OCR [context], Modelos Orientados a Layout (e.g., LayoutLM/Donut) [context], Modelos de Detecção de Objetos (para campos e rótulos) [context]. |
| **Módulo III: Mapeamento Semântico (PLN)** | Classificação do significado do campo (rótulo $\rightarrow$ Variável de Negócio). | Classificação de Texto (Modelos Transformer) [context], *Few-Shot Learning* (para novos layouts) [context], Lógica de Negócio (Validação Sintática) [context]. |
| **Módulo IV: Validação e Curadoria** | Garantir a qualidade do *Ground Truth* e do resultado da inferência [context]. | MLOps Tools, Ferramentas de Validação Sintática, Módulo de Detecção de Anomalias [context]. |

## 4. Plano de Mitigação de Riscos e Falsos Positivos

Para combater o envenenamento e a ambiguidade, serão implementadas as seguintes estratégias:

| Problema / Risco | Estratégia de Mitigação | Objetivo de Qualidade de Dados |
| :--- | :--- | :--- |
| **Envenenamento de Dados** (JSONs Incorretos) | **Curadoria de Dados Crítica e Validação Dupla (HITL):** Mapeamento manual de consenso para *Golden Samples*. **Detecção de Outliers** nos dados de treinamento para sinalizar coordenadas e rótulos suspeitos [context]. | Garantir a integridade do conjunto de treinamento [context]. |
| **Rótulos Ambíguos** (Ex: "Nome" repetido) | **Modelo Contextual e Semântico Aprofundado:** O Modelo de PLN deve usar o título do formulário, cabeçalhos de seção e contexto circundante para desambiguar [context]. | Minimizar a confusão entre variáveis com nomes idênticos (Ex: `tit.nome` vs. `respf.nome`) [context]. |
| **Ambiguidade de Códigos/Planos** | **Mapeamento em Duas Fases com Consulta a *Master Data*:** Isolar a classificação de códigos numéricos (e.g., ANS/Produto) para resolver a ambiguidade em um nível de lógica de negócio [context]. | Assegurar que os códigos de planos sejam corretamente associados às variáveis de preços e faixas etárias correspondentes [context]. |
| **Latência e Escala** (Milhares de documentos) | **Otimização e Paralelização MLOps:** Otimização dos modelos de *Deep Learning* (e.g., poda, quantização) e processamento assíncrono (filas de mensagens) [context]. | Manter a latência baixa ($\le 5s$) e o *throughput* alto [context]. |
| **Variação/Qualidade do PDF** | **Pré-processamento de Imagem Robusto:** Módulo para correção de inclinação, ruído e aprimoramento de contraste antes do OCR/Modelagem [context]. | Padronizar a qualidade do dado visual de entrada para o Módulo II (Extração) [context]. |

## 5. Próximos Passos (Início de Desenvolvimento)

1.  Estruturar o ambiente de desenvolvimento (Python, bibliotecas de Visão e PLN).
2.  Desenvolver o Módulo I (Pré-processamento) e as funções de validação sintática (CPF/CNPJ).
3.  Criação do pipeline de ingestão para carregar e validar os 500+ JSON e os PDFs, e iniciar a criação do vocabulário padronizado (Ontologia) com base na distribuição de variáveis fornecida [context].