# Databricks notebook source
# MAGIC %md
# MAGIC # Fraud & AML Detection — Lakehouse
# MAGIC
# MAGIC Este notebook é o ponto de entrada do projeto: explica a arquitetura e
# MAGIC aponta para os notebooks de cada etapa. Não executa nada sozinho — é
# MAGIC leitura, não pipeline.
# MAGIC
# MAGIC ## As duas trilhas
# MAGIC
# MAGIC Fraude transacional e lavagem de dinheiro (AML) parecem "o mesmo problema
# MAGIC de fraude" à primeira vista, mas pedem formulações diferentes:
# MAGIC
# MAGIC | | Fraude transacional | AML |
# MAGIC |---|---|---|
# MAGIC | Unidade de análise | uma transação, isolada | a relação entre contas ao longo do tempo |
# MAGIC | Formulação | classificação binária supervisionada | detecção de padrão em rede + regras auditáveis |
# MAGIC | Sinal principal | desvio de valor/canal/horário do comportamento do cliente | topologia: quem paga quem, em que ordem, quão rápido |
# MAGIC | Rótulo disponível? | sim, geralmente farto | raro e tardio (SAR confirmado leva meses) |
# MAGIC | Ferramenta aqui | XGBoost + calibração, Feature Engineering Client, MLflow/UC Registry | GraphFrames + NetworkX |
# MAGIC
# MAGIC ## Como navegar
# MAGIC
# MAGIC 1. **`config`** (raiz) — parametriza o catálogo Unity Catalog usado em tudo.
# MAGIC 2. **`01-Data-ingestion/`** — bootstrap do catálogo, geração de dados
# MAGIC    sintéticos (fraude de cartão + rede AML), bronze, silver.
# MAGIC 3. **`02-Fraud-Detection-ML/`** — feature engineering, treino/calibração do
# MAGIC    XGBoost, registro no Unity Catalog Model Registry (alias
# MAGIC    Champion/Challenger), monitoramento de drift (PSI) e shadow mode.
# MAGIC 4. **`03-AML-Network-Detection/`** — construção do grafo de transferências,
# MAGIC    detecção de structuring/smurfing e layering (fan-in/fan-out, ciclos),
# MAGIC    score de risco por conta e fila de alertas.
# MAGIC
# MAGIC A orquestração de ponta a ponta (ordem de execução, tasks em paralelo entre
# MAGIC as duas trilhas a partir do silver) está definida em `databricks.yml`
# MAGIC (Databricks Asset Bundle).
# MAGIC
# MAGIC ## Origem e atribuição
# MAGIC
# MAGIC A estrutura geral (padrão medalhão + Feature Store + MLflow/Unity Catalog
# MAGIC Model Registry, e a organização em pastas numeradas na raiz) foi inspirada
# MAGIC no Databricks Solution Accelerator **"Lakehouse for FSI — Fraud Detection"**
# MAGIC (dbdemos). Todo o código, os dados sintéticos, a trilha de AML em grafo
# MAGIC (ausente do accelerator original), a calibração de probabilidade, o padrão
# MAGIC de promoção Champion/Challenger e o monitoramento de drift foram
# MAGIC implementados e estendidos de forma autoral — nenhum notebook foi copiado
# MAGIC do demo. Detalhes completos em `README.md`.
