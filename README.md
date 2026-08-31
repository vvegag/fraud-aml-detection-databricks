# Fraud & AML Detection — Databricks Lakehouse

Portfólio autoral construído para fechar um gap específico antes de assumir uma
posição de **Data Scientist III (Segurança Corporativa)**, com foco em risco de
crédito, fraude e PLDFT (Prevenção à Lavagem de Dinheiro e Financiamento ao
Terrorismo), num banco que roda a stack de dados em Databricks.

## Por que este projeto existe

Fraude transacional e lavagem de dinheiro costumam ser tratadas como "o mesmo
problema" em portfólios de ML — não são. Este repositório deixa a diferença
explícita construindo as duas trilhas lado a lado, sobre a mesma base de dados
sintética:

| | Fraude transacional | AML (lavagem de dinheiro) |
|---|---|---|
| **Unidade de análise** | uma transação, isolada | a relação entre contas ao longo do tempo |
| **Formulação do problema** | classificação binária supervisionada | detecção de padrão em rede + regras auditáveis |
| **Sinal principal** | desvio de valor/canal/horário do comportamento do cliente | topologia: quem paga quem, em que ordem, quão rápido |
| **Rótulo disponível?** | sim, geralmente farto (chargeback, contestação) | raro e tardio — SAR confirmado leva meses |
| **Ferramenta** | XGBoost + calibração, Feature Store, MLflow/UC Registry | GraphFrames (Spark) + NetworkX para busca de ciclos |
| **Notebooks** | `04`–`06` | `07`–`09` |

Tratar os dois como "classificação tabular com features diferentes" é o erro
mais comum em portfólios de fraude — a trilha de AML aqui é deliberadamente **um
problema de grafo**, não uma tabela com mais colunas.

## Arquitetura

Padrão medalhão (bronze/silver/gold) sobre Unity Catalog, com as duas trilhas
divergindo a partir do silver:

```
                         ┌─ 04 gold_fraud_features ─ 05 fraud_model_training ─ 06 fraud_drift_monitoring
00 setup ─ 01 data_gen ─ 02 bronze ─ 03 silver ─┤
                         └─ 07 aml_graph_construction ─ 08 aml_pattern_detection ─ 09 aml_risk_scoring_alerts
```

- **00 · setup** — cria catálogo, schemas (`bronze`/`silver`/`gold`/`monitoring`) e volume de pouso.
- **01 · geração de dados** — dados sintéticos com padrões de fraude de cartão
  (`stolen_card`, `account_takeover`, `merchant_collusion`) e de rede AML
  (`structuring`, `layering` fan-in/fan-out, `layering` em ciclo) injetados com
  ground truth separado, usado só para avaliação.
- **02 · bronze** — ingestão sem transformação de negócio, com metadados de proveniência.
- **03 · silver** — dedup, validação, quarentena de registros rejeitados, conformação com dimensão de clientes.
- **04 · gold (fraude)** — features de velocidade (janelas 1h/24h/7d) e desvio
  comportamental, publicadas como Feature Table via `FeatureEngineeringClient`.
- **05 · modelo de fraude** — XGBoost com `scale_pos_weight` para o desbalanceamento,
  calibração isotônica, split temporal (evita vazamento), registro no **Unity
  Catalog Model Registry** com padrão de alias `Champion`/`Challenger`.
- **06 · monitoramento** — drift de feature via PSI, comparação Champion vs
  Challenger em shadow mode — a lógica que sustentaria um lançamento seguro
  (shadow → canary por hash de conta → promoção de alias) numa base de dezenas
  de milhões de contas, sem redeploy de quem consome o modelo.
- **07 · grafo AML** — contas como vértices, transferências como arestas
  (GraphFrames); PageRank, grau de entrada/saída, componentes conectados.
- **08 · detecção de padrão** — structuring/smurfing e conta de passagem via
  window functions Spark; ciclos de layering via NetworkX sobre os componentes
  conectados pequenos (já isolados no passo anterior).
- **09 · score de risco AML** — combina sinais estruturais + tipologias
  detectadas num score explicável por conta e numa fila de alertas priorizada
  (candidatos a SAR), com avaliação contra o ground truth sintético.

## Origem e atribuição

A estrutura geral (padrão medalhão + Feature Store + MLflow/Unity Catalog Model
Registry) foi inspirada no **Databricks Solution Accelerator "Lakehouse for
FSI — Fraud Detection"** (dbdemos), notebook
`00-FSI-fraud-detection-introduction-lakehouse`, que usei como referência de
arquitetura ao planejar este projeto. Todo o código, os dados sintéticos, a
trilha de AML em grafo (ausente do accelerator original), a calibração de
probabilidade, o padrão de promoção Champion/Challenger e o monitoramento de
drift foram implementados e estendidos de forma autoral — nenhum notebook foi
copiado do demo.

## Como rodar

Requer um workspace Databricks com Unity Catalog habilitado e um cluster com
GraphFrames habilitado (`spark.databricks.graphframes.enabled=true`, já
configurado em `databricks.yml`).

**Via Databricks Asset Bundle:**

```bash
databricks bundle deploy -t dev
databricks bundle run fraud_aml_pipeline -t dev
```

**Manual:** importe a pasta `notebooks/` para o Workspace e rode na ordem
numérica — cada notebook expõe seus parâmetros via `dbutils.widgets` (o único
obrigatório é `catalog`).

## Estrutura

```
notebooks/
  00_setup/                  criação de catálogo/schemas/volume
  01_data_generation/        geração de dados sintéticos (fraude + AML)
  02_bronze/                 ingestão
  03_silver/                 limpeza e conformação
  04_gold_features/          feature engineering — fraude
  05_fraud_model/            treino, calibração, registro MLflow/UC
  06_fraud_monitoring/       drift (PSI) e shadow mode Champion/Challenger
  07_aml_graph/              construção do grafo + detecção de padrão
  08_aml_scoring/            score de risco e fila de alertas AML
databricks.yml                Asset Bundle: job com as duas trilhas em paralelo após o silver
requirements.txt              dependências para lint/IDE local (não para o cluster)
```

## Status

Projeto de portfólio/estudo, não uma solução pronta para produção — os pesos
do score de AML (notebook 09), por exemplo, são julgamento de negócio
documentado, não calibrados contra SARs confirmados reais. O objetivo é
demonstrar a arquitetura, as convenções de MLOps no Databricks e o
entendimento da diferença entre os dois problemas.
