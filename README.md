# Fraud & AML Detection — Databricks Lakehouse

Portfólio autoral de ciência de dados aplicada a risco financeiro: detecção de
fraude transacional e de lavagem de dinheiro (AML — Anti-Money Laundering),
construído sobre a stack Databricks Lakehouse.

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
                                              ┌─ 04-Gold-fraud-features ─ 05-Fraud-model-training ─ 06-Fraud-drift-monitoring
00-Setup ─ 01-Generate-data ─ 02-Bronze ─ 03-Silver ─┤
                                              └─ 07-AML-graph-construction ─ 08-AML-pattern-detection ─ 09-AML-risk-scoring-alerts
```

- **`config`** (raiz) — parametriza o catálogo Unity Catalog usado por todos os
  notebooks (`%run ../config`), num único lugar.
- **`00-Fraud-AML-detection-introduction-lakehouse`** (raiz) — ponto de entrada,
  explica a arquitetura e aponta para cada etapa.
- **`01-Data-ingestion/00-Setup-catalog`** — cria catálogo, schemas
  (`bronze`/`silver`/`gold`/`monitoring`) e volume de pouso.
- **`01-Data-ingestion/01-Generate-synthetic-data`** — dados sintéticos com
  padrões de fraude de cartão (`stolen_card`, `account_takeover`,
  `merchant_collusion`) e de rede AML (`structuring`, `layering`
  fan-in/fan-out, `layering` em ciclo) injetados com ground truth separado,
  usado só para avaliação.
- **`01-Data-ingestion/02-Bronze-ingestion`** — ingestão sem transformação de negócio, com metadados de proveniência.
- **`01-Data-ingestion/03-Silver-transactions`** — dedup, validação, quarentena de registros rejeitados, conformação com dimensão de clientes.
- **`02-Fraud-Detection-ML/04-Gold-fraud-features`** — features de velocidade
  (janelas 1h/24h/7d) e desvio comportamental, publicadas como Feature Table
  via `FeatureEngineeringClient`.
- **`02-Fraud-Detection-ML/05-Fraud-model-training-mlflow-uc`** — XGBoost com
  `scale_pos_weight` para o desbalanceamento, calibração isotônica, split
  temporal (evita vazamento), registro no **Unity Catalog Model Registry**
  com padrão de alias `Champion`/`Challenger`.
- **`02-Fraud-Detection-ML/06-Fraud-drift-monitoring`** — drift de feature via
  PSI, comparação Champion vs Challenger em shadow mode — a lógica que
  sustentaria um lançamento seguro (shadow → canary por hash de conta →
  promoção de alias) numa base de dezenas de milhões de contas, sem redeploy
  de quem consome o modelo.
- **`03-AML-Network-Detection/07-AML-graph-construction`** — contas como
  vértices, transferências como arestas (GraphFrames); PageRank, grau de
  entrada/saída, componentes conectados.
- **`03-AML-Network-Detection/08-AML-pattern-detection`** — structuring/smurfing
  e conta de passagem via window functions Spark; ciclos de layering via
  NetworkX sobre os componentes conectados pequenos (já isolados no passo
  anterior).
- **`03-AML-Network-Detection/09-AML-risk-scoring-alerts`** — combina sinais
  estruturais + tipologias detectadas num score explicável por conta e numa
  fila de alertas priorizada (candidatos a SAR), com avaliação contra o
  ground truth sintético.

## Origem e atribuição

A estrutura geral — padrão medalhão + Feature Store + MLflow/Unity Catalog
Model Registry, e também a organização em pastas numeradas na raiz
(`01-Data-ingestion`, `02-...`) com um notebook de introdução e um `config`
central no topo — foi inspirada no **Databricks Solution Accelerator
"Lakehouse for FSI — Fraud Detection"** (dbdemos), notebook
`00-FSI-fraud-detection-introduction-lakehouse`, que usei como referência de
arquitetura e de convenção de projeto ao planejar este repositório. Todo o
código, os dados sintéticos, a trilha de AML em grafo (ausente do accelerator
original), a calibração de probabilidade, o padrão de promoção
Champion/Challenger e o monitoramento de drift foram implementados e
estendidos de forma autoral — nenhum notebook foi copiado do demo.

## Como rodar

Requer um workspace Databricks com Unity Catalog habilitado e um cluster com
GraphFrames habilitado (`spark.databricks.graphframes.enabled=true`, já
configurado em `databricks.yml`).

**Via Databricks Asset Bundle:**

```bash
databricks bundle deploy -t dev
databricks bundle run fraud_aml_pipeline -t dev
```

**Manual:** importe a raiz do repositório para o Workspace e rode os notebooks
na ordem numérica das pastas — o `config` é chamado automaticamente via
`%run ../config` por cada um (só `01-Data-ingestion/00-Setup-catalog` declara
seu próprio widget `catalog`, por ser o notebook que cria o catálogo).

## Estrutura

```
00-Fraud-AML-detection-introduction-lakehouse.py   ponto de entrada / visão geral
config.py                                          catálogo Unity Catalog, %run pelos demais
01-Data-ingestion/
  00-Setup-catalog.py        criação de catálogo/schemas/volume
  01-Generate-synthetic-data.py  geração de dados sintéticos (fraude + AML)
  02-Bronze-ingestion.py     ingestão
  03-Silver-transactions.py  limpeza e conformação
02-Fraud-Detection-ML/
  04-Gold-fraud-features.py  feature engineering — fraude
  05-Fraud-model-training-mlflow-uc.py  treino, calibração, registro MLflow/UC
  06-Fraud-drift-monitoring.py  drift (PSI) e shadow mode Champion/Challenger
03-AML-Network-Detection/
  07-AML-graph-construction.py  construção do grafo
  08-AML-pattern-detection.py   detecção de padrão (structuring/layering)
  09-AML-risk-scoring-alerts.py score de risco e fila de alertas AML
databricks.yml                Asset Bundle: job com as duas trilhas em paralelo após o silver
requirements.txt              dependências para lint/IDE local (não para o cluster)
```

## Status

Projeto de portfólio/estudo, não uma solução pronta para produção — os pesos
do score de AML (notebook 09), por exemplo, são julgamento de negócio
documentado, não calibrados contra SARs confirmados reais. O objetivo é
demonstrar a arquitetura, as convenções de MLOps no Databricks e o
entendimento da diferença entre os dois problemas.
