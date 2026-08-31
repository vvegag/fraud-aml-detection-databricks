# Databricks notebook source
# MAGIC %md
# MAGIC # Config
# MAGIC
# MAGIC Notebook central de configuração — define o catálogo Unity Catalog e os
# MAGIC schemas usados por todos os notebooks do projeto num único lugar. Cada
# MAGIC notebook das pastas `01-Data-ingestion`, `02-Fraud-Detection-ML` e
# MAGIC `03-AML-Network-Detection` começa com `%run ../config` em vez de duplicar a
# MAGIC própria definição de catálogo — muda o catálogo aqui uma vez, propaga para
# MAGIC o pipeline inteiro.
# MAGIC
# MAGIC Exceção: `01-Data-ingestion/00-Setup-catalog.py`, que roda antes deste
# MAGIC notebook fazer sentido (é ele quem cria o catálogo), mantém seu próprio
# MAGIC widget.

# COMMAND ----------

dbutils.widgets.text("catalog", "fraud_aml_detection", "Catálogo Unity Catalog")
CATALOG = dbutils.widgets.get("catalog")

BRONZE_SCHEMA = f"{CATALOG}.bronze"
SILVER_SCHEMA = f"{CATALOG}.silver"
GOLD_SCHEMA = f"{CATALOG}.gold"
MONITORING_SCHEMA = f"{CATALOG}.monitoring"

print(f"Catálogo ativo: {CATALOG}")
