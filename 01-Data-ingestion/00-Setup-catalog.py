# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Setup — Unity Catalog, Schemas e Volumes
# MAGIC
# MAGIC Cria a estrutura de catálogo usada por todo o pipeline (fraude transacional + AML em grafo):
# MAGIC - 1 catálogo
# MAGIC - schemas `bronze`, `silver`, `gold`, `monitoring`
# MAGIC - 1 volume para pouso dos dados sintéticos brutos
# MAGIC
# MAGIC Idempotente: pode ser reexecutado sem duplicar objetos.

# COMMAND ----------

dbutils.widgets.text("catalog", "fraud_aml_detection", "Nome do catálogo")
CATALOG = dbutils.widgets.get("catalog")

# COMMAND ----------

spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")

for schema in ["bronze", "silver", "gold", "monitoring"]:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{schema}")

spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.bronze.raw_landing")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verificação

# COMMAND ----------

display(spark.sql(f"SHOW SCHEMAS IN {CATALOG}"))

# COMMAND ----------

print(f"Catálogo pronto: {CATALOG}")
print(f"Volume de pouso: /Volumes/{CATALOG}/bronze/raw_landing")
