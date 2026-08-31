# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Bronze — Ingestão
# MAGIC
# MAGIC Lê os arquivos "brutos" do volume de pouso e grava como tabelas Delta Bronze,
# MAGIC sem transformação de negócio — só metadados de ingestão e schema enforcement.
# MAGIC Em produção isso seria Auto Loader (`cloudFiles`) lendo incrementalmente; aqui,
# MAGIC como o dado é gerado em lote único, um `read` + `overwrite` idempotente é
# MAGIC suficiente e mais simples de entender no notebook.

# COMMAND ----------

dbutils.widgets.text("catalog", "fraud_aml_detection", "Nome do catálogo")
CATALOG = dbutils.widgets.get("catalog")

LANDING_PATH = f"/Volumes/{CATALOG}/bronze/raw_landing"

# COMMAND ----------

from pyspark.sql import functions as F

def ingest_to_bronze(source_name: str, table_name: str):
    df = spark.read.parquet(f"{LANDING_PATH}/{source_name}")
    df = (
        df.withColumn("_ingested_at", F.current_timestamp())
        .withColumn("_source_file", F.lit(source_name))
    )
    (
        df.write.mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(f"{CATALOG}.bronze.{table_name}")
    )
    n = spark.table(f"{CATALOG}.bronze.{table_name}").count()
    print(f"{CATALOG}.bronze.{table_name}: {n:,} linhas")

# COMMAND ----------

ingest_to_bronze("customers", "customers")
ingest_to_bronze("card_transactions", "card_transactions")
ingest_to_bronze("network_transfers", "network_transfers")
ingest_to_bronze("network_transfers_ground_truth", "network_transfers_ground_truth")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Checagem rápida de qualidade

# COMMAND ----------

for t in ["customers", "card_transactions", "network_transfers"]:
    dup = (
        spark.table(f"{CATALOG}.bronze.{t}")
        .groupBy(spark.table(f"{CATALOG}.bronze.{t}").columns[0])
        .count()
        .filter("count > 1")
        .count()
    )
    print(f"{t}: {dup} chaves duplicadas na primeira coluna")
