# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Silver — Limpeza e conformação
# MAGIC
# MAGIC Regras de negócio mínimas de limpeza, aplicadas às três tabelas Bronze:
# MAGIC dedup por chave, remoção de valores inválidos (negativos/nulos), join com
# MAGIC dimensão de clientes/contas, e quarentena de registros rejeitados (não são
# MAGIC simplesmente descartados — vão para uma tabela `_rejected` para auditoria).

# COMMAND ----------

dbutils.widgets.text("catalog", "fraud_aml_detection", "Nome do catálogo")
CATALOG = dbutils.widgets.get("catalog")

# COMMAND ----------

from pyspark.sql import functions as F, Window

# COMMAND ----------

# MAGIC %md
# MAGIC ## Clientes/contas

# COMMAND ----------

customers_bronze = spark.table(f"{CATALOG}.bronze.customers")

customers_silver = (
    customers_bronze
    .dropDuplicates(["account_id"])
    .filter(F.col("avg_monthly_income") > 0)
    .withColumn("account_open_date", F.to_date("account_open_date"))
    .select(
        "customer_id", "account_id", "country", "account_open_date",
        "customer_segment", "avg_monthly_income", "is_high_risk_jurisdiction",
    )
)

customers_silver.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.silver.customers")

print(f"customers silver: {customers_silver.count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Transações de cartão

# COMMAND ----------

card_bronze = spark.table(f"{CATALOG}.bronze.card_transactions")

# quarentena: valor <= 0, ou event_ts nulo
valid_mask = (F.col("amount") > 0) & F.col("event_ts").isNotNull()

card_rejected = card_bronze.filter(~valid_mask)
card_valid = card_bronze.filter(valid_mask).dropDuplicates(["transaction_id"])

card_silver = (
    card_valid
    .join(customers_silver.select("customer_id", "account_id", "country"), on="customer_id", how="left")
    .withColumn("event_date", F.to_date("event_ts"))
    .select(
        "transaction_id", "customer_id", "account_id", "amount", "channel",
        "merchant_category", "event_ts", "event_date", "country", "is_fraud", "fraud_type",
    )
)

card_silver.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.silver.card_transactions")
card_rejected.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.silver.card_transactions_rejected")

print(f"card_transactions silver: {card_silver.count():,} | rejeitadas: {card_rejected.count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Transferências de rede

# COMMAND ----------

transfers_bronze = spark.table(f"{CATALOG}.bronze.network_transfers")

transfers_valid_mask = (
    (F.col("amount") > 0)
    & F.col("event_ts").isNotNull()
    & (F.col("src_account_id") != F.col("dst_account_id"))
)

transfers_silver = (
    transfers_bronze.filter(transfers_valid_mask)
    .dropDuplicates(["transfer_id"])
    .withColumn("event_date", F.to_date("event_ts"))
    .select("transfer_id", "src_account_id", "dst_account_id", "amount", "event_ts", "event_date")
)

transfers_silver.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.silver.network_transfers")

print(f"network_transfers silver: {transfers_silver.count():,}")

# COMMAND ----------

display(spark.sql(f"""
    SELECT fraud_type, count(*) AS n, round(avg(amount), 2) AS avg_amount
    FROM {CATALOG}.silver.card_transactions
    GROUP BY fraud_type
    ORDER BY n DESC
"""))
