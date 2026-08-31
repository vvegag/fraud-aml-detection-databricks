# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Gold — Feature Engineering (trilha de fraude transacional)
# MAGIC
# MAGIC Constrói features de **velocidade e desvio de comportamento** por transação,
# MAGIC calculadas com window functions do Spark (nunca `.apply`/`.iterrows` — ver
# MAGIC convenção do projeto). A tabela final é publicada via
# MAGIC `FeatureEngineeringClient` no Unity Catalog, com `transaction_id` como chave
# MAGIC primária, para poder ser consumida tanto em batch training quanto em
# MAGIC serving/scoring com lookup automático.

# COMMAND ----------

dbutils.widgets.text("catalog", "fraud_aml_detection", "Nome do catálogo")
CATALOG = dbutils.widgets.get("catalog")

# COMMAND ----------

from pyspark.sql import functions as F, Window

card_txns = spark.table(f"{CATALOG}.silver.card_transactions")
card_txns = card_txns.withColumn("event_ts_long", F.col("event_ts").cast("long"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Janelas de velocidade por cliente (1h, 24h, 7d)
# MAGIC
# MAGIC Window ranged pelo timestamp (em segundos), não por número de linhas — é o
# MAGIC que dá o comportamento "últimas N horas" real.

# COMMAND ----------

HOUR = 3600
DAY = 86400

w_customer_time = lambda seconds: (
    Window.partitionBy("customer_id")
    .orderBy("event_ts_long")
    .rangeBetween(-seconds, -1)  # exclui a própria transação, só histórico anterior
)

features = (
    card_txns
    .withColumn("txn_count_1h", F.count("transaction_id").over(w_customer_time(HOUR)))
    .withColumn("txn_sum_1h", F.coalesce(F.sum("amount").over(w_customer_time(HOUR)), F.lit(0.0)))
    .withColumn("txn_count_24h", F.count("transaction_id").over(w_customer_time(DAY)))
    .withColumn("txn_sum_24h", F.coalesce(F.sum("amount").over(w_customer_time(DAY)), F.lit(0.0)))
    .withColumn("txn_count_7d", F.count("transaction_id").over(w_customer_time(7 * DAY)))
    .withColumn("distinct_merchant_cat_7d",
                F.approx_count_distinct("merchant_category").over(w_customer_time(7 * DAY)))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Desvio do comportamento habitual
# MAGIC
# MAGIC Compara a transação atual com a média/desvio-padrão histórico do cliente
# MAGIC (todo o histórico anterior, sem vazamento de dados futuros).

# COMMAND ----------

w_customer_all_prior = (
    Window.partitionBy("customer_id")
    .orderBy("event_ts_long")
    .rangeBetween(Window.unboundedPreceding, -1)
)

features = (
    features
    .withColumn("hist_avg_amount", F.avg("amount").over(w_customer_all_prior))
    .withColumn("hist_stddev_amount", F.stddev("amount").over(w_customer_all_prior))
    .withColumn(
        "amount_zscore",
        F.when(
            F.col("hist_stddev_amount").isNotNull() & (F.col("hist_stddev_amount") > 0),
            (F.col("amount") - F.col("hist_avg_amount")) / F.col("hist_stddev_amount"),
        ).otherwise(F.lit(0.0)),
    )
    .withColumn(
        "seconds_since_last_txn",
        F.col("event_ts_long") - F.lag("event_ts_long", 1).over(
            Window.partitionBy("customer_id").orderBy("event_ts_long")
        ),
    )
    .withColumn("hour_of_day", F.hour("event_ts"))
    .withColumn("is_night_txn", (F.col("hour_of_day") < 6) | (F.col("hour_of_day") > 23))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sinal de risco do merchant (proxy: taxa histórica de fraude por categoria)
# MAGIC
# MAGIC Calculado só sobre o histórico anterior à transação seria o ideal em produção
# MAGIC (via join assimétrico); aqui, para manter o notebook simples, usamos a taxa
# MAGIC global por categoria — suficiente como feature de portfólio, com a ressalva
# MAGIC documentada.

# COMMAND ----------

merchant_risk = (
    card_txns.groupBy("merchant_category")
    .agg(F.avg("is_fraud").alias("merchant_category_fraud_rate"))
)

features = features.join(merchant_risk, on="merchant_category", how="left")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Publicação como Feature Table (Databricks Feature Engineering)

# COMMAND ----------

from databricks.feature_engineering import FeatureEngineeringClient

fe = FeatureEngineeringClient()

feature_cols = [
    "transaction_id", "customer_id", "account_id", "event_ts", "event_date",
    "amount", "channel", "merchant_category", "hour_of_day", "is_night_txn",
    "txn_count_1h", "txn_sum_1h", "txn_count_24h", "txn_sum_24h", "txn_count_7d",
    "distinct_merchant_cat_7d", "hist_avg_amount", "hist_stddev_amount", "amount_zscore",
    "seconds_since_last_txn", "merchant_category_fraud_rate",
    "is_fraud", "fraud_type",
]

feature_table_name = f"{CATALOG}.gold.fraud_transaction_features"

spark.sql(f"DROP TABLE IF EXISTS {feature_table_name}")

fe.create_table(
    name=feature_table_name,
    primary_keys=["transaction_id"],
    df=features.select(*feature_cols).na.fill(0),
    description="Features de velocidade e desvio comportamental por transação de cartão, para o modelo de fraude transacional.",
)

print(f"Feature table publicada: {feature_table_name}")
