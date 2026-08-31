# Databricks notebook source
# MAGIC %md
# MAGIC # 09 · AML — Score de risco por conta e fila de alertas (SAR-candidate)
# MAGIC
# MAGIC Combina os sinais estruturais do grafo (`07_aml_graph_construction`) com os
# MAGIC padrões de tipologia detectados (`08_aml_pattern_detection`) num **score de
# MAGIC risco por conta** e numa tabela de alertas priorizada — o equivalente, na
# MAGIC trilha de AML, ao "score do modelo" da trilha de fraude. A diferença
# MAGIC deliberada: aqui o score é um **combinador de regras + sinais de rede
# MAGIC explicáveis**, não um classificador supervisionado — em AML real, rótulos de
# MAGIC "é lavagem" confirmados são raríssimos e demorados (dependem de investigação
# MAGIC e SAR confirmado), então o ponto de partida de qualquer solução séria é
# MAGIC detecção não supervisionada baseada em rede + regras auditáveis, com
# MAGIC aprendizado supervisionado entrando depois, quando já há um histórico de
# MAGIC casos confirmados por analistas.
# MAGIC
# MAGIC A run é logada no MLflow mesmo sem ser um modelo treinado — por rastreabilidade
# MAGIC e auditoria (quais regras/pesos geraram qual alerta, quando).

# COMMAND ----------

dbutils.widgets.text("catalog", "fraud_aml_detection", "Nome do catálogo")
CATALOG = dbutils.widgets.get("catalog")

# COMMAND ----------

from pyspark.sql import functions as F
import mlflow

graph_features = spark.table(f"{CATALOG}.gold.aml_account_graph_features")
pattern_alerts = spark.table(f"{CATALOG}.gold.aml_pattern_alerts")
customers = spark.table(f"{CATALOG}.silver.customers")

try:
    cycle_alerts = spark.table(f"{CATALOG}.gold.aml_cycle_alerts")
    accounts_in_cycles = (
        cycle_alerts
        .withColumn("account_id", F.explode(F.split(F.regexp_replace("cycle_accounts", r" -> .*$", ""), ",")))
        .select("account_id")
        .distinct()
    )
    has_cycle_table = True
except Exception:
    has_cycle_table = False

# COMMAND ----------

# MAGIC %md
# MAGIC ## Normalização dos sinais estruturais (percentil dentro da rede)
# MAGIC
# MAGIC PageRank e fan_ratio têm escalas arbitrárias — converter para percentil
# MAGIC (0 a 1) permite somar com os sinais binários de padrão numa fórmula única e
# MAGIC interpretável.

# COMMAND ----------

graph_scored = graph_features.withColumn(
    "pagerank_percentile", F.percent_rank().over(__import__("pyspark").sql.Window.orderBy("pagerank"))
).withColumn(
    "fan_ratio_extreme",
    F.greatest(F.col("fan_ratio"), F.when(F.col("fan_ratio") > 0, 1 / F.col("fan_ratio")).otherwise(F.lit(0.0))),
)

# COMMAND ----------

pattern_flags = (
    pattern_alerts.groupBy("account_id")
    .agg(F.collect_set("typology").alias("typologies"))
)

risk = (
    graph_scored
    .join(pattern_flags, on="account_id", how="left")
    .join(customers.select("account_id", "country", "is_high_risk_jurisdiction"), on="account_id", how="left")
    .withColumn("has_structuring_flag", F.array_contains("typologies", "structuring_smurfing"))
    .withColumn("has_pass_through_flag", F.array_contains("typologies", "layering_pass_through"))
)

if has_cycle_table:
    risk = risk.join(
        accounts_in_cycles.withColumn("has_cycle_flag", F.lit(True)),
        on="account_id", how="left",
    )
else:
    risk = risk.withColumn("has_cycle_flag", F.lit(False))

risk = risk.na.fill({"has_structuring_flag": False, "has_pass_through_flag": False,
                      "has_cycle_flag": False, "is_high_risk_jurisdiction": False})

# COMMAND ----------

# MAGIC %md
# MAGIC ## Fórmula de score
# MAGIC
# MAGIC Pesos documentados e ajustáveis — em produção seriam calibrados contra SARs
# MAGIC confirmados; aqui refletem julgamento de negócio razoável (ciclo fechado é o
# MAGIC sinal mais forte porque é o mais difícil de produzir por acaso).

# COMMAND ----------

WEIGHTS = {
    "cycle": 0.40,
    "structuring": 0.25,
    "pass_through": 0.20,
    "network_centrality": 0.10,
    "jurisdiction": 0.05,
}

risk_scored = risk.withColumn(
    "aml_risk_score",
    F.col("has_cycle_flag").cast("double") * WEIGHTS["cycle"]
    + F.col("has_structuring_flag").cast("double") * WEIGHTS["structuring"]
    + F.col("has_pass_through_flag").cast("double") * WEIGHTS["pass_through"]
    + F.col("pagerank_percentile") * WEIGHTS["network_centrality"]
    + F.col("is_high_risk_jurisdiction").cast("double") * WEIGHTS["jurisdiction"],
).withColumn(
    "risk_tier",
    F.when(F.col("aml_risk_score") >= 0.5, "high")
    .when(F.col("aml_risk_score") >= 0.25, "medium")
    .otherwise("low"),
)

risk_scored.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.gold.aml_account_risk_scores")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Fila de alertas (candidatos a SAR) — só high/medium, ordenados por score

# COMMAND ----------

sar_queue = (
    risk_scored
    .filter(F.col("risk_tier").isin("high", "medium"))
    .select(
        "account_id", "country", "is_high_risk_jurisdiction", "aml_risk_score", "risk_tier",
        "has_cycle_flag", "has_structuring_flag", "has_pass_through_flag",
        "inDegree", "outDegree", "in_strength", "out_strength", "pagerank",
    )
    .orderBy(F.desc("aml_risk_score"))
    .withColumn("generated_at", F.current_timestamp())
)

sar_queue.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.gold.aml_sar_candidate_queue")

print(f"Contas na fila de alerta (high/medium): {sar_queue.count()}")
display(sar_queue.limit(20))

# COMMAND ----------

with mlflow.start_run(run_name="aml_risk_scoring_run"):
    mlflow.log_params(WEIGHTS)
    mlflow.log_metric("total_accounts_scored", risk_scored.count())
    mlflow.log_metric("high_risk_accounts", risk_scored.filter(F.col("risk_tier") == "high").count())
    mlflow.log_metric("medium_risk_accounts", risk_scored.filter(F.col("risk_tier") == "medium").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Avaliação contra o ground truth sintético
# MAGIC
# MAGIC Só possível porque os dados são sintéticos e o rótulo de verdade foi
# MAGIC guardado no notebook 01 — em produção não existiria esse oráculo; esta seção
# MAGIC serve para validar que o pipeline de detecção realmente captura as tipologias
# MAGIC injetadas, não para ser reaproveitada como está fora do laboratório.

# COMMAND ----------

ground_truth = spark.table(f"{CATALOG}.bronze.network_transfers_ground_truth")

gt_accounts = (
    ground_truth.filter(F.col("typology") != "legit")
    .select(F.col("src_account_id").alias("account_id")).distinct()
    .union(ground_truth.filter(F.col("typology") != "legit").select(F.col("dst_account_id").alias("account_id")).distinct())
    .distinct()
)

flagged_accounts = risk_scored.filter(F.col("risk_tier").isin("high", "medium")).select("account_id").distinct()

true_positives = gt_accounts.join(flagged_accounts, on="account_id", how="inner").count()
total_suspicious = gt_accounts.count()
total_flagged = flagged_accounts.count()

recall = true_positives / total_suspicious if total_suspicious else 0.0
precision = true_positives / total_flagged if total_flagged else 0.0

print(f"Contas suspeitas (ground truth): {total_suspicious}")
print(f"Contas sinalizadas pelo pipeline: {total_flagged}")
print(f"Recall: {recall:.2%} | Precisão: {precision:.2%}")
