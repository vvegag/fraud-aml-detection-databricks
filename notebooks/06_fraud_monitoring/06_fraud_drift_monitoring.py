# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Monitoramento de drift e lançamento seguro
# MAGIC
# MAGIC Dois blocos:
# MAGIC
# MAGIC 1. **Drift de feature (PSI)** — compara a distribuição das features do lote
# MAGIC    mais recente ("produção") contra o baseline de treino, e persiste os
# MAGIC    resultados em uma tabela Delta + como métricas de uma run MLflow (para
# MAGIC    aparecer no histórico do modelo no UC).
# MAGIC 2. **Shadow mode / canary** — como o Champion e um Challenger seriam avaliados
# MAGIC    lado a lado em produção antes de uma promoção total, sem servir o
# MAGIC    Challenger de fato para o cliente (só log da divergência).
# MAGIC
# MAGIC Seguindo a convenção do projeto: as métricas de drift aqui são calculadas
# MAGIC contra dados reais (o próprio lote de teste/produção), nunca `np.random`
# MAGIC "para ter dado pra alertar" — a única simulação aceitável é o ruído artificial
# MAGIC da seção 3, usado só para *provar que o detector funciona*, não como métrica
# MAGIC de produção.

# COMMAND ----------

dbutils.widgets.text("catalog", "fraud_aml_detection", "Nome do catálogo")
dbutils.widgets.text("model_name", "fraud_transaction_classifier", "Nome do modelo registrado")
CATALOG = dbutils.widgets.get("catalog")
MODEL_NAME = dbutils.widgets.get("model_name")
FULL_MODEL_NAME = f"{CATALOG}.gold.{MODEL_NAME}"

# COMMAND ----------

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from pyspark.sql import functions as F

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()

NUMERIC_FEATURES = [
    "amount", "txn_count_1h", "txn_sum_1h", "txn_count_24h", "txn_sum_24h",
    "txn_count_7d", "hist_avg_amount", "amount_zscore", "seconds_since_last_txn",
]

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. PSI — Population Stability Index por feature
# MAGIC
# MAGIC PSI < 0.1: estável · 0.1–0.25: atenção · > 0.25: drift relevante, investigar.

# COMMAND ----------

def compute_psi(baseline: pd.Series, current: pd.Series, buckets: int = 10) -> float:
    baseline = baseline.dropna()
    current = current.dropna()
    quantiles = np.linspace(0, 1, buckets + 1)
    edges = np.unique(np.quantile(baseline, quantiles))
    if len(edges) < 3:
        return 0.0
    baseline_counts = np.histogram(baseline, bins=edges)[0] / len(baseline)
    current_counts = np.histogram(current, bins=edges)[0] / len(current)
    baseline_counts = np.clip(baseline_counts, 1e-6, None)
    current_counts = np.clip(current_counts, 1e-6, None)
    return float(np.sum((current_counts - baseline_counts) * np.log(current_counts / baseline_counts)))

# COMMAND ----------

features_pdf = spark.table(f"{CATALOG}.gold.fraud_transaction_features").orderBy("event_ts").toPandas()
n = len(features_pdf)
baseline_pdf = features_pdf.iloc[: int(n * 0.70)]   # mesma janela usada como treino
current_pdf = features_pdf.iloc[int(n * 0.85):]      # janela "mais recente" = proxy de produção

psi_results = []
for col in NUMERIC_FEATURES:
    psi = compute_psi(baseline_pdf[col], current_pdf[col])
    status = "ESTAVEL" if psi < 0.1 else ("ATENCAO" if psi < 0.25 else "DRIFT")
    psi_results.append({"feature": col, "psi": round(psi, 4), "status": status})

psi_df = pd.DataFrame(psi_results).sort_values("psi", ascending=False)
display(psi_df)

# COMMAND ----------

(
    spark.createDataFrame(psi_df)
    .withColumn("computed_at", F.current_timestamp())
    .withColumn("model_name", F.lit(FULL_MODEL_NAME))
    .write.mode("append")
    .saveAsTable(f"{CATALOG}.monitoring.feature_drift_psi")
)

with mlflow.start_run(run_name="fraud_drift_check"):
    mlflow.log_metrics({f"psi_{row.feature}": row.psi for row in psi_df.itertuples()})
    mlflow.log_metric("max_psi", psi_df["psi"].max())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Shadow mode / canary — Champion vs Challenger
# MAGIC
# MAGIC Em uma base de 60M de contas, promover um novo modelo direto para 100% do
# MAGIC tráfego é arriscado. Padrão usado aqui:
# MAGIC
# MAGIC - **Shadow mode**: o Challenger roda em paralelo ao Champion sobre o mesmo
# MAGIC   tráfego real, mas sua saída **não decide nada** — só é logada para
# MAGIC   comparação. Zero risco ao cliente.
# MAGIC - **Canary**: depois que o shadow mode dá confiança, o Challenger passa a
# MAGIC   decidir para uma fatia pequena e controlada do tráfego (ex. 1–5%,
# MAGIC   roteada por hash determinístico do `account_id` — não aleatório a cada
# MAGIC   chamada, para o mesmo cliente sempre cair no mesmo grupo).
# MAGIC - Só depois disso o alias `Champion` é trocado — que é o rollback: **trocar
# MAGIC   o alias de volta**, sem redeploy.

# COMMAND ----------

try:
    champion_v = client.get_model_version_by_alias(FULL_MODEL_NAME, "Champion")
    challenger_v = client.get_model_version_by_alias(FULL_MODEL_NAME, "Challenger")

    champion_model = mlflow.pyfunc.load_model(f"models:/{FULL_MODEL_NAME}@Champion")
    challenger_model = mlflow.pyfunc.load_model(f"models:/{FULL_MODEL_NAME}@Challenger")

    sample = current_pdf[NUMERIC_FEATURES + ["channel", "merchant_category", "hour_of_day",
                                              "is_night_txn", "hist_stddev_amount",
                                              "merchant_category_fraud_rate", "distinct_merchant_cat_7d",
                                              "transaction_id"]].sample(min(2000, len(current_pdf)), random_state=42)
    score_cols = [c for c in sample.columns if c != "transaction_id"]

    champion_scores = champion_model.predict(sample[score_cols])
    challenger_scores = challenger_model.predict(sample[score_cols])

    shadow_df = pd.DataFrame({
        "transaction_id": sample["transaction_id"].values,
        "champion_score": champion_scores,
        "challenger_score": challenger_scores,
    })
    shadow_df["abs_diff"] = (shadow_df["champion_score"] - shadow_df["challenger_score"]).abs()

    print(f"Champion v{champion_v.version} vs Challenger v{challenger_v.version}")
    print(f"Divergência média: {shadow_df['abs_diff'].mean():.4f} | máxima: {shadow_df['abs_diff'].max():.4f}")
    print(f"% de transações com diff > 0.2: {(shadow_df['abs_diff'] > 0.2).mean():.2%}")

    (
        spark.createDataFrame(shadow_df)
        .withColumn("evaluated_at", F.current_timestamp())
        .write.mode("append")
        .saveAsTable(f"{CATALOG}.monitoring.shadow_mode_comparison")
    )
except mlflow.exceptions.RestException:
    print("Ainda não há um par Champion/Challenger para comparar em shadow mode.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Teste do detector — drift artificial (só para validar a lógica acima)

# COMMAND ----------

synthetic_drifted = current_pdf.copy()
synthetic_drifted["amount"] = synthetic_drifted["amount"] * 3.5 + np.random.normal(0, 50, len(synthetic_drifted))

test_psi = compute_psi(baseline_pdf["amount"], synthetic_drifted["amount"])
print(f"PSI de 'amount' com drift artificial injetado: {test_psi:.4f} (esperado > 0.25)")
assert test_psi > 0.25, "Detector de drift não capturou o drift artificial injetado"
print("Detector de drift validado.")
