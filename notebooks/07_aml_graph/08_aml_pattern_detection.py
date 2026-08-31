# Databricks notebook source
# MAGIC %md
# MAGIC # 08 · AML — Detecção de padrões (structuring, smurfing, layering)
# MAGIC
# MAGIC Três detectores, cada um alvo de uma tipologia diferente:
# MAGIC
# MAGIC 1. **Structuring/smurfing** — window function em Spark: uma conta fonte
# MAGIC    enviando várias transferências abaixo do limiar de reporte, para vários
# MAGIC    destinos, em curta janela de tempo.
# MAGIC 2. **Fan-in → fan-out rápido (conta de passagem)** — junta o que entra e o
# MAGIC    que sai de cada conta numa janela curta e mede quanto do que entrou foi
# MAGIC    repassado adiante quase imediatamente.
# MAGIC 3. **Ciclos de layering** — busca de ciclos elementares (A→B→C→A) dentro de
# MAGIC    cada componente conectado pequeno, com NetworkX (GraphFrames não tem um
# MAGIC    `simple_cycles` nativo; como os componentes já foram isolados no notebook
# MAGIC    anterior, cada um cabe tranquilamente em memória de um único node).

# COMMAND ----------

dbutils.widgets.text("catalog", "fraud_aml_detection", "Nome do catálogo")
dbutils.widgets.text("reporting_threshold", "10000", "Limiar de reporte (R$)")
CATALOG = dbutils.widgets.get("catalog")
REPORTING_THRESHOLD = float(dbutils.widgets.get("reporting_threshold"))

# COMMAND ----------

from pyspark.sql import functions as F, Window
import networkx as nx
import pandas as pd

transfers = spark.table(f"{CATALOG}.silver.network_transfers") \
    .withColumn("event_ts_long", F.col("event_ts").cast("long"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Structuring/smurfing
# MAGIC
# MAGIC Para cada conta fonte, conta quantas transferências saíram nas últimas 48h
# MAGIC logo abaixo do limiar de reporte (entre 70% e 100% do limiar — abaixo demais
# MAGIC não é indício, é só uma transferência pequena normal), para quantos destinos
# MAGIC distintos.

# COMMAND ----------

near_threshold = transfers.filter(
    (F.col("amount") >= REPORTING_THRESHOLD * 0.70) & (F.col("amount") < REPORTING_THRESHOLD)
)

w_src_48h = Window.partitionBy("src_account_id").orderBy("event_ts_long").rangeBetween(-48 * 3600, 0)

structuring_candidates = (
    near_threshold
    .withColumn("transfers_near_threshold_48h", F.count("transfer_id").over(w_src_48h))
    .withColumn("distinct_destinations_48h", F.approx_count_distinct("dst_account_id").over(w_src_48h))
    .withColumn("total_amount_48h", F.sum("amount").over(w_src_48h))
    .groupBy("src_account_id")
    .agg(
        F.max("transfers_near_threshold_48h").alias("transfers_near_threshold_48h"),
        F.max("distinct_destinations_48h").alias("distinct_destinations_48h"),
        F.max("total_amount_48h").alias("total_amount_48h"),
    )
    # heurística: 3+ transferências logo abaixo do limiar, para 3+ destinos distintos,
    # em 48h — um pagamento parcelado legítimo não teria destinos distintos variados
    .filter((F.col("transfers_near_threshold_48h") >= 3) & (F.col("distinct_destinations_48h") >= 3))
    .withColumnRenamed("src_account_id", "account_id")
    .withColumn("typology", F.lit("structuring_smurfing"))
)

print(f"Contas suspeitas de structuring/smurfing: {structuring_candidates.count()}")
display(structuring_candidates.orderBy(F.desc("total_amount_48h")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Fan-in → fan-out rápido (conta de passagem / mule)

# COMMAND ----------

inflow = transfers.groupBy("dst_account_id").agg(
    F.sum("amount").alias("inflow_total"),
    F.count("transfer_id").alias("inflow_count"),
    F.min("event_ts").alias("first_inflow_ts"),
).withColumnRenamed("dst_account_id", "account_id")

outflow = transfers.groupBy("src_account_id").agg(
    F.sum("amount").alias("outflow_total"),
    F.count("transfer_id").alias("outflow_count"),
    F.max("event_ts").alias("last_outflow_ts"),
).withColumnRenamed("src_account_id", "account_id")

pass_through_candidates = (
    inflow.join(outflow, on="account_id", how="inner")
    .withColumn("pass_through_ratio", F.col("outflow_total") / F.col("inflow_total"))
    .withColumn(
        "hours_between_first_in_and_last_out",
        (F.col("last_outflow_ts").cast("long") - F.col("first_inflow_ts").cast("long")) / 3600,
    )
    # repassou 80%+ do que recebeu, vindo de 3+ origens, em até 24h
    .filter(
        (F.col("pass_through_ratio") >= 0.80)
        & (F.col("inflow_count") >= 3)
        & (F.col("hours_between_first_in_and_last_out") <= 24)
        & (F.col("hours_between_first_in_and_last_out") >= 0)
    )
    .withColumn("typology", F.lit("layering_pass_through"))
)

print(f"Contas suspeitas de pass-through: {pass_through_candidates.count()}")
display(pass_through_candidates.orderBy(F.desc("inflow_total")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Ciclos de layering (NetworkX sobre componentes pequenos)

# COMMAND ----------

components = spark.table(f"{CATALOG}.gold.aml_account_components")

component_sizes = components.groupBy("component").count()
small_components = component_sizes.filter(F.col("count").between(3, 30)).select("component")

candidate_accounts = components.join(small_components, on="component", how="inner")

edges_pdf = (
    transfers
    .join(candidate_accounts.withColumnRenamed("id", "src_account_id"), on="src_account_id", how="inner")
    .select("src_account_id", "dst_account_id", "amount", "event_ts", "component")
    .toPandas()
)

cycle_rows = []
for component_id, group in edges_pdf.groupby("component"):
    dg = nx.DiGraph()
    for _, row in group.iterrows():
        dg.add_edge(row["src_account_id"], row["dst_account_id"],
                    amount=row["amount"], event_ts=row["event_ts"])
    try:
        cycles = list(nx.simple_cycles(dg, length_bound=6))
    except TypeError:
        # versões mais antigas de networkx não têm length_bound
        cycles = [c for c in nx.simple_cycles(dg) if len(c) <= 6]

    for cycle in cycles:
        # exige que a sequência temporal dentro do ciclo seja crescente (A antes de
        # B antes de C...) -- senão não é "o dinheiro voltou", é coincidência de
        # relacionamento bilateral normal entre as mesmas contas
        timestamps = []
        valid = True
        for i in range(len(cycle)):
            src, dst = cycle[i], cycle[(i + 1) % len(cycle)]
            edge_data = dg.get_edge_data(src, dst)
            if edge_data is None:
                valid = False
                break
            timestamps.append(edge_data["event_ts"])
        if valid and timestamps == sorted(timestamps) and len(set(cycle)) == len(cycle):
            cycle_rows.append({
                "component": int(component_id),
                "cycle_accounts": " -> ".join(cycle + [cycle[0]]),
                "cycle_length": len(cycle),
                "typology": "layering_cycle",
            })

cycles_df = pd.DataFrame(cycle_rows).drop_duplicates(subset=["cycle_accounts"])
print(f"Ciclos de layering encontrados: {len(cycles_df)}")
if len(cycles_df) > 0:
    display(spark.createDataFrame(cycles_df))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Persistência dos alertas de padrão

# COMMAND ----------

structuring_out = structuring_candidates.select("account_id", "typology") \
    .withColumn("detail", F.to_json(F.struct("transfers_near_threshold_48h", "distinct_destinations_48h", "total_amount_48h")))
pass_through_out = pass_through_candidates.select("account_id", "typology") \
    .withColumn("detail", F.to_json(F.struct("inflow_total", "outflow_total", "pass_through_ratio")))

pattern_alerts = structuring_out.unionByName(pass_through_out)

pattern_alerts.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.gold.aml_pattern_alerts")

if len(cycles_df) > 0:
    spark.createDataFrame(cycles_df).write.mode("overwrite").option("overwriteSchema", "true") \
        .saveAsTable(f"{CATALOG}.gold.aml_cycle_alerts")

print("Alertas de padrão gravados em gold.aml_pattern_alerts e gold.aml_cycle_alerts")
