# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · AML — Construção do grafo de transferências
# MAGIC
# MAGIC Diferença central em relação à trilha de fraude (notebooks 04–06): ali cada
# MAGIC linha é uma observação independente e o problema é **classificação tabular**.
# MAGIC Aqui a unidade de análise é a **relação entre contas** — o sinal de lavagem
# MAGIC não está numa transferência isolada (uma transferência de R$ 9.000 sozinha é
# MAGIC banal), está na **topologia**: quem paga quem, em que ordem, em que janela de
# MAGIC tempo. Por isso este notebook constrói um grafo dirigido (contas = nós,
# MAGIC transferências = arestas) em vez de mais uma tabela de features por linha.
# MAGIC
# MAGIC Usa **GraphFrames** (nativo do runtime Spark do Databricks) como motor
# MAGIC principal, por escalar em cluster. Para os poucos algoritmos onde GraphFrames
# MAGIC não tem equivalente direto (busca de ciclos elementares), o subgrafo relevante
# MAGIC — já pequeno, filtrado por comunidade — é materializado com **NetworkX** no
# MAGIC notebook seguinte.

# COMMAND ----------

dbutils.widgets.text("catalog", "fraud_aml_detection", "Nome do catálogo")
CATALOG = dbutils.widgets.get("catalog")

# COMMAND ----------

from pyspark.sql import functions as F
from graphframes import GraphFrame

transfers = spark.table(f"{CATALOG}.silver.network_transfers")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Vértices e arestas

# COMMAND ----------

vertices = (
    transfers.select(F.col("src_account_id").alias("id"))
    .union(transfers.select(F.col("dst_account_id").alias("id")))
    .distinct()
)

edges = (
    transfers
    .withColumnRenamed("src_account_id", "src")
    .withColumnRenamed("dst_account_id", "dst")
    .select("src", "dst", "amount", "event_ts", "event_date", "transfer_id")
)

g = GraphFrame(vertices, edges)
print(f"Vértices (contas): {g.vertices.count():,} | Arestas (transferências): {g.edges.count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Métricas estruturais por conta
# MAGIC
# MAGIC - **in/out-degree**: quantas contas mandam/recebem dessa conta.
# MAGIC - **in/out-strength**: soma de valores recebidos/enviados (degree pondera por
# MAGIC   contagem, strength pondera por valor — uma conta pode ter poucas
# MAGIC   transferências mas de valor alto, ou vice-versa; os dois sinais são
# MAGIC   complementares).
# MAGIC - **PageRank**: identifica contas "centrais" na rede — hubs por onde muito
# MAGIC   fluxo passa, candidatas naturais a conta de passagem (mule/shell).

# COMMAND ----------

in_degree = g.inDegrees
out_degree = g.outDegrees

in_strength = edges.groupBy("dst").agg(F.sum("amount").alias("in_strength")).withColumnRenamed("dst", "id")
out_strength = edges.groupBy("src").agg(F.sum("amount").alias("out_strength")).withColumnRenamed("src", "id")

pagerank_result = g.pageRank(resetProbability=0.15, maxIter=10)
pagerank = pagerank_result.vertices.select("id", "pagerank")

account_graph_features = (
    vertices
    .join(in_degree, on="id", how="left")
    .join(out_degree, on="id", how="left")
    .join(in_strength, on="id", how="left")
    .join(out_strength, on="id", how="left")
    .join(pagerank, on="id", how="left")
    .na.fill(0)
    .withColumnRenamed("id", "account_id")
)

# fan-in/fan-out ratio: conta que recebe de muitos mas concentra o repasse pra
# poucos (ou vice-versa) é padrão típico de mula — a razão captura assimetria
account_graph_features = account_graph_features.withColumn(
    "fan_ratio",
    F.when(F.col("outDegree") > 0, F.col("inDegree") / F.col("outDegree")).otherwise(F.lit(0.0)),
)

account_graph_features.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.gold.aml_account_graph_features")

display(account_graph_features.orderBy(F.desc("pagerank")).limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Componentes conectados
# MAGIC
# MAGIC Agrupa contas em "comunidades" de transferência — o grafo inteiro tem
# MAGIC milhares de contas, mas cada esquema de lavagem só envolve um punhado delas
# MAGIC conectadas entre si. Isolar componentes pequenos e densos reduz
# MAGIC drasticamente o espaço de busca do notebook seguinte (procurar ciclos no
# MAGIC grafo inteiro seria inviável; procurar dentro de cada componente de <30 nós
# MAGIC é trivial).

# COMMAND ----------

sc.setCheckpointDir(f"/Volumes/{CATALOG}/bronze/raw_landing/_checkpoints/graphframes")
components = g.connectedComponents()

component_sizes = components.groupBy("component").count().orderBy(F.desc("count"))
display(component_sizes.limit(15))

components.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.gold.aml_account_components")

print(f"Nº de componentes conectados: {components.select('component').distinct().count():,}")
