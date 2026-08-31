# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Geração de dados sintéticos
# MAGIC
# MAGIC Gera três populações de dados que alimentam as duas trilhas do projeto:
# MAGIC
# MAGIC 1. **Clientes e contas** — base para ambas as trilhas.
# MAGIC 2. **Transações "normais + fraude de cartão/conta"** — alimenta a trilha de
# MAGIC    **fraude transacional** (classificação tabular, desbalanceada).
# MAGIC 3. **Transações de rede (contas para contas)** — alimenta a trilha de
# MAGIC    **AML** (grafo), com padrões de *structuring/smurfing* e *layering*
# MAGIC    injetados de propósito, com rótulo de verdade (ground truth) guardado
# MAGIC    separadamente para avaliação — no mundo real esse rótulo não existiria
# MAGIC    a priori, é o que o pipeline de AML tenta descobrir.
# MAGIC
# MAGIC Os dados são gravados como Parquet no volume de pouso (`raw_landing`), que o
# MAGIC notebook `02_bronze_ingestion` lê como se fosse a fonte externa (arquivos
# MAGIC largados por um sistema transacional).

# COMMAND ----------

dbutils.widgets.text("catalog", "fraud_aml_detection", "Nome do catálogo")
dbutils.widgets.text("n_customers", "20000", "Nº de clientes")
dbutils.widgets.text("n_transactions", "500000", "Nº de transações de cartão")
dbutils.widgets.text("n_network_accounts", "3000", "Nº de contas na rede AML")
dbutils.widgets.text("seed", "42", "Seed")

CATALOG = dbutils.widgets.get("catalog")
N_CUSTOMERS = int(dbutils.widgets.get("n_customers"))
N_TXNS = int(dbutils.widgets.get("n_transactions"))
N_NETWORK_ACCOUNTS = int(dbutils.widgets.get("n_network_accounts"))
SEED = int(dbutils.widgets.get("seed"))

LANDING_PATH = f"/Volumes/{CATALOG}/bronze/raw_landing"

# COMMAND ----------

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import uuid

rng = np.random.default_rng(SEED)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Clientes e contas

# COMMAND ----------

COUNTRIES = ["BR", "US", "PT", "AR", "PY", "UY", "PA", "KY", "CH"]
# países usados como proxy de jurisdição de maior risco (offshore/paraísos fiscais
# clássicos em literatura AML) para dar sinal realista ao grafo, não estereótipo de
# nacionalidade de pessoa física
HIGH_RISK_COUNTRIES = {"PA", "KY", "CH"}

customer_ids = [f"CUST{i:07d}" for i in range(N_CUSTOMERS)]
account_open_dates = pd.to_datetime("2023-01-01") + pd.to_timedelta(
    rng.integers(0, 900, size=N_CUSTOMERS), unit="D"
)

customers = pd.DataFrame(
    {
        "customer_id": customer_ids,
        "account_id": [f"ACC{i:08d}" for i in range(N_CUSTOMERS)],
        "country": rng.choice(COUNTRIES, size=N_CUSTOMERS, p=[0.55, 0.15, 0.08, 0.06, 0.04, 0.04, 0.03, 0.03, 0.02]),
        "account_open_date": account_open_dates,
        "customer_segment": rng.choice(
            ["retail", "small_business", "corporate"], size=N_CUSTOMERS, p=[0.82, 0.14, 0.04]
        ),
        "avg_monthly_income": np.round(rng.lognormal(mean=8.2, sigma=0.6, size=N_CUSTOMERS), 2),
    }
)
customers["is_high_risk_jurisdiction"] = customers["country"].isin(HIGH_RISK_COUNTRIES)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Transações de cartão/conta — trilha de fraude transacional
# MAGIC
# MAGIC Simula um extrato de transações com "comportamento normal" por cliente
# MAGIC (valor médio, canal, horário habitual) e injeta 3 tipos de fraude:
# MAGIC - `stolen_card`: rajada de valores altos em curto intervalo, canal/merchant
# MAGIC   fora do padrão do cliente.
# MAGIC - `account_takeover`: mudança de device/canal seguida de transações atípicas.
# MAGIC - `merchant_collusion`: valores levemente acima do padrão, repetidos no mesmo
# MAGIC   merchant, com baixa variância (menos "ruidoso" que os outros dois — mais
# MAGIC   difícil de detectar, de propósito).

# COMMAND ----------

MERCHANT_CATEGORIES = [
    "grocery", "electronics", "travel", "fuel", "restaurant",
    "online_retail", "utilities", "entertainment", "cash_advance", "jewelry",
]
CHANNELS = ["pos", "ecommerce", "atm", "mobile_app"]

def gen_customer_profile(n):
    return pd.DataFrame(
        {
            "customer_id": rng.choice(customer_ids, size=n),
            "base_amount": rng.lognormal(mean=4.0, sigma=0.9, size=n),
            "base_channel": rng.choice(CHANNELS, size=n),
            "base_hour": rng.integers(7, 22, size=n),
        }
    )

start_ts = datetime(2025, 1, 1)
txn_rows = []

# 1) transações normais — grande maioria
n_normal = int(N_TXNS * 0.985)
cust_sample = rng.choice(customer_ids, size=n_normal)
amounts = np.round(rng.lognormal(mean=3.8, sigma=0.9, size=n_normal), 2)
hours = rng.integers(7, 23, size=n_normal)
days = rng.integers(0, 365, size=n_normal)
channels = rng.choice(CHANNELS, size=n_normal, p=[0.35, 0.30, 0.10, 0.25])
merchants = rng.choice(MERCHANT_CATEGORIES, size=n_normal)

normal_txns = pd.DataFrame(
    {
        "transaction_id": [str(uuid.uuid4()) for _ in range(n_normal)],
        "customer_id": cust_sample,
        "amount": amounts,
        "channel": channels,
        "merchant_category": merchants,
        "event_ts": [start_ts + timedelta(days=int(d), hours=int(h), minutes=int(m))
                     for d, h, m in zip(days, hours, rng.integers(0, 59, size=n_normal))],
        "is_fraud": 0,
        "fraud_type": "none",
    }
)

# 2) fraude — burst de valores altos ("stolen card")
n_stolen = int(N_TXNS * 0.006)
victims = rng.choice(customer_ids, size=n_stolen // 6, replace=False)
stolen_rows = []
for v in victims:
    burst_start = start_ts + timedelta(days=int(rng.integers(0, 365)), hours=int(rng.integers(0, 23)))
    for k in range(6):
        stolen_rows.append(
            {
                "transaction_id": str(uuid.uuid4()),
                "customer_id": v,
                "amount": round(float(rng.uniform(800, 4000)), 2),
                "channel": rng.choice(["ecommerce", "atm"]),
                "merchant_category": rng.choice(["electronics", "jewelry", "cash_advance"]),
                "event_ts": burst_start + timedelta(minutes=int(k * rng.uniform(2, 15))),
                "is_fraud": 1,
                "fraud_type": "stolen_card",
            }
        )
stolen_txns = pd.DataFrame(stolen_rows)

# 3) fraude — account takeover (device novo + rajada moderada)
n_ato_customers = int(N_TXNS * 0.003) // 4
ato_victims = rng.choice(customer_ids, size=max(n_ato_customers, 1), replace=False)
ato_rows = []
for v in ato_victims:
    burst_start = start_ts + timedelta(days=int(rng.integers(0, 365)), hours=int(rng.integers(0, 23)))
    for k in range(4):
        ato_rows.append(
            {
                "transaction_id": str(uuid.uuid4()),
                "customer_id": v,
                "amount": round(float(rng.uniform(300, 1500)), 2),
                "channel": "mobile_app",
                "merchant_category": rng.choice(["online_retail", "cash_advance"]),
                "event_ts": burst_start + timedelta(hours=int(k)),
                "is_fraud": 1,
                "fraud_type": "account_takeover",
            }
        )
ato_txns = pd.DataFrame(ato_rows)

# 4) fraude — merchant collusion (sinal fraco, valores próximos do normal)
n_collusion = int(N_TXNS * 0.006)
collusion_victims = rng.choice(customer_ids, size=n_collusion // 5, replace=False)
collusion_merchant = "online_retail"
collusion_rows = []
for v in collusion_victims:
    for k in range(5):
        collusion_rows.append(
            {
                "transaction_id": str(uuid.uuid4()),
                "customer_id": v,
                "amount": round(float(rng.uniform(120, 260)), 2),
                "channel": "ecommerce",
                "merchant_category": collusion_merchant,
                "event_ts": start_ts + timedelta(days=int(rng.integers(0, 365)), hours=int(rng.integers(7, 22))),
                "is_fraud": 1,
                "fraud_type": "merchant_collusion",
            }
        )
collusion_txns = pd.DataFrame(collusion_rows)

card_transactions = pd.concat(
    [normal_txns, stolen_txns, ato_txns, collusion_txns], ignore_index=True
).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

print(f"Transações de cartão: {len(card_transactions):,} | taxa de fraude: {card_transactions['is_fraud'].mean():.4%}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Rede de contas — trilha de AML
# MAGIC
# MAGIC Um subconjunto de contas participa de uma rede de transferências
# MAGIC conta-a-conta. A maioria são transferências legítimas (pagamentos,
# MAGIC transferências familiares). Três topologias suspeitas são injetadas:
# MAGIC
# MAGIC - **Structuring/smurfing**: uma conta "fonte" fraciona um valor grande em
# MAGIC   várias transferências abaixo do limiar de reporte (ex. R$ 10.000),
# MAGIC   distribuídas entre várias contas "laranja" (mules) em curto intervalo.
# MAGIC - **Layering em cadeia (fan-in → fan-out rápido)**: uma conta recebe de
# MAGIC   várias origens e repassa quase tudo adiante em poucas horas — comportamento
# MAGIC   de "conta de passagem".
# MAGIC - **Layering em ciclo**: A → B → C → D → A, valores decaindo levemente a cada
# MAGIC   salto (taxa/comissão), fechando um ciclo — assinatura clássica de lavagem
# MAGIC   para embaralhar a origem dos fundos.

# COMMAND ----------

network_accounts = rng.choice(customers["account_id"], size=N_NETWORK_ACCOUNTS, replace=False)
network_rows = []
network_labels = []  # ground truth só para avaliação, não usado no pipeline de detecção

REPORTING_THRESHOLD = 10000.0

def add_edge(src, dst, amount, ts, typology):
    network_rows.append(
        {
            "transfer_id": str(uuid.uuid4()),
            "src_account_id": src,
            "dst_account_id": dst,
            "amount": round(float(amount), 2),
            "event_ts": ts,
        }
    )
    network_labels.append({"src_account_id": src, "dst_account_id": dst, "typology": typology})

# 3.1 transferências legítimas — grande maioria, grafo esparso e sem ciclos curtos
n_legit_transfers = 40000
for _ in range(n_legit_transfers):
    src, dst = rng.choice(network_accounts, size=2, replace=False)
    ts = start_ts + timedelta(days=int(rng.integers(0, 365)), hours=int(rng.integers(0, 23)))
    add_edge(src, dst, rng.uniform(50, 3000), ts, "legit")

# 3.2 structuring/smurfing — 25 casos
for _ in range(25):
    source = rng.choice(network_accounts)
    mules = rng.choice(network_accounts, size=8, replace=False)
    burst_start = start_ts + timedelta(days=int(rng.integers(0, 365)))
    total_to_split = rng.uniform(60000, 150000)
    remaining = total_to_split
    for i, mule in enumerate(mules):
        if mule == source:
            continue
        piece = min(remaining, rng.uniform(7000, 9800))  # sempre abaixo do limiar
        ts = burst_start + timedelta(hours=int(i * rng.uniform(1, 6)))
        add_edge(source, mule, piece, ts, "structuring")
        remaining -= piece
        if remaining <= 0:
            break

# 3.3 layering fan-in → fan-out (conta de passagem) — 25 casos
for _ in range(25):
    pass_through = rng.choice(network_accounts)
    sources = rng.choice(network_accounts, size=6, replace=False)
    sinks = rng.choice(network_accounts, size=6, replace=False)
    burst_start = start_ts + timedelta(days=int(rng.integers(0, 365)))
    inflow_total = 0.0
    for i, s in enumerate(sources):
        if s == pass_through:
            continue
        amt = rng.uniform(4000, 15000)
        ts = burst_start + timedelta(hours=int(i))
        add_edge(s, pass_through, amt, ts, "layering_fan_in")
        inflow_total += amt
    outflow_start = burst_start + timedelta(hours=8)
    remaining = inflow_total * rng.uniform(0.85, 0.97)  # repassa quase tudo, retém "comissão"
    for i, sink in enumerate(sinks):
        if sink == pass_through or remaining <= 0:
            continue
        piece = remaining / len(sinks)
        ts = outflow_start + timedelta(hours=int(i))
        add_edge(pass_through, sink, piece, ts, "layering_fan_out")

# 3.4 layering em ciclo (A -> B -> C -> D -> A) — 20 casos
for _ in range(20):
    ring = rng.choice(network_accounts, size=4, replace=False)
    burst_start = start_ts + timedelta(days=int(rng.integers(0, 365)))
    amount = rng.uniform(15000, 50000)
    for i in range(4):
        src = ring[i]
        dst = ring[(i + 1) % 4]
        ts = burst_start + timedelta(hours=int(i * rng.uniform(3, 20)))
        add_edge(src, dst, amount, ts, "layering_cycle")
        amount *= rng.uniform(0.90, 0.97)  # "comissão" a cada salto

network_transfers = pd.DataFrame(network_rows).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
network_labels_df = pd.DataFrame(network_labels).drop_duplicates()

print(f"Transferências de rede: {len(network_transfers):,}")
print(network_labels_df["typology"].value_counts())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Gravação no volume de pouso (simula chegada de arquivos)

# COMMAND ----------

spark.createDataFrame(customers).write.mode("overwrite").parquet(f"{LANDING_PATH}/customers")
spark.createDataFrame(card_transactions).write.mode("overwrite").parquet(f"{LANDING_PATH}/card_transactions")
spark.createDataFrame(network_transfers).write.mode("overwrite").parquet(f"{LANDING_PATH}/network_transfers")
# ground truth de AML gravado à parte — usado só no notebook de avaliação, nunca como feature
spark.createDataFrame(network_labels_df).write.mode("overwrite").parquet(f"{LANDING_PATH}/network_transfers_ground_truth")

print("Dados sintéticos gravados em:", LANDING_PATH)
