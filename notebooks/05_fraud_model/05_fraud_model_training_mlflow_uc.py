# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Modelo de fraude transacional — treino, calibração e registro
# MAGIC
# MAGIC XGBoost com `scale_pos_weight` para a classe desbalanceada, calibração de
# MAGIC probabilidade (isotônica) e registro no **Unity Catalog Model Registry** via
# MAGIC MLflow, com padrão de alias `Champion`/`Challenger` para promoção e rollback
# MAGIC sem redeploy de quem consome o modelo.
# MAGIC
# MAGIC Split **temporal** (não aleatório) — treina no passado, valida no futuro,
# MAGIC evitando vazamento que um split aleatório teria (transações do mesmo cliente
# MAGIC vazando entre treino/teste via as features de janela do notebook anterior).

# COMMAND ----------

dbutils.widgets.text("catalog", "fraud_aml_detection", "Nome do catálogo")
dbutils.widgets.text("model_name", "fraud_transaction_classifier", "Nome do modelo registrado")
CATALOG = dbutils.widgets.get("catalog")
MODEL_NAME = dbutils.widgets.get("model_name")
FULL_MODEL_NAME = f"{CATALOG}.gold.{MODEL_NAME}"

# COMMAND ----------

import mlflow
import mlflow.xgboost
from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.isotonic import IsotonicRegression
import pandas as pd
import numpy as np

mlflow.set_registry_uri("databricks-uc")

# COMMAND ----------

features_df = spark.table(f"{CATALOG}.gold.fraud_transaction_features").toPandas()
features_df = features_df.sort_values("event_ts").reset_index(drop=True)

CATEGORICAL = ["channel", "merchant_category"]
NUMERIC = [
    "amount", "hour_of_day", "is_night_txn", "txn_count_1h", "txn_sum_1h",
    "txn_count_24h", "txn_sum_24h", "txn_count_7d", "distinct_merchant_cat_7d",
    "hist_avg_amount", "hist_stddev_amount", "amount_zscore",
    "seconds_since_last_txn", "merchant_category_fraud_rate",
]
FEATURE_COLS = NUMERIC + CATEGORICAL
TARGET = "is_fraud"

features_df[CATEGORICAL] = features_df[CATEGORICAL].astype("category")

# split temporal 70/15/15
n = len(features_df)
train_end = int(n * 0.70)
valid_end = int(n * 0.85)

train_df = features_df.iloc[:train_end]
valid_df = features_df.iloc[train_end:valid_end]
test_df = features_df.iloc[valid_end:]

X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET]
X_valid, y_valid = valid_df[FEATURE_COLS], valid_df[TARGET]
X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET]

print(f"train={len(train_df):,} ({y_train.mean():.4%} fraude) | "
      f"valid={len(valid_df):,} ({y_valid.mean():.4%}) | test={len(test_df):,} ({y_test.mean():.4%})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Treino

# COMMAND ----------

scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

params = {
    "n_estimators": 400,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": scale_pos_weight,
    "tree_method": "hist",
    "enable_categorical": True,
    "eval_metric": "aucpr",
    "random_state": 42,
}

with mlflow.start_run(run_name="fraud_xgboost_calibrated") as run:
    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        verbose=False,
    )

    # calibração isotônica das probabilidades sobre o conjunto de validação
    # (nunca sobre treino, senão a calibração "aprende" o overfit do modelo base)
    raw_valid_proba = model.predict_proba(X_valid)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(raw_valid_proba, y_valid)

    raw_test_proba = model.predict_proba(X_test)[:, 1]
    calibrated_test_proba = calibrator.predict(raw_test_proba)

    pr_auc = average_precision_score(y_test, calibrated_test_proba)
    roc_auc = roc_auc_score(y_test, calibrated_test_proba)

    # recall à precisão operacional de 80% — métrica que fala a língua do time de
    # investigação de fraude (quantos casos reais eu pego, dado um volume de falso
    # positivo que o time consegue triar)
    precisions, recalls, thresholds = precision_recall_curve(y_test, calibrated_test_proba)
    valid_idx = np.where(precisions[:-1] >= 0.80)[0]
    recall_at_p80 = recalls[valid_idx].max() if len(valid_idx) > 0 else 0.0

    metrics = {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "recall_at_precision_80": recall_at_p80,
    }

    mlflow.log_params(params)
    mlflow.log_metrics(metrics)

    signature = infer_signature(X_train, model.predict_proba(X_train)[:, 1])
    model_info = mlflow.xgboost.log_model(
        model,
        "model",
        signature=signature,
        input_example=X_train.head(5),
        registered_model_name=FULL_MODEL_NAME,
    )

    # calibrador logado como artefato à parte — o scoring notebook carrega os dois
    import joblib, tempfile, os
    with tempfile.TemporaryDirectory() as tmp:
        calib_path = os.path.join(tmp, "isotonic_calibrator.pkl")
        joblib.dump(calibrator, calib_path)
        mlflow.log_artifact(calib_path, artifact_path="calibrator")

    print(metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Promoção Champion/Challenger
# MAGIC
# MAGIC Compara a nova versão com o Champion atual (métricas reais da run do
# MAGIC Champion, não um número fixo travado no código) e só promove se houver
# MAGIC melhora real em `pr_auc` — a métrica certa para classe desbalanceada
# MAGIC (ROC-AUC é enganosamente otimista aqui).

# COMMAND ----------

client = MlflowClient()
new_version = model_info.registered_model_version

should_promote = True
try:
    champion = client.get_model_version_by_alias(FULL_MODEL_NAME, "Champion")
    champion_metrics = client.get_run(champion.run_id).data.metrics
    should_promote = metrics["pr_auc"] > champion_metrics.get("pr_auc", 0.0)
    print(f"Champion atual: v{champion.version} | pr_auc={champion_metrics.get('pr_auc'):.4f}")
    if should_promote:
        client.set_registered_model_alias(FULL_MODEL_NAME, "Challenger", champion.version)
except mlflow.exceptions.RestException:
    print("Nenhum Champion existente ainda — esta é a primeira versão registrada.")

if should_promote:
    client.set_registered_model_alias(FULL_MODEL_NAME, "Champion", new_version)
    print(f"v{new_version} promovido a Champion (pr_auc={metrics['pr_auc']:.4f}).")
else:
    client.set_registered_model_alias(FULL_MODEL_NAME, "Challenger", new_version)
    print(f"v{new_version} ficou como Challenger — não superou o Champion atual.")

# COMMAND ----------

client.update_registered_model(
    name=FULL_MODEL_NAME,
    description=(
        "Classificador de fraude transacional (cartão), XGBoost com calibração "
        "isotônica. Consumir via alias @Champion, nunca por número de versão fixo."
    ),
)
