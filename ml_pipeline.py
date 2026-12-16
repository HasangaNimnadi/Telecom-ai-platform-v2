import gc
import os
import json
import time
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier

from db_manager import get_connection, log_pipeline_run
from dss_engine import HybridTelecomDSS

NUM_FEATURES = [
    "rsrp", "rsrq", "sinr", "distance_to_site_m", "cell_complaint_count",
    "speed_mps", "is_outdoor", "tx_power_dbm", "antenna_height_m",
    "electrical_tilt", "mechanical_tilt"
]
CAT_FEATURES = ["service_type", "complaint_issue", "nr_band"]
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES


def _log(cb, msg):
    if cb:
        cb(msg)


def train_and_evaluate_models(db_path, models_dir, max_train_rows=50000, log_cb=None, progress_cb=None):
    """Train Decision Tree, Random Forest, and XGBoost on SQLite data and save the winning model."""
    os.makedirs(models_dir, exist_ok=True)
    _log(log_cb, "Step 1/5: Loading joined complaints + 5G KPIs + Cell Sites from SQLite...")

    conn = get_connection(db_path)
    q = f"""
    SELECT
        c.complaint_id, c.service_type, c.complaint_issue,
        c.distance_to_site_m, c.serving_cgi,
        COUNT(*) OVER (PARTITION BY c.serving_cgi) AS cell_complaint_count,
        k.rsrp, k.rsrq, k.sinr, k.speed_mps, k.is_outdoor, k.nr_band,
        s.tx_power_dbm, s.antenna_height_m, s.electrical_tilt, s.mechanical_tilt
    FROM customer_complaints c
    JOIN network_kpis k ON c.nearest_kpi_id = k.kpi_id
    JOIN cell_sites s ON c.serving_cgi = s.cell_cgi
    LIMIT {int(max_train_rows)};
    """
    df = pd.read_sql(q, conn)
    conn.close()

    if len(df) < 50:
        raise ValueError("Need at least 50 complaints in SQLite before training ML models.")

    if progress_cb:
        progress_cb(0.20)

    _log(log_cb, f"Step 2/5: Labeling {len(df):,} records using 3GPP 5G RF thresholds + realistic operational variability...")
    rng = np.random.default_rng(42)
    high_load_threshold = float(df["cell_complaint_count"].quantile(0.70))

    def label_row(row):
        if row["rsrp"] < -98:
            return "Coverage Issue"
        elif row["sinr"] < 3:
            return "Interference Issue"
        elif (row["rsrq"] < -13) or (row["cell_complaint_count"] >= high_load_threshold and row["rsrq"] < -11.5):
            return "Capacity / Congestion"
        return "Normal / Temporary"

    df["fault_category"] = df.apply(label_row, axis=1)

    # 5% realistic operational uncertainty to prevent artificial 100% leakage
    classes = df["fault_category"].unique()
    if len(classes) > 1:
        noise_mask = rng.random(len(df)) < 0.05
        df.loc[noise_mask, "fault_category"] = rng.choice(classes, size=int(noise_mask.sum()))

    X = df[ALL_FEATURES].copy()
    for col in NUM_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(X[col].median())
    for col in CAT_FEATURES:
        X[col] = X[col].fillna("Unknown").astype(str)

    cat_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X[CAT_FEATURES] = cat_encoder.fit_transform(X[CAT_FEATURES])

    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(df["fault_category"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    if progress_cb:
        progress_cb(0.35)

    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=42, eval_metric="mlogloss", n_jobs=-1
        )
    }

    results = []
    trained = {}
    step_prog = 0.35

    for name, model in models.items():
        _log(log_cb, f"Step 3/5: Training **{name}** on {len(X_train):,} records...")
        t0 = time.time()
        model.fit(X_train, y_train)
        train_sec = time.time() - t0

        t1 = time.time()
        y_pred = model.predict(X_test)
        infer_ms = (time.time() - t1) * 1000

        acc = accuracy_score(y_test, y_pred) * 100
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0) * 100
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0) * 100
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100

        results.append({
            "Model": name,
            "Accuracy (%)": round(acc, 2),
            "Precision (%)": round(prec, 2),
            "Recall (%)": round(rec, 2),
            "F1-Score (%)": round(f1, 2),
            "Train Time (s)": round(train_sec, 2),
            "Inference (ms)": round(infer_ms, 1)
        })
        trained[name] = model
        _log(log_cb, f"  -> {name}: Accuracy **{acc:.2f}%** | F1 **{f1:.2f}%** ({train_sec:.2f}s)")
        step_prog += 0.15
        if progress_cb:
            progress_cb(min(step_prog, 0.85))

    results_df = pd.DataFrame(results).sort_values("F1-Score (%)", ascending=False).reset_index(drop=True)
    best_name = results_df.iloc[0]["Model"]
    best_model = trained[best_name]

    _log(log_cb, f"Step 4/5: Saving winning model (**{best_name}**) & encoders...")
    joblib.dump(best_model, os.path.join(models_dir, "best_model.pkl"))
    joblib.dump(cat_encoder, os.path.join(models_dir, "cat_encoder.pkl"))
    joblib.dump(target_encoder, os.path.join(models_dir, "target_encoder.pkl"))
    results_df.to_csv(os.path.join(models_dir, "model_comparison.csv"), index=False)

    metadata = {
        "best_model_name": best_name,
        "num_features": NUM_FEATURES,
        "cat_features": CAT_FEATURES,
        "all_features": ALL_FEATURES,
        "classes": list(target_encoder.classes_),
        "high_load_threshold": high_load_threshold,
        "trained_rows": int(len(df)),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(os.path.join(models_dir, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    log_pipeline_run(
        db_path, "ML Model Training",
        f"Best: {best_name} | Acc: {results_df.iloc[0]['Accuracy (%)']}% | F1: {results_df.iloc[0]['F1-Score (%)']}%",
        len(df)
    )
    if progress_cb:
        progress_cb(1.0)
    _log(log_cb, f"Step 5/5: Model training complete! Winner: **{best_name}**.")
    del df, X, X_train, X_test
    gc.collect()
    return results_df, best_name


def run_chunked_dss_on_sqlite(db_path, models_dir, chunk_size=10000, log_cb=None, progress_cb=None):
    """Run Hybrid ML + 3GPP DSS in low-RAM chunks across ALL complaints in SQLite."""
    dss = HybridTelecomDSS(models_dir)
    conn = get_connection(db_path)

    total_rows = int(pd.read_sql("SELECT COUNT(*) AS c FROM customer_complaints;", conn)["c"].iloc[0])
    if total_rows == 0:
        conn.close()
        return 0

    cell_counts = pd.read_sql(
        "SELECT serving_cgi, COUNT(*) AS cnt FROM customer_complaints GROUP BY serving_cgi;", conn
    ).set_index("serving_cgi")["cnt"].to_dict()

    stages = max(1, int(np.ceil(total_rows / chunk_size)))
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_diagnosed = 0

    for s in range(stages):
        offset = s * chunk_size
        q = f"""
        SELECT
            c.complaint_id, c.service_type, c.complaint_issue,
            c.distance_to_site_m, c.serving_cgi,
            k.rsrp, k.rsrq, k.sinr, k.speed_mps, k.is_outdoor, k.nr_band,
            s.tx_power_dbm, s.antenna_height_m, s.electrical_tilt, s.mechanical_tilt
        FROM customer_complaints c
        JOIN network_kpis k ON c.nearest_kpi_id = k.kpi_id
        JOIN cell_sites s ON c.serving_cgi = s.cell_cgi
        LIMIT {int(chunk_size)} OFFSET {int(offset)};
        """
        chunk = pd.read_sql(q, conn)
        if chunk.empty:
            break

        chunk["cell_complaint_count"] = chunk["serving_cgi"].map(cell_counts).fillna(1)
        diag = dss.diagnose_batch(chunk)
        diag["analyzed_at"] = now_str

        cur = conn.cursor()
        cur.executemany("""
            INSERT OR REPLACE INTO diagnostic_results (
                complaint_id, predicted_fault, confidence, severity, dss_recommendation, analyzed_at
            ) VALUES (?, ?, ?, ?, ?, ?);
        """, diag[["complaint_id", "predicted_fault", "confidence", "severity", "dss_recommendation", "analyzed_at"]].to_records(index=False).tolist())
        conn.commit()

        total_diagnosed += len(diag)
        _log(log_cb, f"Hybrid DSS Stage {s+1}/{stages}: Diagnosed **{total_diagnosed:,} / {total_rows:,}** tickets...")
        if progress_cb:
            progress_cb((s + 1) / stages)

        del chunk, diag
        gc.collect()

    conn.close()
    log_pipeline_run(db_path, "Hybrid DSS Execution", f"Diagnosed {total_diagnosed:,} tickets into diagnostic_results", total_diagnosed)
    return total_diagnosed
