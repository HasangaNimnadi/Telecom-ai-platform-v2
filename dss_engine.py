import os
import json
import joblib
import numpy as np
import pandas as pd


def get_root_cause_triggers(row):
    """Explain exactly which 3GPP KPI thresholds triggered the root cause."""
    triggers = []
    rsrp = float(row.get("rsrp", -85))
    rsrq = float(row.get("rsrq", -10))
    sinr = float(row.get("sinr", 10))
    dist = float(row.get("distance_to_site_m", 300))

    if rsrp < -110:
        triggers.append(f"CRITICAL RSRP ({rsrp:.1f} dBm < -110 dBm): Severe coverage dead zone.")
    elif rsrp < -98:
        triggers.append(f"Weak RSRP ({rsrp:.1f} dBm < -98 dBm): Poor cell-edge signal power.")
    if sinr < -3:
        triggers.append(f"CRITICAL SINR ({sinr:.1f} dB < -3 dB): Heavy co-channel / PCI interference.")
    elif sinr < 3:
        triggers.append(f"Low SINR ({sinr:.1f} dB < 3 dB): Signal-to-noise degradation detected.")
    if rsrq < -15:
        triggers.append(f"Severe RSRQ ({rsrq:.1f} dB < -15 dB): Heavy cell load / resource block congestion.")
    elif rsrq < -13:
        triggers.append(f"Degraded RSRQ ({rsrq:.1f} dB < -13 dB): Moderate capacity pressure.")
    if dist > 600:
        triggers.append(f"Large distance to serving site ({dist:.0f} m > 600 m).")
    if not triggers:
        triggers.append("All primary 3GPP 5G RF KPIs (RSRP, RSRQ, SINR) are within healthy limits.")
    return triggers


def get_history_based_advice(ticket_row, cell_hist_df):
    """Escalate engineering advice using historical fault data on the same serving cell."""
    cell_id = ticket_row["serving_cgi"]
    fault = ticket_row["predicted_fault"]

    if cell_hist_df is None or cell_hist_df.empty:
        return f"No prior history recorded for Cell {cell_id}.", "Apply standard single-ticket DSS action and monitor for 24 hours."

    total_hist = int(cell_hist_df["cnt"].sum())
    urgent_hist = int(cell_hist_df[cell_hist_df["severity"].isin(["Critical", "High"])]["cnt"].sum())
    same_fault_cnt = int(cell_hist_df[cell_hist_df["fault"] == fault]["cnt"].sum())
    same_fault_pct = (same_fault_cnt / max(total_hist, 1)) * 100

    summary = (
        f"Cell {cell_id} has {total_hist:,} historical tickets ({urgent_hist:,} urgent). "
        f"{same_fault_cnt:,} tickets ({same_fault_pct:.1f}%) share the same root cause ({fault})."
    )

    if fault == "Normal / Temporary":
        advice = "No chronic RF fault pattern for this ticket. Keep under routine 24h KPI watch and verify subscriber device/account."
    elif urgent_hist >= 150 or same_fault_pct >= 40:
        advice = (
            f"ESCALATED CHRONIC HOTSPOT ACTION: Cell {cell_id} shows a recurring {fault} pattern "
            f"({same_fault_cnt:,} historical tickets). Escalate from single-ticket fix to permanent RF cluster "
            "re-optimization (antenna/PCI audit, SON parameter tuning, or capacity/site upgrade)."
        )
    elif urgent_hist >= 20:
        advice = (
            f"MODERATE RECURRING ISSUE: Cell {cell_id} has {urgent_hist:,} prior urgent alerts. "
            "Schedule an RF engineering review during the next maintenance window."
        )
    else:
        advice = "ISOLATED INCIDENT: Low historical fault count on this cell. Apply standard DSS action and monitor for repeat tickets over 48 hours."

    return summary, advice


class HybridTelecomDSS:
    """Hybrid ML + 3GPP Rule-Based Decision Support System."""

    def __init__(self, models_dir):
        self.model = joblib.load(os.path.join(models_dir, "best_model.pkl"))
        self.cat_encoder = joblib.load(os.path.join(models_dir, "cat_encoder.pkl"))
        self.target_encoder = joblib.load(os.path.join(models_dir, "target_encoder.pkl"))
        with open(os.path.join(models_dir, "model_metadata.json"), "r") as f:
            self.meta = json.load(f)

        self.num_features = self.meta["num_features"]
        self.cat_features = self.meta["cat_features"]
        self.all_features = self.meta["all_features"]
        self.high_load_threshold = self.meta.get("high_load_threshold", 150)

    def _prepare_features(self, df):
        X = df[self.all_features].copy()
        for col in self.num_features:
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)
        for col in self.cat_features:
            X[col] = X[col].fillna("Unknown").astype(str)
        X[self.cat_features] = self.cat_encoder.transform(X[self.cat_features])
        return X

    def _rule_engine(self, ml_fault, confidence, row):
        rsrp = float(row.get("rsrp", -85))
        rsrq = float(row.get("rsrq", -10))
        sinr = float(row.get("sinr", 10))
        dist = float(row.get("distance_to_site_m", 300))
        load = float(row.get("cell_complaint_count", 50))
        e_tilt = float(row.get("electrical_tilt", 2))
        tx_pwr = float(row.get("tx_power_dbm", 24))

        final_fault = ml_fault

        # 3GPP Rule-Based safety override for severe coverage holes
        if rsrp < -105 and ml_fault != "Coverage Issue":
            final_fault = "Coverage Issue"
            confidence = max(confidence, 0.90)

        if final_fault == "Coverage Issue":
            severity = "Critical" if rsrp < -110 else "High"
            actions = []
            if e_tilt > 2:
                actions.append(f"reduce electrical downtilt (currently {e_tilt:.0f} deg)")
            if tx_pwr < 30:
                actions.append(f"evaluate downlink power boost (currently {tx_pwr:.0f} dBm)")
            if dist > 600:
                actions.append(f"plan new small-cell/macro infill site ({dist:.0f}m from serving tower)")
            if not actions:
                actions.append("perform RF drive-test and azimuth/tilt optimization")
            recommendation = "Coverage Optimization: " + "; ".join(actions) + "."

        elif final_fault == "Interference Issue":
            severity = "Critical" if sinr < -3 else "High"
            recommendation = (
                f"Interference Mitigation (SINR={sinr:.1f} dB): Audit PCI collisions, "
                "optimize neighbor cell list, and apply Inter-Cell Interference Coordination (ICIC)."
            )

        elif final_fault == "Capacity / Congestion":
            severity = "Critical" if (rsrq < -16 and load >= self.high_load_threshold) else ("High" if rsrq < -14 else "Medium")
            recommendation = (
                f"SON Capacity Action (RSRQ={rsrq:.1f} dB, {int(load)} cell tickets): "
                "Trigger Self-Organizing Network (SON) sector load balancing, enable carrier aggregation, or expand bandwidth."
            )

        else:
            severity = "Low"
            recommendation = (
                "Routine Monitoring: Radio KPIs are healthy. Monitor cell for 24h and verify "
                "handset/SIM configuration, billing status, or transient environmental factors."
            )

        return final_fault, round(confidence * 100, 2), severity, recommendation

    def diagnose_batch(self, df):
        X = self._prepare_features(df)
        probs = self.model.predict_proba(X)
        pred_indices = np.argmax(probs, axis=1)
        pred_labels = self.target_encoder.inverse_transform(pred_indices)
        pred_confs = np.max(probs, axis=1)

        results = []
        for idx, (_, row) in enumerate(df.iterrows()):
            fault, conf, sev, rec = self._rule_engine(pred_labels[idx], float(pred_confs[idx]), row)
            results.append({
                "complaint_id": int(row["complaint_id"]) if "complaint_id" in row else idx + 1,
                "predicted_fault": fault,
                "confidence": conf,
                "severity": sev,
                "dss_recommendation": rec
            })
        return pd.DataFrame(results)

    def diagnose_single(self, ticket_dict):
        single_df = pd.DataFrame([ticket_dict])
        X = self._prepare_features(single_df)
        probs = self.model.predict_proba(X)[0]
        class_probs = {
            cls: round(float(p) * 100, 2)
            for cls, p in zip(self.target_encoder.classes_, probs)
        }
        res = self.diagnose_batch(single_df).iloc[0].to_dict()
        res["class_probabilities"] = class_probs
        return res
