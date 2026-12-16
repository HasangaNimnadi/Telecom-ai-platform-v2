import hashlib
import os
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.neighbors import BallTree

from drive_manager import (
    get_auth_url,
    exchange_code_for_credentials,
    get_drive_service,
    ensure_project_folders,
    upload_or_update_file,
    download_file_if_exists,
    list_folder_files
)
from db_manager import (
    get_connection,
    init_database,
    get_table_counts,
    get_dashboard_kpis,
    get_fault_breakdown,
    get_top_priority_cells,
    get_sampled_points,
    search_tickets,
    get_cell_history_summary,
    get_filter_options,
    get_pipeline_runs
)
from data_ingestor import (
    import_cell_sites_df,
    import_network_kpis_df,
    bootstrap_5g_reference_pack,
    import_complaints_df,
    import_fcc_multistage,
    fetch_csv_from_url
)
from dss_engine import (
    HybridTelecomDSS,
    get_root_cause_triggers,
    get_history_based_advice
)
from ml_pipeline import (
    train_and_evaluate_models,
    run_chunked_dss_on_sqlite
)
from report_generator import (
    generate_executive_pdf,
    generate_ticket_pdf
)

st.set_page_config(
    page_title="Telecom AI Platform V2",
    page_icon="📡",
    layout="wide"
)

EARTH_RADIUS_M = 6371000.0
COLOR_MAP = {
    "Coverage Issue": "#EF4444",
    "Interference Issue": "#F97316",
    "Capacity / Congestion": "#8B5CF6",
    "Normal / Temporary": "#10B981"
}


def get_user_workspace(user_key):
    """Create an isolated local workspace per signed-in user."""
    h = hashlib.md5(user_key.encode("utf-8")).hexdigest()[:12]
    ws = os.path.join("/tmp", f"telecom_v2_{h}")
    db_dir = os.path.join(ws, "database")
    models_dir = os.path.join(ws, "models")
    os.makedirs(db_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    db_path = os.path.join(db_dir, "telecom_analytics.db")
    init_database(db_path)
    return ws, db_path, models_dir


def sync_workspace_to_drive(db_path, models_dir, log_cb=None):
    """Upload SQLite DB and trained models to the signed-in user's Google Drive."""
    if not st.session_state.get("drive_connected"):
        return
    service = get_drive_service(st.session_state["drive_creds"])
    folders = st.session_state["drive_folders"]
    upload_or_update_file(service, db_path, folders["database"], "telecom_analytics.db", log_cb)
    for fname in ["best_model.pkl", "cat_encoder.pkl", "target_encoder.pkl", "model_metadata.json", "model_comparison.csv"]:
        fpath = os.path.join(models_dir, fname)
        if os.path.exists(fpath):
            upload_or_update_file(service, fpath, folders["models"], fname, log_cb)


def model_exists(models_dir):
    return os.path.exists(os.path.join(models_dir, "best_model.pkl"))


# ================= HANDLE GOOGLE OAUTH CALLBACK =================
client_id = st.secrets.get("GOOGLE_CLIENT_ID", "")
client_secret = st.secrets.get("GOOGLE_CLIENT_SECRET", "")
redirect_uri = st.secrets.get("REDIRECT_URI", "")

if "code" in st.query_params and not st.session_state.get("drive_connected"):
    auth_code = st.query_params["code"]
    try:
        with st.status("Connecting to your Google Drive & setting up workspace...", expanded=True) as status:
            st.write("Exchanging Google OAuth authorization code...")
            creds, user_email = exchange_code_for_credentials(auth_code, client_id, client_secret, redirect_uri)
            service = get_drive_service(creds)

            st.write(f"Signed in as **{user_email}**. Checking/creating `Telecom_AI_Platform_V2` folders...")
            folders = ensure_project_folders(service, log_callback=st.write)

            ws, db_path, models_dir = get_user_workspace(user_email)
            st.write("Checking Google Drive for existing database & trained models...")
            download_file_if_exists(service, folders["database"], "telecom_analytics.db", db_path, st.write)
            init_database(db_path)
            for fname in ["best_model.pkl", "cat_encoder.pkl", "target_encoder.pkl", "model_metadata.json", "model_comparison.csv"]:
                download_file_if_exists(service, folders["models"], fname, os.path.join(models_dir, fname), st.write)

            st.session_state["drive_connected"] = True
            st.session_state["drive_creds"] = creds
            st.session_state["drive_folders"] = folders
            st.session_state["user_email"] = user_email
            st.session_state["workspace_ready"] = True
            st.query_params.clear()
            status.update(label="Google Drive Workspace Ready!", state="complete", expanded=False)
    except Exception as e:
        st.error(f"Google Sign-In failed: {e}")
        st.query_params.clear()

# ================= HEADER & LOGIN GATE =================
st.title("📡 Intelligent Telecom AI & 5G KPI Platform (V2)")
st.caption("Automated Per-User Google Drive Workspace | Multi-Stage Ingestion | Live ML Retraining | History-Aware Hybrid DSS")

if not st.session_state.get("workspace_ready"):
    st.info("Welcome! Sign in with your Google account to automatically create `Telecom_AI_Platform_V2` in your own Google Drive, or start a temporary guest session.")
    col_auth1, col_auth2 = st.columns(2)
    with col_auth1:
        if client_id and client_secret and redirect_uri:
            auth_url = get_auth_url(client_id, redirect_uri)
            st.link_button("🔐 Connect My Google Drive (Recommended)", auth_url, type="primary", use_container_width=True)
        else:
            st.warning("Google OAuth Secrets not configured in Streamlit Settings -> Secrets.")
    with col_auth2:
        if st.button("🧪 Continue in Guest Session (Local SQLite Only)", use_container_width=True):
            st.session_state["drive_connected"] = False
            st.session_state["user_email"] = "guest_session"
            st.session_state["workspace_ready"] = True
            st.rerun()
    st.stop()

# Workspace paths for active user
user_email = st.session_state["user_email"]
WS_DIR, DB_PATH, MODELS_DIR = get_user_workspace(user_email)
counts = get_table_counts(DB_PATH)

# Sidebar Status & Global Filters
st.sidebar.markdown(f"**Active User:** `{user_email}`")
if st.session_state.get("drive_connected"):
    st.sidebar.success("Google Drive: Connected (`Telecom_AI_Platform_V2`)")
else:
    st.sidebar.info("Mode: Local Guest Session")

st.sidebar.markdown("### Database Records")
st.sidebar.write(f"- Cell Sites: **{counts['cell_sites']:,}**")
st.sidebar.write(f"- 5G Radio KPIs: **{counts['network_kpis']:,}**")
st.sidebar.write(f"- Complaints: **{counts['customer_complaints']:,}**")
st.sidebar.write(f"- AI Diagnoses: **{counts['diagnostic_results']:,}**")

if st.sidebar.button("🚪 Switch User / Sign Out"):
    st.session_state.clear()
    st.rerun()

# Global Filters (when diagnosed records exist)
selected_faults, selected_sevs = None, None
if counts["diagnostic_results"] > 0:
    st.sidebar.markdown("### Global Dashboard Filters")
    _, _, avail_faults = get_filter_options(DB_PATH)
    selected_faults = st.sidebar.multiselect("Root-Cause Fault", avail_faults, default=avail_faults)
    sev_opts = ["Critical", "High", "Medium", "Low"]
    selected_sevs = st.sidebar.multiselect("Severity Level", sev_opts, default=sev_opts)

# 6 Main Tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🚀 Setup & Visual Pipeline",
    "📊 Dashboard & ML",
    "🔍 Ticket Search & History",
    "📍 Location Predictor",
    "➕ Live Ticket Entry",
    "📄 Reports & Drive Sync"
])

# ================= TAB 1: SETUP, MULTI-STAGE IMPORT & VISUAL ML =================
with tab1:
    st.subheader("Automated End-to-End Pipeline & Multi-Stage Data Importer")

    # 1-Click Full Auto Pipeline for brand-new users
    with st.container(border=True):
        st.markdown("#### Option A: One-Click Full Automated Setup (New Users)")
        st.write("Automatically imports 5G Cell Sites + Radio KPIs, downloads FCC Consumer Complaints in stages, trains Decision Tree / Random Forest / XGBoost, runs Hybrid DSS, and saves everything to your Google Drive.")
        auto_rows = st.selectbox("Initial FCC Complaint Batch Size", [10000, 20000, 40000], index=0)
        if st.button("▶️ Run Full Automated Pipeline Visually", type="primary"):
            prog = st.progress(0.0)
            with st.status("Running Full End-to-End Telecom AI Pipeline...", expanded=True) as status:
                st.write("**[1/5] Preparing 5G Cell Sites & Radio KPIs...**")
                bootstrap_5g_reference_pack(DB_PATH, log_cb=st.write)
                prog.progress(0.25)

                st.write(f"**[2/5] Importing {auto_rows:,} FCC Consumer Complaints in multi-stage chunks...**")
                import_fcc_multistage(DB_PATH, total_rows=auto_rows, chunk_size=10000, log_cb=st.write)
                prog.progress(0.50)

                st.write("**[3/5] Training & Comparing ML Models (Decision Tree, Random Forest, XGBoost)...**")
                res_df, winner = train_and_evaluate_models(DB_PATH, MODELS_DIR, log_cb=st.write)
                prog.progress(0.75)

                st.write("**[4/5] Running Hybrid 3GPP + ML Decision Support System across all tickets...**")
                run_chunked_dss_on_sqlite(DB_PATH, MODELS_DIR, chunk_size=10000, log_cb=st.write)
                prog.progress(0.90)

                if st.session_state.get("drive_connected"):
                    st.write("**[5/5] Syncing SQLite database & trained ML models to your Google Drive...**")
                    sync_workspace_to_drive(DB_PATH, MODELS_DIR, log_cb=st.write)

                prog.progress(1.0)
                status.update(label=f"Pipeline Complete! Winning Model: {winner}", state="complete", expanded=True)
            st.success("All stages completed! Explore the Dashboard, Ticket Search, Location Predictor, and Reports tabs.")
            st.rerun()

    st.markdown("#### Option B: Import More Data (By Service, Link, or Manual Upload) & Retrain")
    imp_col1, imp_col2 = st.columns(2)

    with imp_col1:
        with st.container(border=True):
            st.markdown("##### 1. Import Data into SQLite")
            import_mode = st.radio(
                "Select Import Method",
                ["Built-in Data Service (FCC / 5G)", "Direct CSV URL / Link", "Manual CSV File Upload"],
                horizontal=False
            )

            if import_mode == "Built-in Data Service (FCC / 5G)":
                svc_choice = st.selectbox("Choose Data Service", ["FCC Consumer Complaints API (Multi-Stage)", "5G Base Stations & Radio KPIs (Zenodo / Ref Pack)"])
                if svc_choice.startswith("FCC"):
                    c_rows = st.number_input("Rows to Fetch in This Stage", 5000, 100000, 15000, step=5000)
                    c_offset = st.number_input("Start Offset (increment to fetch newer batches)", 0, 1000000, counts["customer_complaints"], step=10000)
                    if st.button("⬇️ Import FCC Stage Now"):
                        pbar = st.progress(0.0)
                        with st.status("Running Multi-Stage FCC Import...", expanded=True) as st_box:
                            added = import_fcc_multistage(DB_PATH, total_rows=int(c_rows), chunk_size=10000, start_offset=int(c_offset), log_cb=st_box.write, progress_cb=pbar.progress)
                            st_box.update(label=f"Imported {added:,} new FCC complaints!", state="complete")
                        st.rerun()
                else:
                    if st.button("⬇️ Import 5G Sites & KPIs"):
                        with st.status("Importing 5G Cell Sites & Radio KPIs...", expanded=True) as st_box:
                            bootstrap_5g_reference_pack(DB_PATH, log_cb=st_box.write)
                            st_box.update(label="5G Sites & KPIs Imported!", state="complete")
                        st.rerun()

            elif import_mode == "Direct CSV URL / Link":
                target_tbl = st.selectbox("Dataset Type", ["Customer Complaints", "Location / Cell Sites", "5G Radio KPIs"])
                csv_url = st.text_input("Paste Direct CSV URL", placeholder="https://example.com/dataset.csv")
                if st.button("🌐 Fetch & Import from Link") and csv_url.strip():
                    with st.status(f"Fetching {target_tbl} from URL...", expanded=True) as st_box:
                        fetched = fetch_csv_from_url(csv_url.strip())
                        st_box.write(f"Downloaded {len(fetched):,} rows. Cleaning and inserting into SQLite...")
                        if target_tbl == "Customer Complaints":
                            import_complaints_df(DB_PATH, fetched, source_label="URL Link", log_cb=st_box.write)
                        elif target_tbl == "Location / Cell Sites":
                            import_cell_sites_df(DB_PATH, fetched, log_cb=st_box.write)
                        else:
                            import_network_kpis_df(DB_PATH, fetched, log_cb=st_box.write)
                        st_box.update(label="URL Import Complete!", state="complete")
                    st.rerun()

            else:
                target_tbl = st.selectbox("Target Dataset Type", ["Customer Complaints", "Location / Cell Sites", "5G Radio KPIs"])
                up_file = st.file_uploader("Upload CSV File from Your Computer", type=["csv"])
                if up_file is not None and st.button("📤 Import Uploaded CSV into SQLite"):
                    with st.status(f"Importing uploaded {target_tbl}...", expanded=True) as st_box:
                        up_df = pd.read_csv(up_file, low_memory=False)
                        st_box.write(f"Read {len(up_df):,} rows from `{up_file.name}`.")
                        if target_tbl == "Customer Complaints":
                            import_complaints_df(DB_PATH, up_df, source_label=up_file.name, log_cb=st_box.write)
                        elif target_tbl == "Location / Cell Sites":
                            import_cell_sites_df(DB_PATH, up_df, log_cb=st_box.write)
                        else:
                            import_network_kpis_df(DB_PATH, up_df, log_cb=st_box.write)
                        st_box.update(label="Manual Upload Complete!", state="complete")
                    st.rerun()

    with imp_col2:
        with st.container(border=True):
            st.markdown("##### 2. Retrain ML Models & Re-Run Hybrid DSS")
            st.write("After importing new complaints, locations, or 5G KPIs, click below to visually retrain Decision Tree, Random Forest, and XGBoost and update all SQLite diagnoses.")
            if st.button("🧠 Retrain ML Models & Update All Diagnoses", type="primary"):
                pbar = st.progress(0.0)
                with st.status("Retraining ML Models & Running Hybrid DSS...", expanded=True) as st_box:
                    res_df, winner = train_and_evaluate_models(DB_PATH, MODELS_DIR, log_cb=st_box.write, progress_cb=lambda v: pbar.progress(v * 0.6))
                    run_chunked_dss_on_sqlite(DB_PATH, MODELS_DIR, chunk_size=10000, log_cb=st_box.write, progress_cb=lambda v: pbar.progress(0.6 + v * 0.35))
                    if st.session_state.get("drive_connected"):
                        sync_workspace_to_drive(DB_PATH, MODELS_DIR, log_cb=st_box.write)
                    pbar.progress(1.0)
                    st_box.update(label=f"Retraining Complete! Winner: {winner}", state="complete")
                st.rerun()

            comp_csv = os.path.join(MODELS_DIR, "model_comparison.csv")
            if os.path.exists(comp_csv):
                st.markdown("**Latest Model Benchmark:**")
                st.dataframe(pd.read_csv(comp_csv), use_container_width=True, hide_index=True)

# ================= TAB 2: EXECUTIVE DASHBOARD & ML =================
with tab2:
    if counts["diagnostic_results"] == 0:
        st.info("No diagnosed records yet. Go to **🚀 Setup & Visual Pipeline** and click **Run Full Automated Pipeline** first.")
    else:
        kpi = get_dashboard_kpis(DB_PATH, selected_faults, selected_sevs)
        fault_df = get_fault_breakdown(DB_PATH, selected_faults, selected_sevs)
        top_cells_df = get_top_priority_cells(DB_PATH, selected_faults, selected_sevs, limit=10)
        sample_df = get_sampled_points(DB_PATH, selected_faults, selected_sevs, limit=2500)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Complaints", f"{int(kpi['total_tickets'] or 0):,}")
        c2.metric("Urgent Alerts", f"{int(kpi['urgent_tickets'] or 0):,}")
        c3.metric("Avg 5G RSRP", f"{float(kpi['avg_rsrp'] or 0):.1f} dBm")
        c4.metric("Avg 5G SINR", f"{float(kpi['avg_sinr'] or 0):.1f} dB")
        c5.metric("Avg AI Confidence", f"{float(kpi['avg_conf'] or 0):.1f}%")

        col_l, col_r = st.columns(2)
        with col_l:
            fig_pie = px.pie(
                fault_df, names="fault_category", values="tickets", hole=0.45,
                title="Root-Cause Fault Distribution (SQL Aggregated)",
                color="fault_category", color_discrete_map=COLOR_MAP
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        with col_r:
            fig_scat = px.scatter(
                sample_df, x="rsrp", y="sinr", color="predicted_fault",
                hover_data=["complaint_id", "serving_cgi", "rsrq", "severity"],
                title="5G Radio KPI Correlation (RSRP vs. SINR — Sampled)",
                labels={"rsrp": "SS-RSRP (dBm)", "sinr": "SS-SINR (dB)"},
                color_discrete_map=COLOR_MAP
            )
            st.plotly_chart(fig_scat, use_container_width=True)

        st.subheader("Top Priority Cell Sites Requiring Engineering Intervention")
        st.dataframe(top_cells_df, use_container_width=True, hide_index=True)

# ================= TAB 3: TICKET SEARCH, TRIGGERS & HISTORY =================
with tab3:
    if counts["diagnostic_results"] == 0:
        st.info("Run the pipeline in Tab 1 first to enable Ticket Search & History.")
    else:
        st.subheader("Search & Inspect Individual Tickets with History-Aware DSS")
        cells_list, issues_list, _ = get_filter_options(DB_PATH)
        s1, s2, s3, s4 = st.columns(4)
        q_tid = s1.text_input("Search Ticket ID", "")
        q_cell = s2.selectbox("Serving Cell CGI", ["All"] + cells_list)
        q_issue = s3.selectbox("Complaint Issue", ["All"] + issues_list)
        q_sev = s4.selectbox("Severity", ["All", "Critical", "High", "Medium", "Low"])

        matches = search_tickets(DB_PATH, ticket_id=q_tid, cell_cgi=q_cell, issue=q_issue, severity=q_sev, limit=50)
        if matches.empty:
            st.warning("No tickets matched your search filters.")
        else:
            sel_id = st.selectbox("Select a Ticket ID to Inspect Individually", matches["complaint_id"].tolist())
            t_row = matches[matches["complaint_id"] == sel_id].iloc[0]

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Root Cause", t_row["predicted_fault"])
            k2.metric("Severity", t_row["severity"])
            k3.metric("RSRP", f"{t_row['rsrp']:.1f} dBm")
            k4.metric("RSRQ", f"{t_row['rsrq']:.1f} dB")
            k5.metric("SINR", f"{t_row['sinr']:.1f} dB")

            triggers = get_root_cause_triggers(t_row)
            cell_hist_df = get_cell_history_summary(DB_PATH, t_row["serving_cgi"])
            hist_summary, hist_advice = get_history_based_advice(t_row, cell_hist_df)

            c_trig, c_hist = st.columns(2)
            with c_trig:
                st.markdown("#### Exact Root-Cause Triggers")
                for tr in triggers:
                    if any(w in tr for w in ["CRITICAL", "Weak", "Low", "Severe", "Large distance"]):
                        st.warning(tr)
                    else:
                        st.success(tr)
                st.info(f"**Base DSS Recommendation:** {t_row['dss_recommendation']}")

            with c_hist:
                st.markdown(f"#### Historical Cell Context (Cell `{t_row['serving_cgi']}`)")
                st.write(hist_summary)
                if "ESCALATED" in hist_advice:
                    st.error(hist_advice)
                else:
                    st.info(hist_advice)

                if not cell_hist_df.empty:
                    agg_h = cell_hist_df.groupby("fault", as_index=False)["cnt"].sum()
                    fig_h = px.bar(agg_h, x="fault", y="cnt", color="fault", color_discrete_map=COLOR_MAP,
                                   height=250, title=f"Historical Fault Counts on Cell {t_row['serving_cgi']}")
                    st.plotly_chart(fig_h, use_container_width=True)

            t_pdf = generate_ticket_pdf(t_row, triggers, hist_summary, hist_advice)
            st.download_button(
                label=f"📄 Download Individual Ticket Report (PDF) — #{int(sel_id)}",
                data=t_pdf,
                file_name=f"Ticket_{int(sel_id)}_Diagnostic_Report.pdf",
                mime="application/pdf",
                type="primary"
            )

# ================= TAB 4: LOCATION-WISE PREDICTOR & MAP =================
with tab4:
    if counts["diagnostic_results"] == 0 or not model_exists(MODELS_DIR):
        st.info("Run the pipeline in Tab 1 first to enable Location-Wise Predictions & Map.")
    else:
        st.subheader("Location-Wise Risk Prediction & Geospatial Hotspot Map")
        map_sample = get_sampled_points(DB_PATH, selected_faults, selected_sevs, limit=2500)
        l_col1, l_col2 = st.columns([1, 2])

        with l_col1:
            st.markdown("#### Predict Network Risk by Location")
            lat_in = st.number_input("Latitude", value=round(float(map_sample["latitude"].mean()), 5), format="%.5f")
            lon_in = st.number_input("Longitude", value=round(float(map_sample["longitude"].mean()), 5), format="%.5f")
            rad_m = st.slider("Analysis Radius (meters)", 100, 3000, 500, 100)

            if st.button("📍 Predict Location Risk", type="primary"):
                tree = BallTree(np.radians(map_sample[["latitude", "longitude"]].values), metric="haversine")
                q_rad = np.radians([[lat_in, lon_in]])
                idxs = tree.query_radius(q_rad, r=rad_m / EARTH_RADIUS_M)[0]
                if len(idxs) == 0:
                    _, nn = tree.query(q_rad, k=min(20, len(map_sample)))
                    nearby = map_sample.iloc[nn[0]]
                    st.caption(f"No points inside {rad_m}m — using nearest {len(nearby)} historical records.")
                else:
                    nearby = map_sample.iloc[idxs]
                    st.caption(f"Analyzed {len(nearby):,} historical points within {rad_m}m.")

                dss = HybridTelecomDSS(MODELS_DIR)
                loc_res = dss.diagnose_single({
                    "complaint_id": 0,
                    "rsrp": float(nearby["rsrp"].mean()),
                    "rsrq": float(nearby["rsrq"].mean()),
                    "sinr": float(nearby["sinr"].mean()),
                    "distance_to_site_m": float(nearby["distance_to_site_m"].mean()),
                    "cell_complaint_count": int(len(nearby)),
                    "speed_mps": 5.0, "is_outdoor": 1,
                    "tx_power_dbm": float(nearby["tx_power_dbm"].mean()),
                    "antenna_height_m": float(nearby["antenna_height_m"].mean()),
                    "electrical_tilt": float(nearby["electrical_tilt"].mean()),
                    "mechanical_tilt": float(nearby["mechanical_tilt"].mean()),
                    "service_type": "Phone", "complaint_issue": "Dropped Calls", "nr_band": "N78"
                })
                st.success(f"**Predicted Location Risk:** {loc_res['predicted_fault']} ({loc_res['severity']})")
                st.write(f"Avg Local KPIs: RSRP `{nearby['rsrp'].mean():.1f} dBm` | RSRQ `{nearby['rsrq'].mean():.1f} dB` | SINR `{nearby['sinr'].mean():.1f} dB`")
                st.info(loc_res["dss_recommendation"])

                probs_df = pd.DataFrame(
                    [{"Fault": k, "Probability (%)": v} for k, v in loc_res["class_probabilities"].items()]
                )
                st.plotly_chart(px.bar(probs_df, x="Fault", y="Probability (%)", color="Fault", color_discrete_map=COLOR_MAP, height=240, title="ML Class Probabilities"), use_container_width=True)

        with l_col2:
            fig_map = px.scatter_map(
                map_sample, lat="latitude", lon="longitude", color="predicted_fault",
                size_max=10, zoom=12, height=560, hover_name="complaint_issue",
                hover_data={"complaint_id": True, "serving_cgi": True, "rsrp": ":.1f", "sinr": ":.1f", "severity": True, "latitude": False, "longitude": False},
                color_discrete_map=COLOR_MAP, map_style="open-street-map"
            )
            fig_map.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0})
            st.plotly_chart(fig_map, use_container_width=True)

# ================= TAB 5: LIVE SINGLE-TICKET ENTRY =================
with tab5:
    if counts["cell_sites"] == 0 or not model_exists(MODELS_DIR):
        st.info("Run the pipeline in Tab 1 first so cell sites and the AI model are ready.")
    else:
        st.subheader("Insert a New Individual Ticket Live into SQLite + Google Drive")
        conn = get_connection(DB_PATH)
        sites_df = pd.read_sql("SELECT * FROM cell_sites;", conn)
        conn.close()

        with st.form("live_ticket_insert"):
            c1, c2, c3 = st.columns(3)
            rsrp_v = c1.slider("SS-RSRP (dBm)", -135.0, -50.0, -109.0, 0.5)
            rsrq_v = c2.slider("SS-RSRQ (dB)", -20.0, -3.0, -15.0, 0.5)
            sinr_v = c3.slider("SS-SINR (dB)", -15.0, 30.0, 1.0, 0.5)

            c4, c5, c6 = st.columns(3)
            lat_v = c4.number_input("Latitude", value=round(float(sites_df["latitude"].mean()), 5), format="%.5f")
            lon_v = c5.number_input("Longitude", value=round(float(sites_df["longitude"].mean()), 5), format="%.5f")
            iss_v = c6.selectbox("Complaint Issue", ["Dropped Calls", "No Signal", "Slow Speed", "Billing", "Availability"])

            submitted = st.form_submit_button("🔍 Diagnose & Save Ticket Permanently", type="primary")

        if submitted:
            # Find nearest cell site
            bs_tree = BallTree(np.radians(sites_df[["latitude", "longitude"]].values), metric="haversine")
            dist_bs, idx_bs = bs_tree.query(np.radians([[lat_v, lon_v]]), k=1)
            site = sites_df.iloc[int(idx_bs[0][0])]
            dist_m = float(dist_bs[0][0] * EARTH_RADIUS_M)

            conn = get_connection(DB_PATH)
            new_kpi_id = int(pd.read_sql("SELECT COALESCE(MAX(kpi_id), 0) AS m FROM network_kpis;", conn)["m"].iloc[0]) + 1
            new_cid = int(pd.read_sql("SELECT COALESCE(MAX(complaint_id), 9000000) AS m FROM customer_complaints;", conn)["m"].iloc[0]) + 1
            cell_load = int(pd.read_sql("SELECT COUNT(*) AS c FROM customer_complaints WHERE serving_cgi = ?;", conn, params=[site["cell_cgi"]])["c"].iloc[0]) + 1

            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            dss = HybridTelecomDSS(MODELS_DIR)
            diag = dss.diagnose_single({
                "complaint_id": new_cid, "rsrp": rsrp_v, "rsrq": rsrq_v, "sinr": sinr_v,
                "distance_to_site_m": dist_m, "cell_complaint_count": cell_load,
                "speed_mps": 5.0, "is_outdoor": 1, "tx_power_dbm": float(site["tx_power_dbm"]),
                "antenna_height_m": float(site["antenna_height_m"]),
                "electrical_tilt": float(site["electrical_tilt"]),
                "mechanical_tilt": float(site["mechanical_tilt"]),
                "service_type": "Phone", "complaint_issue": iss_v, "nr_band": "N78"
            })

            conn.execute("""
                INSERT INTO network_kpis (kpi_id, timestamp, latitude, longitude, speed_mps, is_outdoor, network_type, nci, nr_tac, nr_band, nr_pci, rsrp, rsrq, sinr)
                VALUES (?, ?, ?, ?, 5.0, 1, 'SA', 0, 0, 'N78', 0, ?, ?, ?);
            """, (new_kpi_id, now_str, lat_v, lon_v, rsrp_v, rsrq_v, sinr_v))

            conn.execute("""
                INSERT INTO customer_complaints (complaint_id, complaint_date, service_type, access_method, complaint_issue, city, state, aligned_lat, aligned_lon, nearest_kpi_id, distance_to_kpi_m, serving_cgi, distance_to_site_m)
                VALUES (?, ?, 'Phone', 'Wireless', ?, 'Live Entry', 'N/A', ?, ?, ?, 0.0, ?, ?);
            """, (new_cid, now_str, iss_v, lat_v, lon_v, new_kpi_id, site["cell_cgi"], round(dist_m, 2)))

            conn.execute("""
                INSERT INTO diagnostic_results (complaint_id, predicted_fault, confidence, severity, dss_recommendation, analyzed_at)
                VALUES (?, ?, ?, ?, ?, ?);
            """, (new_cid, diag["predicted_fault"], diag["confidence"], diag["severity"], diag["dss_recommendation"], now_str))
            conn.commit()
            conn.close()

            if st.session_state.get("drive_connected"):
                sync_workspace_to_drive(DB_PATH, MODELS_DIR)

            st.success(f"Saved Ticket **#{new_cid}** (Cell `{site['cell_cgi']}`) | Diagnosis: **{diag['predicted_fault']}** ({diag['severity']}, {diag['confidence']}%)")
            st.info(f"**DSS Recommendation:** {diag['dss_recommendation']}")

# ================= TAB 6: REPORTS, PIPELINE AUDIT & DRIVE SYNC =================
with tab6:
    st.subheader("Automated Reporting & Google Drive Workspace Sync")
    if counts["diagnostic_results"] > 0:
        kpi = get_dashboard_kpis(DB_PATH, selected_faults, selected_sevs)
        fault_df = get_fault_breakdown(DB_PATH, selected_faults, selected_sevs)
        top_cells_df = get_top_priority_cells(DB_PATH, selected_faults, selected_sevs, limit=5)
        urgent_samples = search_tickets(DB_PATH, severity="Critical", limit=6)
        if urgent_samples.empty:
            urgent_samples = search_tickets(DB_PATH, limit=6)

        r1, r2, r3 = st.columns(3)
        with r1:
            exec_pdf = generate_executive_pdf(kpi, fault_df, top_cells_df, urgent_samples)
            st.download_button(
                "📄 Download Executive PDF Report",
                data=exec_pdf,
                file_name=f"Telecom_AI_Executive_Report_{datetime.now().strftime('%Y%m%d')}.pdf",
                mime="application/pdf",
                type="primary"
            )
        with r2:
            exp_df = get_sampled_points(DB_PATH, selected_faults, selected_sevs, limit=10000)
            st.download_button(
                "⬇️ Export Diagnosed Tickets (CSV)",
                data=exp_df.to_csv(index=False).encode("utf-8"),
                file_name="telecom_diagnostics_export.csv",
                mime="text/csv"
            )
        with r3:
            if st.session_state.get("drive_connected") and st.button("☁️ Sync Database & Models to Drive Now"):
                with st.status("Syncing to Google Drive...", expanded=True) as st_box:
                    sync_workspace_to_drive(DB_PATH, MODELS_DIR, log_cb=st_box.write)
                    st_box.update(label="Google Drive Sync Complete!", state="complete")

    if st.session_state.get("drive_connected"):
        st.subheader("Live Files in Your Google Drive (`Telecom_AI_Platform_V2`)")
        service = get_drive_service(st.session_state["drive_creds"])
        folders = st.session_state["drive_folders"]
        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**`database/` folder:**")
            db_files = list_folder_files(service, folders["database"])
            st.dataframe(pd.DataFrame(db_files) if db_files else pd.DataFrame(columns=["name"]), use_container_width=True, hide_index=True)
        with d2:
            st.markdown("**`models/` folder:**")
            m_files = list_folder_files(service, folders["models"])
            st.dataframe(pd.DataFrame(m_files) if m_files else pd.DataFrame(columns=["name"]), use_container_width=True, hide_index=True)

    st.subheader("Pipeline Execution History (Audit Log)")
    runs_df = get_pipeline_runs(DB_PATH, limit=30)
    st.dataframe(runs_df, use_container_width=True, hide_index=True)
