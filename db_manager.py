import os
import sqlite3
from datetime import datetime
import pandas as pd


def get_connection(db_path):
    """Open an indexed SQLite connection in WAL mode for fast, safe writes."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_database(db_path):
    """Create all 5 relational tables and SQL indexes if they do not exist."""
    conn = get_connection(db_path)
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS cell_sites (
        cell_cgi TEXT PRIMARY KEY,
        pci INTEGER,
        eci INTEGER,
        tac INTEGER,
        latitude REAL,
        longitude REAL,
        azimuth_angle REAL,
        dl_frequency REAL,
        bandwidth TEXT,
        electrical_tilt REAL,
        mechanical_tilt REAL,
        tx_power_dbm REAL,
        antenna_height_m REAL
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS network_kpis (
        kpi_id INTEGER PRIMARY KEY,
        timestamp TEXT,
        latitude REAL,
        longitude REAL,
        speed_mps REAL,
        is_outdoor INTEGER,
        network_type TEXT,
        nci INTEGER,
        nr_tac INTEGER,
        nr_band TEXT,
        nr_pci INTEGER,
        rsrp REAL,
        rsrq REAL,
        sinr REAL
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS customer_complaints (
        complaint_id INTEGER PRIMARY KEY,
        complaint_date TEXT,
        service_type TEXT,
        access_method TEXT,
        complaint_issue TEXT,
        city TEXT,
        state TEXT,
        aligned_lat REAL,
        aligned_lon REAL,
        nearest_kpi_id INTEGER,
        distance_to_kpi_m REAL,
        serving_cgi TEXT,
        distance_to_site_m REAL,
        FOREIGN KEY (nearest_kpi_id) REFERENCES network_kpis(kpi_id),
        FOREIGN KEY (serving_cgi) REFERENCES cell_sites(cell_cgi)
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS diagnostic_results (
        result_id INTEGER PRIMARY KEY AUTOINCREMENT,
        complaint_id INTEGER UNIQUE,
        predicted_fault TEXT,
        confidence REAL,
        severity TEXT,
        dss_recommendation TEXT,
        analyzed_at TEXT,
        FOREIGN KEY (complaint_id) REFERENCES customer_complaints(complaint_id)
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS pipeline_runs (
        run_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_time TEXT,
        stage_name TEXT,
        details TEXT,
        rows_affected INTEGER,
        status TEXT
    );
    """)

    # SQL Indexes for fast search and aggregation on large datasets
    cur.execute("CREATE INDEX IF NOT EXISTS idx_comp_cgi ON customer_complaints(serving_cgi);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_comp_kpi ON customer_complaints(nearest_kpi_id);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_diag_comp ON diagnostic_results(complaint_id);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_diag_fault ON diagnostic_results(predicted_fault);")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_diag_sev ON diagnostic_results(severity);")

    conn.commit()
    conn.close()


def log_pipeline_run(db_path, stage_name, details, rows_affected=0, status="SUCCESS"):
    """Record a pipeline action (import, ML training, DSS run) in pipeline_runs."""
    conn = get_connection(db_path)
    conn.execute(
        "INSERT INTO pipeline_runs (run_time, stage_name, details, rows_affected, status) VALUES (?, ?, ?, ?, ?);",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), stage_name, details, int(rows_affected), status)
    )
    conn.commit()
    conn.close()


def get_pipeline_runs(db_path, limit=30):
    conn = get_connection(db_path)
    df = pd.read_sql(f"SELECT * FROM pipeline_runs ORDER BY run_id DESC LIMIT {int(limit)};", conn)
    conn.close()
    return df


def get_table_counts(db_path):
    """Return row counts for all core tables."""
    conn = get_connection(db_path)
    counts = {}
    for tbl in ["cell_sites", "network_kpis", "customer_complaints", "diagnostic_results"]:
        counts[tbl] = int(pd.read_sql(f"SELECT COUNT(*) AS c FROM {tbl};", conn)["c"].iloc[0])
    conn.close()
    return counts


def _build_filter_clause(faults=None, sevs=None):
    clauses, params = [], []
    if faults:
        placeholders = ",".join(["?"] * len(faults))
        clauses.append(f"d.predicted_fault IN ({placeholders})")
        params.extend(faults)
    if sevs:
        placeholders = ",".join(["?"] * len(sevs))
        clauses.append(f"d.severity IN ({placeholders})")
        params.extend(sevs)
    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where_sql, params


def get_dashboard_kpis(db_path, faults=None, sevs=None):
    """Compute dashboard summary KPIs directly in SQL (low RAM usage)."""
    where_sql, params = _build_filter_clause(faults, sevs)
    conn = get_connection(db_path)
    q = f"""
    SELECT
        COUNT(*) AS total_tickets,
        SUM(CASE WHEN d.severity IN ('Critical', 'High') THEN 1 ELSE 0 END) AS urgent_tickets,
        AVG(k.rsrp) AS avg_rsrp,
        AVG(k.rsrq) AS avg_rsrq,
        AVG(k.sinr) AS avg_sinr,
        AVG(d.confidence) AS avg_conf
    FROM customer_complaints c
    JOIN network_kpis k ON c.nearest_kpi_id = k.kpi_id
    JOIN diagnostic_results d ON c.complaint_id = d.complaint_id
    {where_sql};
    """
    row = pd.read_sql(q, conn, params=params).iloc[0].to_dict()
    conn.close()
    return row


def get_fault_breakdown(db_path, faults=None, sevs=None):
    where_sql, params = _build_filter_clause(faults, sevs)
    conn = get_connection(db_path)
    q = f"""
    SELECT d.predicted_fault AS fault_category, COUNT(*) AS tickets, ROUND(AVG(d.confidence), 2) AS avg_conf
    FROM diagnostic_results d
    {where_sql}
    GROUP BY d.predicted_fault
    ORDER BY tickets DESC;
    """
    df = pd.read_sql(q, conn, params=params)
    conn.close()
    return df


def get_top_priority_cells(db_path, faults=None, sevs=None, limit=10):
    where_sql, params = _build_filter_clause(faults, sevs)
    conn = get_connection(db_path)
    q = f"""
    SELECT
        c.serving_cgi,
        COUNT(*) AS total_tickets,
        SUM(CASE WHEN d.severity IN ('Critical', 'High') THEN 1 ELSE 0 END) AS urgent_tickets,
        ROUND(AVG(k.rsrp), 1) AS avg_rsrp,
        ROUND(AVG(k.sinr), 1) AS avg_sinr,
        COALESCE(
            (SELECT d2.predicted_fault
             FROM customer_complaints c2
             JOIN diagnostic_results d2 ON c2.complaint_id = d2.complaint_id
             WHERE c2.serving_cgi = c.serving_cgi AND d2.predicted_fault != 'Normal / Temporary'
             GROUP BY d2.predicted_fault
             ORDER BY COUNT(*) DESC LIMIT 1),
            'Normal / Temporary'
        ) AS dominant_fault
    FROM customer_complaints c
    JOIN network_kpis k ON c.nearest_kpi_id = k.kpi_id
    JOIN diagnostic_results d ON c.complaint_id = d.complaint_id
    {where_sql}
    GROUP BY c.serving_cgi
    ORDER BY urgent_tickets DESC, total_tickets DESC
    LIMIT {int(limit)};
    """
    df = pd.read_sql(q, conn, params=params)
    conn.close()
    return df


def get_sampled_points(db_path, faults=None, sevs=None, limit=2500):
    """Fetch a fast sample of diagnosed tickets for scatter plots and maps."""
    where_sql, params = _build_filter_clause(faults, sevs)
    conn = get_connection(db_path)
    q = f"""
    SELECT
        c.complaint_id, c.complaint_date, c.service_type, c.complaint_issue,
        c.aligned_lat AS latitude, c.aligned_lon AS longitude,
        c.serving_cgi, c.distance_to_site_m,
        k.rsrp, k.rsrq, k.sinr,
        s.tx_power_dbm, s.antenna_height_m, s.electrical_tilt, s.mechanical_tilt,
        d.predicted_fault, d.confidence, d.severity, d.dss_recommendation, d.analyzed_at
    FROM customer_complaints c
    JOIN network_kpis k ON c.nearest_kpi_id = k.kpi_id
    JOIN cell_sites s ON c.serving_cgi = s.cell_cgi
    JOIN diagnostic_results d ON c.complaint_id = d.complaint_id
    {where_sql}
    ORDER BY RANDOM()
    LIMIT {int(limit)};
    """
    df = pd.read_sql(q, conn, params=params)
    conn.close()
    return df


def search_tickets(db_path, ticket_id="", cell_cgi="All", issue="All", severity="All", limit=50):
    """Fast indexed SQL ticket search for the Individual Ticket Inspector."""
    clauses, params = [], []
    if ticket_id.strip():
        clauses.append("CAST(c.complaint_id AS TEXT) LIKE ?")
        params.append(f"%{ticket_id.strip()}%")
    if cell_cgi != "All":
        clauses.append("c.serving_cgi = ?")
        params.append(cell_cgi)
    if issue != "All":
        clauses.append("c.complaint_issue = ?")
        params.append(issue)
    if severity != "All":
        clauses.append("d.severity = ?")
        params.append(severity)

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    conn = get_connection(db_path)
    q = f"""
    SELECT
        c.complaint_id, c.complaint_date, c.service_type, c.complaint_issue,
        c.aligned_lat AS latitude, c.aligned_lon AS longitude,
        c.serving_cgi, c.distance_to_site_m,
        k.rsrp, k.rsrq, k.sinr,
        s.tx_power_dbm, s.antenna_height_m, s.electrical_tilt, s.mechanical_tilt,
        d.predicted_fault, d.confidence, d.severity, d.dss_recommendation, d.analyzed_at
    FROM customer_complaints c
    JOIN network_kpis k ON c.nearest_kpi_id = k.kpi_id
    JOIN cell_sites s ON c.serving_cgi = s.cell_cgi
    JOIN diagnostic_results d ON c.complaint_id = d.complaint_id
    {where_sql}
    ORDER BY c.complaint_id DESC
    LIMIT {int(limit)};
    """
    df = pd.read_sql(q, conn, params=params)
    conn.close()
    return df


def get_cell_history_summary(db_path, serving_cgi):
    """Fetch historical fault counts for a specific serving cell in SQL."""
    conn = get_connection(db_path)
    q = """
    SELECT d.predicted_fault AS fault, d.severity, COUNT(*) AS cnt
    FROM customer_complaints c
    JOIN diagnostic_results d ON c.complaint_id = d.complaint_id
    WHERE c.serving_cgi = ?
    GROUP BY d.predicted_fault, d.severity;
    """
    df = pd.read_sql(q, conn, params=[serving_cgi])
    conn.close()
    return df


def get_filter_options(db_path):
    """Return distinct Cell CGIs, Complaint Issues, and Faults from SQLite."""
    conn = get_connection(db_path)
    cells = pd.read_sql("SELECT DISTINCT serving_cgi FROM customer_complaints ORDER BY serving_cgi;", conn)["serving_cgi"].dropna().tolist()
    issues = pd.read_sql("SELECT DISTINCT complaint_issue FROM customer_complaints ORDER BY complaint_issue;", conn)["complaint_issue"].dropna().tolist()
    faults = pd.read_sql("SELECT DISTINCT predicted_fault FROM diagnostic_results ORDER BY predicted_fault;", conn)["predicted_fault"].dropna().tolist()
    conn.close()
    return cells, issues, faults
