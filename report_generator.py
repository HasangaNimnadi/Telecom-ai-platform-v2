from datetime import datetime
from fpdf import FPDF


def _safe_text(text):
    return str(text).encode("latin-1", "replace").decode("latin-1")


def _write_wrapped(pdf, height, text):
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, height, _safe_text(text))


def generate_executive_pdf(kpi_dict, fault_df, top_cells_df, urgent_samples_df):
    """Build an executive PDF report from fast SQL-aggregated summaries."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_fill_color(30, 41, 59)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(pdf.epw, 12, "Automated Telecom Complaint & RF KPI Diagnostic Report", ln=True, align="C", fill=True)

    pdf.set_text_color(80, 80, 80)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(pdf.epw, 7, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Hybrid ML + 3GPP DSS Platform V2", ln=True, align="C")
    pdf.ln(4)

    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "1. Executive Summary", ln=True)
    pdf.set_font("Helvetica", "", 10)

    total = int(kpi_dict.get("total_tickets") or 0)
    urgent = int(kpi_dict.get("urgent_tickets") or 0)
    summary_lines = [
        f"- Total Complaints Analyzed: {total:,}",
        f"- Critical / High Priority Alerts: {urgent:,} ({(urgent / max(total, 1) * 100):.1f}%)",
        f"- Average 5G KPIs: RSRP = {float(kpi_dict.get('avg_rsrp') or 0):.1f} dBm | RSRQ = {float(kpi_dict.get('avg_rsrq') or 0):.1f} dB | SINR = {float(kpi_dict.get('avg_sinr') or 0):.1f} dB",
        f"- Average AI Confidence: {float(kpi_dict.get('avg_conf') or 0):.1f}%"
    ]
    for line in summary_lines:
        _write_wrapped(pdf, 6, line)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "2. Root-Cause Fault Distribution", ln=True)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(226, 232, 240)
    pdf.cell(75, 7, "Predicted Fault Category", border=1, fill=True)
    pdf.cell(35, 7, "Tickets", border=1, fill=True, align="C")
    pdf.cell(35, 7, "Share (%)", border=1, fill=True, align="C")
    pdf.cell(45, 7, "Avg Confidence (%)", border=1, fill=True, align="C", ln=True)

    pdf.set_font("Helvetica", "", 9)
    for _, row in fault_df.iterrows():
        share = (row["tickets"] / max(total, 1)) * 100
        pdf.cell(75, 7, _safe_text(row["fault_category"]), border=1)
        pdf.cell(35, 7, f"{int(row['tickets']):,}", border=1, align="C")
        pdf.cell(35, 7, f"{share:.1f}%", border=1, align="C")
        pdf.cell(45, 7, f"{float(row['avg_conf']):.1f}%", border=1, align="C", ln=True)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "3. Top 5 Priority Cell Sites", ln=True)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(226, 232, 240)
    pdf.cell(38, 7, "Cell CGI", border=1, fill=True)
    pdf.cell(24, 7, "Urgent", border=1, fill=True, align="C")
    pdf.cell(28, 7, "Avg RSRP", border=1, fill=True, align="C")
    pdf.cell(28, 7, "Avg SINR", border=1, fill=True, align="C")
    pdf.cell(72, 7, "Dominant Fault", border=1, fill=True, ln=True)

    pdf.set_font("Helvetica", "", 9)
    for _, r in top_cells_df.head(5).iterrows():
        pdf.cell(38, 7, _safe_text(r["serving_cgi"]), border=1)
        pdf.cell(24, 7, f"{int(r['urgent_tickets']):,}", border=1, align="C")
        pdf.cell(28, 7, f"{float(r['avg_rsrp']):.1f} dBm", border=1, align="C")
        pdf.cell(28, 7, f"{float(r['avg_sinr']):.1f} dB", border=1, align="C")
        pdf.cell(72, 7, _safe_text(r["dominant_fault"]), border=1, ln=True)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "4. Sample Urgent DSS Recommendations", ln=True)
    pdf.set_font("Helvetica", "", 9)
    for _, r in urgent_samples_df.head(6).iterrows():
        line = (
            f"Ticket #{int(r['complaint_id'])} | Cell {r['serving_cgi']} | "
            f"[{r['predicted_fault']} - {r['severity']}]: {r['dss_recommendation']}"
        )
        _write_wrapped(pdf, 5.5, line)
        pdf.ln(1.5)

    return bytes(pdf.output())


def generate_ticket_pdf(ticket_row, triggers, history_summary, history_advice):
    """Build a detailed PDF diagnostic report for a single customer ticket."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_fill_color(30, 41, 59)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(pdf.epw, 12, f"Individual Ticket Diagnostic Report - #{int(ticket_row['complaint_id'])}", ln=True, align="C", fill=True)

    pdf.set_text_color(80, 80, 80)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(pdf.epw, 7, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Serving Cell CGI: {ticket_row['serving_cgi']}", ln=True, align="C")
    pdf.ln(4)

    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "1. Ticket & Serving Cell Metadata", ln=True)
    pdf.set_font("Helvetica", "", 10)
    meta_lines = [
        f"- Complaint ID: {int(ticket_row['complaint_id'])} | Date: {ticket_row.get('complaint_date', 'N/A')}",
        f"- Service Type: {ticket_row.get('service_type', 'N/A')} | Reported Issue: {ticket_row.get('complaint_issue', 'N/A')}",
        f"- Location (Lat, Lon): ({float(ticket_row['latitude']):.5f}, {float(ticket_row['longitude']):.5f}) | Distance to Site: {float(ticket_row['distance_to_site_m']):.1f} m",
        f"- Serving Cell CGI: {ticket_row['serving_cgi']} | Tx Power: {float(ticket_row['tx_power_dbm']):.1f} dBm | Electrical Tilt: {float(ticket_row['electrical_tilt']):.1f} deg"
    ]
    for line in meta_lines:
        _write_wrapped(pdf, 6, line)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "2. Radio KPIs & Root-Cause Triggers", ln=True)
    pdf.set_font("Helvetica", "", 10)
    _write_wrapped(pdf, 6, f"- 5G KPIs: RSRP = {float(ticket_row['rsrp']):.1f} dBm | RSRQ = {float(ticket_row['rsrq']):.1f} dB | SINR = {float(ticket_row['sinr']):.1f} dB")
    _write_wrapped(pdf, 6, f"- AI Diagnosis: {ticket_row['predicted_fault']} | Severity: {ticket_row['severity']} | Confidence: {float(ticket_row['confidence']):.1f}%")
    for t in triggers:
        _write_wrapped(pdf, 5.5, f"  * Trigger: {t}")
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "3. Historical Site Context & Escalated DSS Recommendation", ln=True)
    pdf.set_font("Helvetica", "", 10)
    _write_wrapped(pdf, 6, f"Cell History: {history_summary}")
    pdf.ln(2)
    _write_wrapped(pdf, 6, f"Base DSS Action: {ticket_row['dss_recommendation']}")
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 10)
    _write_wrapped(pdf, 6, f"History-Based Recommendation: {history_advice}")

    return bytes(pdf.output())
