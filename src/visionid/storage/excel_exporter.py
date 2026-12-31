"""Styled OpenPyXL .xlsx export for single sessions and class semester matrices."""

from __future__ import annotations

import io
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from visionid.storage.database import (
    AttendanceSessionRecord,
    ClassRecord,
    Database,
    LeaderRecord,
)

HEADER_FILL = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
TITLE_FONT = Font(name="Calibri", size=14, bold=True, color="0F172A")
META_LABEL_FONT = Font(name="Calibri", size=10, bold=True, color="334155")
META_VAL_FONT = Font(name="Calibri", size=10, color="0F172A")
PRESENT_FILL = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
PRESENT_FONT = Font(name="Calibri", size=10, bold=True, color="166534")
ABSENT_FILL = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
ABSENT_FONT = Font(name="Calibri", size=10, bold=True, color="991B1B")
THIN_BORDER = Border(
    left=Side(style="thin", color="CBD5E1"),
    right=Side(style="thin", color="CBD5E1"),
    top=Side(style="thin", color="CBD5E1"),
    bottom=Side(style="thin", color="CBD5E1"),
)


def _auto_fit_columns(ws) -> None:
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            val = "" if cell.value is None else str(cell.value)
            if cell.row >= 5:
                max_len = max(max_len, len(val))
        ws.column_dimensions[col_letter].width = max(12, min(max_len + 4, 38))


def _style_status_cell(cell, status_text: str, *, short_mark: bool = False) -> None:
    cell.alignment = Alignment(horizontal="center", vertical="center")
    cell.border = THIN_BORDER
    is_present = status_text in {"Present", "P"}
    cell.fill = PRESENT_FILL if is_present else ABSENT_FILL
    cell.font = PRESENT_FONT if is_present else ABSENT_FONT
    if short_mark:
        cell.value = "P" if is_present else "A"


def export_session_xlsx(
    db: Database,
    *,
    class_info: ClassRecord,
    leader: LeaderRecord,
    session: AttendanceSessionRecord,
) -> bytes:
    """Build a styled single-session Present/Absent Excel workbook in memory."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Session Attendance"

    ws["A1"] = f"Attendance Report — {class_info.class_name}"
    ws["A1"].font = TITLE_FONT

    meta_pairs = [
        ("Course Code:", class_info.course_code or "-", "Professor:", class_info.professor_name),
        ("Section:", class_info.section or "-", "Class Leader:", leader.full_name),
        ("Session Date:", session.session_date, "Session Title:", session.title or "Regular Session"),
    ]
    for idx, (l1, v1, l2, v2) in enumerate(meta_pairs, start=2):
        ws[f"A{idx}"] = l1
        ws[f"A{idx}"].font = META_LABEL_FONT
        ws[f"B{idx}"] = v1
        ws[f"B{idx}"].font = META_VAL_FONT
        ws[f"C{idx}"] = l2
        ws[f"C{idx}"].font = META_LABEL_FONT
        ws[f"D{idx}"] = v2
        ws[f"D{idx}"].font = META_VAL_FONT

    header_row = 6
    headers = ["Student ID", "Full Name", "Status", "Scan Time (UTC)", "Confidence (%)", "Method"]
    for col_idx, text in enumerate(headers, start=1):
        cell = ws.cell(row=header_row, column=col_idx, value=text)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center" if col_idx >= 3 else "left", vertical="center")
        cell.border = THIN_BORDER

    rows = db.get_session_roster_status(session.id)
    for offset, row in enumerate(rows, start=1):
        r_idx = header_row + offset
        ws.cell(row=r_idx, column=1, value=row.student_id_code).border = THIN_BORDER
        ws.cell(row=r_idx, column=2, value=row.full_name).border = THIN_BORDER

        st_cell = ws.cell(row=r_idx, column=3, value=row.status)
        _style_status_cell(st_cell, row.status)

        time_val = row.marked_at.replace("T", " ").replace("Z", "") if row.marked_at else "-"
        t_cell = ws.cell(row=r_idx, column=4, value=time_val)
        t_cell.alignment = Alignment(horizontal="center", vertical="center")
        t_cell.border = THIN_BORDER

        conf_val = round(row.confidence * 100.0, 1) if row.confidence is not None else "-"
        c_cell = ws.cell(row=r_idx, column=5, value=conf_val)
        c_cell.alignment = Alignment(horizontal="center", vertical="center")
        c_cell.border = THIN_BORDER

        meth_val = "Face Scan" if row.method == "face_scan" else ("Manual" if row.method == "manual" else "-")
        m_cell = ws.cell(row=r_idx, column=6, value=meth_val)
        m_cell.alignment = Alignment(horizontal="center", vertical="center")
        m_cell.border = THIN_BORDER

    ws.freeze_panes = f"A{header_row + 1}"
    last_row = max(header_row, header_row + len(rows))
    ws.auto_filter.ref = f"A{header_row}:F{last_row}"
    _auto_fit_columns(ws)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def export_class_matrix_xlsx(
    db: Database,
    *,
    class_info: ClassRecord,
    leader: LeaderRecord,
) -> bytes:
    """Build a multi-date semester matrix workbook (P/A per session + attendance summary)."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Attendance Matrix"

    ws["A1"] = f"Class Attendance Matrix — {class_info.class_name}"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = "Professor:"
    ws["A2"].font = META_LABEL_FONT
    ws["B2"] = class_info.professor_name
    ws["C2"] = "Class Leader:"
    ws["C2"].font = META_LABEL_FONT
    ws["D2"] = leader.full_name

    students = db.list_students(class_info.id)
    sessions = list(reversed(db.list_sessions(class_info.id)))  # Chronological order

    session_maps: dict[int, dict[int, str]] = {}
    for sess in sessions:
        rows = db.get_session_roster_status(sess.id)
        session_maps[sess.id] = {r.student_db_id: r.status for r in rows}

    header_row = 4
    headers = ["Student ID", "Full Name"]
    for sess in sessions:
        label = f"{sess.session_date}" + (f"\n{sess.title}" if sess.title else "")
        headers.append(label)
    headers.extend(["Total Present", "Total Absent", "Attendance %"])

    for col_idx, text in enumerate(headers, start=1):
        cell = ws.cell(row=header_row, column=col_idx, value=text)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center" if col_idx >= 3 else "left", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER

    for offset, st in enumerate(students, start=1):
        r_idx = header_row + offset
        ws.cell(row=r_idx, column=1, value=st.student_id_code).border = THIN_BORDER
        ws.cell(row=r_idx, column=2, value=st.full_name).border = THIN_BORDER

        present_total = 0
        for s_offset, sess in enumerate(sessions):
            status = session_maps[sess.id].get(st.id, "Absent")
            if status == "Present":
                present_total += 1
            cell = ws.cell(row=r_idx, column=3 + s_offset, value="P" if status == "Present" else "A")
            _style_status_cell(cell, status, short_mark=True)

        absent_total = len(sessions) - present_total
        pct = round((present_total / len(sessions)) * 100.0, 1) if sessions else 0.0

        summary_col = 3 + len(sessions)
        for idx_off, val in enumerate([present_total, absent_total, f"{pct}%"]):
            c = ws.cell(row=r_idx, column=summary_col + idx_off, value=val)
            c.alignment = Alignment(horizontal="center", vertical="center")
            c.border = THIN_BORDER

    ws.freeze_panes = f"C{header_row + 1}"
    if headers:
        last_col = get_column_letter(len(headers))
        last_row = max(header_row, header_row + len(students))
        ws.auto_filter.ref = f"A{header_row}:{last_col}{last_row}"
    _auto_fit_columns(ws)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
