"""FastAPI application for VisionID class attendance & FaceID-style enrollment."""

from __future__ import annotations

import asyncio
import hmac
import io
import logging
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any

import qrcode
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from visionid.config import AppSettings
from visionid.models_manager import ensure_models
from visionid.services.attendance import AttendanceScanner
from visionid.services.auth import AuthError, AuthService
from visionid.services.enrollment import EnrollmentManager, decode_jpeg_bytes
from visionid.storage.database import AttendanceSessionRecord, ClassRecord, Database, LeaderRecord
from visionid.storage.excel_exporter import export_class_matrix_xlsx, export_session_xlsx
from visionid.vision.detector import FaceDetector
from visionid.vision.recognizer import FaceRecognizer

WEB_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"


class CreateClassPayload(BaseModel):
    class_name: str
    course_code: str = ""
    professor_name: str
    section: str = ""


class UpdateInvitePayload(BaseModel):
    enroll_open: bool | None = None
    regenerate_token: bool = False


class StartEnrollPayload(BaseModel):
    student_id: str
    full_name: str


class CreateSessionPayload(BaseModel):
    session_date: str
    title: str = ""


class ManualStatusPayload(BaseModel):
    student_db_id: int
    status: str


def _safe_filename(text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text.strip())
    return cleaned.strip("_") or "attendance"


def create_app(settings: AppSettings | None = None) -> FastAPI:
    """Create and configure the VisionID FastAPI application."""
    vlogger = logging.getLogger("visionid")
    if not vlogger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
        vlogger.addHandler(handler)
    vlogger.setLevel(logging.INFO)

    cfg = settings or AppSettings.from_env()
    yunet_path, sface_path = ensure_models(cfg.models_dir)

    db = Database(cfg.data_dir / "visionid.db", cfg.embedding_fernet_key)
    detector = FaceDetector(yunet_path, cfg)
    recognizer = FaceRecognizer(sface_path)
    auth_service = AuthService(db, cfg)
    enrollment_mgr = EnrollmentManager(db, detector, recognizer, cfg)
    scanner = AttendanceScanner(db, detector, recognizer, cfg)

    app = FastAPI(title="VisionID", version="0.1.0")
    app.state.settings = cfg
    app.state.db = db
    app.state.auth = auth_service
    app.state.enrollment = enrollment_mgr
    app.state.scanner = scanner

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    asset_version = secrets.token_hex(4)
    templates.env.globals["asset_v"] = asset_version

    @app.middleware("http")
    async def _no_stale_static_cache(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response

    def _current_leader(request: Request) -> LeaderRecord | None:
        token = request.cookies.get(cfg.session_cookie_name)
        return auth_service.resolve_leader_from_token(token)

    def _require_leader(request: Request) -> LeaderRecord:
        leader = _current_leader(request)
        if leader is None:
            raise HTTPException(status_code=401, detail="Authentication required")
        return leader

    def _require_owned_class(leader: LeaderRecord, class_id: int) -> ClassRecord:
        cls = db.get_class_by_id(class_id)
        if cls is None:
            raise HTTPException(status_code=404, detail="Class not found")
        if cls.leader_id != leader.id:
            raise HTTPException(status_code=403, detail="Access denied")
        return cls

    def _require_owned_session(leader: LeaderRecord, session_id: int) -> tuple[AttendanceSessionRecord, ClassRecord]:
        sess = db.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Attendance session not found")
        cls = _require_owned_class(leader, sess.class_id)
        return sess, cls

    def _get_or_issue_csrf(request: Request) -> tuple[str, bool]:
        existing = request.cookies.get("visionid_csrf")
        if existing and len(existing) >= 16:
            return existing, False
        return secrets.token_urlsafe(24), True

    def _check_csrf_form(request: Request, submitted: str) -> None:
        cookie_csrf = request.cookies.get("visionid_csrf") or ""
        if not cookie_csrf or not hmac.compare_digest(cookie_csrf, submitted or ""):
            raise HTTPException(status_code=403, detail="Invalid CSRF token")

    def _check_csrf_header(request: Request) -> None:
        cookie_csrf = request.cookies.get("visionid_csrf") or ""
        header_csrf = request.headers.get("X-CSRF-Token") or ""
        if not cookie_csrf or not hmac.compare_digest(cookie_csrf, header_csrf):
            raise HTTPException(status_code=403, detail="Invalid CSRF token")

    def _set_csrf_cookie(response: Response, token: str) -> None:
        response.set_cookie(
            key="visionid_csrf",
            value=token,
            httponly=False,
            secure=cfg.secure_cookies,
            samesite="lax",
            max_age=cfg.session_max_age_seconds,
            path="/",
        )

    def _set_session_cookie(response: Response, leader_id: int) -> None:
        response.set_cookie(
            key=cfg.session_cookie_name,
            value=auth_service.issue_session_token(leader_id),
            httponly=True,
            secure=cfg.secure_cookies,
            samesite="lax",
            max_age=cfg.session_max_age_seconds,
            path="/",
        )

    def _external_base_url(request: Request) -> str:
        proto = request.headers.get("X-Forwarded-Proto") or request.url.scheme
        host = request.headers.get("X-Forwarded-Host") or request.headers.get("Host") or request.url.netloc
        if host:
            return f"{proto}://{host}".rstrip("/")
        return cfg.base_url

    # --- Health ---

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    # --- Leader Auth ---

    @app.get("/login", response_class=HTMLResponse)
    def login_page(request: Request):
        if _current_leader(request) is not None:
            return RedirectResponse(url="/", status_code=302)
        csrf, is_new = _get_or_issue_csrf(request)
        resp = templates.TemplateResponse(
            request=request,
            name="auth.html",
            context={"mode": "login", "error": None, "csrf_token": csrf},
        )
        if is_new:
            _set_csrf_cookie(resp, csrf)
        return resp

    @app.post("/login", response_class=HTMLResponse)
    def login_submit(
        request: Request,
        identifier: str = Form(...),
        password: str = Form(...),
        csrf_token: str = Form(...),
    ):
        _check_csrf_form(request, csrf_token)
        leader = auth_service.authenticate(identifier, password)
        if leader is None:
            return templates.TemplateResponse(
                request=request,
                name="auth.html",
                context={"mode": "login", "error": "Invalid username/email or password.", "csrf_token": csrf_token},
                status_code=401,
            )
        resp = RedirectResponse(url="/", status_code=302)
        _set_session_cookie(resp, leader.id)
        return resp

    @app.get("/register", response_class=HTMLResponse)
    def register_page(request: Request):
        if _current_leader(request) is not None:
            return RedirectResponse(url="/", status_code=302)
        csrf, is_new = _get_or_issue_csrf(request)
        resp = templates.TemplateResponse(
            request=request,
            name="auth.html",
            context={"mode": "register", "error": None, "csrf_token": csrf},
        )
        if is_new:
            _set_csrf_cookie(resp, csrf)
        return resp

    @app.post("/register", response_class=HTMLResponse)
    def register_submit(
        request: Request,
        username: str = Form(...),
        email: str = Form(...),
        full_name: str = Form(...),
        password: str = Form(...),
        signup_code: str = Form(...),
        csrf_token: str = Form(...),
    ):
        _check_csrf_form(request, csrf_token)
        try:
            leader = auth_service.register_leader(
                username=username,
                email=email,
                full_name=full_name,
                password=password,
                signup_code=signup_code,
            )
        except AuthError as exc:
            return templates.TemplateResponse(
                request=request,
                name="auth.html",
                context={"mode": "register", "error": str(exc), "csrf_token": csrf_token},
                status_code=400,
            )
        resp = RedirectResponse(url="/", status_code=302)
        _set_session_cookie(resp, leader.id)
        return resp

    @app.post("/logout")
    def logout_submit(request: Request, csrf_token: str = Form(...)):
        _check_csrf_form(request, csrf_token)
        resp = RedirectResponse(url="/login", status_code=302)
        resp.delete_cookie(cfg.session_cookie_name, path="/")
        return resp

    # --- Leader Dashboard & Class Management ---

    @app.get("/", response_class=HTMLResponse)
    def dashboard_page(request: Request):
        leader = _current_leader(request)
        if leader is None:
            return RedirectResponse(url="/login", status_code=302)
        csrf, is_new = _get_or_issue_csrf(request)
        classes = db.list_classes_for_leader(leader.id)
        base_url = _external_base_url(request)
        total_enrolled = sum(c.student_count for c in classes)
        total_sessions = sum(c.session_count for c in classes)
        resp = templates.TemplateResponse(
            request=request,
            name="dashboard.html",
            context={
                "leader": leader,
                "classes": classes,
                "total_enrolled": total_enrolled,
                "total_sessions": total_sessions,
                "base_url": base_url,
                "csrf_token": csrf,
            },
        )
        if is_new:
            _set_csrf_cookie(resp, csrf)
        return resp

    @app.post("/api/classes")
    def create_class_api(request: Request, payload: CreateClassPayload):
        leader = _require_leader(request)
        _check_csrf_header(request)
        if len(payload.class_name.strip()) < 2 or len(payload.professor_name.strip()) < 2:
            raise HTTPException(status_code=400, detail="Class name and professor name are required")
        created = db.create_class(
            leader_id=leader.id,
            class_name=payload.class_name,
            course_code=payload.course_code,
            professor_name=payload.professor_name,
            section=payload.section,
        )
        return {
            "id": created.id,
            "class_name": created.class_name,
            "course_code": created.course_code,
            "professor_name": created.professor_name,
            "section": created.section,
            "enroll_token": created.enroll_token,
            "enroll_open": created.enroll_open,
        }

    @app.get("/classes/{class_id}", response_class=HTMLResponse)
    def class_detail_page(request: Request, class_id: int):
        leader = _current_leader(request)
        if leader is None:
            return RedirectResponse(url="/login", status_code=302)
        cls = _require_owned_class(leader, class_id)
        csrf, is_new = _get_or_issue_csrf(request)
        all_classes = db.list_classes_for_leader(leader.id)
        students = db.list_students(cls.id)
        sessions = db.list_sessions(cls.id)
        invite_url = f"{_external_base_url(request)}/enroll/{cls.enroll_token}"
        resp = templates.TemplateResponse(
            request=request,
            name="class_detail.html",
            context={
                "leader": leader,
                "cls": cls,
                "classes": all_classes,
                "students": students,
                "sessions": sessions,
                "invite_url": invite_url,
                "csrf_token": csrf,
            },
        )
        if is_new:
            _set_csrf_cookie(resp, csrf)
        return resp

    @app.patch("/api/classes/{class_id}")
    def update_class_invite_api(request: Request, class_id: int, payload: UpdateInvitePayload):
        leader = _require_leader(request)
        _check_csrf_header(request)
        _require_owned_class(leader, class_id)
        updated = db.update_class_invite(
            class_id,
            enroll_open=payload.enroll_open,
            regenerate_token=payload.regenerate_token,
        )
        assert updated is not None
        return {
            "id": updated.id,
            "enroll_token": updated.enroll_token,
            "enroll_open": updated.enroll_open,
            "invite_url": f"{_external_base_url(request)}/enroll/{updated.enroll_token}",
        }

    @app.delete("/api/classes/{class_id}")
    def delete_class_api(request: Request, class_id: int):
        leader = _require_leader(request)
        _check_csrf_header(request)
        _require_owned_class(leader, class_id)
        db.delete_class(class_id)
        return {"deleted": True}

    @app.get("/api/classes/{class_id}/qr")
    def class_qr_png(request: Request, class_id: int):
        leader = _require_leader(request)
        cls = _require_owned_class(leader, class_id)
        invite_url = f"{_external_base_url(request)}/enroll/{cls.enroll_token}"
        qr = qrcode.QRCode(border=2, box_size=8)
        qr.add_data(invite_url)
        qr.make(fit=True)
        img = qr.make_image(fill_color="#0f172a", back_color="#ffffff")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")

    @app.delete("/api/students/{student_db_id}")
    def delete_student_api(request: Request, student_db_id: int):
        leader = _require_leader(request)
        _check_csrf_header(request)
        student = db.get_student(student_db_id)
        if student is None:
            raise HTTPException(status_code=404, detail="Student not found")
        _require_owned_class(leader, student.class_id)
        db.delete_student(student_db_id)
        return {"deleted": True}

    # --- Public Classmate Self-Enrollment (Zero Image Retention) ---

    @app.get("/enroll/{token}", response_class=HTMLResponse)
    def enroll_page(request: Request, token: str):
        cls = db.get_class_by_token(token)
        if cls is None:
            return templates.TemplateResponse(
                request=request,
                name="enroll.html",
                context={"cls": None, "token": token, "closed_reason": "This enrollment link is invalid or expired."},
                status_code=404,
            )
        if not cls.enroll_open:
            return templates.TemplateResponse(
                request=request,
                name="enroll.html",
                context={"cls": cls, "token": token, "closed_reason": "Enrollment is currently paused by your class leader."},
            )
        return templates.TemplateResponse(
            request=request,
            name="enroll.html",
            context={"cls": cls, "token": token, "closed_reason": None},
        )

    @app.post("/api/enroll/{token}/start")
    def enroll_start_api(token: str, payload: StartEnrollPayload):
        try:
            sess = enrollment_mgr.start_session(
                token=token,
                student_id_code=payload.student_id,
                full_name=payload.full_name,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "session_key": sess.session_key,
            "pose_sequence": sess.pose_sequence,
            "target_pose": sess.target_pose,
        }

    @app.post("/api/enroll/{token}/frame")
    async def enroll_frame_fallback(token: str, session_key: str, file: UploadFile = File(...)):
        sess = enrollment_mgr.get_session(session_key)
        cls = db.get_class_by_token(token)
        if sess is None or cls is None or sess.class_id != cls.id:
            raise HTTPException(status_code=404, detail="Enrollment session not found")
        raw = await file.read()
        frame = decode_jpeg_bytes(raw)
        del raw
        if frame is None:
            return {"status": "guiding", "hint": "Invalid camera frame"}
        try:
            return await asyncio.to_thread(enrollment_mgr.process_frame, session_key, frame)
        finally:
            del frame

    @app.websocket("/ws/enroll/{token}")
    async def enroll_ws(websocket: WebSocket, token: str):
        session_key = websocket.query_params.get("session_key", "")
        sess = enrollment_mgr.get_session(session_key)
        cls = db.get_class_by_token(token)
        if sess is None or cls is None or sess.class_id != cls.id:
            await websocket.close(code=4404)
            return

        await websocket.accept()
        try:
            while True:
                msg = await websocket.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                raw = msg.get("bytes")
                if raw is None:
                    continue
                frame = decode_jpeg_bytes(raw)
                del raw
                if frame is None:
                    await websocket.send_json({"status": "guiding", "hint": "Unreadable camera frame"})
                    continue
                try:
                    result = await asyncio.to_thread(enrollment_mgr.process_frame, session_key, frame)
                finally:
                    del frame
                await websocket.send_json(result)
                if result.get("status") in {"completed", "error"}:
                    break
        except WebSocketDisconnect:
            pass

    # --- Leader Attendance Sessions & Pass-Around Scanning ---

    @app.get("/classes/{class_id}/attendance", response_class=HTMLResponse)
    def attendance_page(request: Request, class_id: int, session_id: int | None = None):
        leader = _current_leader(request)
        if leader is None:
            return RedirectResponse(url="/login", status_code=302)
        cls = _require_owned_class(leader, class_id)
        csrf, is_new = _get_or_issue_csrf(request)
        sessions = db.list_sessions(cls.id)
        active_session: AttendanceSessionRecord | None = None
        if session_id is not None:
            cand = db.get_session(session_id)
            if cand and cand.class_id == cls.id:
                active_session = cand
        elif sessions:
            active_session = sessions[0]

        roster = db.get_session_roster_status(active_session.id) if active_session else []
        today_str = datetime.now().strftime("%Y-%m-%d")
        resp = templates.TemplateResponse(
            request=request,
            name="scan.html",
            context={
                "leader": leader,
                "cls": cls,
                "sessions": sessions,
                "active_session": active_session,
                "roster": roster,
                "today_str": today_str,
                "csrf_token": csrf,
            },
        )
        if is_new:
            _set_csrf_cookie(resp, csrf)
        return resp

    @app.post("/api/classes/{class_id}/sessions")
    def create_session_api(request: Request, class_id: int, payload: CreateSessionPayload):
        leader = _require_leader(request)
        _check_csrf_header(request)
        cls = _require_owned_class(leader, class_id)
        if not payload.session_date.strip():
            raise HTTPException(status_code=400, detail="Session date is required")
        sess = db.create_session(class_id=cls.id, session_date=payload.session_date, title=payload.title)
        return {
            "id": sess.id,
            "class_id": sess.class_id,
            "session_date": sess.session_date,
            "title": sess.title,
        }

    @app.get("/api/sessions/{session_id}/roster")
    def session_roster_api(request: Request, session_id: int):
        leader = _require_leader(request)
        sess, cls = _require_owned_session(leader, session_id)
        roster = db.get_session_roster_status(sess.id)
        present_count = sum(1 for r in roster if r.status == "Present")
        return {
            "session_id": sess.id,
            "present_count": present_count,
            "total_count": len(roster),
            "roster": [
                {
                    "student_db_id": r.student_db_id,
                    "student_id": r.student_id_code,
                    "full_name": r.full_name,
                    "status": r.status,
                    "confidence": round(r.confidence * 100.0, 1) if r.confidence is not None else None,
                    "marked_at": r.marked_at,
                    "method": r.method,
                }
                for r in roster
            ],
        }

    @app.post("/api/sessions/{session_id}/manual")
    def manual_attendance_api(request: Request, session_id: int, payload: ManualStatusPayload):
        leader = _require_leader(request)
        _check_csrf_header(request)
        sess, cls = _require_owned_session(leader, session_id)
        student = db.get_student(payload.student_db_id)
        if student is None or student.class_id != cls.id:
            raise HTTPException(status_code=404, detail="Student not in this class")
        try:
            db.set_manual_status(session_id=sess.id, student_db_id=student.id, status=payload.status)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "status": payload.status}

    @app.post("/api/sessions/{session_id}/frame")
    async def scan_frame_fallback(request: Request, session_id: int, file: UploadFile = File(...)):
        leader = _require_leader(request)
        _check_csrf_header(request)
        sess, cls = _require_owned_session(leader, session_id)
        raw = await file.read()
        frame = decode_jpeg_bytes(raw)
        del raw
        if frame is None:
            return {"status": "scanning", "hint": "Invalid camera frame"}
        state = scanner.create_scan_state(class_id=cls.id, session_id=sess.id)
        # Single-frame HTTP fallback commits immediately if score passes threshold
        orig_frames = cfg.scan_confirm_frames
        try:
            result = await asyncio.to_thread(scanner.process_scan_frame, state, frame)
            if result.get("status") == "confirming" and orig_frames > 1:
                result = await asyncio.to_thread(scanner.process_scan_frame, state, frame)
            roster = db.get_session_roster_status(sess.id)
            result["present_count"] = sum(1 for r in roster if r.status == "Present")
            result["total_count"] = len(roster)
        finally:
            del frame
        return result

    @app.websocket("/ws/scan/{session_id}")
    async def scan_ws(websocket: WebSocket, session_id: int):
        leader = auth_service.resolve_leader_from_token(websocket.cookies.get(cfg.session_cookie_name))
        if leader is None:
            await websocket.close(code=4401)
            return
        sess = db.get_session(session_id)
        if sess is None:
            await websocket.close(code=4404)
            return
        cls = db.get_class_by_id(sess.class_id)
        if cls is None or cls.leader_id != leader.id:
            await websocket.close(code=4403)
            return

        await websocket.accept()
        state = scanner.create_scan_state(class_id=cls.id, session_id=sess.id)
        total_students = len(db.list_students(cls.id))
        try:
            while True:
                msg = await websocket.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                raw = msg.get("bytes")
                if raw is None:
                    continue
                frame = decode_jpeg_bytes(raw)
                del raw
                if frame is None:
                    await websocket.send_json({"status": "scanning", "hint": "Unreadable camera frame"})
                    continue
                try:
                    result = await asyncio.to_thread(scanner.process_scan_frame, state, frame)
                finally:
                    del frame
                roster = db.get_session_roster_status(sess.id)
                result["present_count"] = sum(1 for r in roster if r.status == "Present")
                result["total_count"] = total_students
                await websocket.send_json(result)
        except WebSocketDisconnect:
            pass

    # --- Excel Exports ---

    @app.get("/api/sessions/{session_id}/export.xlsx")
    def export_session_endpoint(request: Request, session_id: int):
        leader = _require_leader(request)
        sess, cls = _require_owned_session(leader, session_id)
        xlsx_bytes = export_session_xlsx(db, class_info=cls, leader=leader, session=sess)
        fname = f"{_safe_filename(cls.class_name)}_{sess.session_date}.xlsx"
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    @app.get("/api/classes/{class_id}/export.xlsx")
    def export_class_endpoint(request: Request, class_id: int):
        leader = _require_leader(request)
        cls = _require_owned_class(leader, class_id)
        xlsx_bytes = export_class_matrix_xlsx(db, class_info=cls, leader=leader)
        fname = f"{_safe_filename(cls.class_name)}_matrix.xlsx"
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    return app
