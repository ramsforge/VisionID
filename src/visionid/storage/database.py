"""Privacy-first SQLite persistence with encrypted biometric embeddings and zero image storage."""

from __future__ import annotations

import secrets
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np
from cryptography.fernet import Fernet

from visionid.vision.recognizer import GalleryEntry, l2_normalize


def utcnow_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class LeaderRecord:
    id: int
    username: str
    email: str
    full_name: str
    password_hash: str
    created_at: str


@dataclass(frozen=True)
class ClassRecord:
    id: int
    leader_id: int
    class_name: str
    course_code: str
    professor_name: str
    section: str
    enroll_token: str
    enroll_open: bool
    created_at: str
    student_count: int = 0
    session_count: int = 0


@dataclass(frozen=True)
class StudentRecord:
    id: int
    class_id: int
    student_id_code: str
    full_name: str
    verified_angles: int
    enrolled_at: str


@dataclass(frozen=True)
class AttendanceSessionRecord:
    id: int
    class_id: int
    session_date: str
    title: str
    created_at: str
    present_count: int = 0


@dataclass(frozen=True)
class SessionAttendanceRow:
    student_db_id: int
    student_id_code: str
    full_name: str
    status: str  # "Present" or "Absent"
    confidence: float | None
    marked_at: str | None
    method: str | None


class Database:
    """Thread-safe SQLite repository storing leaders, classes, encrypted embeddings, and attendance."""

    def __init__(self, db_path: Path, embedding_fernet_key: bytes) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._fernet = Fernet(embedding_fernet_key)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self._db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS leaders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    full_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS classes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    leader_id INTEGER NOT NULL REFERENCES leaders(id) ON DELETE CASCADE,
                    class_name TEXT NOT NULL,
                    course_code TEXT NOT NULL DEFAULT '',
                    professor_name TEXT NOT NULL,
                    section TEXT NOT NULL DEFAULT '',
                    enroll_token TEXT NOT NULL UNIQUE,
                    enroll_open INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS students (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    class_id INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
                    student_id_code TEXT NOT NULL COLLATE NOCASE,
                    full_name TEXT NOT NULL,
                    verified_angles INTEGER NOT NULL,
                    enrolled_at TEXT NOT NULL,
                    UNIQUE(class_id, student_id_code)
                );

                CREATE TABLE IF NOT EXISTS student_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
                    pose_label TEXT NOT NULL,
                    embedding_enc BLOB NOT NULL
                );

                CREATE TABLE IF NOT EXISTS attendance_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    class_id INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
                    session_date TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS attendance_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL REFERENCES attendance_sessions(id) ON DELETE CASCADE,
                    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
                    status TEXT NOT NULL DEFAULT 'Present',
                    confidence REAL,
                    marked_at TEXT NOT NULL,
                    method TEXT NOT NULL,
                    UNIQUE(session_id, student_id)
                );

                CREATE INDEX IF NOT EXISTS idx_classes_leader ON classes(leader_id);
                CREATE INDEX IF NOT EXISTS idx_students_class ON students(class_id);
                CREATE INDEX IF NOT EXISTS idx_embeddings_student ON student_embeddings(student_id);
                CREATE INDEX IF NOT EXISTS idx_sessions_class ON attendance_sessions(class_id, session_date);
                CREATE INDEX IF NOT EXISTS idx_records_session ON attendance_records(session_id);
                """
            )

    def _encrypt_embedding(self, vec: np.ndarray) -> bytes:
        raw = l2_normalize(vec).astype(np.float32).tobytes()
        return self._fernet.encrypt(raw)

    def _decrypt_embedding(self, blob: bytes) -> np.ndarray:
        raw = self._fernet.decrypt(blob)
        return np.frombuffer(raw, dtype=np.float32).copy()

    # --- Leaders ---

    def create_leader(self, *, username: str, email: str, full_name: str, password_hash: str) -> LeaderRecord:
        now = utcnow_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO leaders (username, email, full_name, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (username.strip(), email.strip().lower(), full_name.strip(), password_hash, now),
            )
            row = conn.execute("SELECT * FROM leaders WHERE id = ?", (cur.lastrowid,)).fetchone()
        return LeaderRecord(**dict(row))

    def get_leader_by_login(self, identifier: str) -> LeaderRecord | None:
        clean = identifier.strip()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM leaders WHERE username = ? OR email = ?",
                (clean, clean.lower()),
            ).fetchone()
        return LeaderRecord(**dict(row)) if row else None

    def get_leader_by_id(self, leader_id: int) -> LeaderRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM leaders WHERE id = ?", (leader_id,)).fetchone()
        return LeaderRecord(**dict(row)) if row else None

    # --- Classes ---

    def create_class(
        self,
        *,
        leader_id: int,
        class_name: str,
        course_code: str,
        professor_name: str,
        section: str = "",
    ) -> ClassRecord:
        now = utcnow_iso()
        token = secrets.token_urlsafe(16)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO classes (leader_id, class_name, course_code, professor_name, section, enroll_token, enroll_open, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    leader_id,
                    class_name.strip(),
                    course_code.strip(),
                    professor_name.strip(),
                    section.strip(),
                    token,
                    now,
                ),
            )
            cid = int(cur.lastrowid)
        created = self.get_class_by_id(cid)
        assert created is not None
        return created

    def list_classes_for_leader(self, leader_id: int) -> list[ClassRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*,
                    (SELECT COUNT(*) FROM students s WHERE s.class_id = c.id) AS student_count,
                    (SELECT COUNT(*) FROM attendance_sessions a WHERE a.class_id = c.id) AS session_count
                FROM classes c
                WHERE c.leader_id = ?
                ORDER BY c.id DESC
                """,
                (leader_id,),
            ).fetchall()
        return [
            ClassRecord(
                id=r["id"],
                leader_id=r["leader_id"],
                class_name=r["class_name"],
                course_code=r["course_code"],
                professor_name=r["professor_name"],
                section=r["section"],
                enroll_token=r["enroll_token"],
                enroll_open=bool(r["enroll_open"]),
                created_at=r["created_at"],
                student_count=r["student_count"],
                session_count=r["session_count"],
            )
            for r in rows
        ]

    def get_class_by_id(self, class_id: int) -> ClassRecord | None:
        with self._connect() as conn:
            r = conn.execute(
                """
                SELECT c.*,
                    (SELECT COUNT(*) FROM students s WHERE s.class_id = c.id) AS student_count,
                    (SELECT COUNT(*) FROM attendance_sessions a WHERE a.class_id = c.id) AS session_count
                FROM classes c WHERE c.id = ?
                """,
                (class_id,),
            ).fetchone()
        if not r:
            return None
        return ClassRecord(
            id=r["id"],
            leader_id=r["leader_id"],
            class_name=r["class_name"],
            course_code=r["course_code"],
            professor_name=r["professor_name"],
            section=r["section"],
            enroll_token=r["enroll_token"],
            enroll_open=bool(r["enroll_open"]),
            created_at=r["created_at"],
            student_count=r["student_count"],
            session_count=r["session_count"],
        )

    def get_class_by_token(self, token: str) -> ClassRecord | None:
        with self._connect() as conn:
            r = conn.execute(
                """
                SELECT c.*,
                    (SELECT COUNT(*) FROM students s WHERE s.class_id = c.id) AS student_count,
                    (SELECT COUNT(*) FROM attendance_sessions a WHERE a.class_id = c.id) AS session_count
                FROM classes c WHERE c.enroll_token = ?
                """,
                (token.strip(),),
            ).fetchone()
        if not r:
            return None
        return ClassRecord(
            id=r["id"],
            leader_id=r["leader_id"],
            class_name=r["class_name"],
            course_code=r["course_code"],
            professor_name=r["professor_name"],
            section=r["section"],
            enroll_token=r["enroll_token"],
            enroll_open=bool(r["enroll_open"]),
            created_at=r["created_at"],
            student_count=r["student_count"],
            session_count=r["session_count"],
        )

    def update_class_invite(
        self,
        class_id: int,
        *,
        enroll_open: bool | None = None,
        regenerate_token: bool = False,
    ) -> ClassRecord | None:
        with self._connect() as conn:
            if enroll_open is not None:
                conn.execute("UPDATE classes SET enroll_open = ? WHERE id = ?", (1 if enroll_open else 0, class_id))
            if regenerate_token:
                conn.execute("UPDATE classes SET enroll_token = ? WHERE id = ?", (secrets.token_urlsafe(16), class_id))
        return self.get_class_by_id(class_id)

    def delete_class(self, class_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM classes WHERE id = ?", (class_id,))

    # --- Students & Biometric Embeddings (Zero Images) ---

    def student_id_exists(self, class_id: int, student_id_code: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM students WHERE class_id = ? AND student_id_code = ?",
                (class_id, student_id_code.strip()),
            ).fetchone()
        return row is not None

    def register_student(
        self,
        *,
        class_id: int,
        student_id_code: str,
        full_name: str,
        embeddings_by_pose: dict[str, np.ndarray],
        centroid: np.ndarray,
    ) -> StudentRecord:
        now = utcnow_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO students (class_id, student_id_code, full_name, verified_angles, enrolled_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    class_id,
                    student_id_code.strip(),
                    full_name.strip(),
                    len(embeddings_by_pose),
                    now,
                ),
            )
            sid = int(cur.lastrowid)
            rows = [
                (sid, pose, self._encrypt_embedding(vec))
                for pose, vec in embeddings_by_pose.items()
            ]
            rows.append((sid, "centroid", self._encrypt_embedding(centroid)))
            conn.executemany(
                "INSERT INTO student_embeddings (student_id, pose_label, embedding_enc) VALUES (?, ?, ?)",
                rows,
            )
            created = conn.execute("SELECT * FROM students WHERE id = ?", (sid,)).fetchone()
        return StudentRecord(**dict(created))

    def list_students(self, class_id: int) -> list[StudentRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM students WHERE class_id = ? ORDER BY student_id_code ASC, full_name ASC",
                (class_id,),
            ).fetchall()
        return [StudentRecord(**dict(r)) for r in rows]

    def get_student(self, student_db_id: int) -> StudentRecord | None:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM students WHERE id = ?", (student_db_id,)).fetchone()
        return StudentRecord(**dict(r)) if r else None

    def delete_student(self, student_db_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM students WHERE id = ?", (student_db_id,))

    def load_class_gallery(self, class_id: int) -> list[GalleryEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.id AS student_db_id, s.student_id_code, s.full_name, e.pose_label, e.embedding_enc
                FROM student_embeddings e
                JOIN students s ON s.id = e.student_id
                WHERE s.class_id = ?
                """,
                (class_id,),
            ).fetchall()
        return [
            GalleryEntry(
                student_db_id=r["student_db_id"],
                student_id_code=r["student_id_code"],
                full_name=r["full_name"],
                pose_label=r["pose_label"],
                embedding=self._decrypt_embedding(r["embedding_enc"]),
            )
            for r in rows
        ]

    # --- Attendance Sessions & Records (Present / Absent) ---

    def create_session(self, *, class_id: int, session_date: str, title: str = "") -> AttendanceSessionRecord:
        now = utcnow_iso()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO attendance_sessions (class_id, session_date, title, created_at) VALUES (?, ?, ?, ?)",
                (class_id, session_date.strip(), title.strip(), now),
            )
            sid = int(cur.lastrowid)
        sess = self.get_session(sid)
        assert sess is not None
        return sess

    def get_session(self, session_id: int) -> AttendanceSessionRecord | None:
        with self._connect() as conn:
            r = conn.execute(
                """
                SELECT a.*,
                    (SELECT COUNT(*) FROM attendance_records r WHERE r.session_id = a.id AND r.status = 'Present') AS present_count
                FROM attendance_sessions a WHERE a.id = ?
                """,
                (session_id,),
            ).fetchone()
        if not r:
            return None
        return AttendanceSessionRecord(**dict(r))

    def list_sessions(self, class_id: int) -> list[AttendanceSessionRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT a.*,
                    (SELECT COUNT(*) FROM attendance_records r WHERE r.session_id = a.id AND r.status = 'Present') AS present_count
                FROM attendance_sessions a
                WHERE a.class_id = ?
                ORDER BY a.session_date DESC, a.id DESC
                """,
                (class_id,),
            ).fetchall()
        return [AttendanceSessionRecord(**dict(r)) for r in rows]

    def mark_present(
        self,
        *,
        session_id: int,
        student_db_id: int,
        confidence: float | None,
        method: str = "face_scan",
    ) -> tuple[bool, str]:
        """Record a student as Present for the session. Returns (newly_marked, marked_at)."""
        now = utcnow_iso()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT marked_at FROM attendance_records WHERE session_id = ? AND student_id = ?",
                (session_id, student_db_id),
            ).fetchone()
            if existing:
                return False, existing["marked_at"]
            conn.execute(
                """
                INSERT INTO attendance_records (session_id, student_id, status, confidence, marked_at, method)
                VALUES (?, ?, 'Present', ?, ?, ?)
                """,
                (session_id, student_db_id, confidence, now, method),
            )
        return True, now

    def set_manual_status(self, *, session_id: int, student_db_id: int, status: str) -> None:
        """Toggle a student between Present and Absent in a session."""
        if status not in {"Present", "Absent"}:
            raise ValueError("Status must be 'Present' or 'Absent'")
        if status == "Absent":
            with self._connect() as conn:
                conn.execute(
                    "DELETE FROM attendance_records WHERE session_id = ? AND student_id = ?",
                    (session_id, student_db_id),
                )
            return
        self.mark_present(session_id=session_id, student_db_id=student_db_id, confidence=None, method="manual")

    def get_session_roster_status(self, session_id: int) -> list[SessionAttendanceRow]:
        """Return every student in the session's class with Present or Absent status."""
        sess = self.get_session(session_id)
        if sess is None:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.id AS student_db_id, s.student_id_code, s.full_name,
                       r.status, r.confidence, r.marked_at, r.method
                FROM students s
                LEFT JOIN attendance_records r
                    ON r.student_id = s.id AND r.session_id = ?
                WHERE s.class_id = ?
                ORDER BY s.student_id_code ASC, s.full_name ASC
                """,
                (session_id, sess.class_id),
            ).fetchall()
        return [
            SessionAttendanceRow(
                student_db_id=r["student_db_id"],
                student_id_code=r["student_id_code"],
                full_name=r["full_name"],
                status="Present" if r["status"] == "Present" else "Absent",
                confidence=r["confidence"],
                marked_at=r["marked_at"],
                method=r["method"],
            )
            for r in rows
        ]
