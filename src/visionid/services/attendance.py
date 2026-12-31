"""Class-scoped live attendance scanning with temporal confirmation and debouncing."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from visionid.config import AppSettings
from visionid.storage.database import Database
from visionid.vision.detector import FaceDetector
from visionid.vision.recognizer import FaceRecognizer, GalleryEntry


@dataclass
class ScanBufferState:
    """Volatile per-connection temporal buffer for confirming consecutive matching frames."""

    class_id: int
    session_id: int
    gallery: list[GalleryEntry]
    streak_student_id: int | None = None
    streak_count: int = 0
    recent_marks: dict[int, float] = field(default_factory=dict)


class AttendanceScanner:
    """Processes transient leader camera frames and logs Present attendance into SQLite."""

    def __init__(
        self,
        db: Database,
        detector: FaceDetector,
        recognizer: FaceRecognizer,
        settings: AppSettings,
    ) -> None:
        self._db = db
        self._detector = detector
        self._recognizer = recognizer
        self._settings = settings

    def create_scan_state(self, *, class_id: int, session_id: int) -> ScanBufferState:
        """Load encrypted embeddings for this single class into memory for fast scanning."""
        gallery = self._db.load_class_gallery(class_id)
        return ScanBufferState(class_id=class_id, session_id=session_id, gallery=gallery)

    def process_scan_frame(self, state: ScanBufferState, frame_bgr: np.ndarray) -> dict:
        """Analyze one transient camera frame against the active class gallery."""
        if not state.gallery:
            return {"status": "idle", "hint": "No enrolled students in this class yet"}

        analysis = self._detector.analyze_scan_face(frame_bgr)
        if analysis.candidate is None or not analysis.candidate.quality_ok:
            state.streak_student_id = None
            state.streak_count = 0
            return {
                "status": "scanning",
                "hint": analysis.reject_reason or "Point camera at student's face",
            }

        emb = self._recognizer.extract_embedding(frame_bgr, analysis.candidate.raw_detection)
        match = self._recognizer.match_gallery(
            emb,
            state.gallery,
            threshold=self._settings.scan_match_threshold,
            ambiguity_margin=self._settings.scan_ambiguity_margin,
        )
        if not match.matched or match.student_db_id is None:
            state.streak_student_id = None
            state.streak_count = 0
            return {
                "status": "unknown",
                "hint": match.reason if match.reason != "Face not recognized" else "Face not recognized in this class",
                "score": round(match.score, 3),
            }

        sid = match.student_db_id
        now = time.monotonic()

        # Debounce right after marking so handing the phone around feels crisp & non-spammy
        last_seen = state.recent_marks.get(sid)
        if last_seen is not None and (now - last_seen) < self._settings.scan_debounce_seconds:
            return {
                "status": "already_marked",
                "student_db_id": sid,
                "student_id": match.student_id_code,
                "full_name": match.full_name,
                "confidence": round(match.score * 100.0, 1),
                "hint": f"{match.full_name} already marked Present — next student",
            }

        if state.streak_student_id == sid:
            state.streak_count += 1
        else:
            state.streak_student_id = sid
            state.streak_count = 1

        if state.streak_count < self._settings.scan_confirm_frames:
            return {
                "status": "confirming",
                "student_id": match.student_id_code,
                "full_name": match.full_name,
                "progress": state.streak_count / self._settings.scan_confirm_frames,
                "hint": f"Confirming {match.full_name} ({state.streak_count}/{self._settings.scan_confirm_frames})...",
            }

        newly_marked, marked_at = self._db.mark_present(
            session_id=state.session_id,
            student_db_id=sid,
            confidence=match.score,
            method="face_scan",
        )
        state.recent_marks[sid] = now
        state.streak_student_id = None
        state.streak_count = 0

        return {
            "status": "marked_present" if newly_marked else "already_marked",
            "newly_marked": newly_marked,
            "student_db_id": sid,
            "student_id": match.student_id_code,
            "full_name": match.full_name,
            "confidence": round(match.score * 100.0, 1),
            "marked_at": marked_at,
            "hint": (
                f"{match.full_name} ({match.student_id_code}) marked Present"
                if newly_marked
                else f"{match.full_name} already marked Present today"
            ),
        }
