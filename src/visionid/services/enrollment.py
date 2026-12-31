"""5-stage FaceID-style student capture verification with zero image persistence."""

from __future__ import annotations

import hashlib
import logging
import secrets
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from visionid.config import AppSettings
from visionid.storage.database import Database, StudentRecord
from visionid.vision.detector import FaceDetector
from visionid.vision.recognizer import FaceRecognizer, average_embeddings, cosine_similarity

logger = logging.getLogger("visionid.enroll")

POSE_INSTRUCTIONS: dict[str, str] = {
    "front": "Look straight inside the circle",
    "left": "Slowly turn slightly LEFT",
    "right": "Slowly turn slightly RIGHT",
    "up": "Tilt your chin slightly UP",
    "down": "Tilt your chin slightly DOWN",
}


def decode_jpeg_bytes(frame_bytes: bytes) -> np.ndarray | None:
    """Decode incoming compressed JPEG/PNG bytes strictly in RAM."""
    if not frame_bytes or len(frame_bytes) > 5 * 1024 * 1024:
        return None
    buf = np.frombuffer(frame_bytes, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _frame_signature(frame_bgr: np.ndarray) -> np.ndarray:
    """Compute a transient 24x24 grayscale signature in RAM to detect frozen/identical frames."""
    return cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (24, 24), interpolation=cv2.INTER_AREA)


def _is_frozen_duplicate(sig: np.ndarray, prev_sigs: list[np.ndarray]) -> bool:
    for prev in prev_sigs:
        diff = float(np.abs(sig.astype(np.int16) - prev.astype(np.int16)).mean())
        if diff < 1.0:
            return True
    return False


@dataclass
class EnrollmentSession:
    """Volatile in-memory state for one active student FaceID capture flow."""

    session_key: str
    class_id: int
    student_id_code: str
    full_name: str
    pose_sequence: list[str]
    created_at: float = field(default_factory=time.monotonic)
    current_index: int = 0
    embeddings: dict[str, np.ndarray] = field(default_factory=dict)
    frame_sigs: list[np.ndarray] = field(default_factory=list)
    front_baseline: tuple[float, float, float] | None = None
    last_capture_at: float = 0.0
    completed_student: StudentRecord | None = None

    @property
    def target_pose(self) -> str | None:
        if self.current_index >= len(self.pose_sequence):
            return None
        return self.pose_sequence[self.current_index]

    @property
    def captured_poses(self) -> list[str]:
        return list(self.embeddings.keys())


class EnrollmentManager:
    """Coordinates Stage 1-5 enrollment verification without storing any images."""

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
        self._sessions: dict[str, EnrollmentSession] = {}

    def start_session(
        self,
        *,
        token: str,
        student_id_code: str,
        full_name: str,
        randomize_order: bool = True,
    ) -> EnrollmentSession:
        """Validate class link and Student ID uniqueness, then issue randomized 5-angle sequence."""
        self._prune_expired()
        cls = self._db.get_class_by_token(token)
        if cls is None:
            raise ValueError("Invalid enrollment link.")
        if not cls.enroll_open:
            raise ValueError("Enrollment for this class is currently closed by the class leader.")

        clean_id = student_id_code.strip()
        clean_name = full_name.strip()
        if len(clean_id) < 1 or len(clean_id) > 64:
            raise ValueError("Please enter a valid Student ID.")
        if len(clean_name) < 2 or len(clean_name) > 120:
            raise ValueError("Please enter your full name.")
        if self._db.student_id_exists(cls.id, clean_id):
            raise ValueError("This Student ID is already enrolled. Ask your class leader to reset it if needed.")

        angles = ["left", "right", "up", "down"]
        if randomize_order:
            rng = secrets.SystemRandom()
            rng.shuffle(angles)
        sequence = ["front", *angles]

        sess = EnrollmentSession(
            session_key=secrets.token_urlsafe(16),
            class_id=cls.id,
            student_id_code=clean_id,
            full_name=clean_name,
            pose_sequence=sequence,
        )
        self._sessions[sess.session_key] = sess
        return sess

    def get_session(self, session_key: str) -> EnrollmentSession | None:
        self._prune_expired()
        return self._sessions.get(session_key)

    def drop_session(self, session_key: str) -> None:
        sess = self._sessions.pop(session_key, None)
        if sess is not None:
            sess.embeddings.clear()
            sess.frame_sigs.clear()

    def process_frame(self, session_key: str, frame_bgr: np.ndarray) -> dict:
        """Run Stage 1-5 checks on a transient RAM frame and immediately discard pixel data."""
        sess = self.get_session(session_key)
        if sess is None:
            return {"status": "error", "message": "Enrollment session expired. Please restart."}
        if sess.completed_student is not None:
            return {
                "status": "completed",
                "message": "Profile already verified and activated.",
                "captured_poses": sess.captured_poses,
                "pose_sequence": sess.pose_sequence,
                "student": {
                    "student_id": sess.completed_student.student_id_code,
                    "full_name": sess.completed_student.full_name,
                    "verified_angles": sess.completed_student.verified_angles,
                },
            }

        target_pose = sess.target_pose
        assert target_pose is not None

        t0 = time.perf_counter()
        # Stage 1: Single face, sharpness, exposure, centering
        analysis = self._detector.analyze_single_face(
            frame_bgr,
            require_center=True,
            baseline=sess.front_baseline,
            target_pose=target_pose,
        )
        if analysis.candidate is None or not analysis.candidate.quality_ok:
            logger.info(
                "enroll frame rejected key=%s shape=%s target=%s reason=%s ms=%.1f",
                session_key[:6],
                frame_bgr.shape[:2],
                target_pose,
                analysis.reject_reason,
                (time.perf_counter() - t0) * 1000.0,
            )
            return {
                "status": "guiding",
                "target_pose": target_pose,
                "instruction": POSE_INSTRUCTIONS[target_pose],
                "hint": analysis.reject_reason or "Position face inside the circle",
                "detected_pose": analysis.candidate.pose.pose_label if analysis.candidate else None,
                "captured_poses": sess.captured_poses,
                "pose_sequence": sess.pose_sequence,
                "progress": len(sess.captured_poses) / len(sess.pose_sequence),
                "face_centered": bool(analysis.candidate and analysis.candidate.pose.centered),
            }

        cand = analysis.candidate
        detected_pose = cand.pose.pose_label

        # Stage 2: Requested pose match + anti-static-photo variation check
        if detected_pose != target_pose:
            logger.info(
                "enroll pose guiding key=%s target=%s got=%s yaw=%.3f pitch=%.3f peye=%.3f sharp=%.1f ms=%.1f",
                session_key[:6],
                target_pose,
                detected_pose,
                cand.pose.yaw_ratio,
                cand.pose.pitch_ratio,
                cand.pose.pitch_eye,
                cand.sharpness,
                (time.perf_counter() - t0) * 1000.0,
            )
            return {
                "status": "guiding",
                "target_pose": target_pose,
                "instruction": POSE_INSTRUCTIONS[target_pose],
                "hint": POSE_INSTRUCTIONS[target_pose],
                "detected_pose": detected_pose,
                "captured_poses": sess.captured_poses,
                "pose_sequence": sess.pose_sequence,
                "progress": len(sess.captured_poses) / len(sess.pose_sequence),
                "face_centered": cand.pose.centered,
            }

        frame_sig = _frame_signature(frame_bgr)
        if _is_frozen_duplicate(frame_sig, sess.frame_sigs):
            return {
                "status": "guiding",
                "target_pose": target_pose,
                "instruction": POSE_INSTRUCTIONS[target_pose],
                "hint": "Move your head naturally into the requested angle",
                "detected_pose": detected_pose,
                "captured_poses": sess.captured_poses,
                "pose_sequence": sess.pose_sequence,
                "progress": len(sess.captured_poses) / len(sess.pose_sequence),
                "face_centered": True,
            }

        # Extract normalized 128-D feature vector (still strictly in RAM; image no longer needed)
        embedding = self._recognizer.extract_embedding(frame_bgr, cand.raw_detection)

        # Stage 3: Intra-session cross-angle identity coherence check
        anchor = sess.embeddings.get("front")
        if anchor is not None:
            sim = cosine_similarity(anchor, embedding)
            if sim < self._settings.intra_session_cosine_threshold:
                sess.embeddings.clear()
                sess.frame_sigs.clear()
                sess.front_baseline = None
                sess.current_index = 0
                return {
                    "status": "reset",
                    "target_pose": sess.pose_sequence[0],
                    "instruction": POSE_INSTRUCTIONS[sess.pose_sequence[0]],
                    "hint": "Face mismatch detected mid-capture — restarting verification",
                    "captured_poses": [],
                    "pose_sequence": sess.pose_sequence,
                    "progress": 0.0,
                    "face_centered": False,
                }

        if target_pose == "front":
            sess.front_baseline = (cand.pose.yaw_ratio, cand.pose.pitch_ratio, cand.pose.pitch_eye)
        sess.embeddings[target_pose] = embedding
        sess.frame_sigs.append(frame_sig)
        sess.current_index += 1
        sess.last_capture_at = time.monotonic()
        logger.info(
            "enroll angle captured key=%s angle=%s yaw=%.3f pitch=%.3f peye=%.3f sharp=%.1f ms=%.1f",
            session_key[:6],
            target_pose,
            cand.pose.yaw_ratio,
            cand.pose.pitch_ratio,
            cand.pose.pitch_eye,
            cand.sharpness,
            (time.perf_counter() - t0) * 1000.0,
        )

        # Check if all 5 poses are captured -> Stage 4 final guards & SQLite commit
        if sess.current_index >= len(sess.pose_sequence):
            return self._finalize_enrollment(sess)

        next_pose = sess.target_pose
        assert next_pose is not None
        return {
            "status": "angle_captured",
            "captured_angle": target_pose,
            "target_pose": next_pose,
            "instruction": POSE_INSTRUCTIONS[next_pose],
            "hint": f"Great! Now {POSE_INSTRUCTIONS[next_pose].lower()}",
            "detected_pose": detected_pose,
            "captured_poses": sess.captured_poses,
            "pose_sequence": sess.pose_sequence,
            "progress": len(sess.captured_poses) / len(sess.pose_sequence),
            "face_centered": True,
        }

    def _finalize_enrollment(self, sess: EnrollmentSession) -> dict:
        if self._db.student_id_exists(sess.class_id, sess.student_id_code):
            self.drop_session(sess.session_key)
            return {"status": "error", "message": "This Student ID was just enrolled. Ask your class leader for help."}

        centroid = average_embeddings(list(sess.embeddings.values()))
        gallery = self._db.load_class_gallery(sess.class_id)
        dup_match = self._recognizer.match_gallery(
            centroid,
            gallery,
            threshold=self._settings.duplicate_face_threshold,
            ambiguity_margin=0.0,
        )
        if dup_match.matched:
            self.drop_session(sess.session_key)
            return {
                "status": "error",
                "message": "Your face is already enrolled in this class under another Student ID.",
            }

        student = self._db.register_student(
            class_id=sess.class_id,
            student_id_code=sess.student_id_code,
            full_name=sess.full_name,
            embeddings_by_pose=dict(sess.embeddings),
            centroid=centroid,
        )
        sess.completed_student = student
        captured = list(sess.embeddings.keys())
        # Purge biometric vectors & frame signatures from volatile session cache immediately
        sess.embeddings.clear()
        sess.frame_sigs.clear()
        return {
            "status": "completed",
            "message": "Face verified and profile activated.",
            "captured_poses": captured,
            "pose_sequence": sess.pose_sequence,
            "progress": 1.0,
            "student": {
                "student_id": student.student_id_code,
                "full_name": student.full_name,
                "verified_angles": student.verified_angles,
                "enrolled_at": student.enrolled_at,
            },
        }

    def _prune_expired(self) -> None:
        now = time.monotonic()
        expired = [
            key
            for key, sess in self._sessions.items()
            if (now - sess.created_at) > self._settings.enroll_session_timeout_seconds
        ]
        for key in expired:
            self.drop_session(key)
