"""SFace 128-D embedding extraction and class-scoped cosine similarity matching."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class GalleryEntry:
    """One stored embedding vector linked to a student record."""

    student_db_id: int
    student_id_code: str
    full_name: str
    pose_label: str
    embedding: np.ndarray


@dataclass(frozen=True)
class MatchResult:
    """Outcome of matching a live face embedding against a class gallery."""

    matched: bool
    student_db_id: int | None
    student_id_code: str | None
    full_name: str | None
    score: float
    second_best_score: float
    reason: str


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return a contiguous float32 unit vector."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Cannot normalize near-zero embedding vector")
    return (arr / norm).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two embedding vectors."""
    ua = l2_normalize(a)
    ub = l2_normalize(b)
    return float(np.dot(ua, ub))


def average_embeddings(embeddings: list[np.ndarray]) -> np.ndarray:
    """Compute the L2-normalized centroid of multiple embeddings."""
    if not embeddings:
        raise ValueError("At least one embedding is required")
    stacked = np.vstack([l2_normalize(e) for e in embeddings])
    return l2_normalize(stacked.mean(axis=0))


class FaceRecognizer:
    """Thread-safe OpenCV SFace feature extractor and vectorized matcher."""

    def __init__(self, model_path: Path) -> None:
        self._lock = threading.Lock()
        self._recognizer = cv2.FaceRecognizerSF.create(str(model_path), "")

    def extract_embedding(self, frame_bgr: np.ndarray, raw_detection: np.ndarray) -> np.ndarray:
        """Align face via YuNet landmarks and extract a unit-norm 128-D float32 vector."""
        det = np.asarray(raw_detection, dtype=np.float32)
        with self._lock:
            aligned = self._recognizer.alignCrop(frame_bgr, det)
            feat = self._recognizer.feature(aligned)
        return l2_normalize(feat)

    @staticmethod
    def match_gallery(
        query_embedding: np.ndarray,
        gallery: list[GalleryEntry],
        *,
        threshold: float,
        ambiguity_margin: float,
    ) -> MatchResult:
        """Match a query embedding against all stored angle vectors of one class.

        Takes the highest similarity per distinct student, checks the match threshold,
        and enforces an ambiguity margin over the second-best distinct student.
        """
        if not gallery:
            return MatchResult(
                matched=False,
                student_db_id=None,
                student_id_code=None,
                full_name=None,
                score=0.0,
                second_best_score=0.0,
                reason="No students enrolled in this class yet",
            )

        query = l2_normalize(query_embedding)
        matrix = np.vstack([entry.embedding for entry in gallery])
        scores = matrix @ query

        best_per_student: dict[int, tuple[float, GalleryEntry]] = {}
        for idx, entry in enumerate(gallery):
            score = float(scores[idx])
            prev = best_per_student.get(entry.student_db_id)
            if prev is None or score > prev[0]:
                best_per_student[entry.student_db_id] = (score, entry)

        ranked = sorted(best_per_student.values(), key=lambda item: item[0], reverse=True)
        best_score, best_entry = ranked[0]
        second_score = ranked[1][0] if len(ranked) > 1 else -1.0

        if best_score < threshold:
            return MatchResult(
                matched=False,
                student_db_id=None,
                student_id_code=None,
                full_name=None,
                score=best_score,
                second_best_score=second_score,
                reason="Face not recognized",
            )

        if len(ranked) > 1 and (best_score - second_score) < ambiguity_margin:
            return MatchResult(
                matched=False,
                student_db_id=None,
                student_id_code=None,
                full_name=None,
                score=best_score,
                second_best_score=second_score,
                reason="Ambiguous match — hold steady and face camera",
            )

        return MatchResult(
            matched=True,
            student_db_id=best_entry.student_db_id,
            student_id_code=best_entry.student_id_code,
            full_name=best_entry.full_name,
            score=best_score,
            second_best_score=second_score,
            reason="Matched",
        )
