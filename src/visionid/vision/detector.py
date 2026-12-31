"""YuNet face detection and Stage-1 quality/framing verification."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from visionid.config import AppSettings
from visionid.vision.pose import PoseEstimate, estimate_pose


@dataclass(frozen=True)
class FaceCandidate:
    """Validated face detection plus quality and pose metrics."""

    raw_detection: np.ndarray
    bbox: tuple[int, int, int, int]
    score: float
    sharpness: float
    brightness: float
    pose: PoseEstimate
    quality_ok: bool
    reject_reason: str | None = None


@dataclass(frozen=True)
class FrameAnalysis:
    """Result of Stage-1 detection on a single transient frame."""

    face_count: int
    candidate: FaceCandidate | None
    reject_reason: str | None


class FaceDetector:
    """Thread-safe OpenCV YuNet face detector with Stage-1 quality gates."""

    def __init__(self, model_path: Path, settings: AppSettings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._detector = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (320, 320),
            settings.det_score_threshold,
            settings.det_nms_threshold,
            10,
        )

    def detect_raw(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Run YuNet on a BGR image and return an (N, 15) float32 array."""
        h, w = frame_bgr.shape[:2]
        with self._lock:
            self._detector.setInputSize((w, h))
            _, faces = self._detector.detect(frame_bgr)
        if faces is None:
            return np.empty((0, 15), dtype=np.float32)
        return faces

    def analyze_single_face(
        self,
        frame_bgr: np.ndarray,
        *,
        require_center: bool = True,
        baseline: tuple[float, float] | tuple[float, float, float] | None = None,
        target_pose: str | None = None,
    ) -> FrameAnalysis:
        """Enforce single-face presence, framing, sharpness, exposure, and pose estimation."""
        if frame_bgr is None or frame_bgr.size == 0:
            return FrameAnalysis(face_count=0, candidate=None, reject_reason="Empty camera frame")

        faces = self.detect_raw(frame_bgr)
        count = int(faces.shape[0])
        if count == 0:
            return FrameAnalysis(face_count=0, candidate=None, reject_reason="No face detected — position your face in the frame")
        if count > 1:
            return FrameAnalysis(face_count=count, candidate=None, reject_reason="Multiple faces detected — only one person may be in frame")

        return self._evaluate_detection(
            frame_bgr,
            faces[0],
            face_count=1,
            require_center=require_center,
            baseline=baseline,
            target_pose=target_pose,
        )

    def analyze_scan_face(self, frame_bgr: np.ndarray) -> FrameAnalysis:
        """Evaluate primary foreground face during attendance scanning.

        Permits tiny distant background faces, but rejects multiple competing foreground faces.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return FrameAnalysis(face_count=0, candidate=None, reject_reason="Empty camera frame")

        faces = self.detect_raw(frame_bgr)
        count = int(faces.shape[0])
        if count == 0:
            return FrameAnalysis(face_count=0, candidate=None, reject_reason="Point camera at student's face")

        areas = faces[:, 2] * faces[:, 3]
        order = np.argsort(-areas)
        primary = faces[int(order[0])]
        if count > 1:
            second_area = float(areas[int(order[1])])
            if second_area >= 0.50 * float(areas[int(order[0])]):
                return FrameAnalysis(
                    face_count=count,
                    candidate=None,
                    reject_reason="Multiple close faces — scan one student at a time",
                )

        return self._evaluate_detection(frame_bgr, primary, face_count=count, require_center=False)

    def _evaluate_detection(
        self,
        frame_bgr: np.ndarray,
        det: np.ndarray,
        *,
        face_count: int,
        require_center: bool,
        baseline: tuple[float, float] | tuple[float, float, float] | None = None,
        target_pose: str | None = None,
    ) -> FrameAnalysis:
        """Validate quality metrics and pose on a chosen YuNet detection row."""
        frame_h, frame_w = frame_bgr.shape[:2]
        x, y, w, h = (int(round(v)) for v in det[0:4])
        score = float(det[14])

        # Clamp crop safely inside frame bounds while verifying face isn't clipped at border
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(frame_w, x + w)
        y2 = min(frame_h, y + h)
        if x1 >= x2 or y1 >= y2:
            return FrameAnalysis(face_count=face_count, candidate=None, reject_reason="Face is out of bounds")

        clipped_margin = (x < -12) or (y < -12) or (x + w > frame_w + 12) or (y + h > frame_h + 12)
        pose = estimate_pose(det, frame_bgr.shape, self._settings, baseline=baseline, target_pose=target_pose)

        crop = frame_bgr[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(gray.mean())

        landmarks = det[4:14].reshape(5, 2)
        landmarks_in_bounds = bool(
            np.all(landmarks[:, 0] >= 0)
            and np.all(landmarks[:, 0] <= frame_w)
            and np.all(landmarks[:, 1] >= 0)
            and np.all(landmarks[:, 1] <= frame_h)
        )

        area_ratio = (w * h) / max(float(frame_w * frame_h), 1.0)
        reject_reason: str | None = None
        if score < self._settings.det_score_threshold:
            reject_reason = "Face unclear — face the camera cleanly"
        elif clipped_margin or not landmarks_in_bounds:
            reject_reason = "Keep your full face inside the frame"
        elif min(w, h) < self._settings.min_face_size_px or area_ratio < self._settings.min_face_area_ratio:
            reject_reason = "Move slightly closer to the camera"
        elif area_ratio > self._settings.max_face_area_ratio:
            reject_reason = "Move slightly back from the camera"
        elif require_center and not pose.centered:
            reject_reason = "Center your face inside the circle"
        elif brightness < self._settings.min_brightness:
            reject_reason = "Too dark — move to brighter lighting"
        elif brightness > self._settings.max_brightness:
            reject_reason = "Too bright / overexposed — reduce backlight"
        elif sharpness < self._settings.min_laplacian_var:
            reject_reason = "Image blurry — hold steady for a moment"

        candidate = FaceCandidate(
            raw_detection=det,
            bbox=(x, y, w, h),
            score=score,
            sharpness=sharpness,
            brightness=brightness,
            pose=pose,
            quality_ok=(reject_reason is None),
            reject_reason=reject_reason,
        )
        return FrameAnalysis(face_count=face_count, candidate=candidate, reject_reason=reject_reason)
