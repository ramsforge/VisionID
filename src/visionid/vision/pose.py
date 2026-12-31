"""5-point facial landmark geometry for FaceID-style multi-angle capture guidance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from visionid.config import AppSettings

PoseLabel = Literal["front", "left", "right", "up", "down", "transitional"]
POSE_LABELS: tuple[str, ...] = ("front", "left", "right", "up", "down")


@dataclass(frozen=True)
class PoseEstimate:
    """Estimated head pose and framing quality from YuNet 5-point landmarks."""

    pose_label: PoseLabel
    yaw_ratio: float
    pitch_ratio: float
    pitch_eye: float
    center_offset_x: float
    center_offset_y: float
    centered: bool
    hint: str


def estimate_pose(
    detection: np.ndarray,
    frame_shape: tuple[int, ...],
    settings: AppSettings,
    *,
    baseline: tuple[float, float] | tuple[float, float, float] | None = None,
    target_pose: str | None = None,
) -> PoseEstimate:
    """Classify head pose (front/left/right/up/down) from a YuNet 15-element row.

    Uses both `pitch_ratio = (nose_y - eye_y) / (mouth_y - eye_y)` and
    `pitch_eye = (nose_y - eye_y) / eye_span`. Because `eye_span` stays nearly
    constant during head pitch (whereas `mouth_y - eye_y` foreshortens on chin-up),
    `pitch_eye` reliably detects comfortable 10-20 degree chin-up movement.
    """
    frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
    x, y, w, h = (float(v) for v in detection[0:4])
    x_re, y_re = float(detection[4]), float(detection[5])
    x_le, y_le = float(detection[6]), float(detection[7])
    x_nt, y_nt = float(detection[8]), float(detection[9])
    x_rcm, y_rcm = float(detection[10]), float(detection[11])
    x_lcm, y_lcm = float(detection[12]), float(detection[13])

    face_cx = (x + w * 0.5) / max(frame_w, 1)
    face_cy = (y + h * 0.5) / max(frame_h, 1)
    offset_x = float(face_cx - 0.5)
    offset_y = float(face_cy - 0.5)
    centered = bool(
        abs(offset_x) <= settings.center_tolerance
        and abs(offset_y) <= settings.center_tolerance
    )

    eye_mid_x = 0.5 * (x_re + x_le)
    eye_mid_y = 0.5 * (y_re + y_le)
    mouth_mid_y = 0.5 * (y_rcm + y_lcm)

    eye_span = max(abs(x_le - x_re), 1.0)
    eye_mouth_span = max(mouth_mid_y - eye_mid_y, 1.0)

    yaw_ratio = float((x_nt - eye_mid_x) / eye_span)
    pitch_ratio = float((y_nt - eye_mid_y) / eye_mouth_span)
    pitch_eye = float((y_nt - eye_mid_y) / eye_span)

    if not centered:
        return PoseEstimate(
            pose_label="transitional",
            yaw_ratio=yaw_ratio,
            pitch_ratio=pitch_ratio,
            pitch_eye=pitch_eye,
            center_offset_x=offset_x,
            center_offset_y=offset_y,
            centered=False,
            hint="Center your face inside the circle",
        )

    if baseline is None:
        base_yaw, base_pitch, base_pitch_eye = 0.0, 0.56, 0.58
    elif len(baseline) == 2:
        base_yaw, base_pitch = baseline
        base_pitch_eye = 0.58
    else:
        base_yaw, base_pitch, base_pitch_eye = baseline

    dyaw = yaw_ratio - base_yaw
    dpitch = pitch_ratio - base_pitch
    dpitch_eye = pitch_eye - base_pitch_eye

    if target_pose == "front" and abs(yaw_ratio) <= 0.16 and 0.43 <= pitch_ratio <= 0.72:
        label: PoseLabel = "front"
        hint = "Hold steady looking straight"
    elif target_pose == "left" and (dyaw >= 0.11 or yaw_ratio >= 0.15):
        label = "left"
        hint = "Left angle captured"
    elif target_pose == "right" and (dyaw <= -0.11 or yaw_ratio <= -0.15):
        label = "right"
        hint = "Right angle captured"
    elif target_pose == "up" and abs(dyaw) <= 0.22 and (
        dpitch_eye <= -0.07 or dpitch <= -0.05 or pitch_ratio <= 0.45 or pitch_eye <= 0.44
    ):
        label = "up"
        hint = "Up angle captured"
    elif target_pose == "down" and abs(dyaw) <= 0.22 and (
        dpitch_eye >= 0.08 or dpitch >= 0.07 or pitch_ratio >= 0.67
    ):
        label = "down"
        hint = "Down angle captured"
    elif yaw_ratio >= 0.16 and abs(pitch_ratio - base_pitch) <= 0.24:
        label = "left"
        hint = "Left angle captured"
    elif yaw_ratio <= -0.16 and abs(pitch_ratio - base_pitch) <= 0.24:
        label = "right"
        hint = "Right angle captured"
    elif pitch_ratio <= 0.43 and abs(yaw_ratio) <= 0.24:
        label = "up"
        hint = "Up angle captured"
    elif pitch_ratio >= 0.68 and abs(yaw_ratio) <= 0.24:
        label = "down"
        hint = "Down angle captured"
    elif abs(yaw_ratio) <= 0.14 and 0.44 <= pitch_ratio <= 0.67:
        label = "front"
        hint = "Hold steady looking straight"
    else:
        label = "transitional"
        hint = "Slowly move into the requested angle"

    return PoseEstimate(
        pose_label=label,
        yaw_ratio=yaw_ratio,
        pitch_ratio=pitch_ratio,
        pitch_eye=pitch_eye,
        center_offset_x=offset_x,
        center_offset_y=offset_y,
        centered=centered,
        hint=hint,
    )
