"""Typed configuration for VisionID loaded from environment variables."""

from __future__ import annotations

import base64
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AppSettings:
    """Application settings for VisionID."""

    secret_key: str
    leader_signup_code: str
    embedding_fernet_key: bytes
    data_dir: Path
    models_dir: Path
    secure_cookies: bool
    base_url: str
    session_cookie_name: str = "visionid_session"
    session_max_age_seconds: int = 60 * 60 * 24 * 14

    # Stage 1: YuNet & frame quality gates
    det_score_threshold: float = 0.78
    det_nms_threshold: float = 0.30
    min_face_size_px: int = 70
    min_face_area_ratio: float = 0.018
    max_face_area_ratio: float = 0.78
    center_tolerance: float = 0.36
    min_laplacian_var: float = 18.0
    min_brightness: float = 28.0
    max_brightness: float = 235.0

    # Stage 2-4: Pose & SFace embedding verification
    intra_session_cosine_threshold: float = 0.38
    duplicate_face_threshold: float = 0.45
    scan_match_threshold: float = 0.42
    scan_ambiguity_margin: float = 0.05
    scan_confirm_frames: int = 2
    scan_debounce_seconds: float = 5.0
    enroll_session_timeout_seconds: int = 300

    @classmethod
    def from_env(cls) -> "AppSettings":
        """Load settings from environment variables with safe defaults for local dev."""
        secret = os.environ.get("VISIONID_SECRET_KEY", "dev-insecure-secret-change-in-prod")
        signup_code = os.environ.get("VISIONID_LEADER_SIGNUP_CODE", "RAMESSES-LEADER-2026")
        raw_emb_key = os.environ.get("VISIONID_EMBEDDING_KEY", "").strip()
        if raw_emb_key:
            digest = hashlib.sha256(raw_emb_key.encode("utf-8")).digest()
        else:
            digest = hashlib.sha256(f"{secret}:visionid-embeddings-v1".encode("utf-8")).digest()
        fernet_key = base64.urlsafe_b64encode(digest)

        data_dir = Path(os.environ.get("VISIONID_DATA_DIR", str(PROJECT_ROOT / "data")))
        models_dir = Path(os.environ.get("VISIONID_MODELS_DIR", str(PROJECT_ROOT / "models")))
        secure_cookies = _env_bool("VISIONID_SECURE_COOKIES", True)
        base_url = os.environ.get("VISIONID_BASE_URL", "https://visionid.ramesseshub.site").rstrip("/")

        return cls(
            secret_key=secret,
            leader_signup_code=signup_code,
            embedding_fernet_key=fernet_key,
            data_dir=data_dir,
            models_dir=models_dir,
            secure_cookies=secure_cookies,
            base_url=base_url,
        )
