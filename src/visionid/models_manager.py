"""ONNX model downloader and SHA-256 verifier for YuNet and SFace."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    """Specification for a required OpenCV Zoo ONNX model."""

    filename: str
    url: str
    sha256: str


YUNET_SPEC = ModelSpec(
    filename="face_detection_yunet_2023mar.onnx",
    url="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
)

SFACE_SPEC = ModelSpec(
    filename="face_recognition_sface_2021dec.onnx",
    url="https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
)

ALL_MODELS = (YUNET_SPEC, SFACE_SPEC)


def file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def ensure_models(models_dir: Path) -> tuple[Path, Path]:
    """Ensure YuNet and SFace ONNX files exist locally and match SHA-256 when configured."""
    models_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for spec in ALL_MODELS:
        dest = models_dir / spec.filename
        if not dest.exists() or dest.stat().st_size == 0:
            tmp = models_dir / f".{spec.filename}.tmp"
            req = urllib.request.Request(spec.url, headers={"User-Agent": "VisionID/0.1"})
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
                while chunk := resp.read(1024 * 1024):
                    out.write(chunk)
            os.replace(tmp, dest)
        if spec.sha256:
            actual = file_sha256(dest)
            if actual.lower() != spec.sha256.lower():
                raise RuntimeError(f"Checksum mismatch for {dest.name}: {actual} != {spec.sha256}")
        paths.append(dest)
    return paths[0], paths[1]
