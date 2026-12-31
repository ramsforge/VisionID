<div align="center">

# VisionID

> **Privacy-first, web-hosted facial recognition classroom attendance system.**  
> **Zero Image Storage • 5-Angle FaceID Enrollment • YuNet + SFace 128-D Matching • Encrypted SQLite + Excel Export**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20WebSockets-009688?style=flat-square&logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/Vision-OpenCV%20YuNet%20%2B%20SFace-5c3ee8?style=flat-square&logo=opencv&logoColor=white)
![Privacy](https://img.shields.io/badge/Images%20Stored-0%20(RAM--Only)-2ea043?style=flat-square)

</div>

---

## Overview

**VisionID** is a self-hosted web application designed for smartphone and laptop browsers over HTTPS (`https://visionid.ramesseshub.site`). A class leader creates courses, distributes a QR / public enrollment link to classmates, and scans attendance in person on a phone or webcam.

Unlike traditional attendance tools that archive raw mugshots, **VisionID never stores any student photos, video frames, or thumbnails anywhere**. Camera frames exist strictly in volatile server RAM during inference and are immediately freed once geometric checks pass and a **Fernet-encrypted 128-D SFace embedding** is computed.

---

## Key Capabilities

### Class Leader Portal & Access Control
- **Invite-Gated Account Creation:** Leaders register with a username, password (`argon2-cffi`), and server-configured signup code (`VISIONID_LEADER_SIGNUP_CODE`).
- **Course Management:** Create isolated classes with course name, code, professor name, and semester metadata.
- **Shareable QR Enrollment Links:** Each class generates a revocable public URL (`/enroll/{token}`) and QR code so students enroll directly from their own phones with zero leader login required.

### FaceID-Style Multi-Angle Self-Enrollment
- **Guided 5-Pose Capture:** Students enter their name and Student ID, then complete a 5-segment circular capture ring (`Front` baseline followed by randomized `Left`, `Right`, `Up`, `Down` challenges).
- **Foreshortening-Invariant Pitch Tracking:** Combines mouth-to-eye ratios (`pitch_ratio`) with eye-span-normalized nose elevation (`pitch_eye = (nose_y - eye_y) / eye_span`) anchored to the student's frontal pose, preventing chin-up tracking stalls on handheld smartphone cameras.
- **Instant Profile Activation:** Once all 5 stages pass verification, the student appears immediately on the class roster with `0` stored photos.

### Live Attendance Scanning & Reporting
- **Pass-Around Mobile Scanner:** Real-time binary JPEG streaming over WebSockets (`/ws/scan/{session_id}`) with automatic HTTPS `POST` fallback, camera switching, and audio/visual confirmation.
- **Present / Absent Roster & Override:** Every date-stamped session records timestamped matches (`Present`) and allows manual leader overrides (`Present` / `Absent`) inside the slide-up drawer.
- **Formatted `.xlsx` Export:** Generates per-session sheets and full semester attendance matrices (`Present` / `Absent` color-coded cells plus attendance percentages) in memory via `OpenPyXL`.

---

## Computer Vision & Verification Pipeline

```text
Browser Camera (HTTPS getUserMedia, 480x480 JPEG)
   │
   ▼  Binary WebSocket (/ws/enroll, /ws/scan) or HTTPS POST fallback
Volatile Server RAM Frame Buffer (cv2.imdecode -> freed immediately)
   ├── Stage 1 · YuNet Detection & Quality Gates
   │     ├── Face count check (N = 1 for enrollment; foreground isolation for scan)
   │     ├── Confidence >= 0.78 | Bounding box >= 70 px | Area ratio 0.018–0.78
   │     ├── Reticle centering (|dx|, |dy| <= 0.36)
   │     └── Mean luma [28, 235] & Laplacian focus variance >= 18.0
   ├── Stage 2 · 5-Landmark Pose Geometry
   │     ├── yaw_ratio = (nose_x - eye_mid_x) / eye_span
   │     └── pitch_eye = (nose_y - eye_mid_y) / eye_span (relative to frontal baseline)
   ├── Stage 3 · Anti-Freeze Check
   │     └── 24x24 grayscale frame delta (MAE >= 1.0 across captures)
   └── Stage 4–5 · SFace 128-D Hypersphere Matching
         ├── 5-point alignCrop (112x112) -> L2-normalized 128-D vector
         ├── Enrollment coherence: cos(e_angle, e_front) >= 0.38
         ├── Duplicate face guard: max cos(c_new, c_existing) < 0.45
         └── Scan recognition: top-1 cos >= 0.42, margin (S1 - S2) >= 0.05, 2 consecutive frames
   │
   ▼  ZERO-IMAGE PRIVACY BOUNDARY (no pixels cross this line)
SQLite (WAL Mode) + Fernet AES Encryption
   └── Encrypted 128-D vectors (5 angles + centroid), class rosters, & attendance logs
```

---

## Privacy & Security Guarantees

- **Zero Image Retention:** SQLite tables contain zero image, frame, blob, or thumbnail columns (`students`, `student_embeddings`, `attendance_sessions`, `attendance_records`, `leaders`, `classes`). No media-serving routes exist anywhere in the application.
- **Encrypted Embeddings at Rest:** All 128-D float32 vectors are encrypted with symmetric **Fernet AES** (`VISIONID_EMBEDDING_KEY` or HMAC-derived key) prior to SQLite insertion.
- **Session & Request Hardening:** `Argon2id` password hashing, `ItsDangerous` signed `HttpOnly` / `SameSite=Lax` cookies, CSRF double-submit header checks on state-changing leader requests, and strict class-ownership enforcement.

---

## Repository Structure

```text
VisionID/
├── src/visionid/
│   ├── config.py                  # Environment settings & CV verification thresholds
│   ├── models_manager.py          # OpenCV Zoo ONNX downloader & SHA-256 verifier
│   ├── vision/
│   │   ├── detector.py            # YuNet detector & Stage-1 photometric/framing gates
│   │   ├── pose.py                # 5-landmark yaw/pitch_eye geometry estimation
│   │   └── recognizer.py          # SFace 128-D extraction & margin-aware cosine search
│   ├── services/
│   │   ├── auth.py                # Argon2id leader auth & signed session cookies
│   │   ├── enrollment.py          # 5-stage volatile enrollment session state machine
│   │   └── attendance.py          # Streak-confirmed scanning & debounce service
│   ├── storage/
│   │   ├── database.py            # SQLite WAL schema & Fernet embedding persistence
│   │   └── excel_exporter.py      # OpenPyXL session & semester matrix .xlsx generator
│   └── web/
│       ├── app.py                 # FastAPI HTTP + WebSocket routes
│       ├── static/                # Linear Slate CSS & client capture JS (enroll.js, scan.js)
│       └── templates/             # Jinja2 views (auth, dashboard, class_detail, enroll, scan)
├── models/                        # ONNX weights cache (auto-downloaded & SHA-256 verified)
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── run.py
```

---

## Quick Start

### Prerequisites
- **Python:** 3.11+ (tested with Python 3.12 in Docker and Python 3.14 on Windows)
- **HTTPS (for remote phones):** Mobile browsers require HTTPS (`getUserMedia()`) on non-localhost origins.

### 1. Local Development
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
python run.py
```
Open `http://127.0.0.1:8000` in your browser. On first startup, `models_manager.py` automatically downloads and SHA-256-verifies `face_detection_yunet_2023mar.onnx` (~227 KB) and `face_recognition_sface_2021dec.onnx` (~36.9 MB) into `models/`.

### 2. Docker Deployment
Copy `.env.example` to `.env`, set strong secrets, and launch:
```bash
cp .env.example .env
docker compose up -d --build
```

#### Environment Variables
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `VISIONID_SECRET_KEY` | dev placeholder | Signing key for cookies & CSRF tokens (must change in production) |
| `VISIONID_LEADER_SIGNUP_CODE` | `RAMESSES-LEADER-2026` | Required invite code for creating a new class leader account |
| `VISIONID_EMBEDDING_KEY` | derived from secret | Optional dedicated secret for Fernet AES embedding encryption |
| `VISIONID_DATA_DIR` | `./data` (`/data` in Docker) | Persistent SQLite database directory |
| `VISIONID_MODELS_DIR` | `./models` (`/app/models`) | Directory for verified YuNet & SFace ONNX weights |
| `VISIONID_SECURE_COOKIES` | `true` | Enforce `Secure` session cookies over HTTPS (`false` for local HTTP dev) |
| `VISIONID_BASE_URL` | `https://visionid.ramesseshub.site` | Canonical origin used for QR codes & origin validation |
