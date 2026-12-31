"""Local development entrypoint for VisionID."""

from __future__ import annotations

import os
import uvicorn


def main() -> None:
    os.environ.setdefault("VISIONID_SECURE_COOKIES", "false")
    uvicorn.run(
        "visionid.web.app:create_app",
        factory=True,
        host=os.environ.get("VISIONID_HOST", "127.0.0.1"),
        port=int(os.environ.get("VISIONID_PORT", "8000")),
        reload=False,
    )


if __name__ == "__main__":
    main()
