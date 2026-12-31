"""Class leader authentication, Argon2id hashing, signup code verification, and signed cookies."""

from __future__ import annotations

import hmac
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from visionid.config import AppSettings
from visionid.storage.database import Database, LeaderRecord


class AuthError(ValueError):
    """Raised when registration or login validation fails."""


class AuthService:
    """Manages leader credentials, signup code verification, and signed session cookies."""

    def __init__(self, db: Database, settings: AppSettings) -> None:
        self._db = db
        self._settings = settings
        self._hasher = PasswordHasher()
        self._serializer = URLSafeTimedSerializer(settings.secret_key, salt="visionid-leader-session")

    def verify_signup_code(self, provided_code: str) -> bool:
        """Constant-time check against configured VISIONID_LEADER_SIGNUP_CODE."""
        expected = self._settings.leader_signup_code.strip()
        candidate = (provided_code or "").strip()
        if not expected:
            return False
        return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))

    def register_leader(
        self,
        *,
        username: str,
        email: str,
        full_name: str,
        password: str,
        signup_code: str,
    ) -> LeaderRecord:
        """Validate signup code and inputs, hash password, and create leader account."""
        if not self.verify_signup_code(signup_code):
            raise AuthError("Invalid class leader sign-up code.")

        clean_user = username.strip()
        clean_email = email.strip().lower()
        clean_name = full_name.strip()
        if len(clean_user) < 3:
            raise AuthError("Username must be at least 3 characters.")
        if "@" not in clean_email or "." not in clean_email:
            raise AuthError("Enter a valid email address.")
        if len(clean_name) < 2:
            raise AuthError("Enter your full name.")
        if len(password) < 8:
            raise AuthError("Password must be at least 8 characters.")

        if self._db.get_leader_by_login(clean_user) or self._db.get_leader_by_login(clean_email):
            raise AuthError("A class leader account with that username or email already exists.")

        pw_hash = self._hasher.hash(password)
        return self._db.create_leader(
            username=clean_user,
            email=clean_email,
            full_name=clean_name,
            password_hash=pw_hash,
        )

    def authenticate(self, identifier: str, password: str) -> LeaderRecord | None:
        """Verify username/email + password and transparently rehash if needed."""
        leader = self._db.get_leader_by_login(identifier)
        if leader is None:
            return None
        try:
            self._hasher.verify(leader.password_hash, password)
        except VerifyMismatchError:
            return None
        return leader

    def issue_session_token(self, leader_id: int) -> str:
        """Create a signed session cookie value for a leader ID."""
        return self._serializer.dumps({"lid": leader_id})

    def resolve_leader_from_token(self, token: str | None) -> LeaderRecord | None:
        """Decode and validate a signed session cookie, returning the active leader or None."""
        if not token:
            return None
        try:
            data = self._serializer.loads(token, max_age=self._settings.session_max_age_seconds)
        except (BadSignature, SignatureExpired):
            return None
        leader_id = data.get("lid")
        if not isinstance(leader_id, int):
            return None
        return self._db.get_leader_by_id(leader_id)
