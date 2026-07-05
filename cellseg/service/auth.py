"""역할 기반 권한 (기획서 SYS-07).

역할: 운영자(viewer — 조회/알람), 엔지니어(engineer — 라벨/학습/배치),
관리자(admin — 룰/배포/승인). API key 헤더(X-API-Key) 기반의 얇은 구현으로,
프로덕션에서는 사내 SSO/OIDC로 교체하는 확장점이다(인터페이스 동일).
"""
from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass
from pathlib import Path

ROLE_LEVELS = {"viewer": 0, "engineer": 1, "admin": 2}


@dataclass(frozen=True)
class User:
    username: str
    role: str

    def can(self, required_role: str) -> bool:
        return ROLE_LEVELS[self.role] >= ROLE_LEVELS[required_role]


class ApiKeyStore:
    """API key → 사용자/역할 매핑. 파일 영속(JSON, 키는 해시 저장)."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self._keys: dict[str, dict] = {}  # sha256(key) -> {username, role}
        if self.path and self.path.exists():
            self._keys = json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._keys, indent=2), encoding="utf-8")

    @staticmethod
    def _hash(key: str) -> str:
        return hashlib.sha256(key.encode()).hexdigest()

    def issue(self, username: str, role: str) -> str:
        """새 API key 발급 (원문은 1회만 반환, 저장은 해시)."""
        if role not in ROLE_LEVELS:
            raise ValueError(f"알 수 없는 역할: {role} (viewer|engineer|admin)")
        key = secrets.token_urlsafe(24)
        self._keys[self._hash(key)] = {"username": username, "role": role}
        self._save()
        return key

    def revoke(self, username: str) -> int:
        before = len(self._keys)
        self._keys = {h: v for h, v in self._keys.items()
                      if v["username"] != username}
        self._save()
        return before - len(self._keys)

    def authenticate(self, key: str | None) -> User | None:
        if not key:
            return None
        rec = self._keys.get(self._hash(key))
        return User(rec["username"], rec["role"]) if rec else None


def make_role_guard(store: ApiKeyStore, open_mode: bool = False):
    """FastAPI 의존성 팩토리: require("admin") 형태로 사용.

    open_mode=True(기본 개발/데모)면 키 없이 admin으로 통과시킨다 —
    운영 배포 시 open_mode=False + 키 발급이 필수.
    """
    from fastapi import Header, HTTPException

    def require(required_role: str):
        def dep(x_api_key: str | None = Header(default=None)) -> User:
            if open_mode and x_api_key is None:
                return User("dev", "admin")
            user = store.authenticate(x_api_key)
            if user is None:
                raise HTTPException(401, "유효하지 않은 API key")
            if not user.can(required_role):
                raise HTTPException(403, f"권한 부족: {required_role} 필요 (현재 {user.role})")
            return user
        return dep

    return require
