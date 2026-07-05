"""구조화 로깅/감사 추적 (기획서 SYS-03).

- JSON Lines 구조화 로그: 판정·룰변경·모델전환·라벨수정·override 전건 기록
- 레벨별 파일 분리와 보존기간은 운영 로테이션(logrotate/cron)에 위임하고,
  이 모듈은 스키마 일관성과 조회를 담당한다.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

AUDIT_EVENTS = {
    "inspection",        # 판정
    "rule_change",       # 룰 변경
    "model_transition",  # 모델 전환/승격/롤백
    "label_edit",        # 라벨 수정
    "override",          # 수동 재판정
    "auth",              # 키 발급/폐기
}


class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, event: str, actor: str, detail: dict[str, Any],
              level: str = "info") -> dict:
        if event not in AUDIT_EVENTS:
            raise ValueError(f"알 수 없는 감사 이벤트: {event}")
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": level,
            "event": event,
            "actor": actor,
            **detail,
        }
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        return record

    def query(self, event: str | None = None, actor: str | None = None,
              limit: int = 200) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if event and rec.get("event") != event:
                continue
            if actor and rec.get("actor") != actor:
                continue
            out.append(rec)
        return out[-limit:]
