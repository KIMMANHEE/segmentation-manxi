"""임계값(룰) 프로파일 (기획서 INF-07).

동일 모델에 대해 라인/제품별 threshold·룰 프로파일을 저장·전환한다.
프로파일 = 이름이 붙은 RuleTable. 전환은 룰 엔진 즉시 적용(재로드 불필요)과
동일한 경로를 쓰며, 전환 이력이 감사 로그에 남는다.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from .rules import Rule, RuleEngine, RuleTable


class RuleProfileStore:
    """디렉터리 기반 프로파일 저장소: {name}.yaml 파일 하나가 프로파일 하나."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, name: str, table: RuleTable, *, line: str | None = None,
             product: str | None = None) -> Path:
        path = self.root / f"{name}.yaml"
        payload = {
            "profile": {"name": name, "line": line, "product": product},
            **table.to_dict(),
        }
        # Rule dataclass의 shape dict 등 그대로 직렬화
        path.write_text(yaml.safe_dump(json.loads(json.dumps(payload)),
                                       allow_unicode=True, sort_keys=False),
                        encoding="utf-8")
        return path

    def load(self, name: str) -> RuleTable:
        path = self.root / f"{name}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"프로파일 없음: {name}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return RuleTable(
            version=int(raw.get("version", 1)),
            rules=[Rule(**r) for r in raw["rules"]],
            default_verdict=raw.get("default_verdict", "OK"),
            fail_safe_verdict=raw.get("fail_safe_verdict", "RECHECK"),
        )

    def list_profiles(self) -> list[dict]:
        out = []
        for p in sorted(self.root.glob("*.yaml")):
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
            meta = raw.get("profile", {})
            out.append({"name": meta.get("name", p.stem),
                        "line": meta.get("line"), "product": meta.get("product"),
                        "version": raw.get("version")})
        return out

    def activate(self, name: str, engine: RuleEngine, author: str) -> RuleTable:
        """프로파일 전환: 룰 엔진에 즉시 적용 + 감사 이력."""
        table = self.load(name)
        engine.update_table(table, author=author, reason=f"프로파일 전환: {name}")
        return table
