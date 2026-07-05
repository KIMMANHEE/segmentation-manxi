"""검사 결과 영속화 — SQLite (기획서 14.2 DB 스키마 초안).

프로덕션에서는 PostgreSQL로 교체 가능한 얇은 저장 계층. 판정·결함 인스턴스·
리뷰 태그(미검/과검, RES-14)를 기록하고 복합 필터 검색(RES-13)을 지원한다.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id TEXT PRIMARY KEY, path TEXT, line TEXT, lot TEXT, cell_id TEXT,
    captured_at TEXT, w INTEGER, h INTEGER, bit INTEGER, status TEXT DEFAULT 'ok'
);
CREATE TABLE IF NOT EXISTS inspections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id TEXT, model_version_id TEXT, rule_version_id INTEGER,
    verdict TEXT, fail_safe INTEGER DEFAULT 0,
    latency_ms_breakdown TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS defect_instances (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id INTEGER REFERENCES inspections(id),
    roi TEXT, class TEXT, area_px INTEGER, bbox TEXT, score REAL,
    structural INTEGER DEFAULT 0,
    review_tag TEXT, crop_path TEXT
);
CREATE TABLE IF NOT EXISTS rules_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    version INTEGER, table_json TEXT, author TEXT,
    active_from TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_insp_image ON inspections(image_id);
CREATE INDEX IF NOT EXISTS idx_insp_verdict ON inspections(verdict);
CREATE INDEX IF NOT EXISTS idx_def_class ON defect_instances(class);
"""


class InspectionDB:
    def __init__(self, path: str | Path = ":memory:"):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)

    def close(self) -> None:
        self.conn.close()

    # --- images (IMG-06) ---
    def upsert_image(self, image_id: str, path: str = "", meta: dict | None = None,
                     w: int = 0, h: int = 0, bit: int = 8) -> None:
        meta = meta or {}
        self.conn.execute(
            "INSERT OR REPLACE INTO images (id, path, line, lot, cell_id, captured_at, w, h, bit)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (image_id, path, meta.get("line"), meta.get("lot"), meta.get("cell_id"),
             meta.get("captured_at"), w, h, bit))
        self.conn.commit()

    # --- inspections (INF-08) ---
    def record_inspection(self, result) -> int:
        """InspectionResult 기록. 반환: inspection id."""
        cur = self.conn.execute(
            "INSERT INTO inspections (image_id, model_version_id, rule_version_id,"
            " verdict, fail_safe, latency_ms_breakdown) VALUES (?,?,?,?,?,?)",
            (result.image_id, result.model_version, result.rule_version,
             result.verdict, int(result.fail_safe),
             json.dumps(result.latency_ms, default=float)))
        insp_id = cur.lastrowid
        rows = [(insp_id, i.roi, i.defect_class, i.area_px,
                 json.dumps(i.bbox), i.score_max, int(i.structural))
                for i in result.instances]
        if result.structural:
            rows += [(insp_id, "tab", name, 0, "[]", 1.0, 1)
                     for name in result.structural.defects]
        self.conn.executemany(
            "INSERT INTO defect_instances (inspection_id, roi, class, area_px, bbox,"
            " score, structural) VALUES (?,?,?,?,?,?,?)", rows)
        self.conn.commit()
        return insp_id

    def tag_instance(self, instance_id: int, review_tag: str) -> None:
        """미검/과검 태깅 (RES-14): tp | fp | fn | reclass."""
        if review_tag not in ("tp", "fp", "fn", "reclass"):
            raise ValueError("review_tag는 tp|fp|fn|reclass 중 하나")
        self.conn.execute("UPDATE defect_instances SET review_tag=? WHERE id=?",
                          (review_tag, instance_id))
        self.conn.commit()

    def review_queue(self) -> list[dict]:
        """fp/fn 태깅분 → 라벨링 큐 (LBL-09)."""
        rows = self.conn.execute(
            "SELECT d.*, i.image_id FROM defect_instances d"
            " JOIN inspections i ON d.inspection_id = i.id"
            " WHERE d.review_tag IN ('fp','fn','reclass') ORDER BY d.id DESC").fetchall()
        return [dict(r) for r in rows]

    # --- 검색/통계 (RES-13, RES-02) ---
    def search_inspections(self, verdict: str | None = None, lot: str | None = None,
                           defect_class: str | None = None, limit: int = 100) -> list[dict]:
        q = ("SELECT DISTINCT i.* FROM inspections i"
             " LEFT JOIN images im ON i.image_id = im.id"
             " LEFT JOIN defect_instances d ON d.inspection_id = i.id WHERE 1=1")
        args: list = []
        if verdict:
            q += " AND i.verdict = ?"; args.append(verdict)
        if lot:
            q += " AND im.lot = ?"; args.append(lot)
        if defect_class:
            q += " AND d.class = ?"; args.append(defect_class)
        q += " ORDER BY i.id DESC LIMIT ?"; args.append(limit)
        return [dict(r) for r in self.conn.execute(q, args).fetchall()]

    def statistics(self) -> dict:
        verdicts = dict(self.conn.execute(
            "SELECT verdict, COUNT(*) FROM inspections GROUP BY verdict").fetchall())
        pareto = self.conn.execute(
            "SELECT class, COUNT(*) as n FROM defect_instances"
            " GROUP BY class ORDER BY n DESC").fetchall()
        lat = self.conn.execute(
            "SELECT latency_ms_breakdown FROM inspections"
            " ORDER BY id DESC LIMIT 1000").fetchall()
        totals = sorted(json.loads(r[0]).get("total", 0) for r in lat if r[0])
        return {
            "verdicts": verdicts,
            "defect_pareto": [tuple(r) for r in pareto],
            "latency_p99_ms": totals[int(len(totals) * 0.99)] if totals else None,
            "num_inspections": sum(verdicts.values()),
        }

    # --- rules (INF-06 버전 관리) ---
    def save_rule_version(self, version: int, table: dict, author: str) -> None:
        self.conn.execute(
            "INSERT INTO rules_versions (version, table_json, author) VALUES (?,?,?)",
            (version, json.dumps(table, ensure_ascii=False), author))
        self.conn.commit()

    def latest_inspection_of_image(self, image_id: str) -> dict | None:
        """리뷰 뷰어용: 최신 검사 + 결함 인스턴스 목록 (RES-12)."""
        row = self.conn.execute(
            "SELECT * FROM inspections WHERE image_id=? ORDER BY id DESC LIMIT 1",
            (image_id,)).fetchone()
        if row is None:
            return None
        insp = dict(row)
        rows = self.conn.execute(
            "SELECT * FROM defect_instances WHERE inspection_id=? ORDER BY area_px DESC",
            (insp["id"],)).fetchall()
        insp["instances"] = [dict(r) for r in rows]
        return insp

    # --- 재현 추론용 조회 (INF-12) ---
    def get_inspection(self, inspection_id: int) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM inspections WHERE id=?", (inspection_id,)).fetchone()
        return dict(row) if row else None

    def get_rule_version(self, version: int) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM rules_versions WHERE version=? ORDER BY id DESC LIMIT 1",
            (version,)).fetchone()
        return dict(row) if row else None
