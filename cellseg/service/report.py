"""리포트 내보내기 (기획서 RES-18).

필터된 검사 결과를 HTML(결함 crop 썸네일 포함)·CSV로 내보낸다.
일/주간 자동 리포트는 이 생성기를 cron/스케줄러에 연결한다.
"""
from __future__ import annotations

import base64
import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from .db import InspectionDB


def _crop_thumbnail_b64(image: np.ndarray, bbox, pad: int = 12,
                        max_size: int = 96) -> str:
    y0, x0, y1, x1 = bbox
    h, w = image.shape
    y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
    y1, x1 = min(h, y1 + pad), min(w, x1 + pad)
    crop = image[y0:y1, x0:x1]
    im = Image.fromarray(crop)
    im.thumbnail((max_size, max_size), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def export_csv(db: InspectionDB, out_path: str | Path, *,
               verdict: str | None = None, lot: str | None = None,
               limit: int = 10000) -> int:
    """검사 결과 CSV 내보내기. 반환: 행 수."""
    rows = db.search_inspections(verdict=verdict, lot=lot, limit=limit)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8-sig") as f:  # Excel 호환 BOM
        writer = csv.writer(f)
        writer.writerow(["inspection_id", "image_id", "verdict",
                         "effective_verdict", "model_version", "rule_version",
                         "fail_safe", "num_defects", "defect_classes",
                         "latency_total_ms", "created_at"])
        for r in rows:
            insts = db.conn.execute(
                "SELECT class FROM defect_instances WHERE inspection_id=?",
                (r["id"],)).fetchall()
            lat = json.loads(r["latency_ms_breakdown"] or "{}")
            writer.writerow([
                r["id"], r["image_id"], r["verdict"],
                db.effective_verdict(r["id"]),
                r["model_version_id"], r["rule_version_id"], r["fail_safe"],
                len(insts), ";".join(sorted({i[0] for i in insts})),
                round(lat.get("total", 0), 1), r["created_at"]])
    return len(rows)


def export_html(db: InspectionDB, out_path: str | Path, *,
                images: dict[str, np.ndarray] | None = None,
                verdict: str | None = None, lot: str | None = None,
                limit: int = 200, title: str = "검사 리포트") -> int:
    """HTML 리포트: 판정 요약 + 결함 Pareto + 인스턴스 crop 썸네일 (RES-18).

    images: {image_id: ndarray} — 제공되면 결함부 crop 썸네일을 인라인 포함.
    """
    rows = db.search_inspections(verdict=verdict, lot=lot, limit=limit)
    stats = db.statistics()
    generated = datetime.now(timezone.utc).isoformat()

    parts = [f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>{title}</title>
<style>
 body{{font-family:system-ui,'Noto Sans KR',sans-serif;margin:24px;color:#1c2733}}
 table{{border-collapse:collapse;width:100%;font-size:13px;margin:12px 0}}
 td,th{{border:1px solid #d8dee6;padding:5px 8px;text-align:left}}
 th{{background:#f0f3f7}}
 .OK{{color:#1d8f4e;font-weight:700}} .NG{{color:#c0392b;font-weight:700}}
 .RECHECK{{color:#b9770e;font-weight:700}}
 img{{image-rendering:pixelated;border:1px solid #ccc;vertical-align:middle}}
 h2{{font-size:16px;margin-top:24px}}
</style></head><body>
<h1>{title}</h1>
<p>생성: {generated} · 대상 {len(rows)}건 (필터 verdict={verdict or '전체'}, lot={lot or '전체'})</p>
<h2>판정 분포</h2><table><tr>"""]
    for k, v in stats["verdicts"].items():
        parts.append(f"<th class='{k}'>{k}</th>")
    parts.append("</tr><tr>")
    for v in stats["verdicts"].values():
        parts.append(f"<td>{v}</td>")
    parts.append("</tr></table>")

    parts.append("<h2>결함 유형 Pareto</h2><table><tr><th>클래스</th><th>건수</th></tr>")
    for cls, n in stats["defect_pareto"]:
        parts.append(f"<tr><td>{cls}</td><td>{n}</td></tr>")
    parts.append("</table>")

    parts.append("<h2>검사 상세</h2><table><tr><th>ID</th><th>이미지</th>"
                 "<th>판정</th><th>결함 (crop)</th><th>레이턴시</th><th>시각</th></tr>")
    for r in rows:
        insts = db.conn.execute(
            "SELECT * FROM defect_instances WHERE inspection_id=?"
            " ORDER BY area_px DESC LIMIT 8", (r["id"],)).fetchall()
        cells = []
        for d in insts:
            label = f"{d['class']}({d['area_px']}px)"
            if images and r["image_id"] in images and not d["structural"]:
                bbox = json.loads(d["bbox"])
                b64 = _crop_thumbnail_b64(images[r["image_id"]], bbox)
                cells.append(f"<span>{label}<br>"
                             f"<img src='data:image/png;base64,{b64}'></span>")
            else:
                cells.append(label)
        lat = json.loads(r["latency_ms_breakdown"] or "{}")
        eff = db.effective_verdict(r["id"])
        v_html = (f"<span class='{r['verdict']}'>{r['verdict']}</span>"
                  + (f" → <span class='{eff}'>{eff}</span> (override)"
                     if eff != r["verdict"] else ""))
        parts.append(
            f"<tr><td>{r['id']}</td><td>{r['image_id']}</td><td>{v_html}</td>"
            f"<td>{' '.join(cells) or '—'}</td>"
            f"<td>{round(lat.get('total', 0), 1)}ms</td>"
            f"<td>{r['created_at']}</td></tr>")
    parts.append("</table></body></html>")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(parts), encoding="utf-8")
    return len(rows)
