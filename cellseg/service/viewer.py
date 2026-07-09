"""16K 고속 리뷰 뷰어 (기획서 7.2 RES-10/11/12/15/17).

자립형(외부 CDN 없음) 캔버스 기반 딥줌 뷰어:
- 전체 보기 ↔ 1:1 픽셀 왕복 (휠 줌, 드래그 팬), 픽셀 좌표 인스펙터
- 결함 인스턴스 오버레이 토글 + 클래스 색상 범례 (RES-11)
- 결함 내비게이터: 목록 클릭 → 해당 위치 점프·자동 확대 (RES-12)
- GT 비교 채색: TP 초록 / FP 노랑 / FN 빨강 (RES-15)
- 인스턴스별 판정 근거 표시 (RES-17)
"""

VIEWER_HTML = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>CellSeg 리뷰 뷰어 — __IMAGE_ID__</title>
<style>
  :root { --bg:#111418; --card:#1b2027; --fg:#e6e9ec; --dim:#8a94a0; --accent:#4ecde6; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg);
         font-family:system-ui,'Noto Sans KR',sans-serif; display:flex; height:100vh; }
  #side { width:320px; min-width:320px; background:var(--card); padding:14px;
          overflow-y:auto; border-right:1px solid #2a313a; }
  #side h1 { font-size:15px; margin:0 0 4px; }
  #side .dim { color:var(--dim); font-size:12px; }
  #main { flex:1; position:relative; }
  canvas { display:block; width:100%; height:100%; cursor:grab; }
  #hud { position:absolute; top:10px; left:10px; background:rgba(0,0,0,.55);
         padding:6px 10px; border-radius:6px; font-size:12px; color:#cfd6dd; }
  .inst { padding:7px 9px; border-radius:6px; margin:6px 0; cursor:pointer;
          font-size:13px; background:#242b34; border-left:4px solid #4ecde6; }
  .inst:hover { background:#2c3541; }
  .inst.tp { border-color:#2ecc71; } .inst.fp { border-color:#f1c40f; }
  .inst.fn { border-color:#e74c3c; }
  .inst .meta { color:var(--dim); font-size:11px; margin-top:2px; }
  .legend span { display:inline-block; margin-right:10px; font-size:12px; }
  .dot { display:inline-block; width:9px; height:9px; border-radius:5px;
         margin-right:4px; }
  label { font-size:13px; display:block; margin:6px 0; }
  #verdict { font-size:22px; font-weight:700; margin:6px 0; }
  #rlist { width:230px; min-width:230px; background:var(--card); border-left:1px solid #2a313a;
           overflow-y:auto; padding:10px; }
  #rlist h2 { font-size:12px; color:var(--dim); text-transform:uppercase; margin:2px 0 8px; }
  #rlist .ri { padding:6px 8px; border-radius:6px; margin:4px 0; cursor:pointer; font-size:12px;
               background:#242b34; display:flex; justify-content:space-between; gap:6px; }
  #rlist .ri:hover { background:#2c3541; }
  #rlist .ri.cur { outline:2px solid var(--accent); }
  select { background:#242b34; color:var(--fg); border:1px solid #313a45; border-radius:6px;
           padding:4px; font-size:12px; }
</style>
</head>
<body>
<div id="side">
  <h1>__IMAGE_ID__</h1>
  <div class="dim">휠: 줌 · 드래그: 이동 · 더블클릭: 1:1</div>
  <div id="verdict">—</div>
  <label><input type="checkbox" id="toggle-boxes" checked> 결함 오버레이 (RES-11)</label>
  <label>표시 방식:
    <select id="ovl-mode">
      <option value="box">박스(Rect)</option>
      <option value="heat">히트맵(Heatmap)</option>
    </select>
  </label>
  <div class="legend">
    <span><i class="dot" style="background:#2ecc71"></i>TP</span>
    <span><i class="dot" style="background:#f1c40f"></i>FP</span>
    <span><i class="dot" style="background:#e74c3c"></i>FN(미검)</span>
    <span><i class="dot" style="background:#4ecde6"></i>미평가</span>
  </div>
  <label><input type="checkbox" id="toggle-roi"> ROI 영역 표시 (라벨/M1)</label>
  <div class="legend" id="roi-legend" style="display:none">
    <span><i class="dot" style="background:#4ecde6"></i>electrode</span>
    <span><i class="dot" style="background:#2ecc71"></i>insulation</span>
    <span><i class="dot" style="background:#e74c3c"></i>tab</span>
  </div>
  <h2 style="font-size:12px;color:var(--dim);text-transform:uppercase">추론 지연</h2>
  <div id="latency" class="dim" style="font-size:12px">—</div>
  <h2 style="font-size:12px;color:var(--dim);text-transform:uppercase">결함 내비게이터 (RES-12)</h2>
  <div id="instances"></div>
</div>
<div id="main">
  <canvas id="cv"></canvas>
  <div id="hud">로딩 중…</div>
</div>
<div id="rlist">
  <h2>검사한 이미지</h2>
  <div id="rlist-items"><div class="dim">불러오는 중…</div></div>
</div>
<script>
const IMAGE_ID = "__IMAGE_ID__";
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
let info = null, instances = [], gtMisses = [];
let z = 0.1, ox = 0, oy = 0;          // 화면 = 이미지좌표 * z + (ox,oy)
const cache = new Map();               // "level/x_y" -> Image
let showBoxes = true, overlayMode = 'box';
let showRoi = false, roiImg = null;
let heatImg = null, heatTried = false;   // 픽셀별 결함 히트맵(실제 모양)
function ensureHeat() {
  if (heatTried) return;
  heatTried = true;
  heatImg = new Image();
  heatImg.onload = draw;
  heatImg.onerror = () => { heatImg = null; };   // 없으면 인스턴스 원형으로 폴백
  heatImg.src = `/api/images/${IMAGE_ID}/defect_heatmap`;
}

function resize() { cv.width = cv.clientWidth; cv.height = cv.clientHeight; draw(); }
window.addEventListener('resize', resize);

function tileUrl(l, x, y) { return `/api/pyramids/${IMAGE_ID}/tile/${l}/${x}/${y}`; }
function getTile(l, x, y) {
  const k = `${l}/${x}_${y}`;
  if (cache.has(k)) return cache.get(k);
  const img = new Image();
  img.onload = draw;
  img.src = tileUrl(l, x, y);
  cache.set(k, img);
  return img;
}

function statusColor(s) {
  return {tp:'#2ecc71', fp:'#f1c40f', fn:'#e74c3c'}[s] || '#4ecde6';
}

function draw() {
  if (!info) return;
  ctx.fillStyle = '#0b0e11';
  ctx.fillRect(0, 0, cv.width, cv.height);
  // 레벨 선택: 화면픽셀당 이미지픽셀 1/z 에 가장 가까운 1/2^L
  let L = Math.max(0, Math.min(info.num_levels - 1, Math.floor(Math.log2(1 / z))));
  const lv = info.levels[L], s = z * Math.pow(2, L), t = info.tile_size;
  const x0 = Math.max(0, Math.floor((-ox) / (t * s)));
  const y0 = Math.max(0, Math.floor((-oy) / (t * s)));
  const x1 = Math.min(lv.tiles_x - 1, Math.ceil((cv.width - ox) / (t * s)));
  const y1 = Math.min(lv.tiles_y - 1, Math.ceil((cv.height - oy) / (t * s)));
  ctx.imageSmoothingEnabled = s < 1;
  for (let ty = y0; ty <= y1; ty++)
    for (let tx = x0; tx <= x1; tx++) {
      const img = getTile(L, tx, ty);
      if (img.complete && img.naturalWidth)
        ctx.drawImage(img, ox + tx * t * s, oy + ty * t * s,
                      img.naturalWidth * s, img.naturalHeight * s);
    }
  if (showRoi && roiImg && roiImg.complete && roiImg.naturalWidth) {
    ctx.imageSmoothingEnabled = false;   // ROI 마스크(저해상)를 이미지 전체로 확대
    ctx.drawImage(roiImg, ox, oy, info.width * z, info.height * z);
  }
  if (showBoxes) {
    if (overlayMode === 'heat') {
      if (heatImg && heatImg.complete && heatImg.naturalWidth) {
        ctx.imageSmoothingEnabled = true;   // 픽셀별 결함 score 히트맵(실제 모양)
        ctx.drawImage(heatImg, ox, oy, info.width * z, info.height * z);
      } else {
        drawHeat();   // 폴백: 인스턴스 원형(히트맵 미보존 시)
      }
    } else {
      for (const it of instances) drawBox(it.bbox, statusColor(it.status), it.label);
      for (const g of gtMisses) drawBox(g.bbox, '#e74c3c', 'FN ' + (g.label || ''));
    }
  }
  document.getElementById('hud').textContent =
    `zoom ${(z*100).toFixed(0)}% · level ${L} · ${info.width}×${info.height}`;
}

function jet(t) {   // 0..1 → "r,g,b" (blue→green→yellow→red)
  t = Math.max(0, Math.min(1, t));
  const r = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4*t - 3))));
  const g = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4*t - 2))));
  const b = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4*t - 1))));
  return `${r},${g},${b}`;
}
function drawHeat() {   // 결함 score 기반 히트맵(가산 글로우). bbox+score 사용
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  for (const it of instances) {
    const b = it.bbox; if (!b || b.length < 4) continue;
    const [by0, bx0, by1, bx1] = b;
    const cx = ox + ((bx0 + bx1) / 2) * z, cy = oy + ((by0 + by1) / 2) * z;
    const rad = Math.max((bx1 - bx0), (by1 - by0), 6) * z * 0.9 + 14;
    const sc = Math.max(0.2, it.score || 0.5);
    const col = jet(sc);
    const grd = ctx.createRadialGradient(cx, cy, 0, cx, cy, rad);
    grd.addColorStop(0, `rgba(${col},${(0.85 * sc).toFixed(3)})`);
    grd.addColorStop(1, `rgba(${col},0)`);
    ctx.fillStyle = grd;
    ctx.beginPath(); ctx.arc(cx, cy, rad, 0, Math.PI * 2); ctx.fill();
  }
  ctx.restore();
}

function drawBox(b, color, label) {
  const [by0, bx0, by1, bx1] = b;
  const pad = 3 / Math.max(z, 0.01);
  const x = ox + (bx0 - pad) * z, y = oy + (by0 - pad) * z;
  const w = (bx1 - bx0 + pad * 2) * z, h = (by1 - by0 + pad * 2) * z;
  ctx.strokeStyle = color; ctx.lineWidth = 2;
  ctx.strokeRect(x, y, Math.max(w, 6), Math.max(h, 6));
  if (label && z > 0.2) {
    ctx.fillStyle = color; ctx.font = '11px sans-serif';
    ctx.fillText(label, x, y - 4);
  }
}

// 팬/줌
let dragging = false, lx = 0, ly = 0;
cv.addEventListener('mousedown', e => { dragging = true; lx = e.clientX; ly = e.clientY; });
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {
  if (!dragging) return;
  ox += e.clientX - lx; oy += e.clientY - ly; lx = e.clientX; ly = e.clientY; draw();
});
cv.addEventListener('wheel', e => {
  e.preventDefault();
  const f = e.deltaY < 0 ? 1.25 : 0.8;
  const mx = e.offsetX, my = e.offsetY;
  ox = mx - (mx - ox) * f; oy = my - (my - oy) * f; z *= f;
  draw();
}, {passive: false});
cv.addEventListener('dblclick', e => {   // 1:1 픽셀 왕복 (RES-10)
  const ix = (e.offsetX - ox) / z, iy = (e.offsetY - oy) / z;
  z = (z >= 0.99) ? Math.min(cv.width / info.width, cv.height / info.height) : 1.0;
  ox = cv.width / 2 - ix * z; oy = cv.height / 2 - iy * z; draw();
});
document.getElementById('toggle-boxes').onchange = e => { showBoxes = e.target.checked; draw(); };
document.getElementById('ovl-mode').onchange = e => {
  overlayMode = e.target.value;
  if (overlayMode === 'heat') ensureHeat();
  draw();
};
document.getElementById('toggle-roi').onchange = e => {
  showRoi = e.target.checked;
  document.getElementById('roi-legend').style.display = showRoi ? 'block' : 'none';
  if (showRoi && !roiImg) {
    roiImg = new Image();
    roiImg.onload = draw;
    roiImg.onerror = () => { roiImg = null;
      document.getElementById('hud').textContent = 'ROI 마스크 없음(추론 또는 ROI 라벨 필요)'; };
    roiImg.src = `/api/images/${IMAGE_ID}/roi_overlay`;
  }
  draw();
};

const vcol = v => ({OK:'#2ecc71', NG:'#e74c3c', RECHECK:'#f39c12'}[v] || '#8a94a0');
async function loadInspectedList() {
  const imgs = await fetch('/api/images').then(r => r.json());
  const insp = imgs.filter(im => im.verdict);
  document.getElementById('rlist-items').innerHTML = insp.map(im =>
    `<div class="ri ${im.id === IMAGE_ID ? 'cur' : ''}" onclick="location.href='/viewer/' + '${im.id}'">
       <span>${im.id}</span><span style="color:${vcol(im.verdict)}">${im.verdict}</span></div>`).join('')
    || '<div class="dim">검사한 이미지가 없습니다</div>';
}

function jumpTo(it) {   // 결함 내비게이터 (RES-12): 점프 + 자동 확대
  z = 1.0;
  const cyx = it.centroid || [(it.bbox[0]+it.bbox[2])/2, (it.bbox[1]+it.bbox[3])/2];
  ox = cv.width / 2 - cyx[1] * z; oy = cv.height / 2 - cyx[0] * z; draw();
}

async function load() {
  info = await fetch(`/api/pyramids/${IMAGE_ID}/info`).then(r => r.json());
  const data = await fetch(`/api/images/${IMAGE_ID}/instances`).then(r => r.json());
  instances = data.instances || []; gtMisses = data.gt_misses || [];
  const lat = data.latency_ms || {};
  const order = ['preprocess','stage1_roi','structure','tile_plan','stage2_defect','merge_blob','anomaly','rule_judge'];
  const parts = order.filter(k => lat[k] != null).map(k => `${k} ${(+lat[k]).toFixed(1)}`);
  document.getElementById('latency').innerHTML = (lat.total != null)
    ? `<b style="color:var(--fg)">전체 ${(+lat.total).toFixed(1)} ms</b><br>` + parts.join(' · ')
    : '검사 기록 없음';
  const v = document.getElementById('verdict');
  v.textContent = data.verdict || '검사 기록 없음';
  v.style.color = {OK:'#2ecc71', NG:'#e74c3c', RECHECK:'#f39c12'}[data.verdict] || '#8a94a0';
  const list = document.getElementById('instances');
  list.innerHTML = instances.map((it, i) =>
    `<div class="inst ${it.status || ''}" onclick="jumpTo(instances[${i}])">
       <b>${it.label}</b> · ${it.area_px}px · score ${(it.score || 0).toFixed(2)}
       <div class="meta">${it.reason || ''}</div>
     </div>`).join('')
    + gtMisses.map((g, i) =>
    `<div class="inst fn" onclick="jumpTo(gtMisses[${i}])">
       <b>미검(FN)</b> ${g.label || ''} · ${g.area_px || '?'}px</div>`).join('');
  resize();
  z = Math.min(cv.width / info.width, cv.height / info.height) * 0.95;
  ox = (cv.width - info.width * z) / 2; oy = (cv.height - info.height * z) / 2;
  draw();
  loadInspectedList();
}
load();
</script>
</body>
</html>
"""


def render_viewer(image_id: str) -> str:
    return VIEWER_HTML.replace("__IMAGE_ID__", image_id)
