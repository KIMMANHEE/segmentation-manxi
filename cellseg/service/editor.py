"""라벨링 편집기 (기획서 4.3 LBL-02/03).

자립형 캔버스 라벨 에디터 — 딥줌 피라미드 위에서 편집한다:
- 브러시/지우개(크기 조절), 픽셀 단위 연필(2px 결함용) (LBL-02)
- 밝기/대비/감마 조절 (어두운 grayscale 결함 시인성)
- 전체 축소 ↔ 1:1 픽셀 확대 왕복, 미니맵 대체로 HUD 좌표 표시 (LBL-03)
- ROI 레이어 선택 + 클래스 팔레트 (스키마 API 연동, LBL-01 2계층 구조)
- 실행취소(스트로크 단위), 저장 시 LabelStore로 PNG 업로드

폴리곤/magic wand는 후속 확장(도구 플러그인 지점 주석 참조).
"""

EDITOR_HTML = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>CellSeg 라벨 에디터 — __IMAGE_ID__</title>
<style>
  :root { --bg:#111418; --card:#1b2027; --fg:#e6e9ec; --dim:#8a94a0; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); display:flex;
         height:100vh; font-family:system-ui,'Noto Sans KR',sans-serif; }
  #side { width:300px; min-width:300px; background:var(--card); padding:14px;
          overflow-y:auto; border-right:1px solid #2a313a; font-size:13px; }
  #side h1 { font-size:15px; margin:0 0 8px; }
  #main { flex:1; position:relative; }
  canvas { display:block; width:100%; height:100%; }
  #brushcur { position:fixed; border:1.5px solid #4ecde6; border-radius:50%;
              pointer-events:none; transform:translate(-50%,-50%); display:none;
              z-index:20; box-shadow:0 0 0 1px rgba(0,0,0,.6); }
  #hud { position:absolute; top:10px; left:10px; background:rgba(0,0,0,.55);
         padding:6px 10px; border-radius:6px; font-size:12px; }
  .tool { display:inline-block; padding:6px 10px; margin:2px; border-radius:6px;
          background:#242b34; cursor:pointer; border:1px solid transparent; }
  .tool.active { border-color:#4ecde6; color:#4ecde6; }
  .cls { display:block; padding:5px 8px; margin:3px 0; border-radius:5px;
         background:#242b34; cursor:pointer; border-left:4px solid transparent; }
  .cls.active { border-left-color:currentColor; background:#2c3541; }
  label { display:block; margin:8px 0 2px; color:var(--dim); font-size:12px; }
  input[type=range] { width:100%; }
  select, button { width:100%; padding:7px; margin:4px 0; border-radius:6px;
          border:none; background:#242b34; color:var(--fg); cursor:pointer; }
  button.primary { background:#2ecc71; color:#08130c; font-weight:700; }
  #status { font-size:12px; color:var(--dim); margin-top:8px; min-height:16px; }
</style>
</head>
<body>
<div id="side">
  <h1>라벨 에디터 — __IMAGE_ID__</h1>
  <div>
    <span class="tool active" data-tool="brush">🖌 브러시</span>
    <span class="tool" data-tool="pencil">✏️ 연필(1px)</span>
    <span class="tool" data-tool="eraser">⌫ 지우개</span>
    <span class="tool" data-tool="pan">✋ 이동</span>
  </div>
  <label>브러시 크기: <span id="bs-val">4</span>px</label>
  <input type="range" id="brush-size" min="1" max="32" value="4">
  <label>레이어</label>
  <select id="layer-select">
    <option value="roi">Layer A · ROI 영역 (M1)</option>
    <option value="defect">Layer B · 결함 (M2)</option>
  </select>
  <label id="roi-label" style="display:none">ROI (결함 레이어)</label>
  <select id="roi-select" style="display:none"></select>
  <div id="classes"></div>
  <label>밝기 <span id="b-val">0</span></label>
  <input type="range" id="brightness" min="-80" max="80" value="0">
  <label>대비 <span id="c-val">1.0</span></label>
  <input type="range" id="contrast" min="50" max="200" value="100">
  <label>감마 <span id="g-val">1.0</span></label>
  <input type="range" id="gamma" min="40" max="250" value="100">
  <label>오버레이 투명도</label>
  <input type="range" id="alpha" min="0" max="100" value="45">
  <button id="undo">↩ 실행취소 (스트로크)</button>
  <button id="save" class="primary">💾 저장 → 검수대기 제출은 큐에서</button>
  <div id="status"></div>
  <div style="color:var(--dim);font-size:11px;margin-top:10px">
    휠: 줌 · 스페이스/이동 도구: 팬 · 더블클릭: 1:1<br>
    polygon/magic-wand 도구는 확장 지점(TOOLS 객체)에 플러그인로 추가
  </div>
</div>
<div id="main">
  <canvas id="cv"></canvas>
  <div id="hud">로딩 중…</div>
  <div id="brushcur"></div>
</div>
<script>
const IMAGE_ID = "__IMAGE_ID__";
const PALETTE = ['#00000000','#e74c3c','#2ecc71','#3498db','#f1c40f','#9b59b6',
                 '#e67e22','#1abc9c','#fd79a8','#74b9ff'];
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
let info = null, schema = null;
let z = 0.2, ox = 0, oy = 0;
const tileCache = new Map();
let tool = 'brush', brushSize = 4, cls = 1, roi = null, alpha = 0.45, layer = 'roi';
let labels = null;      // Uint8Array W*H — 현재 ROI 레이어의 클래스 맵
let labelCv = null, labelCtx = null, labelImg = null;  // 풀해상도 오버레이
let undoStack = [];
let bright = 0, contrast = 1.0, gamma = 1.0;

function resize(){ cv.width = cv.clientWidth; cv.height = cv.clientHeight; draw(); }
window.addEventListener('resize', resize);

function getTile(l, x, y){
  const k = `${l}/${x}_${y}`;
  if (tileCache.has(k)) return tileCache.get(k);
  const img = new Image();
  img.onload = draw;
  img.src = `/api/pyramids/${IMAGE_ID}/tile/${l}/${x}/${y}`;
  tileCache.set(k, img);
  return img;
}

function rebuildOverlay(){
  const d = labelImg.data;
  for (let i = 0; i < labels.length; i++){
    const c = labels[i];
    const o = i * 4;
    if (c === 0){ d[o+3] = 0; continue; }
    const hex = PALETTE[c % PALETTE.length];
    d[o]   = parseInt(hex.slice(1,3),16);
    d[o+1] = parseInt(hex.slice(3,5),16);
    d[o+2] = parseInt(hex.slice(5,7),16);
    d[o+3] = 255;
  }
  labelCtx.putImageData(labelImg, 0, 0);
}

function draw(){
  if (!info) return;
  ctx.fillStyle = '#0b0e11'; ctx.fillRect(0,0,cv.width,cv.height);
  const L = Math.max(0, Math.min(info.num_levels-1, Math.floor(Math.log2(1/z))));
  const lv = info.levels[L], s = z * Math.pow(2,L), t = info.tile_size;
  ctx.filter = `brightness(${1+bright/128}) contrast(${contrast})`;
  ctx.imageSmoothingEnabled = s < 1;
  const x0=Math.max(0,Math.floor(-ox/(t*s))), y0=Math.max(0,Math.floor(-oy/(t*s)));
  const x1=Math.min(lv.tiles_x-1, Math.ceil((cv.width-ox)/(t*s)));
  const y1=Math.min(lv.tiles_y-1, Math.ceil((cv.height-oy)/(t*s)));
  for (let ty=y0; ty<=y1; ty++) for (let tx=x0; tx<=x1; tx++){
    const img = getTile(L,tx,ty);
    if (img.complete && img.naturalWidth)
      ctx.drawImage(img, ox+tx*t*s, oy+ty*t*s, img.naturalWidth*s, img.naturalHeight*s);
  }
  ctx.filter = 'none';
  if (labelCv){
    ctx.globalAlpha = alpha;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(labelCv, ox, oy, info.width*z, info.height*z);
    ctx.globalAlpha = 1;
  }
  document.getElementById('hud').textContent =
    `zoom ${(z*100).toFixed(0)}% · ${layer==='roi'?'ROI 영역':roi||''} · 클래스 ${cls}`;
}

function stamp(ix, iy, value, r, rr, gg, bb){
  const W = info.width, H = info.height;
  const cx = Math.round(ix), cy = Math.round(iy);
  for (let dy=-r; dy<=r; dy++) for (let dx=-r; dx<=r; dx++){
    if (dx*dx+dy*dy > r*r) continue;
    const x = cx+dx, y = cy+dy;
    if (x<0||y<0||x>=W||y>=H) continue;
    labels[y*W+x] = value;
    const o = (y*W+x)*4;
    labelImg.data[o]=rr; labelImg.data[o+1]=gg; labelImg.data[o+2]=bb;
    labelImg.data[o+3] = value===0 ? 0 : 255;
  }
}
let lastIx=null, lastIy=null;
// 빠른 마우스 이동에도 끊기지 않도록 이전 점→현재 점을 보간해 연속 스탬프
function paintTo(ix, iy){
  const value = tool === 'eraser' ? 0 : cls;
  const r = tool === 'pencil' ? 0 : Math.floor(brushSize/2);
  const hex = PALETTE[value % PALETTE.length];
  const rr=parseInt(hex.slice(1,3),16)||0, gg=parseInt(hex.slice(3,5),16)||0,
        bb=parseInt(hex.slice(5,7),16)||0;
  if (lastIx===null){ stamp(ix, iy, value, r, rr, gg, bb); }
  else {
    const ddx=ix-lastIx, ddy=iy-lastIy, dist=Math.hypot(ddx, ddy);
    const step=Math.max(1, r*0.5), n=Math.max(1, Math.ceil(dist/step));
    for (let i=1; i<=n; i++) stamp(lastIx+ddx*i/n, lastIy+ddy*i/n, value, r, rr, gg, bb);
  }
  lastIx=ix; lastIy=iy;
  labelCtx.putImageData(labelImg, 0, 0);   // 데모 스케일 OK; 대형은 dirty-rect 최적화 지점
  draw();
}

// 브러시/지우개 크기를 화면 원형 커서로 미리보기 (클릭 전에 실제 크기 감지)
function updateBrushCursor(e){
  const bc = document.getElementById('brushcur');
  if (!(tool==='brush' || tool==='eraser' || tool==='pencil')){ bc.style.display='none'; return; }
  const rect = cv.getBoundingClientRect();
  if (e.clientX<rect.left || e.clientX>rect.right || e.clientY<rect.top || e.clientY>rect.bottom){
    bc.style.display='none'; return;
  }
  const r = tool==='pencil' ? 0 : Math.floor(brushSize/2);
  const d = Math.max(3, (2*r+1)*z);   // 화면상 지름(px) = 이미지 브러시크기 × 줌
  bc.style.width=d+'px'; bc.style.height=d+'px';
  bc.style.left=e.clientX+'px'; bc.style.top=e.clientY+'px';
  bc.style.borderColor = tool==='eraser' ? '#e74c3c' : '#4ecde6';
  bc.style.display='block';
}
function applyToolCursor(){
  cv.style.cursor = (tool==='pan') ? 'grab' : 'none';
  if (tool==='pan') document.getElementById('brushcur').style.display='none';
}
cv.addEventListener('mouseleave', ()=>{ document.getElementById('brushcur').style.display='none'; });

let painting=false, panning=false, lx=0, ly=0;
cv.addEventListener('mousedown', e => {
  lx=e.clientX; ly=e.clientY;
  if (tool==='pan' || e.buttons===4){ panning=true; return; }
  undoStack.push(labels.slice()); if (undoStack.length>10) undoStack.shift();
  painting=true; lastIx=null; lastIy=null;
  paintTo((e.offsetX-ox)/z, (e.offsetY-oy)/z);
});
window.addEventListener('mouseup', ()=>{ painting=false; panning=false; lastIx=null; lastIy=null; });
window.addEventListener('mousemove', e => {
  updateBrushCursor(e);
  if (panning){ ox+=e.clientX-lx; oy+=e.clientY-ly; lx=e.clientX; ly=e.clientY; draw(); }
  else if (painting){
    const rect = cv.getBoundingClientRect();
    paintTo((e.clientX-rect.left-ox)/z, (e.clientY-rect.top-oy)/z);
  }
});
cv.addEventListener('wheel', e => {
  e.preventDefault();
  const f = e.deltaY<0 ? 1.25 : 0.8;
  ox = e.offsetX-(e.offsetX-ox)*f; oy = e.offsetY-(e.offsetY-oy)*f; z*=f; draw();
}, {passive:false});
cv.addEventListener('dblclick', e => {
  const ix=(e.offsetX-ox)/z, iy=(e.offsetY-oy)/z;
  z = z>=0.99 ? Math.min(cv.width/info.width, cv.height/info.height) : 1.0;
  ox = cv.width/2-ix*z; oy = cv.height/2-iy*z; draw();
});

document.querySelectorAll('.tool').forEach(el => el.onclick = () => {
  document.querySelectorAll('.tool').forEach(x=>x.classList.remove('active'));
  el.classList.add('active'); tool = el.dataset.tool; applyToolCursor();
});
applyToolCursor();
document.getElementById('brush-size').oninput = e => {
  brushSize = +e.target.value;
  document.getElementById('bs-val').textContent = brushSize; };
document.getElementById('brightness').oninput = e => {
  bright = +e.target.value;
  document.getElementById('b-val').textContent = bright; draw(); };
document.getElementById('contrast').oninput = e => {
  contrast = e.target.value/100;
  document.getElementById('c-val').textContent = contrast.toFixed(1); draw(); };
document.getElementById('gamma').oninput = e => {
  gamma = e.target.value/100;
  document.getElementById('g-val').textContent = gamma.toFixed(1); draw(); };
document.getElementById('alpha').oninput = e => { alpha = e.target.value/100; draw(); };
document.getElementById('undo').onclick = () => {
  const prev = undoStack.pop();
  if (prev){ labels.set(prev); rebuildOverlay(); draw(); }
};

function labelUrl(){
  return layer === 'roi'
    ? `/api/labels/${IMAGE_ID}/roi`
    : `/api/labels/${IMAGE_ID}/defect/${roi}`;
}

async function loadLayer(){
  // Layer A(ROI): 클래스 = ROI 영역(electrode/insulation/tab, index 1..)
  // Layer B(결함): 클래스 = 선택 ROI의 결함 헤드
  const classes = layer === 'roi'
    ? schema.rois.slice(1)                 // background(0) 제외 → index 1..N
    : schema.defect_classes[roi];
  labels = new Uint8Array(info.width * info.height);
  const res = await fetch(labelUrl());
  if (res.ok){
    const blob = await res.blob();
    const bmp = await createImageBitmap(blob);
    const tc = document.createElement('canvas');
    tc.width = bmp.width; tc.height = bmp.height;
    const t2 = tc.getContext('2d'); t2.drawImage(bmp, 0, 0);
    const d = t2.getImageData(0, 0, bmp.width, bmp.height).data;
    for (let i = 0; i < labels.length && i < d.length/4; i++)
      labels[i] = d[i*4];  // R 채널 = 인덱스
  }
  const clsDiv = document.getElementById('classes');
  clsDiv.innerHTML = classes.map((n, i) =>
    `<span class="cls${i===0?' active':''}" data-cls="${i+1}"
       style="color:${PALETTE[(i+1)%PALETTE.length]}">${i+1}. ${n}</span>`).join('');
  cls = 1;
  clsDiv.querySelectorAll('.cls').forEach(el => el.onclick = () => {
    clsDiv.querySelectorAll('.cls').forEach(x=>x.classList.remove('active'));
    el.classList.add('active'); cls = +el.dataset.cls;
  });
  rebuildOverlay(); draw();
}

async function switchLayer(){
  layer = document.getElementById('layer-select').value;
  const show = layer === 'defect';
  document.getElementById('roi-label').style.display = show ? 'block' : 'none';
  document.getElementById('roi-select').style.display = show ? 'block' : 'none';
  if (show) roi = document.getElementById('roi-select').value;
  await loadLayer();
}

document.getElementById('save').onclick = async () => {
  const W = info.width, H = info.height;
  const out = document.createElement('canvas'); out.width = W; out.height = H;
  const octx = out.getContext('2d');
  const img = octx.createImageData(W, H);
  for (let i = 0; i < labels.length; i++){
    img.data[i*4] = labels[i]; img.data[i*4+3] = 255;  // R = 클래스, 불투명
  }
  octx.putImageData(img, 0, 0);
  const blob = await new Promise(r => out.toBlob(r, 'image/png'));
  const form = new FormData();
  form.append('file', blob, 'label.png');
  const res = await fetch(`${labelUrl()}?author=editor`, {method: 'PUT', body: form});
  const j = await res.json();
  const st = document.getElementById('status');
  if (!res.ok){ st.textContent = '저장 실패'; return; }
  if (layer === 'roi'){
    const px = Object.entries(j.rois).filter(([, v]) => v > 0)
      .map(([k, v]) => `${k}:${v}`).join(' · ');
    st.textContent = `ROI 저장됨 (v${j.version}) · ${px}`;
  } else {
    st.textContent = `저장됨 (v${j.version}) · 린트 ${j.lint_issues.length}건`
      + (j.lint_issues[0] ? ` — ${j.lint_issues[0].message}` : '');
  }
};

async function load(){
  [info, schema] = await Promise.all([
    fetch(`/api/pyramids/${IMAGE_ID}/info`).then(r=>r.json()),
    fetch('/api/schema').then(r=>r.json()),
  ]);
  labelCv = document.createElement('canvas');
  labelCv.width = info.width; labelCv.height = info.height;
  labelCtx = labelCv.getContext('2d');
  labelImg = labelCtx.createImageData(info.width, info.height);
  const sel = document.getElementById('roi-select');
  sel.innerHTML = Object.keys(schema.defect_classes)
    .map(r => `<option>${r}</option>`).join('');
  roi = sel.value;
  sel.onchange = () => { roi = sel.value; loadLayer(); };
  document.getElementById('layer-select').onchange = switchLayer;
  resize();
  z = Math.min(cv.width/info.width, cv.height/info.height)*0.95;
  ox = (cv.width-info.width*z)/2; oy = (cv.height-info.height*z)/2;
  await switchLayer();
}
load();
</script>
</body>
</html>
"""


def render_editor(image_id: str) -> str:
    return EDITOR_HTML.replace("__IMAGE_ID__", image_id)
