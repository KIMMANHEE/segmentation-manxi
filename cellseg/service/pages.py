"""워크플로 UI 페이지 (자립형 HTML, 외부 CDN 없음).

내 이미지로 이미지작업→데이터셋→학습→추론→확인의 5단계를 잇는 화면.
기존 /editor(라벨), /viewer(리뷰), /dashboard(운영)와 연결된다.
"""

_STYLE = """
<style>
 :root{--bg:#0f1216;--card:#1a1f27;--fg:#e6e9ec;--dim:#8a94a0;--accent:#4ecde6;}
 *{box-sizing:border-box;}
 body{margin:0;background:var(--bg);color:var(--fg);
      font-family:system-ui,'Noto Sans KR',sans-serif;}
 header{padding:14px 22px;border-bottom:1px solid #2a313a;display:flex;
        align-items:center;gap:14px;}
 header h1{font-size:16px;margin:0;} header a{color:var(--dim);text-decoration:none;font-size:13px;}
 header a:hover{color:var(--accent);}
 main{max-width:1100px;margin:0 auto;padding:22px;}
 .steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;}
 .step{background:var(--card);border-radius:12px;padding:18px;border:1px solid #232a33;}
 .step .n{color:var(--accent);font-size:12px;font-weight:700;}
 .step h3{margin:6px 0 4px;font-size:15px;} .step p{color:var(--dim);font-size:12px;margin:0 0 10px;}
 .step .cnt{font-size:26px;font-weight:700;}
 .btn{display:inline-block;padding:8px 14px;border-radius:8px;background:#242b34;color:var(--fg);
      text-decoration:none;border:1px solid #313a45;cursor:pointer;font-size:13px;}
 .btn.primary{background:var(--accent);color:#08222a;font-weight:700;border:none;}
 .btn:hover{border-color:var(--accent);}
 .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px;}
 .thumb{background:var(--card);border-radius:8px;overflow:hidden;border:1px solid #232a33;}
 .thumb img{width:100%;height:110px;object-fit:cover;display:block;background:#000;}
 .thumb .cap{padding:6px 8px;font-size:11px;color:var(--dim);white-space:nowrap;overflow:hidden;
             text-overflow:ellipsis;}
 .thumb .badge{font-size:10px;padding:1px 5px;border-radius:5px;background:#2a313a;}
 table{width:100%;border-collapse:collapse;font-size:13px;margin-top:10px;}
 td,th{border-bottom:1px solid #262d36;padding:6px 8px;text-align:left;}
 th{color:var(--dim);font-weight:500;}
 input,select{background:#242b34;color:var(--fg);border:1px solid #313a45;border-radius:6px;
              padding:7px;font-size:13px;}
 label{display:block;margin:8px 0 3px;color:var(--dim);font-size:12px;}
 .bar{height:8px;background:#2a313a;border-radius:4px;overflow:hidden;margin:4px 0;}
 .bar>div{height:100%;background:var(--accent);transition:width .3s;}
 #log{background:#0b0e11;border-radius:8px;padding:10px;font-family:monospace;font-size:12px;
      max-height:260px;overflow:auto;white-space:pre-wrap;color:#bcc6cf;}
 .row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;}
</style>
"""

_NAV = """
<header>
  <h1>🔋 CellSeg Inspector</h1>
  <a href="/">① 이미지</a><a href="/roi-templates">② ROI 템플릿</a>
  <a href="/datasets">③ 데이터셋</a>
  <a href="/train">④ 학습</a><a href="/dashboard">운영 모니터</a>
  <span style="flex:1"></span><a href="/docs">API</a>
</header>
"""


def home_page() -> str:
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>CellSeg — 워크플로</title>{_STYLE}
<style>
 #listview{{display:flex;gap:12px;height:74vh;}}
 #lv-viewer{{flex:2;min-width:0;display:flex;flex-direction:column;background:var(--card);
             border-radius:10px;overflow:hidden;border:1px solid #232a33;}}
 .lv-bar{{display:flex;align-items:center;gap:8px;padding:8px 10px;
          border-bottom:1px solid #262d36;font-size:13px;}}
 #lv-canvas{{flex:1;overflow:hidden;position:relative;background:#000;cursor:grab;}}
 #lv-img{{position:absolute;transform-origin:0 0;user-select:none;-webkit-user-drag:none;}}
 #lv-list{{flex:1;min-width:300px;overflow:auto;background:var(--card);border-radius:10px;
           padding:6px;border:1px solid #232a33;}}
 #lv-list td,#lv-list th{{padding:6px 8px;}}
 #lv-list tbody tr{{cursor:default;}}
 #lv-list tbody tr:hover{{background:#222a33;}}
</style></head><body>{_NAV}
<main>
  <p style="color:var(--dim)">내 이미지로 <b>이미지 작업 → 라벨링 → 데이터셋 → 학습 → 추론·확인</b>을
  순서대로 진행하세요.</p>
  <div class="steps" id="steps"></div>
  <h3 style="margin-top:26px">이미지 <span id="imgcnt" style="color:var(--dim)"></span>
    <button class="btn" id="viewtoggle" style="float:right" onclick="toggleView()">📋 리스트 보기</button></h3>
  <div class="row" style="margin-bottom:10px">
    <input type="file" id="files" multiple accept=".png,.bmp,.tif,.tiff,.jpg,.jpeg">
    <button class="btn primary" onclick="upload()">업로드</button>
    <input id="folder" placeholder="또는 서버 폴더 경로" style="flex:1">
    <button class="btn" onclick="ingestFolder()">폴더 등록</button>
    <span id="msg" style="color:var(--dim);font-size:12px"></span>
  </div>
  <div class="row" style="margin-bottom:10px;background:var(--card);padding:10px;border-radius:8px">
    <b style="font-size:13px">⑤ 추론</b>
    <label style="margin:0">M2(결함)</label><select id="model"></select>
    <label style="margin:0">M1(ROI)</label><select id="m1model"></select>
    <label style="margin:0" title="결함을 ROI 영역 안으로만 제한. 라벨=정확한 roi.png 사용(배경 오검출 제거)">ROI 출처</label>
    <select id="roisrc">
      <option value="auto">자동(라벨 우선)</option>
      <option value="label">라벨 ROI(권장)</option>
      <option value="m1">M1 모델</option>
    </select>
    <button class="btn" onclick="loadModel()">모델 로드</button>
    <button class="btn primary" onclick="runAll()">전체 이미지 검사</button>
    <span id="imsg" style="color:var(--dim);font-size:12px"></span>
  </div>
  <div id="latency" style="display:none;background:var(--card);padding:10px;border-radius:8px;
       margin-bottom:10px;font-size:12px"></div>
  <div class="grid" id="gallery"></div>
  <div id="listview">
    <div id="lv-viewer">
      <div class="lv-bar"><b id="lv-name">← 리스트에서 이미지명을 클릭하세요</b>
        <a class="btn" id="lv-insp" href="#" style="margin-left:auto">🔍 검사 기록</a></div>
      <div id="lv-canvas"><img id="lv-img" draggable="false"></div>
    </div>
    <div id="lv-list">
      <table><thead><tr><th>이미지명</th><th>ROI 라벨</th><th>결함 라벨</th><th></th></tr></thead>
        <tbody id="listtbody"></tbody></table>
    </div>
  </div>
</main>
<script>
async function refresh(){{
  const s = await fetch('/api/workflow/summary').then(r=>r.json());
  document.getElementById('steps').innerHTML = [
    ['①','이미지 작업', s.images, '/', '업로드/보기'],
    ['②','라벨링', s.labeled+' / '+s.images, null, '결함 라벨(에디터)'],
    ['③','데이터셋', s.datasets, '/datasets', '버전 스냅샷'],
    ['④','학습', s.models, '/train', '모델 학습/등록'],
    ['⑤','추론·확인', s.inspections, '/dashboard', '검사·리뷰'],
  ].map(([n,t,c,href,p])=>`<div class="step"><div class="n">${{n}}</div>
     <h3>${{t}}</h3><p>${{p}}</p><div class="cnt">${{c}}</div>
     ${{href?`<a class="btn" href="${{href}}">열기</a>`:''}}</div>`).join('');
  document.getElementById('imgcnt').textContent='('+s.images+'장, 라벨 '+s.labeled+')';
  const imgs = await fetch('/api/images').then(r=>r.json());
  const vcolor={{OK:'#2ecc71',NG:'#e74c3c',RECHECK:'#f39c12'}};
  document.getElementById('gallery').innerHTML = imgs.map(im=>`
    <div class="thumb">
      <a href="/viewer/${{im.id}}"><img loading="lazy" src="/api/images/${{im.id}}/thumb"></a>
      <div class="cap">${{im.id}} <span class="badge">${{im.w}}×${{im.h}}</span>
        ${{im.labeled?'<span class="badge" style="color:#2ecc71">라벨</span>':''}}
        ${{im.verdict?`<span class="badge" style="color:${{vcolor[im.verdict]||'#8a94a0'}}">${{im.verdict}}</span>`:''}}
        <a href="/editor/${{im.id}}" style="float:right;color:var(--accent)">라벨</a></div>
    </div>`).join('') || '<p style="color:var(--dim)">이미지를 업로드하세요.</p>';
  const yn = v => v?'<span style="color:#2ecc71">✅ 완료</span>':'<span style="color:#8a94a0">— 미완</span>';
  document.getElementById('listtbody').innerHTML = imgs.map(im=>`<tr>
    <td><a onclick="loadViewer('${{im.id}}')" style="cursor:pointer;color:var(--accent)">${{im.id}}</a>
      <span class="badge">${{im.w}}×${{im.h}}</span></td>
    <td>${{yn(im.roi_labeled)}}</td><td>${{yn(im.defect_labeled)}}</td>
    <td><a class="btn" style="padding:2px 8px" href="/editor/${{im.id}}">✏️ 라벨</a></td>
  </tr>`).join('') || '<tr><td colspan="4" style="color:var(--dim)">이미지 없음</td></tr>';
  const models = await fetch('/api/models').then(r=>r.json());
  const isM1 = m => m.model_name==='roi_parser_fastscnn';
  const opt = m => `<option value="${{m.version_id}}">${{m.version_id}} (${{m.state}})</option>`;
  document.getElementById('model').innerHTML = models.filter(m=>!isM1(m)).map(opt).join('')
    || '<option value="">학습된 M2 없음</option>';
  document.getElementById('m1model').innerHTML =
    '<option value="">없음 (단일 ROI)</option>' + models.filter(isM1).map(opt).join('');
}}
let listMode=true;   // 초기 = 리스트 보기(둘 다 보이던 버그 수정: 항상 하나만 표시)
function applyView(){{
  document.getElementById('gallery').style.display=listMode?'none':'grid';
  document.getElementById('listview').style.display=listMode?'flex':'none';
  document.getElementById('viewtoggle').textContent=listMode?'🖼 갤러리 보기':'📋 리스트 보기';
}}
function toggleView(){{ listMode=!listMode; applyView(); }}
applyView();
// 리스트 왼쪽 뷰어 (휠 줌 + 드래그 팬)
let lvZ=1,lvX=0,lvY=0,lvW=1,lvH=1;
function lvApply(){{ document.getElementById('lv-img').style.transform=
  `translate(${{lvX}}px,${{lvY}}px) scale(${{lvZ}})`; }}
window.loadViewer=function(id){{
  document.getElementById('lv-name').textContent=id;
  document.getElementById('lv-insp').href='/viewer/'+id;
  const im=document.getElementById('lv-img');
  im.onload=()=>{{ lvW=im.naturalWidth; lvH=im.naturalHeight;
    const box=document.getElementById('lv-canvas');
    lvZ=box.clientHeight/lvH; lvX=Math.max(0,(box.clientWidth-lvW*lvZ)/2); lvY=0; lvApply(); }};
  im.src='/api/images/'+id+'/raw';
}};
(function(){{
  const box=document.getElementById('lv-canvas'); if(!box)return;
  box.addEventListener('wheel',e=>{{ e.preventDefault();
    const r=box.getBoundingClientRect(), cx=e.clientX-r.left, cy=e.clientY-r.top;
    const f=e.deltaY<0?1.2:1/1.2; lvX=cx-(cx-lvX)*f; lvY=cy-(cy-lvY)*f; lvZ*=f; lvApply(); }},{{passive:false}});
  let pan=null;
  box.addEventListener('mousedown',e=>{{ pan={{x:e.clientX,y:e.clientY,ox:lvX,oy:lvY}}; box.style.cursor='grabbing'; }});
  window.addEventListener('mousemove',e=>{{ if(pan){{ lvX=pan.ox+(e.clientX-pan.x); lvY=pan.oy+(e.clientY-pan.y); lvApply(); }} }});
  window.addEventListener('mouseup',()=>{{ pan=null; box.style.cursor='grab'; }});
}})();
async function loadModel(){{
  const mv=document.getElementById('model').value; if(!mv)return;
  const m1=document.getElementById('m1model').value;
  document.getElementById('imsg').textContent='로딩 중…';
  const body={{model_version_id:mv,roi:'electrode',roi_source:document.getElementById('roisrc').value}};
  if(m1) body.m1_model_version_id=m1;
  const r=await fetch('/api/inference/load',{{method:'POST',headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify(body)}}).then(r=>r.json());
  document.getElementById('imsg').textContent='로드됨: '+(r.loaded||r.detail||'실패')
    +(r.mode?(' ['+r.mode+' · ROI:'+(r.roi_source||'')+']'):'');
}}
async function runAll(){{
  document.getElementById('imsg').textContent='검사 중…';
  const r=await fetch('/api/inference/run_all',{{method:'POST'}}).then(r=>r.json());
  document.getElementById('imsg').textContent=r.detail||(r.inspected+'장 검사: '+JSON.stringify(r.verdicts));
  renderLatency(r.latency);
  refresh();
}}
function renderLatency(L){{
  const el=document.getElementById('latency');
  if(!L||!L.n){{el.style.display='none';return;}}
  const order=['preprocess','stage1_roi','structure','tile_plan','stage2_defect','merge_blob','anomaly','rule_judge','total'];
  const stages=order.filter(s=>L.summary[s]);
  const rows=stages.map(s=>`<tr><td>${{s}}</td><td style="text-align:right">${{L.summary[s].mean}}</td>
      <td style="text-align:right;color:var(--dim)">${{L.summary[s].max}}</td></tr>`).join('');
  el.innerHTML=`<b>추론 지연 (${{L.n}}장)</b> · 전체 평균 <b>${{(L.summary.total||{{}}).mean||'?'}} ms</b>
    <table style="margin-top:6px"><thead><tr><th>프로세스</th><th style="text-align:right">평균(ms)</th>
    <th style="text-align:right">최대(ms)</th></tr></thead><tbody>${{rows}}</tbody></table>
    <div style="color:var(--dim);margin-top:4px">이미지별 상세는 각 이미지 검사 기록에 저장됨</div>`;
  el.style.display='block';
}}
async function upload(){{
  const f=document.getElementById('files').files; if(!f.length)return;
  const fd=new FormData(); for(const x of f) fd.append('files',x);
  document.getElementById('msg').textContent='업로드 중…';
  const r=await fetch('/api/images/ingest',{{method:'POST',body:fd}}).then(r=>r.json());
  document.getElementById('msg').textContent=r.ingested+'장 등록됨';
  refresh();
}}
async function ingestFolder(){{
  const p=document.getElementById('folder').value; if(!p)return;
  document.getElementById('msg').textContent='등록 중…';
  const r=await fetch('/api/images/ingest_folder?path='+encodeURIComponent(p),
                      {{method:'POST'}}).then(r=>r.json());
  document.getElementById('msg').textContent=(r.ingested||0)+'장 등록됨'+(r.error?(' ('+r.error+')'):'');
  refresh();
}}
refresh();
</script></body></html>"""


def roi_templates_page() -> str:
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>CellSeg — ROI 템플릿</title>{_STYLE}
<style>
 #wrap{{display:flex;gap:16px;align-items:flex-start;}}
 #cvbox{{flex:1;min-width:0;background:#0b0e11;border-radius:10px;padding:8px;}}
 #cv{{width:100%;height:74vh;background:#000;border-radius:6px;cursor:crosshair;display:block;}}
 #panel{{width:300px;min-width:300px;}}
 .roibtn{{display:inline-block;padding:5px 10px;margin:2px;border-radius:6px;cursor:pointer;
          border:2px solid transparent;background:#242b34;font-size:12px;}}
 .roibtn.active{{border-color:currentColor;}}
 .reg{{font-size:12px;padding:4px 6px;border-bottom:1px solid #262d36;display:flex;
       justify-content:space-between;align-items:center;}}
 .reg button{{width:auto;padding:2px 7px;margin:0;background:#3a2530;}}
</style></head><body>{_NAV}
<main>
  <h3>ROI 템플릿 (② 반자동 ROI 라벨)</h3>
  <p style="color:var(--dim)">공정·제품 모델별로 ROI 영역을 한 번 그려두고 같은 모델
  이미지들에 <b>일괄 적용</b>합니다. 모델 간 미세 오프셋/크기 차이는 dx/dy/scale로
  개별 또는 일괄 조정하고, 예외는 에디터 Layer A에서 손보정하세요.</p>
  <div class="row" style="margin-bottom:8px">
    <label style="margin:0">공정</label><select id="proc"></select>
    <label style="margin:0">제품 모델</label><input id="model" placeholder="예: A123" style="width:120px">
    <label style="margin:0">참조 이미지</label><select id="ref"></select>
    <button class="btn" onclick="loadTpl()">불러오기</button>
    <span id="msg" style="color:var(--dim);font-size:12px"></span>
  </div>
  <div id="wrap">
    <div id="cvbox">
      <div class="row" style="margin-bottom:4px">
        <span class="btn" style="padding:3px 9px" onclick="fitView()">전체</span>
        <span class="btn" style="padding:3px 9px" onclick="fillH()">높이맞춤</span>
        <span class="btn" style="padding:3px 9px" onclick="zoom1()">1:1</span>
        <span style="color:var(--dim);font-size:11px">휠=줌 · [✋이동] 모드 또는 가운데버튼 드래그=팬</span>
      </div>
      <canvas id="cv"></canvas>
      <div style="color:var(--dim);font-size:11px;margin-top:4px">
        ROI 클래스+도형을 고른 뒤 드래그(사각형)/클릭(폴리곤)으로 영역을 추가하세요.</div>
    </div>
    <div id="panel">
      <label>도형</label>
      <div>
        <span class="roibtn active" id="mode-rect" onclick="setShape('rect')">▭ 사각형</span>
        <span class="roibtn" id="mode-poly" onclick="setShape('poly')">⬠ 폴리곤</span>
        <span class="roibtn" id="mode-pan" onclick="setShape('pan')">✋ 이동</span>
      </div>
      <div id="polyhint" style="display:none;color:var(--dim);font-size:11px;margin:2px 0">
        클릭으로 꼭짓점 추가 · 더블클릭 또는 [완료]로 닫기
        <button class="btn" style="padding:2px 8px;margin-top:2px" onclick="finishPoly()">완료</button>
        <button class="btn" style="padding:2px 8px" onclick="cancelPoly()">취소</button>
      </div>
      <label>ROI 클래스</label><div id="rois"></div>
      <label>영역 목록</label><div id="reglist" style="max-height:160px;overflow:auto"></div>
      <label>미세 조정 (미리보기·적용 공통)</label>
      <div class="row"><span style="font-size:12px;width:20px">dx</span>
        <input id="dx" type="range" min="-200" max="200" value="0" style="flex:1"><span id="dxv" style="font-size:12px;width:38px">0</span></div>
      <div class="row"><span style="font-size:12px;width:20px">dy</span>
        <input id="dy" type="range" min="-200" max="200" value="0" style="flex:1"><span id="dyv" style="font-size:12px;width:38px">0</span></div>
      <div class="row"><span style="font-size:12px;width:20px">배율</span>
        <input id="sc" type="range" min="50" max="150" value="100" style="flex:1"><span id="scv" style="font-size:12px;width:38px">1.00</span></div>
      <button class="btn" onclick="autoAlign()">🎯 이 이미지 자동 정렬 미리보기</button>
      <button class="btn primary" onclick="saveTpl()">템플릿 저장</button>
      <label>또는 픽셀 좌표 붙여넣기 (참조 이미지 실제 크기 기준)</label>
      <textarea id="pxjson" rows="4" placeholder='[{{"roi":"electrode","shape":"rect","coords":[1700,0,13794,1430]}},
 {{"roi":"insulation","shape":"rect","coords":[1670,0,1730,1430]}}]'
        style="width:100%;background:#242b34;color:var(--fg);border:1px solid #313a45;border-radius:6px;font-size:11px;font-family:monospace"></textarea>
      <button class="btn" onclick="savePx()">픽셀 좌표로 저장</button>
      <hr style="border-color:#262d36">
      <label>일괄 적용 대상</label>
      <select id="applyscope">
        <option value="all">이 모델 참조 이미지 전체(현재 로드된 이미지 목록)</option>
        <option value="one">참조 이미지 1장만</option>
      </select>
      <label style="display:inline-flex;align-items:center;gap:6px;margin-top:8px">
        <input type="checkbox" id="autoalign" checked style="width:auto"> 이미지별 자동 정렬(밝기 기반 dx/dy)</label>
      <label style="display:inline-flex;align-items:center;gap:6px">
        <input type="checkbox" id="saveadj" style="width:auto"> 조정값을 템플릿 기본으로 저장</label>
      <button class="btn primary" onclick="applyTpl()">ROI 라벨 일괄 생성</button>
      <div id="amsg" style="color:var(--dim);font-size:12px;margin-top:6px"></div>
    </div>
  </div>
  <h4 style="margin-top:18px">저장된 템플릿</h4>
  <table id="tlist"><thead><tr><th>공정</th><th>모델</th><th>영역</th>
    <th>조정(dx,dy,scale)</th><th>수정</th></tr></thead><tbody></tbody></table>
</main>
<script>
const COLORS={{electrode:'#4ecde6',insulation:'#2ecc71',tab:'#e74c3c',background:'#666'}};
const cv=document.getElementById('cv'), ctx=cv.getContext('2d');
let rois=[], curRoi='electrode', regions=[], img=null, imgW=1, imgH=1;
let Z=1, panX=0, panY=0;   // 줌(이미지px→캔버스px), 팬 오프셋(캔버스px)
let dx=0,dy=0,scale=1;

function txPx(nx,ny){{ // 정규화→이미지px, 중심기준 scale+오프셋 (백엔드 render_mask와 동일)
  let px=nx*imgW, py=ny*imgH, cx=imgW/2, cy=imgH/2;
  return [cx+(px-cx)*scale+dx, cy+(py-cy)*scale+dy];
}}
function i2c(ix,iy){{ return [ix*Z+panX, iy*Z+panY]; }}   // 이미지px→캔버스px
function fitView(){{ if(!img)return; Z=Math.min(cv.clientWidth/imgW, cv.clientHeight/imgH);
  panX=(cv.clientWidth-imgW*Z)/2; panY=(cv.clientHeight-imgH*Z)/2; draw(); }}
function fillH(){{ if(!img)return; Z=cv.clientHeight/imgH; panX=0;
  panY=0; draw(); }}
function zoom1(){{ if(!img)return; const cx=cv.clientWidth/2, cy=cv.clientHeight/2, f=1/Z;
  panX=cx-(cx-panX)*f; panY=cy-(cy-panY)*f; Z=1; draw(); }}
window.fitView=fitView; window.fillH=fillH; window.zoom1=zoom1;

function draw(){{
  if(!img)return;
  cv.width=cv.clientWidth; cv.height=cv.clientHeight;
  ctx.fillStyle='#000'; ctx.fillRect(0,0,cv.width,cv.height);
  ctx.imageSmoothingEnabled=Z<2;
  ctx.drawImage(img, panX, panY, imgW*Z, imgH*Z);
  for(const r of regions){{
    ctx.fillStyle=COLORS[r.roi]+'55'; ctx.strokeStyle=COLORS[r.roi]; ctx.lineWidth=2;
    if(r.shape==='rect'){{
      const [a,b]=i2c(...txPx(r.coords[0],r.coords[1])), [c,d]=i2c(...txPx(r.coords[2],r.coords[3]));
      ctx.fillRect(a,b,c-a,d-b); ctx.strokeRect(a,b,c-a,d-b);
    }} else if(r.shape==='poly'){{
      ctx.beginPath();
      r.coords.forEach((p,i)=>{{const [x,y]=i2c(...txPx(p[0],p[1])); i?ctx.lineTo(x,y):ctx.moveTo(x,y);}});
      ctx.closePath(); ctx.fill(); ctx.stroke();
    }}
  }}
  if(polyPts.length){{
    ctx.strokeStyle=COLORS[curRoi]; ctx.fillStyle=COLORS[curRoi]+'44'; ctx.lineWidth=2;
    ctx.beginPath();
    polyPts.forEach((p,i)=>{{const [x,y]=i2c(...txPx(p[0],p[1])); i?ctx.lineTo(x,y):ctx.moveTo(x,y);}});
    if(polyCur){{const [x,y]=i2c(...txPx(polyCur[0],polyCur[1])); ctx.lineTo(x,y);}}
    ctx.stroke();
    polyPts.forEach(p=>{{const [x,y]=i2c(...txPx(p[0],p[1])); ctx.fillRect(x-4,y-4,8,8);}});
  }}
}}
let drag=null, panning=null, shapeMode='rect', polyPts=[], polyCur=null;
function evNorm(e){{const r=cv.getBoundingClientRect();
  const ix=(e.clientX-r.left-panX)/Z, iy=(e.clientY-r.top-panY)/Z;
  return [ix/imgW, iy/imgH];}}
window.setShape=m=>{{shapeMode=m;
  ['rect','poly','pan'].forEach(k=>document.getElementById('mode-'+k).classList.toggle('active',m===k));
  document.getElementById('polyhint').style.display=m==='poly'?'block':'none';
  cv.style.cursor=m==='pan'?'grab':'crosshair'; cancelPoly();}};
window.finishPoly=()=>{{ if(polyPts.length>=3){{
    regions.push({{roi:curRoi,shape:'poly',coords:polyPts.map(p=>[+p[0].toFixed(4),+p[1].toFixed(4)])}});
    renderRegs();}}
  polyPts=[]; polyCur=null; draw();}};
window.cancelPoly=()=>{{polyPts=[]; polyCur=null; draw();}};

cv.addEventListener('wheel',e=>{{ e.preventDefault(); if(!img)return;
  const r=cv.getBoundingClientRect(), cx=e.clientX-r.left, cy=e.clientY-r.top;
  const f=e.deltaY<0?1.2:1/1.2; panX=cx-(cx-panX)*f; panY=cy-(cy-panY)*f; Z*=f; draw(); }},{{passive:false}});
cv.addEventListener('mousedown',e=>{{
  if(shapeMode==='pan'||e.button===1){{ e.preventDefault();
    panning={{x:e.clientX,y:e.clientY,px:panX,py:panY}}; return; }}
  if(shapeMode==='poly'){{ polyPts.push(evNorm(e)); draw(); return; }}
  drag={{start:evNorm(e)}};}});
cv.addEventListener('mousemove',e=>{{
  if(panning){{ panX=panning.px+(e.clientX-panning.x); panY=panning.py+(e.clientY-panning.y); draw(); return; }}
  if(shapeMode==='poly'){{ if(polyPts.length){{polyCur=evNorm(e); draw();}} return; }}
  if(!drag)return; drag.end=evNorm(e); draw();
  const [a,b]=i2c(...txPx(drag.start[0],drag.start[1])),[c,d]=i2c(...txPx(drag.end[0],drag.end[1]));
  ctx.strokeStyle=COLORS[curRoi]; ctx.lineWidth=2; ctx.strokeRect(a,b,c-a,d-b); }});
cv.addEventListener('dblclick',e=>{{ if(shapeMode==='poly'){{e.preventDefault(); finishPoly();}} }});
window.addEventListener('mouseup',()=>{{
  if(panning){{ panning=null; return; }}
  if(shapeMode==='poly'){{ return; }}
  if(drag&&drag.end){{
  const x0=Math.min(drag.start[0],drag.end[0]),y0=Math.min(drag.start[1],drag.end[1]),
        x1=Math.max(drag.start[0],drag.end[0]),y1=Math.max(drag.start[1],drag.end[1]);
  if(x1-x0>0.002&&y1-y0>0.002){{regions.push({{roi:curRoi,shape:'rect',
    coords:[+x0.toFixed(4),+y0.toFixed(4),+x1.toFixed(4),+y1.toFixed(4)]}}); renderRegs();}}
  }} drag=null; draw(); }});

function renderRegs(){{
  document.getElementById('reglist').innerHTML=regions.map((r,i)=>
    `<div class="reg"><span style="color:${{COLORS[r.roi]}}">${{r.roi}}
       <span style="color:var(--dim)">${{r.shape==='poly'?('▲'+r.coords.length):'▭'}}</span></span>
     <button onclick="delReg(${{i}})">삭제</button></div>`).join('')||
    '<span style="color:var(--dim);font-size:12px">영역 없음</span>';
  draw();
}}
window.delReg=i=>{{regions.splice(i,1);renderRegs();}};

async function setRefImage(id){{
  if(!id)return;
  img=new Image(); img.onload=()=>{{imgW=img.naturalWidth;imgH=img.naturalHeight;fillH();}};
  img.src='/api/images/'+id+'/raw';
}}
async function loadTpl(){{
  const proc=document.getElementById('proc').value, model=document.getElementById('model').value;
  await setRefImage(document.getElementById('ref').value);
  if(!model){{document.getElementById('msg').textContent='';return;}}
  const r=await fetch('/api/roi-templates/'+proc+'__'+model);
  if(r.ok){{const t=await r.json(); regions=t.regions||[];
    const a=t.adjust||{{}}; setAdj(a.dx||0,a.dy||0,a.scale||1);
    document.getElementById('msg').textContent='기존 템플릿 로드('+regions.length+'영역)';}}
  else {{regions=[]; document.getElementById('msg').textContent='새 템플릿';}}
  renderRegs();
}}
function setAdj(x,y,s){{dx=x;dy=y;scale=s;
  document.getElementById('dx').value=x; document.getElementById('dxv').textContent=x;
  document.getElementById('dy').value=y; document.getElementById('dyv').textContent=y;
  document.getElementById('sc').value=Math.round(s*100); document.getElementById('scv').textContent=s.toFixed(2);}}
async function saveTpl(){{
  const body={{process:document.getElementById('proc').value,model:document.getElementById('model').value,
    regions:regions,ref_image_id:document.getElementById('ref').value}};
  if(!body.model){{document.getElementById('msg').textContent='제품 모델명을 입력하세요';return;}}
  const r=await fetch('/api/roi-templates',{{method:'POST',headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify(body)}});
  document.getElementById('msg').textContent=r.ok?'저장됨':'저장 실패'; refresh();
}}
async function autoAlign(){{
  const proc=document.getElementById('proc').value, model=document.getElementById('model').value;
  const ref=document.getElementById('ref').value;
  if(!model||!ref){{document.getElementById('msg').textContent='모델 저장 + 참조 이미지 필요';return;}}
  if(!regions.length){{document.getElementById('msg').textContent='먼저 템플릿을 저장하세요';return;}}
  const r=await fetch('/api/roi-templates/'+proc+'__'+model+'/align/'+ref);
  if(!r.ok){{document.getElementById('msg').textContent='정렬 실패(템플릿 저장 여부 확인)';return;}}
  const a=await r.json(); setAdj(a.dx,a.dy,scale);
  document.getElementById('msg').textContent='자동 정렬 dx='+a.dx+' dy='+a.dy+' → 슬라이더 반영(오버레이 확인)';
  draw();
}}
async function savePx(){{
  const model=document.getElementById('model').value;
  const ref=document.getElementById('ref').value;
  if(!model){{document.getElementById('msg').textContent='제품 모델명을 입력하세요';return;}}
  if(!ref){{document.getElementById('msg').textContent='참조 이미지를 선택하세요(실제 크기 기준)';return;}}
  let px; try{{ px=JSON.parse(document.getElementById('pxjson').value); }}
  catch(e){{ document.getElementById('msg').textContent='JSON 파싱 오류'; return; }}
  const body={{process:document.getElementById('proc').value,model:model,regions:px,
    ref_image_id:ref,coord_mode:'px'}};
  const r=await fetch('/api/roi-templates',{{method:'POST',headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify(body)}});
  if(r.ok){{const t=await r.json(); regions=t.regions||[]; renderRegs();
    document.getElementById('msg').textContent='픽셀 좌표 저장·정규화 완료('+regions.length+'영역)';}}
  else {{const e=await r.json(); document.getElementById('msg').textContent='실패: '+(e.detail||'');}}
  refresh();
}}
async function applyTpl(){{
  const proc=document.getElementById('proc').value, model=document.getElementById('model').value;
  if(!model){{document.getElementById('amsg').textContent='모델을 먼저 저장하세요';return;}}
  const scope=document.getElementById('applyscope').value;
  const body={{dx:dx,dy:dy,scale:scale,save_adjust:document.getElementById('saveadj').checked,
    auto_align:document.getElementById('autoalign').checked}};
  if(scope==='one') body.image_ids=[document.getElementById('ref').value];
  document.getElementById('amsg').textContent='적용 중…';
  const r=await fetch('/api/roi-templates/'+proc+'__'+model+'/apply',
    {{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(body)}});
  const j=await r.json();
  document.getElementById('amsg').textContent=r.ok?(j.applied+'장에 ROI 라벨 생성됨'):'적용 실패';
}}
['dx','dy','sc'].forEach(id=>document.getElementById(id).oninput=e=>{{
  if(id==='sc'){{scale=e.target.value/100; document.getElementById('scv').textContent=scale.toFixed(2);}}
  else if(id==='dx'){{dx=+e.target.value; document.getElementById('dxv').textContent=dx;}}
  else {{dy=+e.target.value; document.getElementById('dyv').textContent=dy;}}
  draw();}});

let procRois={{}}, allRois=[];   // 공정별 ROI 세트 / 전역 폴백
function buildRois(){{
  const p=document.getElementById('proc').value;
  const list=(procRois[p] && procRois[p].length) ? procRois[p] : allRois;
  rois=list;
  if(!rois.includes(curRoi)) curRoi=rois[0];
  document.getElementById('rois').innerHTML=rois.map((r,i)=>
    `<span class="roibtn${{r===curRoi?' active':''}}" style="color:${{COLORS[r]||'#ccc'}}" data-r="${{r}}">${{r}}</span>`).join('')
    + (procRois[p]? '' : ' <span style="color:var(--dim);font-size:11px">(공정 ROI 미정의 → 전역)</span>');
  // ROI 팔레트 버튼만 바인딩(#rois 스코프). 도형 토글(mode-*)의 onclick은 건드리지 않는다.
  document.querySelectorAll('#rois .roibtn').forEach(el=>el.onclick=()=>{{
    document.querySelectorAll('#rois .roibtn').forEach(x=>x.classList.remove('active'));
    el.classList.add('active'); curRoi=el.dataset.r;}});
}}
async function refresh(){{
  const procs=await fetch('/api/processes').then(r=>r.json());
  procRois={{}}; procs.forEach(p=>procRois[p.id]=p.rois);
  document.getElementById('proc').innerHTML=procs.map(p=>
    `<option value="${{p.id}}">${{p.name}}${{p.defined?'':' · ROI 미정의'}}</option>`).join('');
  document.getElementById('proc').onchange=buildRois;
  const imgs=await fetch('/api/images').then(r=>r.json());
  const ref=document.getElementById('ref');
  ref.innerHTML=imgs.map(im=>`<option>${{im.id}}</option>`).join('');
  ref.onchange=()=>setRefImage(ref.value);
  if(imgs.length) setRefImage(imgs[0].id);
  buildRois();
  const tpls=await fetch('/api/roi-templates').then(r=>r.json());
  document.querySelector('#tlist tbody').innerHTML=tpls.map(t=>{{const a=t.adjust||{{}};
    return `<tr><td>${{t.process}}</td><td>${{t.model}}</td><td>${{(t.regions||[]).length}}</td>
    <td>${{(a.dx||0)}}, ${{(a.dy||0)}}, ${{(a.scale||1).toFixed(2)}}</td>
    <td><a class="btn" style="padding:3px 8px" onclick="pick('${{t.process}}','${{t.model}}')">편집</a></td></tr>`;}}).join('');
}}
window.pick=(p,m)=>{{document.getElementById('proc').value=p;document.getElementById('model').value=m;buildRois();loadTpl();}};
document.getElementById('rois').innerHTML='';
fetch('/api/schema').then(r=>r.json()).then(sc=>{{
  allRois=sc.rois.filter(r=>r!=='background');
  refresh();
}});
</script></body></html>"""


def datasets_page() -> str:
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>CellSeg — 데이터셋</title>{_STYLE}</head><body>{_NAV}
<main>
  <h3>데이터셋 구성 (③)</h3>
  <p style="color:var(--dim)">라벨된 이미지를 골라 불변 스냅샷 데이터셋 버전을 만듭니다
  (lot 단위 train/val/test 분할). <b>M1</b>은 ROI 라벨 이미지, <b>M2</b>는 결함 라벨
  이미지가 필요하며 <b>GOOD(정상)</b> 이미지도 M2 네거티브로 함께 넣으면 과검이 줄어듭니다.</p>
  <div class="row">
    <input id="dsid" placeholder="데이터셋 ID (예: ds_myline)" value="ds_myline">
    <label style="margin:0">val</label><input id="val" type="number" value="0.15" step="0.05" style="width:80px">
    <label style="margin:0">test</label><input id="test" type="number" value="0.15" step="0.05" style="width:80px">
    <button class="btn primary" onclick="build()">데이터셋 생성</button>
    <span id="msg" style="color:var(--dim);font-size:12px"></span>
  </div>
  <div class="row" style="margin-top:8px">
    <label style="margin:0">필터</label>
    <select id="lfilter" onchange="renderPick()">
      <option value="any">라벨된 전체(ROI 또는 결함)</option>
      <option value="roi">ROI 라벨(M1용)</option>
      <option value="defect">결함 라벨(M2용)</option>
      <option value="good">GOOD 후보(ROI만·결함 없음 → M2 네거티브)</option>
      <option value="all">모든 이미지</option>
    </select>
    <button class="btn" onclick="selectAllShown()">보이는 항목 전체 선택</button>
    <button class="btn" onclick="clearSel()">선택 해제</button>
    <span id="selcnt" style="color:var(--dim);font-size:12px"></span>
  </div>
  <h4 style="margin-top:14px">이미지 선택 <span style="color:var(--dim);font-size:12px">(뱃지: ROI/결함 라벨 유무)</span></h4>
  <div class="grid" id="pick"></div>
  <h4 style="margin-top:22px">데이터셋 버전</h4>
  <table id="dslist"><thead><tr><th>ID</th><th>버전</th><th>이미지</th>
    <th>train/val/test</th><th>생성</th></tr></thead><tbody></tbody></table>
</main>
<script>
let selected=new Set(), allImgs=[];
function passFilter(im){{
  const f=document.getElementById('lfilter').value;
  if(f==='all') return true;
  if(f==='roi') return im.roi_labeled;
  if(f==='defect') return im.defect_labeled;
  if(f==='good') return im.roi_labeled && !im.defect_labeled;
  return im.roi_labeled || im.defect_labeled;   // any
}}
function badge(on,txt,col){{ return `<span class="badge" style="color:${{on?col:'#8a94a0'}}">${{on?'✅':'—'}} ${{txt}}</span>`; }}
function renderPick(){{
  const imgs=allImgs.filter(passFilter);
  document.getElementById('pick').innerHTML = imgs.map(im=>`
    <div class="thumb" data-id="${{im.id}}" onclick="toggle('${{im.id}}',this)"
         style="cursor:pointer;outline:${{selected.has(im.id)?'2px solid var(--accent)':''}}">
      <img src="/api/images/${{im.id}}/thumb">
      <div class="cap">${{im.id}}<br>${{badge(im.roi_labeled,'ROI','#4ecde6')}} ${{badge(im.defect_labeled,'결함','#2ecc71')}}</div></div>`).join('')
    || '<p style="color:var(--dim)">해당 조건의 이미지가 없습니다.</p>';
  updateCnt();
}}
function updateCnt(){{ document.getElementById('selcnt').textContent='선택 '+selected.size+'장'; }}
window.selectAllShown=()=>{{ allImgs.filter(passFilter).forEach(im=>selected.add(im.id)); renderPick(); }};
window.clearSel=()=>{{ selected.clear(); renderPick(); }};
async function refresh(){{
  allImgs=await fetch('/api/images').then(r=>r.json());
  renderPick();
  const ds=await fetch('/api/datasets').then(r=>r.json());
  document.querySelector('#dslist tbody').innerHTML = ds.map(d=>`<tr>
    <td>${{d.dataset_id}}</td><td>v${{d.version}}</td><td>${{d.num_items}}</td>
    <td>${{d.splits.train}}/${{d.splits.val}}/${{d.splits.test}}</td>
    <td>${{(d.created_at||'').slice(0,19)}}</td></tr>`).join('');
}}
function toggle(id,el){{ if(selected.has(id)){{selected.delete(id);el.style.outline='';}}
  else{{selected.add(id);el.style.outline='2px solid var(--accent)';}} updateCnt(); }}
async function build(){{
  if(!selected.size){{document.getElementById('msg').textContent='이미지를 선택하세요';return;}}
  const body={{dataset_id:document.getElementById('dsid').value,
    image_ids:[...selected],val_ratio:+document.getElementById('val').value,
    test_ratio:+document.getElementById('test').value}};
  const r=await fetch('/api/datasets',{{method:'POST',headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify(body)}}).then(r=>r.json());
  document.getElementById('msg').textContent='v'+r.version+' 생성 ('+r.num_items+'장)';
  selected.clear(); refresh();
}}
refresh();
</script></body></html>"""


def train_page() -> str:
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>CellSeg — 학습</title>{_STYLE}</head><body>{_NAV}
<main>
  <h3>모델 학습 (④)</h3>
  <div class="row">
    <label style="margin:0">데이터셋</label>
    <select id="ds"></select>
    <label style="margin:0">대상</label>
    <select id="target">
      <option value="roi">ROI 분할 (M1)</option>
      <option value="defect" selected>결함 (M2)</option>
    </select>
    <label style="margin:0">iters</label><input id="iters" type="number" value="500" style="width:90px">
    <label style="margin:0">crop</label><input id="crop" type="number" value="256" style="width:90px">
    <label style="margin:0">width</label><input id="width" type="number" value="16" style="width:70px">
    <label style="margin:0" title="ROI 학습 시 경계 ±Npx를 손실에서 무시(0=off)">경계무시</label>
    <input id="bignore" type="number" value="0" style="width:60px">
    <button class="btn primary" onclick="start()">학습 시작</button>
    <span id="msg" style="color:var(--dim);font-size:12px"></span>
  </div>
  <div style="margin-top:14px">
    <div class="row"><b id="jstat">—</b><span id="jprog" style="color:var(--dim)"></span></div>
    <div class="bar"><div id="pbar" style="width:0%"></div></div>
    <div id="log"></div>
  </div>
  <h4 style="margin-top:20px">학습 잡</h4>
  <table id="jobs"><thead><tr><th>잡</th><th>데이터셋</th><th>상태</th><th>iter</th>
    <th>최종손실</th><th>모델</th></tr></thead><tbody></tbody></table>
</main>
<script>
let poll=null, cur=null;
async function refresh(){{
  const ds=await fetch('/api/datasets').then(r=>r.json());
  const sel=document.getElementById('ds');
  sel.innerHTML=ds.map(d=>`<option value="${{d.dataset_id}}:${{d.version}}">${{d.dataset_id}} v${{d.version}} (${{d.num_items}})</option>`).join('');
  const jobs=await fetch('/api/train/jobs').then(r=>r.json());
  document.querySelector('#jobs tbody').innerHTML=jobs.map(j=>`<tr>
    <td>${{j.job_id}}</td><td>${{j.dataset_id}} v${{j.dataset_version}}</td>
    <td>${{j.status}}</td><td>${{j.iteration}}/${{j.max_iters}}</td>
    <td>${{j.last_metric&&j.last_metric.loss!=null?j.last_metric.loss.toFixed(3):'—'}}</td>
    <td>${{j.model_version_id||''}}</td></tr>`).join('');
}}
async function start(){{
  const [dsid,ver]=document.getElementById('ds').value.split(':');
  const body={{dataset_id:dsid,version:+ver,target:document.getElementById('target').value,
    max_iters:+document.getElementById('iters').value,
    crop_size:+document.getElementById('crop').value,width:+document.getElementById('width').value,
    roi_boundary_ignore:+document.getElementById('bignore').value}};
  const r=await fetch('/api/train',{{method:'POST',headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify(body)}}).then(r=>r.json());
  if(r.error){{document.getElementById('msg').textContent=r.error;return;}}
  cur=r.job_id; document.getElementById('msg').textContent='시작: '+cur;
  if(poll)clearInterval(poll); poll=setInterval(track,1500); track();
}}
async function track(){{
  if(!cur)return;
  const j=await fetch('/api/train/jobs/'+cur).then(r=>r.json());
  document.getElementById('jstat').textContent=j.status;
  document.getElementById('jprog').textContent=' '+j.iteration+'/'+j.max_iters;
  document.getElementById('pbar').style.width=(100*j.progress)+'%';
  document.getElementById('log').textContent=(j.metrics||[]).map(m=>
    'iter '+m.iteration+'  loss '+(m.loss!=null?m.loss.toFixed(4):'-')+
    (m.instance_recall!=null?('  recall '+(+m.instance_recall).toFixed(3)):'')).join('\\n');
  refresh();
  if(['completed','failed','cancelled'].includes(j.status)){{clearInterval(poll);poll=null;
    document.getElementById('msg').textContent=j.status+(j.model_version_id?(' → '+j.model_version_id):'');}}
}}
refresh();
</script></body></html>"""
