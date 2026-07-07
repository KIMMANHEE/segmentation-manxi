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
  <a href="/">① 이미지</a><a href="/datasets">③ 데이터셋</a>
  <a href="/train">④ 학습</a><a href="/dashboard">운영 모니터</a>
  <span style="flex:1"></span><a href="/docs">API</a>
</header>
"""


def home_page() -> str:
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>CellSeg — 워크플로</title>{_STYLE}</head><body>{_NAV}
<main>
  <p style="color:var(--dim)">내 이미지로 <b>이미지 작업 → 라벨링 → 데이터셋 → 학습 → 추론·확인</b>을
  순서대로 진행하세요.</p>
  <div class="steps" id="steps"></div>
  <h3 style="margin-top:26px">이미지 <span id="imgcnt" style="color:var(--dim)"></span></h3>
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
    <button class="btn" onclick="loadModel()">모델 로드</button>
    <button class="btn primary" onclick="runAll()">전체 이미지 검사</button>
    <span id="imsg" style="color:var(--dim);font-size:12px"></span>
  </div>
  <div class="grid" id="gallery"></div>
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
  const models = await fetch('/api/models').then(r=>r.json());
  const isM1 = m => m.model_name==='roi_parser_fastscnn';
  const opt = m => `<option value="${{m.version_id}}">${{m.version_id}} (${{m.state}})</option>`;
  document.getElementById('model').innerHTML = models.filter(m=>!isM1(m)).map(opt).join('')
    || '<option value="">학습된 M2 없음</option>';
  document.getElementById('m1model').innerHTML =
    '<option value="">없음 (단일 ROI)</option>' + models.filter(isM1).map(opt).join('');
}}
async function loadModel(){{
  const mv=document.getElementById('model').value; if(!mv)return;
  const m1=document.getElementById('m1model').value;
  document.getElementById('imsg').textContent='로딩 중…';
  const body={{model_version_id:mv,roi:'electrode'}};
  if(m1) body.m1_model_version_id=m1;
  const r=await fetch('/api/inference/load',{{method:'POST',headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify(body)}}).then(r=>r.json());
  document.getElementById('imsg').textContent='로드됨: '+(r.loaded||r.detail||'실패')
    +(r.mode?(' ['+r.mode+']'):'');
}}
async function runAll(){{
  document.getElementById('imsg').textContent='검사 중…';
  const r=await fetch('/api/inference/run_all',{{method:'POST'}}).then(r=>r.json());
  document.getElementById('imsg').textContent=r.detail||(r.inspected+'장 검사: '+JSON.stringify(r.verdicts));
  refresh();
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


def datasets_page() -> str:
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>CellSeg — 데이터셋</title>{_STYLE}</head><body>{_NAV}
<main>
  <h3>데이터셋 구성 (③)</h3>
  <p style="color:var(--dim)">라벨된 이미지를 골라 불변 스냅샷 데이터셋 버전을 만듭니다
  (lot 단위 train/val/test 분할).</p>
  <div class="row">
    <input id="dsid" placeholder="데이터셋 ID (예: ds_myline)" value="ds_myline">
    <label style="margin:0">val</label><input id="val" type="number" value="0.15" step="0.05" style="width:80px">
    <label style="margin:0">test</label><input id="test" type="number" value="0.15" step="0.05" style="width:80px">
    <button class="btn primary" onclick="build()">데이터셋 생성</button>
    <span id="msg" style="color:var(--dim);font-size:12px"></span>
  </div>
  <h4 style="margin-top:18px">라벨된 이미지 선택</h4>
  <div class="grid" id="pick"></div>
  <h4 style="margin-top:22px">데이터셋 버전</h4>
  <table id="dslist"><thead><tr><th>ID</th><th>버전</th><th>이미지</th>
    <th>train/val/test</th><th>생성</th></tr></thead><tbody></tbody></table>
</main>
<script>
let selected=new Set();
async function refresh(){{
  const imgs=(await fetch('/api/images').then(r=>r.json())).filter(i=>i.labeled);
  document.getElementById('pick').innerHTML = imgs.map(im=>`
    <div class="thumb" onclick="toggle('${{im.id}}',this)" style="cursor:pointer">
      <img src="/api/images/${{im.id}}/thumb">
      <div class="cap">${{im.id}}</div></div>`).join('')
    || '<p style="color:var(--dim)">라벨된 이미지가 없습니다. /editor 에서 라벨하세요.</p>';
  const ds=await fetch('/api/datasets').then(r=>r.json());
  document.querySelector('#dslist tbody').innerHTML = ds.map(d=>`<tr>
    <td>${{d.dataset_id}}</td><td>v${{d.version}}</td><td>${{d.num_items}}</td>
    <td>${{d.splits.train}}/${{d.splits.val}}/${{d.splits.test}}</td>
    <td>${{(d.created_at||'').slice(0,19)}}</td></tr>`).join('');
}}
function toggle(id,el){{ if(selected.has(id)){{selected.delete(id);el.style.outline='';}}
  else{{selected.add(id);el.style.outline='2px solid var(--accent)';}} }}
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
    crop_size:+document.getElementById('crop').value,width:+document.getElementById('width').value}};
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
