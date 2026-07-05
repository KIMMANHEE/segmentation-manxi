"""모델 비교 뷰 (기획서 7.2 RES-16).

동일 이미지에 대한 2개 모델(예: production vs shadow) 결과를 좌우 동기화
팬/줌으로 비교하는 자립형 페이지. 판정 배지·인스턴스 수 차이·한쪽에만 있는
검출(불일치) 목록을 함께 보여준다.
"""

COMPARE_HTML = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>CellSeg 모델 비교 — __IMAGE_ID__</title>
<style>
  :root { --bg:#111418; --card:#1b2027; --fg:#e6e9ec; --dim:#8a94a0; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); display:flex;
         flex-direction:column; height:100vh;
         font-family:system-ui,'Noto Sans KR',sans-serif; }
  header { padding:10px 18px; border-bottom:1px solid #2a313a; display:flex;
           gap:20px; align-items:center; font-size:13px; }
  header h1 { font-size:15px; margin:0; }
  .badge { padding:2px 10px; border-radius:10px; font-weight:700; font-size:12px; }
  .badge.OK { background:rgba(46,204,113,.15); color:#2ecc71; }
  .badge.NG { background:rgba(231,76,60,.15); color:#e74c3c; }
  .badge.RECHECK { background:rgba(243,156,18,.15); color:#f39c12; }
  #panes { flex:1; display:flex; }
  .pane { flex:1; position:relative; border-right:1px solid #2a313a; }
  .pane canvas { display:block; width:100%; height:100%; }
  .pane .tag { position:absolute; top:8px; left:8px; background:rgba(0,0,0,.6);
               padding:4px 10px; border-radius:6px; font-size:12px; }
  #diff { height:120px; overflow-y:auto; background:var(--card);
          border-top:1px solid #2a313a; padding:8px 16px; font-size:12px; }
  #diff b { color:#f39c12; }
</style>
</head>
<body>
<header>
  <h1>모델 비교 — __IMAGE_ID__</h1>
  <span>좌: <code id="lv">__LEFT__</code> <span class="badge" id="lb">—</span></span>
  <span>우: <code id="rv">__RIGHT__</code> <span class="badge" id="rb">—</span></span>
  <span style="color:var(--dim)">휠 줌·드래그 팬은 양쪽 동기화 (RES-16)</span>
</header>
<div id="panes">
  <div class="pane"><canvas id="cl"></canvas><div class="tag">production(좌)</div></div>
  <div class="pane"><canvas id="cr"></canvas><div class="tag">비교 모델(우)</div></div>
</div>
<div id="diff">불일치 분석 로딩 중…</div>
<script>
const IMAGE_ID="__IMAGE_ID__", LEFT="__LEFT__", RIGHT="__RIGHT__";
let info=null, data=null;
let z=0.2, ox=0, oy=0;                 // 공유 뷰 상태 → 동기화 스크롤
const cache=new Map();
const CL=document.getElementById('cl'), CR=document.getElementById('cr');

function getTile(l,x,y){
  const k=`${l}/${x}_${y}`;
  if (cache.has(k)) return cache.get(k);
  const img=new Image(); img.onload=drawBoth;
  img.src=`/api/pyramids/${IMAGE_ID}/tile/${l}/${x}/${y}`;
  cache.set(k,img); return img;
}
function drawPane(cv, insts, color){
  const ctx=cv.getContext('2d');
  cv.width=cv.clientWidth; cv.height=cv.clientHeight;
  ctx.fillStyle='#0b0e11'; ctx.fillRect(0,0,cv.width,cv.height);
  if(!info) return;
  const L=Math.max(0,Math.min(info.num_levels-1,Math.floor(Math.log2(1/z))));
  const lv=info.levels[L], s=z*Math.pow(2,L), t=info.tile_size;
  const x0=Math.max(0,Math.floor(-ox/(t*s))), y0=Math.max(0,Math.floor(-oy/(t*s)));
  const x1=Math.min(lv.tiles_x-1,Math.ceil((cv.width-ox)/(t*s)));
  const y1=Math.min(lv.tiles_y-1,Math.ceil((cv.height-oy)/(t*s)));
  ctx.imageSmoothingEnabled=s<1;
  for(let ty=y0;ty<=y1;ty++)for(let tx=x0;tx<=x1;tx++){
    const img=getTile(L,tx,ty);
    if(img.complete&&img.naturalWidth)
      ctx.drawImage(img,ox+tx*t*s,oy+ty*t*s,img.naturalWidth*s,img.naturalHeight*s);
  }
  for(const it of insts||[]){
    const [by0,bx0,by1,bx1]=it.bbox, pad=3/Math.max(z,.01);
    ctx.strokeStyle=color; ctx.lineWidth=2;
    ctx.strokeRect(ox+(bx0-pad)*z, oy+(by0-pad)*z,
                   Math.max((bx1-bx0+2*pad)*z,6), Math.max((by1-by0+2*pad)*z,6));
    if(z>0.3){ ctx.fillStyle=color; ctx.font='11px sans-serif';
      ctx.fillText(it.label, ox+bx0*z, oy+by0*z-4); }
  }
}
function drawBoth(){
  drawPane(CL, data?.left?.instances, '#4ecde6');
  drawPane(CR, data?.right?.instances, '#f1c40f');
}
window.addEventListener('resize', drawBoth);
let drag=false,lx=0,ly=0;
for (const cv of [CL,CR]){
  cv.addEventListener('mousedown',e=>{drag=true;lx=e.clientX;ly=e.clientY;});
  cv.addEventListener('wheel',e=>{
    e.preventDefault();
    const f=e.deltaY<0?1.25:0.8;
    ox=e.offsetX-(e.offsetX-ox)*f; oy=e.offsetY-(e.offsetY-oy)*f; z*=f; drawBoth();
  },{passive:false});
}
window.addEventListener('mouseup',()=>drag=false);
window.addEventListener('mousemove',e=>{
  if(!drag)return;
  ox+=e.clientX-lx; oy+=e.clientY-ly; lx=e.clientX; ly=e.clientY; drawBoth();
});

function bboxKey(b){ return b.map(v=>Math.round(v/8)).join(','); }  // 근사 매칭
async function load(){
  [info, data] = await Promise.all([
    fetch(`/api/pyramids/${IMAGE_ID}/info`).then(r=>r.json()),
    fetch(`/api/images/${IMAGE_ID}/compare?left=${LEFT}&right=${RIGHT}`).then(r=>r.json()),
  ]);
  for (const [side, el] of [['left','lb'],['right','rb']]){
    const v=data[side]?.verdict||'—';
    const b=document.getElementById(el); b.textContent=v; b.className='badge '+v;
  }
  const lk=new Set((data.left?.instances||[]).map(i=>bboxKey(i.bbox)));
  const rk=new Set((data.right?.instances||[]).map(i=>bboxKey(i.bbox)));
  const onlyL=(data.left?.instances||[]).filter(i=>!rk.has(bboxKey(i.bbox)));
  const onlyR=(data.right?.instances||[]).filter(i=>!lk.has(bboxKey(i.bbox)));
  document.getElementById('diff').innerHTML =
    `<b>판정 ${data.left?.verdict===data.right?.verdict?'일치':'불일치'}</b> · `
    + `좌 검출 ${data.left?.instances?.length||0} / 우 검출 ${data.right?.instances?.length||0}<br>`
    + `좌에만: ${onlyL.map(i=>`${i.label}@(${i.bbox[0]},${i.bbox[1]})`).join(', ')||'없음'}<br>`
    + `우에만: ${onlyR.map(i=>`${i.label}@(${i.bbox[0]},${i.bbox[1]})`).join(', ')||'없음'}`;
  z=Math.min(CL.clientWidth/info.width, CL.clientHeight/info.height)*0.95;
  ox=(CL.clientWidth-info.width*z)/2; oy=(CL.clientHeight-info.height*z)/2;
  drawBoth();
}
load();
</script>
</body>
</html>
"""


def render_compare(image_id: str, left: str, right: str) -> str:
    return (COMPARE_HTML.replace("__IMAGE_ID__", image_id)
            .replace("__LEFT__", left).replace("__RIGHT__", right))
