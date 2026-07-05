"""운영자 실시간 모니터링 화면 (기획서 7.1 RES-01/02/03/04).

자립형 HTML(외부 CDN 의존 없음) — FastAPI가 /dashboard 로 서빙한다.
1초 주기 헬스비트(WebSocket, INF-10)와 통계 API를 표시한다.
본격 UI(React + OpenSeadragon 딥줌 뷰어)는 Phase 2 별도 트랙이며,
이 화면은 운영 최소 요건(판정 배지/통계/Pareto/레이턴시 게이지/알람)을 담당한다.
"""

DASHBOARD_HTML = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>CellSeg Inspector — 운영 모니터</title>
<style>
  :root { --bg:#111418; --card:#1b2027; --fg:#e6e9ec; --dim:#8a94a0;
          --ok:#2ecc71; --ng:#e74c3c; --recheck:#f39c12; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg);
         font-family:system-ui,'Noto Sans KR',sans-serif; }
  header { padding:14px 22px; border-bottom:1px solid #2a313a;
           display:flex; align-items:center; gap:14px; }
  header h1 { font-size:17px; margin:0; font-weight:600; }
  #conn { font-size:12px; color:var(--dim); }
  main { display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr));
         gap:14px; padding:18px 22px; }
  .card { background:var(--card); border-radius:10px; padding:16px 18px; }
  .card h2 { font-size:13px; color:var(--dim); margin:0 0 10px; font-weight:600;
             text-transform:uppercase; letter-spacing:.04em; }
  .big { font-size:34px; font-weight:700; }
  .verdict-OK { color:var(--ok); } .verdict-NG { color:var(--ng); }
  .verdict-RECHECK { color:var(--recheck); }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  td, th { padding:4px 6px; text-align:left; border-bottom:1px solid #262d36; }
  th { color:var(--dim); font-weight:500; }
  .bar { height:8px; background:#2a313a; border-radius:4px; overflow:hidden; }
  .bar > div { height:100%; background:var(--ok); transition:width .3s; }
  .bar.over > div { background:var(--ng); }
  #alarms li { color:var(--ng); margin-bottom:6px; font-size:14px; }
  #alarms .empty { color:var(--dim); font-size:13px; }
  .badge { display:inline-block; padding:2px 10px; border-radius:10px;
           font-size:12px; font-weight:700; }
  .badge.OK { background:rgba(46,204,113,.15); color:var(--ok); }
  .badge.NG { background:rgba(231,76,60,.15); color:var(--ng); }
  .badge.RECHECK { background:rgba(243,156,18,.15); color:var(--recheck); }
</style>
</head>
<body>
<header>
  <h1>CellSeg Inspector — 실시간 검사 모니터</h1>
  <span id="conn">연결 중…</span>
</header>
<main>
  <div class="card">
    <h2>최근 판정</h2>
    <div class="big" id="last-verdict">—</div>
    <div id="last-id" style="color:var(--dim);font-size:12px"></div>
  </div>
  <div class="card">
    <h2>판정 분포</h2>
    <table id="verdicts"><tbody></tbody></table>
  </div>
  <div class="card">
    <h2>레이턴시 (E2E)</h2>
    <div><span class="big" id="p99">—</span> <span style="color:var(--dim)">ms p99</span></div>
    <div class="bar" id="lat-bar"><div style="width:0%"></div></div>
    <div style="color:var(--dim);font-size:12px;margin-top:6px" id="lat-detail"></div>
  </div>
  <div class="card">
    <h2>결함 유형 Pareto</h2>
    <table id="pareto"><tbody></tbody></table>
  </div>
  <div class="card">
    <h2>알람</h2>
    <ul id="alarms" style="margin:0;padding-left:18px"><li class="empty">알람 없음</li></ul>
  </div>
  <div class="card" style="grid-column:1/-1">
    <h2>최근 검사</h2>
    <table id="recent">
      <thead><tr><th>ID</th><th>이미지</th><th>판정</th><th>모델</th><th>룰</th><th>시각</th></tr></thead>
      <tbody></tbody>
    </table>
  </div>
</main>
<script>
const budgetMs = 30;  // KPI-01 (데모 CPU에선 초과 표시가 정상)
function fmtRow(cells) { return '<tr>' + cells.map(c => '<td>' + c + '</td>').join('') + '</tr>'; }

async function refresh() {
  try {
    const [stats, alarms, recent] = await Promise.all([
      fetch('/api/stats').then(r => r.json()),
      fetch('/api/alarms').then(r => r.json()),
      fetch('/api/inspections?limit=10').then(r => r.json()),
    ]);
    const vb = document.querySelector('#verdicts tbody');
    vb.innerHTML = Object.entries(stats.verdicts || {}).map(([k, v]) =>
      fmtRow(['<span class="badge ' + k + '">' + k + '</span>', v])).join('');
    const pb = document.querySelector('#pareto tbody');
    pb.innerHTML = (stats.defect_pareto || []).slice(0, 8).map(p => fmtRow(p)).join('');
    const al = document.getElementById('alarms');
    al.innerHTML = alarms.length
      ? alarms.map(a => '<li>[' + a.kind + '] ' + a.message + '</li>').join('')
      : '<li class="empty">알람 없음</li>';
    const rb = document.querySelector('#recent tbody');
    rb.innerHTML = recent.map(r => fmtRow([
      r.id, r.image_id, '<span class="badge ' + r.verdict + '">' + r.verdict + '</span>',
      r.model_version_id || '—', r.rule_version_id || '—', r.created_at])).join('');
    if (recent.length) {
      document.getElementById('last-verdict').textContent = recent[0].verdict;
      document.getElementById('last-verdict').className = 'big verdict-' + recent[0].verdict;
      document.getElementById('last-id').textContent = recent[0].image_id;
    }
  } catch (e) { /* 서버 재기동 중 무시 */ }
}

function connectWs() {
  const ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://')
                           + location.host + '/ws/health');
  ws.onopen = () => document.getElementById('conn').textContent = '● 헬스비트 연결됨';
  ws.onclose = () => { document.getElementById('conn').textContent = '○ 재연결 중…';
                       setTimeout(connectWs, 2000); };
  ws.onmessage = (ev) => {
    const h = JSON.parse(ev.data);
    const lat = h.latency || {};
    const p99 = lat.p99_ms || 0;
    document.getElementById('p99').textContent = p99 ? p99.toFixed(0) : '—';
    const bar = document.getElementById('lat-bar');
    bar.classList.toggle('over', p99 > budgetMs);
    bar.firstElementChild.style.width = Math.min(100, p99 / budgetMs * 50) + '%';
    document.getElementById('lat-detail').textContent =
      'p50 ' + (lat.p50_ms || 0).toFixed(0) + 'ms · mean ' + (lat.mean_ms || 0).toFixed(0)
      + 'ms · 모델 ' + (h.model_version || '—') + ' · 룰 v' + (h.rule_version || '—');
  };
}
connectWs();
refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""
