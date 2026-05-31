// Phase 3+4 (v2) — Express API for the Ghibli Reference Engine.
//
//   GET /search?q=&n=&diversity=   semantic search with MMR diversity re-ranking
//   GET /map                       cinematic topographic terrain view of all frames
//   GET /map.json                  map data (UMAP coords, clusters, films)
//   GET /health                    { status, frame_count, films, model_versions }
//
// Local only: query embeddings via Ollama (nomic-embed-text), frames served
// statically from frames/deduped/<slug>/<file>.

const express = require("express");
const path = require("path");
const fs = require("fs");
const { spawn } = require("child_process");

const PORT = process.env.PORT || 42001;
const DB_PATH = path.join(__dirname, "references.db");
const FRAMES_DIR = path.join(__dirname, "frames", "deduped");
const MAP_JSON = path.join(__dirname, "map_data.json");
const PY = path.join(__dirname, ".venv", "bin", "python");
const OLLAMA = process.env.OLLAMA_HOST || "http://localhost:11434";
const EMBED_MODEL = "nomic-embed-text";

// ---- load index from SQLite into memory ------------------------------------
function frameIndex(filename) {
  const m = /(\d+)\.jpg$/.exec(filename);
  return m ? parseInt(m[1], 10) : 0;
}

function loadIndex() {
  const { DatabaseSync } = require("node:sqlite");
  const db = new DatabaseSync(DB_PATH, { readOnly: true });
  const rows = db
    .prepare("SELECT filename, caption, embedding, film FROM frames ORDER BY id")
    .all();
  db.close();
  const n = rows.length;
  const I = {
    n,
    filenames: new Array(n),
    captions: new Array(n),
    films: new Array(n),
    tidx: new Float64Array(n), // temporal index within film
    vectors: new Array(n),
    norms: new Float64Array(n),
  };
  for (let i = 0; i < n; i++) {
    I.filenames[i] = rows[i].filename;
    I.captions[i] = rows[i].caption;
    I.films[i] = rows[i].film || rows[i].filename.split("/")[0];
    I.tidx[i] = frameIndex(rows[i].filename);
    const v = Float64Array.from(JSON.parse(rows[i].embedding));
    I.vectors[i] = v;
    let s = 0;
    for (let j = 0; j < v.length; j++) s += v[j] * v[j];
    I.norms[i] = Math.sqrt(s) || 1;
  }
  return I;
}

let INDEX = { n: 0 };
try {
  INDEX = loadIndex();
  const films = new Set(INDEX.films);
  console.log(`Loaded ${INDEX.n} frames across ${films.size} films.`);
} catch (e) {
  console.error("WARN: could not load index (run embed.py first):", e.message);
}

// ---- ollama embedding ------------------------------------------------------
async function embedQuery(text) {
  const r = await fetch(`${OLLAMA}/api/embeddings`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: EMBED_MODEL, prompt: text }),
  });
  if (!r.ok) throw new Error(`ollama embeddings HTTP ${r.status}`);
  return Float64Array.from((await r.json()).embedding);
}

function cosine(a, b, na, nb) {
  let dot = 0;
  const len = Math.min(a.length, b.length);
  for (let j = 0; j < len; j++) dot += a[j] * b[j];
  return dot / (na * nb);
}

// Combined redundancy between two frames: max of embedding similarity and a
// film/temporal-proximity similarity (same film -> >=0.4, rising to 1.0 as the
// frames get temporally adjacent; filename order is the time proxy).
const TEMPORAL_TAU = 60;
function redundancySim(i, j) {
  const emb = cosine(INDEX.vectors[i], INDEX.vectors[j], INDEX.norms[i], INDEX.norms[j]);
  let film = 0;
  if (INDEX.films[i] === INDEX.films[j]) {
    const close = Math.exp(-Math.abs(INDEX.tidx[i] - INDEX.tidx[j]) / TEMPORAL_TAU);
    film = 0.4 + 0.6 * close;
  }
  return Math.max(emb, film);
}

// MMR re-ranking. diversity in [0,1]; lambda = 1 - diversity (relevance weight).
// Hard per-film cap applied when diversity > 0 so default top-12 spans >=3 films
// with no film contributing > cap results.
function searchMMR(qvec, n, diversity) {
  let qn = 0;
  for (let j = 0; j < qvec.length; j++) qn += qvec[j] * qvec[j];
  qn = Math.sqrt(qn) || 1;
  const rel = new Float64Array(INDEX.n);
  for (let i = 0; i < INDEX.n; i++)
    rel[i] = cosine(INDEX.vectors[i], qvec, INDEX.norms[i], qn);

  // candidate pool: top by relevance (keeps MMR cheap on large indexes)
  const pool = Array.from({ length: INDEX.n }, (_, i) => i)
    .sort((a, b) => rel[b] - rel[a])
    .slice(0, Math.max(200, n * 10));

  const lambda = 1 - diversity;
  const cap = diversity > 0 ? Math.max(3, Math.ceil(n / 4)) : Infinity;
  const filmCount = {};
  const selected = [];
  const chosen = new Set();

  while (selected.length < n) {
    let best = -1, bestScore = -Infinity;
    for (const i of pool) {
      if (chosen.has(i)) continue;
      if ((filmCount[INDEX.films[i]] || 0) >= cap) continue;
      let red = 0;
      for (const s of selected) {
        const r = redundancySim(i, s);
        if (r > red) red = r;
      }
      const mmr = lambda * rel[i] - diversity * red;
      if (mmr > bestScore) { bestScore = mmr; best = i; }
    }
    if (best < 0) break;
    chosen.add(best);
    selected.push(best);
    filmCount[INDEX.films[best]] = (filmCount[INDEX.films[best]] || 0) + 1;
  }
  return selected.map((i) => ({
    filename: INDEX.filenames[i],
    caption: INDEX.captions[i],
    film: INDEX.films[i],
    score: Number(rel[i].toFixed(4)),
  }));
}

async function modelVersions() {
  try {
    const j = await (await fetch(`${OLLAMA}/api/tags`)).json();
    const out = {};
    for (const m of j.models || []) out[m.name] = (m.digest || "").slice(0, 12);
    return out;
  } catch {
    return {};
  }
}

const app = express();

// Fully permissive CORS — allow any origin, method, header (local personal tool).
app.use((req, res, next) => {
  res.header("Access-Control-Allow-Origin", req.headers.origin || "*");
  res.header("Access-Control-Allow-Methods", "*");
  res.header("Access-Control-Allow-Headers", "*");
  res.header("Access-Control-Allow-Credentials", "true");
  res.header("Access-Control-Expose-Headers", "*");
  // let images/assets be embedded/fetched cross-origin without blocking
  res.header("Cross-Origin-Resource-Policy", "cross-origin");
  res.header("Timing-Allow-Origin", "*");
  if (req.method === "OPTIONS") return res.sendStatus(204);
  next();
});

app.get("/health", async (req, res) => {
  const films = {};
  for (const f of INDEX.films || []) films[f] = (films[f] || 0) + 1;
  res.json({
    status: INDEX.n > 0 ? "ok" : "empty",
    frame_count: INDEX.n,
    films,
    model_versions: await modelVersions(),
  });
});

app.get("/search", async (req, res) => {
  const q = (req.query.q || "").toString().trim();
  if (!q) return res.status(400).json({ error: "missing query param q" });
  let n = parseInt(req.query.n, 10);
  if (Number.isNaN(n)) n = 12;
  n = Math.max(1, Math.min(50, n));
  let diversity = parseFloat(req.query.diversity);
  if (Number.isNaN(diversity)) diversity = 0.5; // MMR lambda=0.5 default
  diversity = Math.max(0, Math.min(1, diversity));
  if (INDEX.n === 0)
    return res.status(503).json({ error: "index empty; run embed.py" });
  try {
    const qvec = await embedQuery(q);
    res.json(searchMMR(qvec, n, diversity));
  } catch (e) {
    res.status(500).json({ error: e.message });
  }
});

app.use("/frames", express.static(FRAMES_DIR, { maxAge: "1h" }));

// ---- /map ------------------------------------------------------------------
let mapBuilding = null;
function buildMap() {
  if (mapBuilding) return mapBuilding;
  mapBuilding = new Promise((resolve, reject) => {
    const p = spawn(PY, [path.join(__dirname, "map_build.py")], { cwd: __dirname });
    let err = "";
    p.stdout.on("data", (d) => process.stdout.write(`[map] ${d}`));
    p.stderr.on("data", (d) => (err += d));
    p.on("close", (code) => {
      mapBuilding = null;
      code === 0 ? resolve() : reject(new Error(err || `exit ${code}`));
    });
  });
  return mapBuilding;
}

app.get("/map.json", async (req, res) => {
  try {
    if (req.query.rebuild === "1" || !fs.existsSync(MAP_JSON)) await buildMap();
    res.type("application/json").send(fs.readFileSync(MAP_JSON, "utf8"));
  } catch (e) {
    res.status(500).json({ error: e.message });
  }
});

app.get("/map", (req, res) => res.type("html").send(MAP_HTML));

const MAP_HTML = `<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>Ghibli — Visual Terrain</title>
<style>
  *{box-sizing:border-box}
  html,body{margin:0;height:100%;background:#0a0a0a;color:#cfcfcf;overflow:hidden;
    font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
    -webkit-user-select:none;user-select:none}
  #c{display:block;width:100vw;height:100vh;cursor:grab;touch-action:none}
  #c.drag{cursor:grabbing}
  /* search bar */
  #searchwrap{position:fixed;top:16px;left:50%;transform:translateX(-50%);z-index:20;width:min(560px,92vw)}
  #searchbar{display:flex;align-items:center;gap:8px;background:rgba(20,20,22,.92);
    border:1px solid #2c2c30;border-radius:12px;padding:10px 14px;
    box-shadow:0 10px 40px rgba(0,0,0,.55);backdrop-filter:blur(8px)}
  #searchbar svg{flex:none;opacity:.5}
  #q{flex:1;background:transparent;border:0;outline:0;color:#eee;font-size:15px}
  #q::placeholder{color:#666}
  #clear{cursor:pointer;color:#777;font-size:18px;display:none;padding:0 4px}
  #count{color:#777;font-size:12px;white-space:nowrap}
  #results{margin-top:8px;background:rgba(18,18,20,.95);border:1px solid #2a2a2e;
    border-radius:12px;max-height:46vh;overflow:auto;display:none;padding:6px}
  .res{display:flex;gap:10px;padding:7px;border-radius:8px;cursor:pointer;align-items:center}
  .res:hover{background:#1f1f24}
  .res img{width:84px;height:48px;object-fit:cover;border-radius:5px;flex:none;background:#000}
  .res .meta{min-width:0}
  .res .rf{color:#8fb0c9;font-size:10px;text-transform:uppercase;letter-spacing:.06em}
  .res .rc{color:#bbb;font-size:11px;overflow:hidden;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical}
  .res .rs{color:#566;font-size:10px;margin-left:auto;flex:none}
  /* legend */
  #legend{position:fixed;left:14px;top:14px;z-index:10;max-height:60vh;overflow:auto;
    background:rgba(10,10,10,.55);padding:8px 11px;border-radius:10px;font-size:11px}
  #legend h1{font-size:11px;margin:0 0 6px;font-weight:600;letter-spacing:.09em;
    color:#ddd;text-transform:uppercase}
  .lrow{display:flex;align-items:center;gap:7px;margin:3px 0;color:#9a9a9a;cursor:default}
  .sw{width:9px;height:9px;border-radius:50%;flex:none}
  /* tooltip */
  #tip{position:fixed;pointer-events:none;display:none;max-width:280px;z-index:15;
    background:#121214;border:1px solid #2a2a2e;border-radius:9px;padding:8px;
    box-shadow:0 8px 30px rgba(0,0,0,.6)}
  #tip img{width:100%;border-radius:5px;display:block;margin-bottom:6px}
  #tip .tf{color:#8fb0c9;font-size:10px;text-transform:uppercase;letter-spacing:.06em;margin-bottom:3px}
  #tip .tc{color:#bcbcbc;font-size:11.5px}
  /* zoom controls */
  #zoom{position:fixed;right:14px;bottom:16px;z-index:10;display:flex;flex-direction:column;gap:1px;
    background:#16161a;border:1px solid #2a2a2e;border-radius:9px;overflow:hidden}
  #zoom button{width:34px;height:32px;background:#16161a;color:#ccc;border:0;cursor:pointer;font-size:16px}
  #zoom button:hover{background:#23232a}
  #zoom button:not(:last-child){border-bottom:1px solid #2a2a2e}
  #hint{position:fixed;left:14px;bottom:12px;color:#444;z-index:10;font-size:11px}
  /* image modal */
  #modal{position:fixed;inset:0;z-index:40;display:none;align-items:center;justify-content:center;
    background:rgba(0,0,0,.86);backdrop-filter:blur(3px)}
  #modal .box{max-width:88vw;max-height:88vh;display:flex;flex-direction:column;align-items:center}
  #modal img{max-width:88vw;max-height:74vh;border-radius:8px;box-shadow:0 20px 80px rgba(0,0,0,.7)}
  #modal .mf{color:#9fc0d9;font-size:12px;text-transform:uppercase;letter-spacing:.08em;margin:14px 0 5px}
  #modal .mc{color:#cfcfcf;font-size:13px;max-width:680px;text-align:center;line-height:1.5}
  #modal .x{position:fixed;top:18px;right:22px;color:#888;font-size:30px;cursor:pointer;line-height:1}
</style></head><body>
<canvas id="c"></canvas>
<div id="searchwrap">
  <div id="searchbar">
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></svg>
    <input id="q" placeholder="Search the films — e.g. flying over the ocean, firelight, lonely figure">
    <span id="count"></span><span id="clear">&times;</span>
  </div>
  <div id="results"></div>
</div>
<div id="legend"><h1>Films</h1><div id="films"></div></div>
<div id="tip"></div>
<div id="zoom"><button id="zin">+</button><button id="zout">&minus;</button><button id="zfit" title="fit">&#8862;</button></div>
<div id="hint">drag / two-finger scroll to pan · pinch or +/- to zoom · tap a dot to enlarge</div>
<div id="modal"><span class="x">&times;</span><div class="box"><img><div class="mf"></div><div class="mc"></div></div></div>
<script>
var cv=document.getElementById('c'),ctx=cv.getContext('2d'),tip=document.getElementById('tip');
var DATA=null,COL={},FILMIDX={},CONTOURS=[],GN=110;
var k=1,tx=0,ty=0,baseK=1;          // view transform: screen = world*k + t (y flipped)
var dragging=false,moved=false,down=null,last=null,anim=null;
var hoverP=null,highlight=null;
var PALETTE=["#7da6c4","#c49a7d","#8cc47d","#c4a97d","#b07dc4","#7dc4bd","#c47d97",
 "#a7c47d","#7d8fc4","#c4be7d","#9a7dc4","#7dc49a","#c48db0","#86b08c","#b086b0",
 "#7daec4","#c4ad86","#86c4b0","#c4867d","#9aa0a6"];

function S(p){return [p.x*k+tx,(1-p.y)*k+ty];}
function clampK(v){return Math.max(baseK*0.25,Math.min(baseK*60,v));}

function setView(nk,ntx,nty,animate){
  nk=clampK(nk);
  if(!animate){k=nk;tx=ntx;ty=nty;draw();return;}
  var sk=k,sx=tx,sy=ty,t0=performance.now(),dur=480;
  if(anim)cancelAnimationFrame(anim);
  function step(now){
    var u=Math.min(1,(now-t0)/dur); u=u<.5?2*u*u:1-Math.pow(-2*u+2,2)/2;
    k=sk+(nk-sk)*u;tx=sx+(ntx-sx)*u;ty=sy+(nty-sy)*u;draw();
    if(u<1)anim=requestAnimationFrame(step);
  }
  anim=requestAnimationFrame(step);
}
function zoomAt(cx,cy,factor){
  var nk=clampK(k*factor),r=nk/k;
  tx=cx-(cx-tx)*r; ty=cy-(cy-ty)*r; k=nk; draw();
}
function fitView(points,pad,animate){
  pad=pad||0.12;
  var minx=1,miny=1,maxx=0,maxy=0;
  if(!points.length){minx=0;miny=0;maxx=1;maxy=1;}
  for(var i=0;i<points.length;i++){var p=points[i];
    if(p.x<minx)minx=p.x;if(p.x>maxx)maxx=p.x;if(p.y<miny)miny=p.y;if(p.y>maxy)maxy=p.y;}
  var ww=Math.max(.02,maxx-minx),wh=Math.max(.02,maxy-miny);
  var W=innerWidth,H=innerHeight;
  var nk=Math.min(W/(ww*(1+2*pad)),H/(wh*(1+2*pad)));
  var cxw=(minx+maxx)/2,cyw=(miny+maxy)/2;
  setView(nk, W/2-cxw*nk, H/2-(1-cyw)*nk, animate);
}

/* ---- iso-density contours, precomputed once in world coords ---- */
function computeContours(){
  var g=new Float32Array(GN*GN);
  for(var i=0;i<DATA.points.length;i++){var p=DATA.points[i];
    var gx=Math.min(GN-1,Math.max(0,p.x*(GN-1)))|0,gy=Math.min(GN-1,Math.max(0,(1-p.y)*(GN-1)))|0;
    g[gy*GN+gx]+=1;}
  var tmp=new Float32Array(GN*GN),ker=[0.06,0.12,0.2,0.24,0.2,0.12,0.06],r=3;
  for(var y=0;y<GN;y++)for(var x=0;x<GN;x++){var s=0;for(var d=-r;d<=r;d++){var xx=Math.min(GN-1,Math.max(0,x+d));s+=g[y*GN+xx]*ker[d+r];}tmp[y*GN+x]=s;}
  for(var y2=0;y2<GN;y2++)for(var x2=0;x2<GN;x2++){var s2=0;for(var d2=-r;d2<=r;d2++){var yy=Math.min(GN-1,Math.max(0,y2+d2));s2+=tmp[yy*GN+x2]*ker[d2+r];}g[y2*GN+x2]=s2;}
  var mx=0;for(var m=0;m<g.length;m++)if(g[m]>mx)mx=g[m];
  var levels=[0.10,0.20,0.32,0.46,0.62,0.80],cases={1:[['L','B']],2:[['B','R']],3:[['L','R']],
    4:[['T','R']],5:[['L','T'],['B','R']],6:[['T','B']],7:[['L','T']],8:[['L','T']],9:[['T','B']],
    10:[['L','B'],['T','R']],11:[['T','R']],12:[['L','R']],13:[['B','R']],14:[['L','B']]};
  CONTOURS=[];
  for(var li=0;li<levels.length;li++){
    var thr=levels[li]*mx,segs=[],alpha=0.06+(0.18-0.06)*(li/(levels.length-1));
    for(var yy2=0;yy2<GN-1;yy2++)for(var xx2=0;xx2<GN-1;xx2++){
      var tl=g[yy2*GN+xx2],tr=g[yy2*GN+xx2+1],br=g[(yy2+1)*GN+xx2+1],bl=g[(yy2+1)*GN+xx2];
      var c=(tl>thr?8:0)|(tr>thr?4:0)|(br>thr?2:0)|(bl>thr?1:0);
      if(c===0||c===15)continue;
      function ip(a,b){return (thr-a)/((b-a)||1e-9);}
      var E={T:[xx2+ip(tl,tr),yy2],R:[xx2+1,yy2+ip(tr,br)],B:[xx2+ip(bl,br),yy2+1],L:[xx2,yy2+ip(tl,bl)]};
      var cs=cases[c]||[];
      for(var ci=0;ci<cs.length;ci++){var A=E[cs[ci][0]],B=E[cs[ci][1]];
        // grid coords -> world (note y already in screen-orientation, so wy=1 - gy/(GN-1))
        segs.push([A[0]/(GN-1),1-A[1]/(GN-1),B[0]/(GN-1),1-B[1]/(GN-1)]);}
    }
    CONTOURS.push({alpha:alpha,segs:segs});
  }
}
function drawContours(){
  for(var i=0;i<CONTOURS.length;i++){var L=CONTOURS[i];
    ctx.strokeStyle='rgba(255,255,255,'+L.alpha.toFixed(3)+')';ctx.lineWidth=1;ctx.beginPath();
    for(var j=0;j<L.segs.length;j++){var s=L.segs[j];var A=S({x:s[0],y:s[1]}),B=S({x:s[2],y:s[3]});
      ctx.moveTo(A[0],A[1]);ctx.lineTo(B[0],B[1]);}
    ctx.stroke();}
}

function draw(){
  if(!DATA)return;
  ctx.clearRect(0,0,innerWidth,innerHeight);
  drawContours();
  if(highlight){
    // dimmed (non-matching)
    ctx.globalAlpha=0.10;ctx.fillStyle='#6a6a72';ctx.beginPath();
    for(var i=0;i<DATA.points.length;i++){var p=DATA.points[i];if(highlight.has(p.filename))continue;
      var c=S(p);ctx.moveTo(c[0]+1.6,c[1]);ctx.arc(c[0],c[1],1.6,0,7);}
    ctx.fill();
    // matching (bright, film color, glow)
    ctx.globalAlpha=1;
    for(var f in FILMIDX){ctx.fillStyle=COL[f];ctx.shadowColor=COL[f];ctx.shadowBlur=8;ctx.beginPath();
      for(var n=0;n<FILMIDX[f].length;n++){var q=DATA.points[FILMIDX[f][n]];if(!highlight.has(q.filename))continue;
        var cc=S(q);ctx.moveTo(cc[0]+3.4,cc[1]);ctx.arc(cc[0],cc[1],3.4,0,7);}
      ctx.fill();}
    ctx.shadowBlur=0;
  } else {
    for(var f2 in FILMIDX){ctx.fillStyle=COL[f2];ctx.globalAlpha=.82;ctx.beginPath();
      for(var n2=0;n2<FILMIDX[f2].length;n2++){var p2=DATA.points[FILMIDX[f2][n2]];var c2=S(p2);
        ctx.moveTo(c2[0]+2,c2[1]);ctx.arc(c2[0],c2[1],2,0,7);}
      ctx.fill();}
  }
  ctx.globalAlpha=1;
  // cluster labels
  ctx.fillStyle='rgba(185,185,185,'+(highlight?0.18:0.5)+')';ctx.font='11px -apple-system,sans-serif';ctx.textAlign='center';
  for(var ci2=0;ci2<(DATA.clusters||[]).length;ci2++){var cl=DATA.clusters[ci2];var lc=S({x:cl.cx,y:cl.cy});
    ctx.fillText(cl.label,lc[0],lc[1]);}
  ctx.textAlign='left';
  // hover ring
  if(hoverP&&!dragging){var h=S(hoverP);ctx.strokeStyle='#fff';ctx.lineWidth=1.5;ctx.globalAlpha=.9;
    ctx.beginPath();ctx.arc(h[0],h[1],6,0,7);ctx.stroke();ctx.globalAlpha=1;}
}

function nearest(mx,my){var best=null,bd=140;
  for(var i=0;i<DATA.points.length;i++){var c=S(DATA.points[i]);var d=(c[0]-mx)*(c[0]-mx)+(c[1]-my)*(c[1]-my);
    if(d<bd){bd=d;best=DATA.points[i];}}return best;}
function showTip(p,mx,my){
  tip.innerHTML='<div class="tf">'+p.film.replace(/-/g,' ')+'</div><img loading="lazy" src="/frames/'+p.filename+'"><div class="tc">'+p.caption+'</div>';
  tip.style.display='block';
  var tw=270,th=200,tX=mx+16,tY=my+16;
  if(tX>innerWidth-tw)tX=mx-tw-6;if(tY>innerHeight-th)tY=my-th-6;
  tip.style.left=tX+'px';tip.style.top=tY+'px';
}
function hideTip(){tip.style.display='none';}

/* ---- pointer / pan / zoom ---- */
cv.addEventListener('mousedown',function(e){dragging=true;moved=false;down=[e.clientX,e.clientY];last=down;cv.classList.add('drag');hideTip();});
window.addEventListener('mousemove',function(e){
  if(dragging){var dx=e.clientX-last[0],dy=e.clientY-last[1];last=[e.clientX,e.clientY];
    if(Math.abs(e.clientX-down[0])+Math.abs(e.clientY-down[1])>4)moved=true;tx+=dx;ty+=dy;draw();return;}
  var p=nearest(e.clientX,e.clientY);hoverP=p;if(p){showTip(p,e.clientX,e.clientY);}else hideTip();draw();
});
window.addEventListener('mouseup',function(e){
  if(dragging&&!moved){var p=nearest(e.clientX,e.clientY);if(p)openImage(p);}
  dragging=false;cv.classList.remove('drag');
});
cv.addEventListener('dblclick',function(e){zoomAt(e.clientX,e.clientY,1.8);});
cv.addEventListener('wheel',function(e){e.preventDefault();
  if(e.ctrlKey||e.metaKey){zoomAt(e.clientX,e.clientY,Math.exp(-e.deltaY*0.01));}
  else{tx-=e.deltaX;ty-=e.deltaY;draw();}
},{passive:false});
/* touch: 1-finger pan, 2-finger pinch */
var tDist=0,tMid=null;
cv.addEventListener('touchstart',function(e){if(e.touches.length===1){last=[e.touches[0].clientX,e.touches[0].clientY];down=last;moved=false;}
  else if(e.touches.length===2){tDist=Math.hypot(e.touches[0].clientX-e.touches[1].clientX,e.touches[0].clientY-e.touches[1].clientY);
    tMid=[(e.touches[0].clientX+e.touches[1].clientX)/2,(e.touches[0].clientY+e.touches[1].clientY)/2];}},{passive:false});
cv.addEventListener('touchmove',function(e){e.preventDefault();
  if(e.touches.length===1){var x=e.touches[0].clientX,y=e.touches[0].clientY;tx+=x-last[0];ty+=y-last[1];last=[x,y];
    if(Math.abs(x-down[0])+Math.abs(y-down[1])>5)moved=true;draw();}
  else if(e.touches.length===2){var nd=Math.hypot(e.touches[0].clientX-e.touches[1].clientX,e.touches[0].clientY-e.touches[1].clientY);
    var mid=[(e.touches[0].clientX+e.touches[1].clientX)/2,(e.touches[0].clientY+e.touches[1].clientY)/2];
    if(tDist)zoomAt(mid[0],mid[1],nd/tDist);tDist=nd;tMid=mid;}},{passive:false});
cv.addEventListener('touchend',function(e){if(e.touches.length===0&&!moved&&down){var p=nearest(down[0],down[1]);if(p)openImage(p);}tDist=0;});

document.getElementById('zin').onclick=function(){zoomAt(innerWidth/2,innerHeight/2,1.4);};
document.getElementById('zout').onclick=function(){zoomAt(innerWidth/2,innerHeight/2,1/1.4);};
document.getElementById('zfit').onclick=function(){fitView(highlight?DATA.points.filter(function(p){return highlight.has(p.filename);}):DATA.points,0.12,true);};

/* ---- image modal ---- */
var modal=document.getElementById('modal');
function openImage(p){modal.querySelector('img').src='/frames/'+p.filename;
  modal.querySelector('.mf').textContent=p.film.replace(/-/g,' ');
  modal.querySelector('.mc').textContent=p.caption;modal.style.display='flex';}
function closeModal(){modal.style.display='none';modal.querySelector('img').src='';}
modal.addEventListener('click',function(e){if(e.target===modal||e.target.className==='x')closeModal();});
window.addEventListener('keydown',function(e){if(e.key==='Escape'){closeModal();}});

/* ---- search ---- */
var qEl=document.getElementById('q'),resEl=document.getElementById('results'),
    countEl=document.getElementById('count'),clearEl=document.getElementById('clear'),tmr=null;
function clearSearch(){highlight=null;resEl.style.display='none';resEl.innerHTML='';countEl.textContent='';clearEl.style.display='none';draw();}
clearEl.onclick=function(){qEl.value='';clearSearch();fitView(DATA.points,0.12,true);};
qEl.addEventListener('input',function(){var q=qEl.value.trim();clearEl.style.display=q?'block':'none';
  if(tmr)clearTimeout(tmr);
  if(!q){clearSearch();return;}
  tmr=setTimeout(function(){runSearch(q);},280);});
function runSearch(q){countEl.textContent='…';
  fetch('/search?q='+encodeURIComponent(q)+'&n=30&diversity=0').then(function(r){return r.json();}).then(function(res){
    if(qEl.value.trim()!==q)return;
    highlight=new Set(res.map(function(r){return r.filename;}));
    countEl.textContent=res.length+' hits';
    resEl.innerHTML='';
    res.slice(0,24).forEach(function(r){var d=document.createElement('div');d.className='res';
      d.innerHTML='<img loading="lazy" src="/frames/'+r.filename+'"><div class="meta"><div class="rf">'+r.film.replace(/-/g,' ')+'</div><div class="rc">'+r.caption+'</div></div><div class="rs">'+(r.score!=null?r.score.toFixed(2):'')+'</div>';
      d.onclick=function(){var p=DATA.points.filter(function(pp){return pp.filename===r.filename;})[0];if(p)openImage(p);};
      resEl.appendChild(d);});
    resEl.style.display='block';
    var pts=DATA.points.filter(function(p){return highlight.has(p.filename);});
    if(pts.length)fitView(pts,0.28,true); else draw();
  }).catch(function(e){countEl.textContent='error';});
}

function resize(){cv.width=innerWidth*devicePixelRatio;cv.height=innerHeight*devicePixelRatio;
  ctx.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0);draw();}
window.addEventListener('resize',resize);

fetch('/map.json').then(function(r){return r.json();}).then(function(d){DATA=d;
  var films=Object.keys(d.points.reduce(function(a,p){a[p.film]=1;return a;},{})).sort();
  films.forEach(function(f,i){COL[f]=PALETTE[i%PALETTE.length];FILMIDX[f]=[];});
  d.points.forEach(function(p,i){(FILMIDX[p.film]=FILMIDX[p.film]||[]).push(i);});
  var fl=document.getElementById('films');
  films.forEach(function(f){var row=document.createElement('div');row.className='lrow';
    row.innerHTML='<span class="sw" style="background:'+COL[f]+'"></span>'+f.replace(/-/g,' ');fl.appendChild(row);});
  computeContours();
  cv.width=innerWidth*devicePixelRatio;cv.height=innerHeight*devicePixelRatio;
  ctx.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0);
  fitView(d.points,0.12,false);baseK=k;
}).catch(function(e){document.body.insertAdjacentHTML('beforeend','<p style="color:#a66;padding:20px">map error: '+e+'</p>');});
</script></body></html>`;

app.get("/docs", (req, res) => res.type("html").send(DOCS_HTML));
const DOCS_HTML = `<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ghibli Reference Engine — API Docs</title>
<style>
  :root{--bg:#0c0d10;--panel:#14161b;--line:#23262e;--ink:#cfd3da;--mut:#7b818c;--acc:#7daec4;--grn:#8cc47d;--org:#c4a97d}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);font:14.5px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
  a{color:var(--acc);text-decoration:none}a:hover{text-decoration:underline}
  .wrap{max-width:860px;margin:0 auto;padding:0 22px 120px}
  header{border-bottom:1px solid var(--line);padding:46px 0 26px;margin-bottom:8px}
  h1{font-size:27px;margin:0 0 6px;letter-spacing:-.01em}
  header p{color:var(--mut);margin:0;font-size:15px}
  .links{margin-top:16px;display:flex;gap:10px;flex-wrap:wrap}
  .links a{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:6px 12px;font-size:13px}
  h2{font-size:19px;margin:42px 0 6px;padding-top:10px}
  h3{font-size:15px;margin:26px 0 6px;color:#e4e7ec}
  p,li{color:#c2c6cd}
  code{background:#1b1e25;border:1px solid var(--line);border-radius:5px;padding:1px 6px;font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace;color:#d8dce3}
  pre{background:#15171d;border:1px solid var(--line);border-radius:10px;padding:14px 16px;overflow:auto;font:12.5px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace;color:#cdd2da}
  pre .k{color:var(--acc)}pre .s{color:var(--grn)}pre .c{color:#5d636e}pre .n{color:var(--org)}
  .ep{display:flex;align-items:center;gap:10px;margin:30px 0 4px}
  .verb{background:#1f3a2a;color:#8cc47d;border:1px solid #2c5a3e;border-radius:6px;padding:2px 9px;font:12px ui-monospace,monospace;font-weight:600}
  .path{font:14px ui-monospace,monospace;color:#e8ebf0}
  table{border-collapse:collapse;width:100%;margin:10px 0;font-size:13px}
  th,td{border:1px solid var(--line);padding:7px 10px;text-align:left;vertical-align:top}
  th{background:#171a20;color:#aeb4bd;font-weight:600}
  td code{font-size:12px}
  .flow{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px 18px;color:#aab0b8;font:12.5px/1.7 ui-monospace,monospace;overflow:auto}
  .note{border-left:3px solid var(--acc);background:#12161b;padding:10px 14px;border-radius:0 8px 8px 0;margin:14px 0;color:#aeb4bd;font-size:13.5px}
  .mut{color:var(--mut)}
  hr{border:0;border-top:1px solid var(--line);margin:30px 0}
</style></head><body><div class="wrap">
<header>
  <h1>Ghibli Reference Engine — API</h1>
  <p>A local, semantic frame-retrieval backend for storytelling tools. Type a natural-language mood and get back ranked, film-diverse frame grabs from the Studio Ghibli catalog.</p>
  <div class="links"><a href="/map">&#9673; Visual map</a><a href="/health">&#9889; /health</a><a href="/search?q=warm%20golden%20light&n=8">&#128269; try /search</a></div>
</header>

<h2>What it is</h2>
<p>Every endpoint runs <b>100% locally</b> — no external APIs. Screen captures are scraped, de-duplicated, captioned by a local vision model, and embedded into a semantic vector space. A query is embedded the same way and matched by meaning (cosine similarity), then re-ranked for diversity across films and scenes.</p>

<h2>How it works</h2>
<div class="flow">
  scrape (per film)        animationscreencaps.com  &rarr;  frames/raw/&lt;slug&gt;/<br>
  &nbsp;&nbsp;&darr; phash de-dup (within + cross-film, Hamming &le; 8)<br>
  frames/deduped/&lt;slug&gt;/<br>
  &nbsp;&nbsp;&darr; caption  (llava, local vision model)            &rarr;  captions.json<br>
  &nbsp;&nbsp;&darr; embed    (nomic-embed-text, 768-d)              &rarr;  references.db (SQLite)<br>
  &nbsp;&nbsp;&darr; load matrix into memory at server start<br>
  Express API:  /search   /map   /health   /frames<br>
  &nbsp;&nbsp;&darr; UMAP 2-D + KMeans (offline)                     &rarr;  map_data.json  (the /map terrain)
</div>
<p class="mut">Pipeline scripts: <code>scrape.py</code> &middot; <code>caption.py</code> &middot; <code>embed.py</code> &middot; <code>server.js</code> &middot; <code>map_build.py</code>. Each phase is idempotent / resume-safe.</p>

<h3>The local model stack</h3>
<table>
<tr><th>Role</th><th>Model (Ollama)</th><th>Notes</th></tr>
<tr><td>Vision captioning</td><td><code>llava</code></td><td>~120-word description per frame; images normalized to 672px before inference</td></tr>
<tr><td>Embeddings</td><td><code>nomic-embed-text</code></td><td>768-dim; used for both captions and queries</td></tr>
<tr><td>Map cluster labels</td><td><code>llava</code> / keyword</td><td>2&ndash;3 word theme per KMeans region</td></tr>
</table>

<hr>
<h2>Endpoints</h2>

<div class="ep"><span class="verb">GET</span><span class="path">/search</span></div>
<p>Semantic search with MMR diversity re-ranking. Returns the top frames for a natural-language query.</p>
<table>
<tr><th>Param</th><th>Type</th><th>Default</th><th>Meaning</th></tr>
<tr><td><code>q</code></td><td>string</td><td>&mdash; (required)</td><td>Natural-language query. Embedded, not keyword-matched.</td></tr>
<tr><td><code>n</code></td><td>int</td><td><code>12</code></td><td>Number of results. Clamped to 1&ndash;50.</td></tr>
<tr><td><code>diversity</code></td><td>float</td><td><code>0.5</code></td><td>0&ndash;1. MMR trade-off. <code>0</code> = pure relevance; <code>1</code> = max spread across films/scenes.</td></tr>
</table>
<pre><span class="c"># request</span>
curl <span class="s">"http://localhost:3000/search?q=lonely+figure+at+dusk&n=4&diversity=0.5"</span>

<span class="c"># response: [{ filename, caption, film, score }]</span>
[
  {
    <span class="k">"filename"</span>: <span class="s">"princess-mononoke-1997/frame_03li2.jpg"</span>,
    <span class="k">"caption"</span>:  <span class="s">"A solitary figure stands on a ridge at dusk..."</span>,
    <span class="k">"film"</span>:     <span class="s">"princess-mononoke-1997"</span>,
    <span class="k">"score"</span>:    <span class="n">0.62</span>          <span class="c">// raw cosine relevance (0..1)</span>
  }
]</pre>
<p><code>filename</code> is a path under <code>/frames</code> &mdash; render the image directly from <code>/frames/&lt;filename&gt;</code>.</p>

<div class="ep"><span class="verb">GET</span><span class="path">/health</span></div>
<pre>{
  <span class="k">"status"</span>: <span class="s">"ok"</span>,
  <span class="k">"frame_count"</span>: <span class="n">5400</span>,
  <span class="k">"films"</span>: { <span class="s">"spirited-away"</span>: <span class="n">600</span>, <span class="s">"princess-mononoke-1997"</span>: <span class="n">400</span>, ... },
  <span class="k">"model_versions"</span>: { <span class="s">"llava:latest"</span>: <span class="s">"8dd30f6b0cb1"</span>, ... }
}</pre>

<div class="ep"><span class="verb">GET</span><span class="path">/map</span> <span class="mut">&nbsp;and&nbsp;</span> <span class="path">/map.json</span></div>
<p><code>/map</code> serves the interactive terrain (single self-contained HTML &mdash; Figma-style pan/zoom, tap-to-enlarge, live semantic search overlay). <code>/map.json</code> is the underlying data:</p>
<pre>{
  <span class="k">"method"</span>: <span class="s">"umap"</span>, <span class="k">"k"</span>: <span class="n">6</span>,
  <span class="k">"points"</span>:   [{ <span class="k">x</span>, <span class="k">y</span>, <span class="k">filename</span>, <span class="k">caption</span>, <span class="k">film</span>, <span class="k">cluster</span> }],   <span class="c">// x,y in [0,1]</span>
  <span class="k">"clusters"</span>: [{ <span class="k">id</span>, <span class="k">label</span>, <span class="k">cx</span>, <span class="k">cy</span>, <span class="k">size</span> }],            <span class="c">// label = 2-3 word theme</span>
  <span class="k">"films"</span>:    [<span class="s">"castle-sky-1986"</span>, ...]
}</pre>
<p class="mut">UMAP is computed on the <b>embeddings only</b> &mdash; film is a visual encoding (dot color), it does not influence the layout.</p>

<div class="ep"><span class="verb">GET</span><span class="path">/frames/&lt;film&gt;/&lt;file&gt;.jpg</span></div>
<p>Static image bytes for a frame. Example: <code>/frames/spirited-away/frame_00153.jpg</code>.</p>

<hr>
<h2>How search ranks results (MMR)</h2>
<p>Relevance alone clusters results on one scene from one film. We instead use <b>Maximal Marginal Relevance</b> so the top-N spans the catalog. Greedily, each next pick maximizes:</p>
<pre>mmr(d) = &lambda; &middot; rel(d)  &minus;  (1 &minus; &lambda;) &middot; max  redundancy(d, s)
                                  s &isin; selected

&lambda;          = 1 &minus; diversity                 <span class="c">// query param</span>
rel(d)     = cosine(query, d)               <span class="c">// semantic relevance</span>
redundancy = max( cosine(d, s),             <span class="c">// embedding similarity, OR</span>
                  filmTemporal(d, s) )      <span class="c">// same-film / near-in-time penalty</span>
filmTemporal(d,s) = sameFilm ? 0.4 + 0.6&middot;e^(&minus;|&Delta;frame|/60) : 0</pre>
<p>A hard per-film cap (<code>max(3, ceil(n/4))</code>, applied when <code>diversity &gt; 0</code>) guarantees the default top-12 spans <b>&ge; 3 films with no film contributing &gt; 3 results</b>. Filename order is the time proxy, so two shots seconds apart in the same film won't both rank.</p>

<h2>Data model</h2>
<pre><span class="c">-- references.db (SQLite), loaded into a NumPy/Float64 matrix at startup</span>
<span class="k">CREATE TABLE</span> frames (
  id         <span class="k">INTEGER PRIMARY KEY</span>,
  filename   <span class="k">TEXT UNIQUE</span>,   <span class="c">-- "&lt;film-slug&gt;/frame_NNNNN.jpg"</span>
  caption    <span class="k">TEXT</span>,          <span class="c">-- llava description (~120 words)</span>
  embedding  <span class="k">TEXT</span>,          <span class="c">-- JSON array, 768 floats (nomic-embed-text)</span>
  film       <span class="k">TEXT</span>           <span class="c">-- slug, e.g. "ponyo-2008"</span>
);</pre>

<div class="note"><b>Quality is caption-bounded.</b> Search matches your query to what the vision model <i>described</i>, not the raw pixels. Captions are detailed, but a detail the model didn't mention can't be retrieved. To improve recall for a domain, improve the caption prompt in <code>caption.py</code> and re-embed.</div>

<h2>Extending to another film / catalog</h2>
<ol>
<li>Add the film slug(s) to <code>FILMS</code> in <code>scrape.py</code> and run it &mdash; downloads + de-dups into <code>frames/deduped/&lt;slug&gt;/</code>.</li>
<li><code>python caption.py</code> &mdash; resumes, only captions new frames.</li>
<li><code>python embed.py</code> &mdash; embeds new captions, tags <code>film</code> from the path.</li>
<li>Restart <code>server.js</code> (re-loads the matrix); hit <code>/map.json?rebuild=1</code> to regenerate the terrain.</li>
</ol>
<p class="mut" style="margin-top:40px">Local-only &middot; Ollama + Express + SQLite &middot; <a href="/map">open the map &rarr;</a></p>
</div></body></html>`;

app.listen(PORT, () => console.log(`Ghibli reference engine on http://localhost:${PORT}`));
