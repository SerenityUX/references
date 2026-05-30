// Phase 4 — Express API for the Spirited Away Reference Engine.
//
//   GET /search?q=<query>&n=<int>   semantic search over frame captions
//   GET /map                        interactive UMAP+KMeans scatter of the film
//   GET /health                     { status, frame_count, model_versions }
//
// Everything local: query embeddings via Ollama (nomic-embed-text), frames
// served statically. The /map view is built by map_build.py and cached.

const express = require("express");
const path = require("path");
const fs = require("fs");
const { spawn } = require("child_process");

const PORT = process.env.PORT || 3000;
const DB_PATH = path.join(__dirname, "references.db");
const FRAMES_DIR = path.join(__dirname, "frames", "deduped");
const MAP_JSON = path.join(__dirname, "map_data.json");
const PY = path.join(__dirname, ".venv", "bin", "python");
const OLLAMA = process.env.OLLAMA_HOST || "http://localhost:11434";
const EMBED_MODEL = "nomic-embed-text";

// ---- load index from SQLite into memory ------------------------------------
function loadIndex() {
  const { DatabaseSync } = require("node:sqlite");
  const db = new DatabaseSync(DB_PATH, { readOnly: true });
  const rows = db
    .prepare("SELECT filename, caption, embedding FROM frames ORDER BY id")
    .all();
  db.close();
  const n = rows.length;
  const filenames = new Array(n);
  const captions = new Array(n);
  const vectors = new Array(n);
  const norms = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    filenames[i] = rows[i].filename;
    captions[i] = rows[i].caption;
    const v = Float64Array.from(JSON.parse(rows[i].embedding));
    vectors[i] = v;
    let s = 0;
    for (let j = 0; j < v.length; j++) s += v[j] * v[j];
    norms[i] = Math.sqrt(s) || 1;
  }
  return { n, filenames, captions, vectors, norms };
}

let INDEX = { n: 0, filenames: [], captions: [], vectors: [], norms: [] };
try {
  INDEX = loadIndex();
  console.log(`Loaded ${INDEX.n} frames into memory.`);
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
  const j = await r.json();
  return Float64Array.from(j.embedding);
}

function cosineTopN(qvec, n) {
  let qn = 0;
  for (let j = 0; j < qvec.length; j++) qn += qvec[j] * qvec[j];
  qn = Math.sqrt(qn) || 1;
  const scored = new Array(INDEX.n);
  for (let i = 0; i < INDEX.n; i++) {
    const v = INDEX.vectors[i];
    let dot = 0;
    const len = Math.min(v.length, qvec.length);
    for (let j = 0; j < len; j++) dot += v[j] * qvec[j];
    scored[i] = { i, score: dot / (qn * INDEX.norms[i]) };
  }
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, n).map((s) => ({
    filename: INDEX.filenames[s.i],
    caption: INDEX.captions[s.i],
    score: Number(s.score.toFixed(4)),
  }));
}

// ---- ollama model versions (for /health) -----------------------------------
async function modelVersions() {
  try {
    const r = await fetch(`${OLLAMA}/api/tags`);
    const j = await r.json();
    const out = {};
    for (const m of j.models || []) out[m.name] = (m.digest || "").slice(0, 12);
    return out;
  } catch {
    return {};
  }
}

const app = express();

app.get("/health", async (req, res) => {
  res.json({
    status: INDEX.n > 0 ? "ok" : "empty",
    frame_count: INDEX.n,
    model_versions: await modelVersions(),
  });
});

app.get("/search", async (req, res) => {
  const q = (req.query.q || "").toString().trim();
  if (!q) return res.status(400).json({ error: "missing query param q" });
  let n = parseInt(req.query.n, 10);
  if (Number.isNaN(n)) n = 12;
  n = Math.max(1, Math.min(50, n));
  if (INDEX.n === 0)
    return res.status(503).json({ error: "index empty; run embed.py" });
  try {
    const qvec = await embedQuery(q);
    res.json(cosineTopN(qvec, n));
  } catch (e) {
    res.status(500).json({ error: e.message });
  }
});

// serve frame images: /frames/<filename>
app.use("/frames", express.static(FRAMES_DIR, { maxAge: "1h" }));

// ---- /map ------------------------------------------------------------------
let mapBuilding = null;
function buildMap() {
  if (mapBuilding) return mapBuilding;
  mapBuilding = new Promise((resolve, reject) => {
    const p = spawn(PY, [path.join(__dirname, "map_build.py")], {
      cwd: __dirname,
    });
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

app.get("/map", (req, res) => {
  res.type("html").send(MAP_HTML);
});

const MAP_HTML = `<!doctype html>
<html><head><meta charset="utf-8"><title>Spirited Away — Visual Map</title>
<style>
  :root { color-scheme: dark; }
  body { margin:0; background:#0b0d12; color:#cdd3df;
    font:13px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
  #wrap { display:flex; height:100vh; }
  #canvas-wrap { flex:1; position:relative; }
  canvas { display:block; width:100%; height:100%; }
  #side { width:260px; border-left:1px solid #1c2130; padding:14px 16px;
    overflow:auto; }
  h1 { font-size:15px; margin:0 0 4px; font-weight:600; letter-spacing:.3px; }
  .sub { color:#6b7280; margin-bottom:14px; }
  .legend div { display:flex; align-items:center; gap:8px; margin:3px 0;
    cursor:default; }
  .swatch { width:11px; height:11px; border-radius:2px; flex:none; }
  .lab { flex:1; } .sz { color:#5b6678; }
  #tip { position:absolute; pointer-events:none; display:none; max-width:300px;
    background:#11151e; border:1px solid #2a3142; border-radius:8px;
    padding:8px; box-shadow:0 6px 24px rgba(0,0,0,.5); z-index:5; }
  #tip img { width:100%; border-radius:4px; display:block; margin-bottom:6px; }
  #tip .cap { color:#aeb6c6; font-size:12px; }
  #tip .cl { color:#7aa2f7; font-size:11px; margin-bottom:4px; }
  #hint { position:absolute; left:12px; bottom:10px; color:#48506280; }
</style></head>
<body><div id="wrap">
  <div id="canvas-wrap">
    <canvas id="c"></canvas>
    <div id="tip"></div>
    <div id="hint">scroll = zoom · drag = pan · hover = preview</div>
  </div>
  <div id="side">
    <h1>Spirited Away</h1>
    <div class="sub" id="meta">visual map</div>
    <div class="legend" id="legend"></div>
  </div>
</div>
<script>
const PALETTE = ["#7aa2f7","#f7768e","#9ece6a","#e0af68","#bb9af7","#7dcfff",
 "#ff9e64","#2ac3de","#c0caf5","#73daca","#f7c8dd","#a3be8c","#d08770",
 "#b48ead","#88c0d0","#ebcb8b","#a1efd3","#ff8fab","#8fbcbb","#d8a657"];
const c = document.getElementById('c'), ctx = c.getContext('2d');
const tip = document.getElementById('tip');
let data=null, view={s:1,ox:0,oy:0}, dragging=false, last=null;
function resize(){ const r=c.parentElement.getBoundingClientRect();
  c.width=r.width*devicePixelRatio; c.height=r.height*devicePixelRatio;
  ctx.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0); draw(); }
function px(p){ const r=c.getBoundingClientRect();
  const pad=40; const w=r.width-2*pad, h=r.height-2*pad;
  return [ pad + p.x*w*view.s + view.ox, pad + (1-p.y)*h*view.s + view.oy ]; }
function draw(){ if(!data) return; const r=c.getBoundingClientRect();
  ctx.clearRect(0,0,r.width,r.height);
  for(const p of data.points){ const [X,Y]=px(p);
    ctx.fillStyle=PALETTE[p.cluster%PALETTE.length];
    ctx.globalAlpha=.85; ctx.beginPath(); ctx.arc(X,Y,3,0,7); ctx.fill(); }
  ctx.globalAlpha=1; }
function nearest(mx,my){ let best=null,bd=100;
  for(const p of data.points){ const [X,Y]=px(p);
    const d=(X-mx)**2+(Y-my)**2; if(d<bd){bd=d;best=p;} } return best; }
c.addEventListener('mousemove',e=>{ if(!data) return;
  const r=c.getBoundingClientRect(), mx=e.clientX-r.left, my=e.clientY-r.top;
  if(dragging){ view.ox+=e.clientX-last[0]; view.oy+=e.clientY-last[1];
    last=[e.clientX,e.clientY]; draw(); return; }
  const p=nearest(mx,my);
  if(p){ const cl=data.clusters[p.cluster];
    tip.innerHTML='<div class="cl">'+(cl?cl.label:'')+'</div>'+
      '<img loading="lazy" src="/frames/'+p.filename+'">'+
      '<div class="cap">'+p.caption+'</div>';
    tip.style.display='block';
    let tx=mx+14, ty=my+14; if(tx>r.width-310)tx=mx-300; if(ty>r.height-200)ty=my-180;
    tip.style.left=tx+'px'; tip.style.top=ty+'px'; }
  else tip.style.display='none'; });
c.addEventListener('mousedown',e=>{dragging=true;last=[e.clientX,e.clientY];tip.style.display='none';});
window.addEventListener('mouseup',()=>dragging=false);
c.addEventListener('wheel',e=>{e.preventDefault();
  const f=e.deltaY<0?1.1:0.9; view.s*=f; draw();},{passive:false});
fetch('/map.json').then(r=>r.json()).then(d=>{ data=d;
  document.getElementById('meta').textContent=
    d.points.length+' frames · '+d.k+' clusters · '+d.method.toUpperCase();
  const lg=document.getElementById('legend');
  d.clusters.forEach(cl=>{ const row=document.createElement('div');
    row.innerHTML='<span class="swatch" style="background:'+
      PALETTE[cl.id%PALETTE.length]+'"></span><span class="lab">'+
      cl.label+'</span><span class="sz">'+cl.size+'</span>'; lg.appendChild(row); });
  resize(); }).catch(e=>{ document.getElementById('meta').textContent='map error: '+e; });
window.addEventListener('resize',resize);
</script></body></html>`;

app.listen(PORT, () => console.log(`Reference engine on http://localhost:${PORT}`));
