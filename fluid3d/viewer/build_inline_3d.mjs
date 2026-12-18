#!/usr/bin/env node
/**
 * Builds a 100% self-contained, zero-CDN, zero-iframe, zero-external-file Interactive 3D Tank HTML
 * (~75 KB) with smooth 60 FPS quaternion interpolation across all 4 recorded 3D scenes.
 * Safe for inline <agent-embed> sandboxes and offline viewing!
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const REPLAY_DIR = path.join(ROOT, 'replays');
const OUT_ARTIFACT = '/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/bd9844ec-51a2-4ed1-87a6-07220f892795/fluid3d_interactive_tank.html';

const defs = [
  ['mako3d_drill3d',  'Mako3D · 3D Goal',    'SHARK STRIKER', 2, 4],
  ['manta3d_swim3d',  'Manta3D · 3D Flight', 'MANTA FLIGHT',  0, 4],
  ['mako3d_swim3d',   'Mako3D · 3D Swim',    'SHARK HUNT',    0, 4],
  ['manta3d_drill3d', 'Manta3D · 3D Soccer', 'WING STRIKER',  0, 4],
];

const scenes = [];
for (const [key, label, badge, epIndex, stride] of defs) {
  const d = JSON.parse(fs.readFileSync(path.join(REPLAY_DIR, `${key}.json`), 'utf8'));
  const nBodies = d.parts.length + (d.has_ball ? 1 : 0);
  const ep = d.episodes[Math.min(epIndex, d.episodes.length - 1)];
  const picked = [];
  for (let i = 0; i < ep.frames.length; i += stride) picked.push(ep.frames[i]);
  const last = ep.frames[ep.frames.length - 1];
  if (picked[picked.length - 1] !== last) picked.push(last);

  const nF = picked.length;
  const fLen = nBodies * 7 + 3;
  const i16 = new Int16Array(nF * fLen);
  const meta = [];
  for (let fi = 0; fi < nF; fi++) {
    const f = picked[fi];
    const base = fi * fLen;
    for (let b = 0; b < nBodies; b++) {
      const sb = b * 7;
      i16[base + sb + 0] = Math.max(-32767, Math.min(32767, Math.round(f.s[sb + 0] * 10)));
      i16[base + sb + 1] = Math.max(-32767, Math.min(32767, Math.round(f.s[sb + 1] * 10)));
      i16[base + sb + 2] = Math.max(-32767, Math.min(32767, Math.round(f.s[sb + 2] * 10)));
      i16[base + sb + 3] = Math.max(-32767, Math.min(32767, Math.round(f.s[sb + 3] * 10000)));
      i16[base + sb + 4] = Math.max(-32767, Math.min(32767, Math.round(f.s[sb + 4] * 10000)));
      i16[base + sb + 5] = Math.max(-32767, Math.min(32767, Math.round(f.s[sb + 5] * 10000)));
      i16[base + sb + 6] = Math.max(-32767, Math.min(32767, Math.round(f.s[sb + 6] * 10000)));
    }
    const tb = nBodies * 7;
    i16[base + tb + 0] = Math.round(f.s[tb + 0] * 10);
    i16[base + tb + 1] = Math.round(f.s[tb + 1] * 10);
    i16[base + tb + 2] = Math.round(f.s[tb + 2] * 10);
    meta.push([f.t, f.sc, f.tg, f.goal_flash ? 1 : 0]);
  }
  scenes.push({
    key, label, badge,
    title: d.title, subtitle: d.subtitle, accent: d.accent,
    tank: d.tank, parts: d.parts, has_ball: d.has_ball,
    n: nF, fl: fLen, stride,
    b64: Buffer.from(i16.buffer).toString('base64'),
    m: meta,
  });
}

const packJson = JSON.stringify(scenes);

const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>BattleBench Fluid 3D — Interactive 3D Aquarium</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #030a14;
    color: #e2e8f0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    padding: 8px;
  }
  .wrap { max-width: 960px; margin: 0 auto; display: flex; flex-direction: column; gap: 8px; }
  .bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 6px; padding: 6px 10px;
    background: #071528; border: 1px solid rgba(56,189,248,0.22); border-radius: 10px;
  }
  .grp { display: flex; flex-wrap: wrap; align-items: center; gap: 5px; }
  .btn {
    background: #0f223d; color: #cbd5e1; border: 1px solid rgba(148,163,184,0.25);
    border-radius: 7px; padding: 4px 9px; font-size: 11px; font-weight: 600; cursor: pointer;
  }
  .btn:hover { border-color: #38bdf8; color: #fff; }
  .btn.active { background: rgba(14,165,233,0.28); border-color: #38bdf8; color: #fff; }
  .btn.primary { background: #0284c7; border-color: #38bdf8; color: #fff; }
  .stage {
    position: relative; width: 100%; aspect-ratio: 16 / 9;
    border-radius: 10px; overflow: hidden;
    border: 1px solid rgba(56,189,248,0.25); background: #020812; user-select: none;
  }
  canvas { width: 100%; height: 100%; display: block; cursor: grab; touch-action: none; }
  canvas:active { cursor: grabbing; }
  .hud {
    position: absolute; top: 8px; left: 10px; right: 10px;
    display: flex; justify-content: space-between; align-items: flex-start; pointer-events: none; gap: 8px;
  }
  .card {
    background: rgba(4,14,28,0.78); border: 1px solid rgba(56,189,248,0.22);
    border-radius: 8px; padding: 5px 9px; font-size: 11px;
  }
  .card b { color: #f8fafc; font-size: 12px; }
  .sub { color: #94a3b8; font-size: 10px; margin-top: 1px; }
  .stats { display: flex; gap: 10px; font-variant-numeric: tabular-nums; }
  .st { text-align: right; }
  .st .k { font-size: 9px; text-transform: uppercase; color: #94a3b8; }
  .st .v { font-size: 13px; font-weight: 800; color: #fff; }
  .hint {
    position: absolute; bottom: 8px; right: 10px; pointer-events: none;
    background: rgba(4,14,28,0.75); border: 1px solid rgba(148,163,184,0.22);
    border-radius: 999px; padding: 3px 9px; font-size: 10px; color: #cbd5e1;
  }
  input[type=range] { flex: 1; min-width: 110px; accent-color: #38bdf8; cursor: pointer; }
</style>
</head>
<body>
<div class="wrap">
  <div class="bar">
    <div class="grp" id="tabs"></div>
    <div class="grp">
      <button class="btn active" data-cam="broadcast">3D Broadcast</button>
      <button class="btn" data-cam="follow">Follow</button>
      <button class="btn" data-cam="side">Side Depth</button>
      <button class="btn" data-cam="top">Top</button>
    </div>
  </div>

  <div class="stage">
    <canvas id="cv" width="960" height="540"></canvas>
    <div class="hud">
      <div class="card"><b id="hTitle">Mako3D</b><div class="sub" id="hSub"></div></div>
      <div class="card stats">
        <div class="st"><div class="k">Alt Y</div><div class="v" style="color:#38bdf8" id="sAlt">210</div></div>
        <div class="st"><div class="k" id="sMainK">Goals</div><div class="v" style="color:#34d399" id="sMainV">0</div></div>
        <div class="st"><div class="k">Time</div><div class="v" style="color:#fbbf24" id="sTime">0.0s</div></div>
      </div>
    </div>
    <div class="hint">Drag to orbit 360° · Scroll to zoom</div>
  </div>

  <div class="bar">
    <div class="grp">
      <button class="btn primary" id="btnPlay">Pause</button>
      <button class="btn" data-spd="0.5">0.5×</button>
      <button class="btn active" data-spd="1">1×</button>
      <button class="btn" data-spd="1.5">1.5×</button>
    </div>
    <input type="range" id="scrub" min="0" max="100" step="0.2" value="0" />
  </div>
</div>

<script>
const SCENES = ${packJson};
// Decode base64 Int16 buffers once
for (const sc of SCENES) {
  const bin = atob(sc.b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  sc.raw = new Int16Array(bytes.buffer);
}

const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
const W = cv.width, H = cv.height;

const PHI = (1 + Math.sqrt(5)) / 2;
const ICO = [
  [0,1,PHI],[0,-1,PHI],[0,1,-PHI],[0,-1,-PHI],
  [1,PHI,0],[-1,PHI,0],[1,-PHI,0],[-1,-PHI,0],
  [PHI,0,1],[-PHI,0,1],[PHI,0,-1],[-PHI,0,-1],
].map(v => { const l = Math.hypot(v[0],v[1],v[2]); return [v[0]/l,v[1]/l,v[2]/l]; });

function qRot(q, v) {
  const [w,x,y,z] = q, [vx,vy,vz] = v;
  const tx = 2*(y*vz - z*vy), ty = 2*(z*vx - x*vz), tz = 2*(x*vy - y*vx);
  return [vx + w*tx + (y*tz - z*ty), vy + w*ty + (z*tx - x*tz), vz + w*tz + (x*ty - y*tx)];
}
function qNlerp(a, b, t) {
  let dot = a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
  const s = dot < 0 ? -1 : 1;
  let w = a[0] + (s*b[0] - a[0])*t, x = a[1] + (s*b[1] - a[1])*t,
      y = a[2] + (s*b[2] - a[2])*t, z = a[3] + (s*b[3] - a[3])*t;
  const l = Math.hypot(w,x,y,z) || 1;
  return [w/l, x/l, y/l, z/l];
}
function vSub(a,b){return[a[0]-b[0],a[1]-b[1],a[2]-b[2]];}
function vAdd(a,b){return[a[0]+b[0],a[1]+b[1],a[2]+b[2]];}
function vScale(a,s){return[a[0]*s,a[1]*s,a[2]*s];}
function vDot(a,b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
function vCross(a,b){return[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];}
function vNorm(a){const l=Math.hypot(a[0],a[1],a[2])||1;return[a[0]/l,a[1]/l,a[2]/l];}
function shade(hex, k, al=1) {
  const h = hex.replace('#','');
  const r = parseInt(h.slice(0,2),16), g = parseInt(h.slice(2,4),16), b = parseInt(h.slice(4,6),16);
  const c = Math.max(0.18, Math.min(1.35, k));
  return 'rgba('+Math.min(255,Math.round(r*c))+','+Math.min(255,Math.round(g*c))+','+Math.min(255,Math.round(b*c))+','+al+')';
}

let camMode='broadcast', camYaw=-0.50, camPitch=0.34, camDist=1240, camTarget=[10,200,0], smoothTarget=[10,200,0];
let scIdx=0, frameF=0, playing=true, playSpeed=1.0, tailTrail=[], ballTrail=[], prevF=-1;

function setCam(m) {
  camMode = m;
  document.querySelectorAll('[data-cam]').forEach(b => b.classList.toggle('active', b.dataset.cam===m));
  if (m==='broadcast'){camYaw=-0.50;camPitch=0.34;camDist=1240;camTarget=[10,200,0];}
  else if (m==='follow'){camYaw=-0.28;camPitch=0.24;camDist=660;}
  else if (m==='side'){camYaw=0;camPitch=0.04;camDist=1220;camTarget=[0,210,0];}
  else if (m==='top'){camYaw=0;camPitch=1.42;camDist=1220;camTarget=[0,200,0];}
}

function buildCam(tgt) {
  const cp=Math.cos(camPitch), sp=Math.sin(camPitch), cy=Math.cos(camYaw), sy=Math.sin(camYaw);
  const eye=[tgt[0]+camDist*cp*sy, tgt[1]+camDist*sp, tgt[2]+camDist*cp*cy];
  const fwd=vNorm(vSub(tgt,eye));
  let right=vCross(fwd,[0,1,0]);
  right = Math.hypot(right[0],right[1],right[2])<1e-4 ? [1,0,0] : vNorm(right);
  const up=vNorm(vCross(right,fwd));
  return {eye, fwd, right, up, focal: 680};
}
function proj(cam, p) {
  const d=vSub(p,cam.eye), z=vDot(d,cam.fwd);
  if (z<12) return null;
  const s=cam.focal/z;
  return {sx: W*0.5+vDot(d,cam.right)*s, sy: H*0.5-vDot(d,cam.up)*s, z, scale: s};
}
function line3D(cam, a, b, col, lw=1, dash=null) {
  const pa=proj(cam,a), pb=proj(cam,b);
  if (!pa||!pb) return;
  ctx.save(); if(dash) ctx.setLineDash(dash);
  ctx.strokeStyle=col; ctx.lineWidth=lw;
  ctx.beginPath(); ctx.moveTo(pa.sx,pa.sy); ctx.lineTo(pb.sx,pb.sy); ctx.stroke();
  ctx.restore();
}
function ringFloor(cam, x, z, rad, stroke, fill) {
  const pts=[];
  for (let i=0;i<=18;i++){const a=(i/18)*Math.PI*2;const p=proj(cam,[x+Math.cos(a)*rad,1,z+Math.sin(a)*rad]);if(!p)return;pts.push(p);}
  ctx.beginPath(); pts.forEach((p,i)=>i?ctx.lineTo(p.sx,p.sy):ctx.moveTo(p.sx,p.sy)); ctx.closePath();
  if(fill){ctx.fillStyle=fill;ctx.fill();}
  if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=1.4;ctx.stroke();}
}

const SUN = vNorm([0.35, 0.88, 0.32]);
const BV = [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]];
const BF = [
  {i:[0,3,2,1],n:[0,0,-1]},{i:[4,5,6,7],n:[0,0,1]},{i:[0,1,5,4],n:[0,-1,0]},
  {i:[3,7,6,2],n:[0,1,0]},{i:[0,4,7,3],n:[-1,0,0]},{i:[1,2,6,5],n:[1,0,0]}
];

function sampleState(sc, fFloat) {
  const i0 = Math.max(0, Math.min(sc.n - 1, Math.floor(fFloat)));
  const i1 = Math.min(sc.n - 1, i0 + 1);
  const a = Math.max(0, Math.min(1, fFloat - i0));
  const fl = sc.fl, raw = sc.raw, b0 = i0 * fl, b1 = i1 * fl;
  const nParts = sc.parts.length, nBodies = nParts + (sc.has_ball ? 1 : 0);
  const bodies = [];
  for (let bi = 0; bi < nBodies; bi++) {
    const o = bi * 7;
    const p0 = [raw[b0+o]/10, raw[b0+o+1]/10, raw[b0+o+2]/10];
    const p1 = [raw[b1+o]/10, raw[b1+o+1]/10, raw[b1+o+2]/10];
    const q0 = [raw[b0+o+3]/10000, raw[b0+o+4]/10000, raw[b0+o+5]/10000, raw[b0+o+6]/10000];
    const q1 = [raw[b1+o+3]/10000, raw[b1+o+4]/10000, raw[b1+o+5]/10000, raw[b1+o+6]/10000];
    bodies.push({
      p: [p0[0]+(p1[0]-p0[0])*a, p0[1]+(p1[1]-p0[1])*a, p0[2]+(p1[2]-p0[2])*a],
      q: qNlerp(q0, q1, a),
      meta: bi < nParts ? sc.parts[bi] : null,
    });
  }
  const to = nBodies * 7;
  const tgt = [raw[b0+to]/10, raw[b0+to+1]/10, raw[b0+to+2]/10];
  const m = sc.m[i0];
  return { bodies: bodies.slice(0, nParts), ball: sc.has_ball ? bodies[nParts] : null, tgt, t: m[0], sc: m[1], tg: m[2], flash: !!m[3] };
}

function drawBall(cam, pos, quat, r) {
  const pr = proj(cam, pos); if (!pr) return;
  const sr = Math.max(4, r * pr.scale);
  const gl = ctx.createRadialGradient(pr.sx, pr.sy, sr*0.4, pr.sx, pr.sy, sr*1.8);
  gl.addColorStop(0,'rgba(251,191,36,0.34)'); gl.addColorStop(1,'rgba(251,191,36,0)');
  ctx.fillStyle=gl; ctx.beginPath(); ctx.arc(pr.sx,pr.sy,sr*1.8,0,Math.PI*2); ctx.fill();
  ctx.save(); ctx.beginPath(); ctx.arc(pr.sx,pr.sy,sr,0,Math.PI*2); ctx.clip();
  const gr = ctx.createRadialGradient(pr.sx-sr*0.3,pr.sy-sr*0.3,sr*0.1,pr.sx,pr.sy,sr);
  gr.addColorStop(0,'#fff'); gr.addColorStop(0.65,'#e2e8f0'); gr.addColorStop(1,'#64748b');
  ctx.fillStyle=gr; ctx.fillRect(pr.sx-sr,pr.sy-sr,sr*2,sr*2);
  const vd = vNorm(vSub(cam.eye, pos));
  for (const dir of ICO) {
    const wd = qRot(quat, dir);
    if (vDot(wd, vd) <= 0.08) continue;
    let t1 = vCross(wd,[0,1,0]); if (Math.hypot(t1[0],t1[1],t1[2])<0.05) t1 = vCross(wd,[1,0,0]);
    t1 = vNorm(t1); const t2 = vNorm(vCross(wd,t1));
    ctx.beginPath();
    for (let k=0;k<5;k++){
      const ang=(k/5)*Math.PI*2;
      const pd=vNorm(vAdd(wd,vAdd(vScale(t1,Math.cos(ang)*0.34),vScale(t2,Math.sin(ang)*0.34))));
      const pp=proj(cam,vAdd(pos,vScale(pd,r)));
      if(pp) k?ctx.lineTo(pp.sx,pp.sy):ctx.moveTo(pp.sx,pp.sy);
    }
    ctx.closePath(); ctx.fillStyle='#1e293b'; ctx.fill();
  }
  ctx.restore();
  ctx.strokeStyle='rgba(255,255,255,0.65)'; ctx.lineWidth=1; ctx.beginPath(); ctx.arc(pr.sx,pr.sy,sr,0,Math.PI*2); ctx.stroke();
}

function drawFrame() {
  const sc = SCENES[scIdx];
  const st = sampleState(sc, frameF);
  const headP = st.bodies[0].p, tailP = st.bodies[st.bodies.length-1].p;

  if (prevF < 0 || Math.abs(frameF - prevF) > 1.5) { tailTrail=[]; ballTrail=[]; }
  prevF = frameF;
  tailTrail.push(tailP); if (tailTrail.length > 32) tailTrail.shift();
  if (st.ball) { ballTrail.push(st.ball.p); if (ballTrail.length > 24) ballTrail.shift(); }

  if (camMode==='follow') {
    const aim = st.ball ? vScale(vAdd(headP, st.ball.p), 0.5) : headP;
    smoothTarget = [smoothTarget[0]+(aim[0]-smoothTarget[0])*0.12, smoothTarget[1]+(aim[1]-smoothTarget[1])*0.12, smoothTarget[2]+(aim[2]-smoothTarget[2])*0.12];
  } else smoothTarget = camTarget;
  const cam = buildCam(smoothTarget);

  // Background & rays
  const bg = ctx.createLinearGradient(0,0,0,H);
  bg.addColorStop(0,'#072442'); bg.addColorStop(0.5,'#041428'); bg.addColorStop(1,'#020914');
  ctx.fillStyle=bg; ctx.fillRect(0,0,W,H);
  for (let i=0;i<5;i++) {
    const rx=W*(0.14+i*0.18)+Math.sin(st.t*0.5+i)*15;
    const g=ctx.createLinearGradient(rx,0,rx+50,H*0.8);
    g.addColorStop(0,'rgba(56,189,248,0.08)'); g.addColorStop(1,'rgba(56,189,248,0)');
    ctx.fillStyle=g; ctx.beginPath(); ctx.moveTo(rx-20,0); ctx.lineTo(rx+28,0); ctx.lineTo(rx+95,H*0.8); ctx.lineTo(rx-10,H*0.8); ctx.closePath(); ctx.fill();
  }

  // Tank wireframe + floor grid
  const hx=sc.tank.x*0.5, hy=sc.tank.y, hz=sc.tank.z*0.5, ghy=sc.tank.goal_hy, ghz=sc.tank.goal_hz, gcy=hy*0.5;
  const fc=[[-hx,0,-hz],[hx,0,-hz],[hx,0,hz],[-hx,0,hz]].map(p=>proj(cam,p));
  if (fc.every(Boolean)){ctx.beginPath();fc.forEach((p,i)=>i?ctx.lineTo(p.sx,p.sy):ctx.moveTo(p.sx,p.sy));ctx.closePath();ctx.fillStyle='rgba(6,26,48,0.78)';ctx.fill();}
  for (let x=-hx;x<=hx;x+=90) line3D(cam,[x,0.5,-hz],[x,0.5,hz],Math.abs(x)<1?'rgba(56,189,248,0.34)':'rgba(56,189,248,0.11)',Math.abs(x)<1?1.5:1);
  for (let z=-hz;z<=hz;z+=90) line3D(cam,[-hx,0.5,z],[hx,0.5,z],'rgba(56,189,248,0.11)',1);
  ringFloor(cam,0,0,88,'rgba(56,189,248,0.28)',null);
  const cs=[[-hx,0,-hz],[hx,0,-hz],[hx,0,hz],[-hx,0,hz],[-hx,hy,-hz],[hx,hy,-hz],[hx,hy,hz],[-hx,hy,hz]];
  for (const [a,b] of [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]) line3D(cam,cs[a],cs[b],'rgba(56,189,248,0.30)',1.2);

  if (sc.has_ball) {
    const drawGoal = (gx, dir, col, act) => {
      const gx2=gx+dir*56, y0=gcy-ghy, y1=gcy+ghy, z0=-ghz, z1=ghz, fcCol=act?'#34d399':col;
      for (let i=1;i<=3;i++){const yy=y0+(y1-y0)*(i/4); line3D(cam,[gx,yy,z0],[gx2,yy,z0],col,0.8); line3D(cam,[gx,yy,z1],[gx2,yy,z1],col,0.8); line3D(cam,[gx2,yy,z0],[gx2,yy,z1],col,0.8);}
      for (let i=1;i<=3;i++){const zz=z0+(z1-z0)*(i/4); line3D(cam,[gx,y0,zz],[gx2,y0,zz],col,0.8); line3D(cam,[gx,y1,zz],[gx2,y1,zz],col,0.8); line3D(cam,[gx2,y0,zz],[gx2,y1,zz],col,0.8);}
      const gp=[[gx,y0,z0],[gx,y1,z0],[gx,y1,z1],[gx,y0,z1],[gx2,y0,z0],[gx2,y1,z0],[gx2,y1,z1],[gx2,y0,z1]];
      for (const [a,b] of [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]) line3D(cam,gp[a],gp[b],fcCol,act?3:2.1);
    };
    drawGoal(hx, 1, 'rgba(251,113,133,0.9)', st.flash);
    drawGoal(-hx, -1, 'rgba(56,189,248,0.42)', false);
  }

  // Drop shadows & altitude lines
  const isC = sc.accent==='#38bdf8';
  const dropCue = (p, rad, col, fl, lbl) => {
    ringFloor(cam,p[0],p[2],rad,col,fl); line3D(cam,p,[p[0],1,p[2]],col,1.2,[4,4]);
    const pf=proj(cam,[p[0],1,p[2]]); if(pf){ctx.fillStyle=col;ctx.font='700 9px sans-serif';ctx.fillText(lbl,pf.sx+6,pf.sy+3);}
  };
  dropCue(headP, 16, isC?'rgba(56,189,248,0.7)':'rgba(192,132,252,0.7)', isC?'rgba(56,189,248,0.16)':'rgba(192,132,252,0.16)', 'Y:'+Math.round(headP[1]));
  if (st.ball) dropCue(st.ball.p, 22, 'rgba(251,191,36,0.82)', 'rgba(251,191,36,0.18)', 'BALL Y:'+Math.round(st.ball.p[1]));
  else dropCue(st.tgt, 18, 'rgba(52,211,153,0.8)', 'rgba(52,211,153,0.18)', 'ORB Y:'+Math.round(st.tgt[1]));

  // Wakes
  for (let i=1;i<tailTrail.length;i++) line3D(cam,tailTrail[i-1],tailTrail[i],shade(sc.accent,1.15,(i/tailTrail.length)*0.5),1.2+(i/tailTrail.length)*2.2);
  if (st.ball) for (let i=1;i<ballTrail.length;i++) line3D(cam,ballTrail[i-1],ballTrail[i],'rgba(251,191,36,'+((i/ballTrail.length)*0.45).toFixed(2)+')',1.2+(i/ballTrail.length)*2);

  // Depth-sorted 3D bodies + ball/orb
  const items = [];
  for (const bd of st.bodies) {
    const m = bd.meta;
    if (m.shape === 'sphere') {
      const pr = proj(cam, bd.p);
      if (pr) items.push({ z: pr.z, draw: () => {
        const sr = Math.max(3, m.r * pr.scale);
        const gr = ctx.createRadialGradient(pr.sx-sr*0.3,pr.sy-sr*0.3,sr*0.1,pr.sx,pr.sy,sr);
        gr.addColorStop(0,'#f0f9ff'); gr.addColorStop(0.35,m.color); gr.addColorStop(1,shade(m.color,0.35));
        ctx.fillStyle=gr; ctx.beginPath(); ctx.arc(pr.sx,pr.sy,sr,0,Math.PI*2); ctx.fill();
        const vd = vNorm(vSub(cam.eye, bd.p));
        for (const s of [-1,1]) {
          const ed = qRot(bd.q, vNorm([0.75,0.28,s*0.58]));
          if (vDot(ed,vd)<0.05) continue;
          const ep = proj(cam, vAdd(bd.p, vScale(ed, m.r*0.95)));
          if (ep){ctx.fillStyle='#fef08a';ctx.beginPath();ctx.arc(ep.sx,ep.sy,Math.max(1.5,2.4*ep.scale),0,Math.PI*2);ctx.fill();}
        }
      }});
    } else {
      const hx=m.lx*0.5, hy=m.ly*0.5, hz=m.lz*0.5;
      const wv = BV.map(v => vAdd(bd.p, qRot(bd.q, [v[0]*hx, v[1]*hy, v[2]*hz])));
      const pv = wv.map(v => proj(cam, v));
      for (const f of BF) {
        const wn = qRot(bd.q, f.n);
        const fc = vScale(vAdd(vAdd(wv[f.i[0]],wv[f.i[1]]),vAdd(wv[f.i[2]],wv[f.i[3]])), 0.25);
        const tc = vSub(cam.eye, fc);
        if (vDot(wn, tc) <= 0) continue;
        const p4 = f.i.map(k => pv[k]); if (p4.some(p => !p)) continue;
        const az = (p4[0].z+p4[1].z+p4[2].z+p4[3].z)*0.25;
        const inten = 0.44 + 0.68*Math.max(0,vDot(wn,SUN)) + 0.22*Math.pow(1-Math.max(0,vDot(wn,vNorm(tc))),2);
        const fill = shade(m.color, inten, 0.96), stroke = shade(m.color, inten*1.25, 0.5);
        items.push({ z: az, draw: () => {
          ctx.beginPath(); ctx.moveTo(p4[0].sx,p4[0].sy); ctx.lineTo(p4[1].sx,p4[1].sy); ctx.lineTo(p4[2].sx,p4[2].sy); ctx.lineTo(p4[3].sx,p4[3].sy); ctx.closePath();
          ctx.fillStyle=fill; ctx.fill(); ctx.strokeStyle=stroke; ctx.lineWidth=0.7; ctx.stroke();
        }});
      }
    }
  }
  if (st.ball) {
    const pr = proj(cam, st.ball.p);
    if (pr) items.push({ z: pr.z, draw: () => drawBall(cam, st.ball.p, st.ball.q, sc.tank.ball_r) });
  } else {
    const pr = proj(cam, st.tgt);
    if (pr) items.push({ z: pr.z, draw: () => {
      const r = 17 * pr.scale;
      const gl = ctx.createRadialGradient(pr.sx,pr.sy,r*0.2,pr.sx,pr.sy,r*2.2);
      gl.addColorStop(0,'rgba(52,211,153,0.95)'); gl.addColorStop(0.5,'rgba(16,185,129,0.35)'); gl.addColorStop(1,'rgba(16,185,129,0)');
      ctx.fillStyle=gl; ctx.beginPath(); ctx.arc(pr.sx,pr.sy,r*2.2,0,Math.PI*2); ctx.fill();
      ctx.fillStyle='#ecfdf5'; ctx.beginPath(); ctx.arc(pr.sx,pr.sy,Math.max(3,r*0.6),0,Math.PI*2); ctx.fill();
    }});
  }
  items.sort((a,b) => b.z - a.z);
  for (const it of items) it.draw();

  if (st.flash) {
    ctx.save(); ctx.fillStyle='rgba(16,185,129,0.14)'; ctx.fillRect(0,0,W,H);
    ctx.font='900 42px sans-serif'; ctx.textAlign='center'; ctx.fillStyle='#34d399';
    ctx.fillText('3D GOAL!', W*0.5, H*0.24); ctx.restore();
  }

  document.getElementById('hTitle').textContent = sc.title;
  document.getElementById('hSub').textContent = sc.subtitle;
  document.getElementById('sAlt').textContent = Math.round(headP[1]) + ' / ' + sc.tank.y;
  document.getElementById('sMainK').textContent = sc.has_ball ? 'Goals' : '3D Orbs';
  document.getElementById('sMainV').textContent = sc.has_ball ? st.sc : st.tg;
  document.getElementById('sTime').textContent = st.t.toFixed(1) + 's';
  const scr = document.getElementById('scrub'); scr.max = Math.max(1, sc.n - 1); scr.value = frameF;
}

// UI wiring
const tabs = document.getElementById('tabs');
SCENES.forEach((s, i) => {
  const b = document.createElement('button');
  b.className = 'btn' + (i===0 ? ' active' : '');
  b.textContent = s.label;
  b.onclick = () => { scIdx=i; frameF=0; prevF=-1; document.querySelectorAll('#tabs .btn').forEach((x,k)=>x.classList.toggle('active',k===i)); drawFrame(); };
  tabs.appendChild(b);
});
document.querySelectorAll('[data-cam]').forEach(b => b.onclick = () => { setCam(b.dataset.cam); drawFrame(); });
document.querySelectorAll('[data-spd]').forEach(b => b.onclick = () => { playSpeed=Number(b.dataset.spd); document.querySelectorAll('[data-spd]').forEach(x=>x.classList.toggle('active',x===b)); });
document.getElementById('btnPlay').onclick = () => { playing=!playing; document.getElementById('btnPlay').textContent=playing?'Pause':'Play'; };
document.getElementById('scrub').oninput = e => { frameF=Number(e.target.value); prevF=-1; drawFrame(); };

let drag=false, lx=0, ly=0;
cv.addEventListener('pointerdown', e => { drag=true; lx=e.clientX; ly=e.clientY; cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointerup', () => drag=false);
cv.addEventListener('pointermove', e => {
  if (!drag) return;
  camYaw -= (e.clientX - lx) * 0.008;
  camPitch = Math.max(-0.45, Math.min(1.48, camPitch + (e.clientY - ly) * 0.007));
  lx = e.clientX; ly = e.clientY; drawFrame();
});
cv.addEventListener('wheel', e => { e.preventDefault(); camDist = Math.max(460, Math.min(1850, camDist + e.deltaY*0.65)); drawFrame(); }, {passive:false});

let lastTs = performance.now();
function loop(ts) {
  const dt = Math.min(0.05, (ts - lastTs) / 1000); lastTs = ts;
  if (playing) {
    const sc = SCENES[scIdx];
    frameF += dt * (20.0 / sc.stride) * playSpeed;
    if (frameF >= sc.n - 1) { frameF = 0; prevF = -1; }
    drawFrame();
  }
  requestAnimationFrame(loop);
}
setCam('broadcast'); drawFrame(); requestAnimationFrame(loop);
</script>
</body>
</html>`;

fs.writeFileSync(OUT_ARTIFACT, html, 'utf8');
console.log('Built self-contained inline 3D tank ->', OUT_ARTIFACT, (fs.statSync(OUT_ARTIFACT).size / 1024).toFixed(1), 'KB');
