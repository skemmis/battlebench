#!/usr/bin/env node
/**
 * Builds BOTH:
 *   1. Full 2v2 3D Underwater Soccer Aquarium Viewer (fluid3d/battlebench_fluid_3d_2v2.html)
 *   2. Ultra-compact 100% self-contained inline <agent-embed> version (fluid3d_2v2_inline.html)
 *
 * Features:
 *   - 4 simultaneous articulated 3D marine creatures (Blue vs Red teams, 4 distinct species!)
 *   - 6 glowing floating 3D Nutrient Boost Pods (floor / mid / surface) with respawn rings
 *   - Live 2-channel Bioluminescent Light Auras on every creature
 *   - Live 4-player Energy / Limp-Home HUD + 2v2 Scoreboard + 3D Goal Celebrations
 *   - True 3D rotating black-and-white soccer ball + Rocket-League altitude drop-lines
 *   - Mouse/touch 360-deg orbit, scroll zoom, Broadcast / Ball-Cam / Side / Top presets
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const REPLAY_DIR = path.join(ROOT, 'replays');
const OUT_FULL = path.join(ROOT, 'battlebench_fluid_3d_2v2.html');
const OUT_INLINE = '/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/bd9844ec-51a2-4ed1-87a6-07220f892795/fluid3d_2v2_inline.html';

const matchFiles = [];
for (const fname of fs.readdirSync(REPLAY_DIR).sort()) {
  if (fname.startsWith('match_2v2_contestant_') && fname.endsWith('.json')) {
    const key = fname.replace(/\.json$/, '');
    const sp = key.replace('match_2v2_contestant_', '');
    matchFiles.push({ key, label: `Contestant · ${sp} vs Mako+Dolphin` });
  }
}
matchFiles.push(
  { key: 'match_2v2_all4', label: '2v2 · Mako+Dolphin vs Manta+Plesio' },
  { key: 'match_2v2_sharks_vs_rays', label: '2v2 · Mako+Dolphin vs Manta+Mako' },
);

function packMatches(stride, maxMatches) {
  const packed = [];
  for (const mf of matchFiles) {
    const p = path.join(REPLAY_DIR, `${mf.key}.json`);
    if (!fs.existsSync(p)) continue;
    const d = JSON.parse(fs.readFileSync(p, 'utf8'));
    const totalBodies = d.roster.reduce((a, r) => a + r.parts.length, 0) + 1;
    const nPods = d.n_pods || 6;
    const fLen = totalBodies * 7 + nPods * 4 + 4 * 3 + 4;

    const picked = [];
    for (let i = 0; i < d.frames.length; i += stride) picked.push(d.frames[i]);
    const last = d.frames[d.frames.length - 1];
    if (picked[picked.length - 1] !== last) picked.push(last);

    const nF = picked.length;
    const i16 = new Int16Array(nF * fLen);
    for (let fi = 0; fi < nF; fi++) {
      const f = picked[fi];
      const base = fi * fLen;
      // Bodies (px,py,pz * 10; qw,qx,qy,qz * 10000)
      for (let b = 0; b < totalBodies; b++) {
        const o = b * 7;
        i16[base + o + 0] = Math.max(-32767, Math.min(32767, Math.round(f[o + 0] * 10)));
        i16[base + o + 1] = Math.max(-32767, Math.min(32767, Math.round(f[o + 1] * 10)));
        i16[base + o + 2] = Math.max(-32767, Math.min(32767, Math.round(f[o + 2] * 10)));
        i16[base + o + 3] = Math.max(-32767, Math.min(32767, Math.round(f[o + 3] * 10000)));
        i16[base + o + 4] = Math.max(-32767, Math.min(32767, Math.round(f[o + 4] * 10000)));
        i16[base + o + 5] = Math.max(-32767, Math.min(32767, Math.round(f[o + 5] * 10000)));
        i16[base + o + 6] = Math.max(-32767, Math.min(32767, Math.round(f[o + 6] * 10000)));
      }
      // Pods (px,py,pz * 10, active * 1000)
      const pOff = totalBodies * 7;
      for (let k = 0; k < nPods; k++) {
        const o = pOff + k * 4;
        i16[base + o + 0] = Math.round(f[o + 0] * 10);
        i16[base + o + 1] = Math.round(f[o + 1] * 10);
        i16[base + o + 2] = Math.round(f[o + 2] * 10);
        i16[base + o + 3] = Math.round(f[o + 3] * 1000);
      }
      // Agents energy + 2 lights (* 1000)
      const aOff = pOff + nPods * 4;
      for (let ai = 0; ai < 4; ai++) {
        const o = aOff + ai * 3;
        i16[base + o + 0] = Math.round(f[o + 0] * 1000);
        i16[base + o + 1] = Math.round(f[o + 1] * 1000);
        i16[base + o + 2] = Math.round(f[o + 2] * 1000);
      }
      // Match footer: [score_blue, score_red, last_scorer, t*100]
      const mOff = aOff + 12;
      i16[base + mOff + 0] = Math.round(f[mOff + 0]);
      i16[base + mOff + 1] = Math.round(f[mOff + 1]);
      i16[base + mOff + 2] = Math.round(f[mOff + 2]);
      i16[base + mOff + 3] = Math.round(f[mOff + 3] * 100);
    }
    packed.push({
      key: mf.key,
      label: mf.label,
      title: d.title,
      roster: d.roster,
      tank: d.tank,
      stats: d.stats,
      nBodies: totalBodies,
      nPods,
      n: nF,
      fl: fLen,
      stride,
      b64: Buffer.from(i16.buffer).toString('base64'),
    });
    if (packed.length >= maxMatches) break;
  }
  return packed;
}

function renderHtml(matches, compact) {
  const cvW = compact ? 960 : 1280;
  const cvH = compact ? 540 : 720;
  const focal = compact ? 680 : 900;
  const packJson = JSON.stringify(matches);

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>BattleBench Fluid 3D — 2v2 Underwater Soccer Arena</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #030a14;
    color: #e2e8f0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    padding: ${compact ? '8px' : '14px'};
  }
  .wrap { max-width: ${compact ? '980px' : '1220px'}; margin: 0 auto; display: flex; flex-direction: column; gap: 8px; }
  .bar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; padding: 7px 11px;
    background: #071528; border: 1px solid rgba(56,189,248,0.22); border-radius: 10px;
  }
  .grp { display: flex; flex-wrap: wrap; align-items: center; gap: 5px; }
  .pill {
    background: linear-gradient(135deg, #0284c7, #e11d48);
    color: #fff; font-weight: 800; font-size: 10px; letter-spacing: .08em;
    padding: 3px 8px; border-radius: 999px;
  }
  .btn {
    background: #0f223d; color: #cbd5e1; border: 1px solid rgba(148,163,184,0.25);
    border-radius: 7px; padding: 4px 9px; font-size: 11px; font-weight: 600; cursor: pointer;
  }
  .btn:hover { border-color: #38bdf8; color: #fff; }
  .btn.active { background: rgba(14,165,233,0.28); border-color: #38bdf8; color: #fff; }
  .btn.primary { background: #0284c7; border-color: #38bdf8; color: #fff; }
  .stage {
    position: relative; width: 100%; aspect-ratio: 16 / 9;
    border-radius: 12px; overflow: hidden;
    border: 1px solid rgba(56,189,248,0.28); background: #020812; user-select: none;
  }
  canvas { width: 100%; height: 100%; display: block; cursor: grab; touch-action: none; }
  canvas:active { cursor: grabbing; }
  .hud-top {
    position: absolute; top: 8px; left: 10px; right: 10px;
    display: flex; justify-content: space-between; align-items: flex-start; pointer-events: none; gap: 8px;
  }
  .score-pill {
    display: flex; align-items: center; gap: 12px;
    background: rgba(4,14,28,0.84); border: 1px solid rgba(56,189,248,0.28);
    border-radius: 10px; padding: 6px 14px; font-variant-numeric: tabular-nums;
  }
  .sc-team { font-size: 11px; font-weight: 800; letter-spacing: .04em; }
  .sc-num { font-size: 20px; font-weight: 900; }
  .sc-blue { color: #38bdf8; }
  .sc-red { color: #fb7185; }
  .sc-clk { font-size: 13px; font-weight: 700; color: #fbbf24; padding: 0 6px; border-left: 1px solid rgba(148,163,184,0.2); border-right: 1px solid rgba(148,163,184,0.2); }
  .energy-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px;
  }
  .ecard {
    background: rgba(7,21,40,0.9); border: 1px solid rgba(148,163,184,0.2);
    border-radius: 8px; padding: 5px 8px; font-size: 11px;
  }
  .ecard .row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 3px; }
  .ebar { height: 5px; border-radius: 99px; background: rgba(15,23,42,0.9); overflow: hidden; }
  .efill { height: 100%; border-radius: 99px; transition: width 0.08s; }
  .hint {
    position: absolute; bottom: 8px; right: 10px; pointer-events: none;
    background: rgba(4,14,28,0.78); border: 1px solid rgba(148,163,184,0.22);
    border-radius: 999px; padding: 3px 9px; font-size: 10px; color: #cbd5e1;
  }
  input[type=range] { flex: 1; min-width: 120px; accent-color: #38bdf8; cursor: pointer; }
</style>
</head>
<body>
<div class="wrap">
  <div class="bar">
    <div class="grp">
      <span class="pill">2v2 3D ARENA</span>
      <div class="grp" id="tabs"></div>
    </div>
    <div class="grp">
      <button class="btn active" data-cam="broadcast">3D Broadcast</button>
      <button class="btn" data-cam="ball">Ball Cam</button>
      <button class="btn" data-cam="side">Side Depth</button>
      <button class="btn" data-cam="top">Top</button>
    </div>
  </div>

  <div class="stage">
    <canvas id="cv" width="${cvW}" height="${cvH}"></canvas>
    <div class="hud-top">
      <div class="score-pill">
        <span class="sc-team sc-blue">BLUE</span>
        <span class="sc-num sc-blue" id="scB">0</span>
        <span class="sc-clk" id="scT">0.0s</span>
        <span class="sc-num sc-red" id="scR">0</span>
        <span class="sc-team sc-red">RED</span>
      </div>
      <div class="score-pill" style="font-size:11px;color:#cbd5e1;gap:10px;">
        <span>🟢 6 Floating 3D Boost Pods</span>
        <span>✨ Bioluminescent Light Signals</span>
      </div>
    </div>
    <div class="hint">Drag to orbit 360° · Scroll to zoom · Space to pause</div>
  </div>

  <div class="energy-grid" id="energyGrid"></div>

  <div class="bar">
    <div class="grp">
      <button class="btn primary" id="btnPlay">Pause</button>
      <button class="btn" data-spd="0.5">0.5×</button>
      <button class="btn active" data-spd="1">1×</button>
      <button class="btn" data-spd="1.5">1.5×</button>
      <button class="btn" data-spd="2">2×</button>
    </div>
    <input type="range" id="scrub" min="0" max="100" step="0.2" value="0" />
  </div>
</div>

<script>
const MATCHES = ${packJson};
for (const m of MATCHES) {
  const bin = atob(m.b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  m.raw = new Int16Array(bytes.buffer);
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
  const dot = a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3];
  const s = dot < 0 ? -1 : 1;
  let w=a[0]+(s*b[0]-a[0])*t, x=a[1]+(s*b[1]-a[1])*t, y=a[2]+(s*b[2]-a[2])*t, z=a[3]+(s*b[3]-a[3])*t;
  const l = Math.hypot(w,x,y,z) || 1;
  return [w/l, x/l, y/l, z/l];
}
function vSub(a,b){return[a[0]-b[0],a[1]-b[1],a[2]-b[2]];}
function vAdd(a,b){return[a[0]+b[0],a[1]+b[1],a[2]+b[2]];}
function vScale(a,s){return[a[0]*s,a[1]*s,a[2]*s];}
function vDot(a,b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
function vCross(a,b){return[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];}
function vNorm(a){const l=Math.hypot(a[0],a[1],a[2])||1;return[a[0]/l,a[1]/l,a[2]/l];}
function mixHex(hexA, hexB, f) {
  const pa = hexA.replace('#',''), pb = hexB.replace('#','');
  const r = Math.round(parseInt(pa.slice(0,2),16)*(1-f) + parseInt(pb.slice(0,2),16)*f);
  const g = Math.round(parseInt(pa.slice(2,4),16)*(1-f) + parseInt(pb.slice(2,4),16)*f);
  const b = Math.round(parseInt(pa.slice(4,6),16)*(1-f) + parseInt(pb.slice(4,6),16)*f);
  return '#' + [r,g,b].map(v => v.toString(16).padStart(2,'0')).join('');
}
function shade(hex, k, al=1) {
  const h = hex.replace('#','');
  const r = parseInt(h.slice(0,2),16), g = parseInt(h.slice(2,4),16), b = parseInt(h.slice(4,6),16);
  const c = Math.max(0.18, Math.min(1.35, k));
  return 'rgba('+Math.min(255,Math.round(r*c))+','+Math.min(255,Math.round(g*c))+','+Math.min(255,Math.round(b*c))+','+al+')';
}

let camMode='broadcast', camYaw=-0.46, camPitch=0.35, camDist=1310, camTarget=[0,200,0], smoothTarget=[0,200,0];
let mIdx=0, frameF=0, playing=true, playSpeed=1.0, ballTrail=[], prevF=-1;

function setCam(m) {
  camMode = m;
  document.querySelectorAll('[data-cam]').forEach(b => b.classList.toggle('active', b.dataset.cam===m));
  if (m==='broadcast'){camYaw=-0.46;camPitch=0.35;camDist=1310;camTarget=[0,200,0];}
  else if (m==='ball'){camYaw=-0.34;camPitch=0.28;camDist=740;}
  else if (m==='side'){camYaw=0;camPitch=0.05;camDist=1280;camTarget=[0,210,0];}
  else if (m==='top'){camYaw=0;camPitch=1.42;camDist=1290;camTarget=[0,200,0];}
}

function buildCam(tgt) {
  const cp=Math.cos(camPitch), sp=Math.sin(camPitch), cy=Math.cos(camYaw), sy=Math.sin(camYaw);
  const eye=[tgt[0]+camDist*cp*sy, tgt[1]+camDist*sp, tgt[2]+camDist*cp*cy];
  const fwd=vNorm(vSub(tgt,eye));
  let right=vCross(fwd,[0,1,0]);
  right = Math.hypot(right[0],right[1],right[2])<1e-4 ? [1,0,0] : vNorm(right);
  const up=vNorm(vCross(right,fwd));
  return {eye, fwd, right, up, focal: ${focal}};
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
  if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=1.3;ctx.stroke();}
}

const SUN = vNorm([0.35, 0.88, 0.32]);
const BV = [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]];
const BF = [
  {i:[0,3,2,1],n:[0,0,-1]},{i:[4,5,6,7],n:[0,0,1]},{i:[0,1,5,4],n:[0,-1,0]},
  {i:[3,7,6,2],n:[0,1,0]},{i:[0,4,7,3],n:[-1,0,0]},{i:[1,2,6,5],n:[1,0,0]}
];

function sampleMatch(m, fFloat) {
  const i0 = Math.max(0, Math.min(m.n - 1, Math.floor(fFloat)));
  const i1 = Math.min(m.n - 1, i0 + 1);
  const a = Math.max(0, Math.min(1, fFloat - i0));
  const fl = m.fl, raw = m.raw, b0 = i0 * fl, b1 = i1 * fl;

  const bodies = [];
  for (let bi = 0; bi < m.nBodies; bi++) {
    const o = bi * 7;
    const p0 = [raw[b0+o]/10, raw[b0+o+1]/10, raw[b0+o+2]/10];
    const p1 = [raw[b1+o]/10, raw[b1+o+1]/10, raw[b1+o+2]/10];
    const q0 = [raw[b0+o+3]/10000, raw[b0+o+4]/10000, raw[b0+o+5]/10000, raw[b0+o+6]/10000];
    const q1 = [raw[b1+o+3]/10000, raw[b1+o+4]/10000, raw[b1+o+5]/10000, raw[b1+o+6]/10000];
    // Prevent interpolating across goal kickoff resets (large teleport jump)
    const jump = Math.hypot(p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]) > 90;
    const k = jump ? 0 : a;
    bodies.push({
      p: [p0[0]+(p1[0]-p0[0])*k, p0[1]+(p1[1]-p0[1])*k, p0[2]+(p1[2]-p0[2])*k],
      q: qNlerp(q0, q1, k),
    });
  }
  const pOff = m.nBodies * 7;
  const pods = [];
  for (let k = 0; k < m.nPods; k++) {
    const o = pOff + k * 4;
    pods.push({ p: [raw[b0+o]/10, raw[b0+o+1]/10, raw[b0+o+2]/10], active: raw[b0+o+3] > 500 });
  }
  const aOff = pOff + m.nPods * 4;
  const agents = [];
  for (let ai = 0; ai < 4; ai++) {
    const o = aOff + ai * 3;
    agents.push({ energy: raw[b0+o]/1000, l0: raw[b0+o+1]/1000, l1: raw[b0+o+2]/1000 });
  }
  const mOff = aOff + 12;
  return {
    bodies,
    ball: bodies[m.nBodies - 1],
    pods,
    agents,
    scB: raw[b0+mOff+0],
    scR: raw[b0+mOff+1],
    scorer: raw[b0+mOff+2],
    t: raw[b0+mOff+3] / 100,
  };
}

function drawBall(cam, pos, quat, r) {
  const pr = proj(cam, pos); if (!pr) return;
  const sr = Math.max(4, r * pr.scale);
  const gl = ctx.createRadialGradient(pr.sx, pr.sy, sr*0.35, pr.sx, pr.sy, sr*1.9);
  gl.addColorStop(0,'rgba(251,191,36,0.36)'); gl.addColorStop(1,'rgba(251,191,36,0)');
  ctx.fillStyle=gl; ctx.beginPath(); ctx.arc(pr.sx,pr.sy,sr*1.9,0,Math.PI*2); ctx.fill();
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
  ctx.strokeStyle='rgba(255,255,255,0.7)'; ctx.lineWidth=1.1; ctx.beginPath(); ctx.arc(pr.sx,pr.sy,sr,0,Math.PI*2); ctx.stroke();
}

function drawFrame() {
  const m = MATCHES[mIdx];
  const st = sampleMatch(m, frameF);
  if (prevF < 0 || Math.abs(frameF - prevF) > 1.5) ballTrail = [];
  prevF = frameF;
  if (ballTrail.length && Math.hypot(st.ball.p[0]-ballTrail[ballTrail.length-1][0], st.ball.p[1]-ballTrail[ballTrail.length-1][1], st.ball.p[2]-ballTrail[ballTrail.length-1][2]) > 90) ballTrail = [];
  ballTrail.push(st.ball.p); if (ballTrail.length > 26) ballTrail.shift();

  if (camMode==='ball') {
    smoothTarget = [smoothTarget[0]+(st.ball.p[0]-smoothTarget[0])*0.12, smoothTarget[1]+(st.ball.p[1]-smoothTarget[1])*0.12, smoothTarget[2]+(st.ball.p[2]-smoothTarget[2])*0.12];
  } else smoothTarget = camTarget;
  const cam = buildCam(smoothTarget);

  // Background + volumetric underwater light rays
  const bg = ctx.createLinearGradient(0,0,0,H);
  bg.addColorStop(0,'#072442'); bg.addColorStop(0.5,'#041428'); bg.addColorStop(1,'#020914');
  ctx.fillStyle=bg; ctx.fillRect(0,0,W,H);
  for (let i=0;i<6;i++) {
    const rx=W*(0.10+i*0.16)+Math.sin(st.t*0.4+i)*18;
    const g=ctx.createLinearGradient(rx,0,rx+55,H*0.8);
    g.addColorStop(0,'rgba(56,189,248,0.08)'); g.addColorStop(1,'rgba(56,189,248,0)');
    ctx.fillStyle=g; ctx.beginPath(); ctx.moveTo(rx-22,0); ctx.lineTo(rx+30,0); ctx.lineTo(rx+100,H*0.8); ctx.lineTo(rx-10,H*0.8); ctx.closePath(); ctx.fill();
  }

  // Aquarium tank + floor grid + both 3D goal cages
  const hx=m.tank.x*0.5, hy=m.tank.y, hz=m.tank.z*0.5, ghy=m.tank.goal_hy, ghz=m.tank.goal_hz, gcy=hy*0.5;
  const fc=[[-hx,0,-hz],[hx,0,-hz],[hx,0,hz],[-hx,0,hz]].map(p=>proj(cam,p));
  if (fc.every(Boolean)){ctx.beginPath();fc.forEach((p,i)=>i?ctx.lineTo(p.sx,p.sy):ctx.moveTo(p.sx,p.sy));ctx.closePath();ctx.fillStyle='rgba(6,26,48,0.78)';ctx.fill();}
  for (let x=-hx;x<=hx;x+=96) line3D(cam,[x,0.5,-hz],[x,0.5,hz],Math.abs(x)<1?'rgba(56,189,248,0.34)':'rgba(56,189,248,0.10)',Math.abs(x)<1?1.6:1);
  for (let z=-hz;z<=hz;z+=93.33) line3D(cam,[-hx,0.5,z],[hx,0.5,z],'rgba(56,189,248,0.10)',1);
  ringFloor(cam,0,0,90,'rgba(56,189,248,0.28)',null);
  const cs=[[-hx,0,-hz],[hx,0,-hz],[hx,0,hz],[-hx,0,hz],[-hx,hy,-hz],[hx,hy,-hz],[hx,hy,hz],[-hx,hy,hz]];
  for (const [a,b] of [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]) line3D(cam,cs[a],cs[b],'rgba(56,189,248,0.28)',1.2);

  const drawGoal = (gx, dir, col, flash) => {
    const gx2=gx+dir*58, y0=gcy-ghy, y1=gcy+ghy, z0=-ghz, z1=ghz, fcCol=flash?'#34d399':col;
    for (let i=1;i<=3;i++){const yy=y0+(y1-y0)*(i/4); line3D(cam,[gx,yy,z0],[gx2,yy,z0],col,0.8); line3D(cam,[gx,yy,z1],[gx2,yy,z1],col,0.8); line3D(cam,[gx2,yy,z0],[gx2,yy,z1],col,0.8);}
    for (let i=1;i<=3;i++){const zz=z0+(z1-z0)*(i/4); line3D(cam,[gx,y0,zz],[gx2,y0,zz],col,0.8); line3D(cam,[gx,y1,zz],[gx2,y1,zz],col,0.8); line3D(cam,[gx2,y0,zz],[gx2,y1,zz],col,0.8);}
    const gp=[[gx,y0,z0],[gx,y1,z0],[gx,y1,z1],[gx,y0,z1],[gx2,y0,z0],[gx2,y1,z0],[gx2,y1,z1],[gx2,y0,z1]];
    for (const [a,b] of [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]) line3D(cam,gp[a],gp[b],fcCol,flash?3.2:2.2);
  };
  drawGoal(hx, 1, 'rgba(251,113,133,0.9)', st.scorer === 0);
  drawGoal(-hx, -1, 'rgba(56,189,248,0.9)', st.scorer === 1);

  // Ball drop cue + wake
  ringFloor(cam, st.ball.p[0], st.ball.p[2], 23, 'rgba(251,191,36,0.85)', 'rgba(251,191,36,0.18)');
  line3D(cam, st.ball.p, [st.ball.p[0],1,st.ball.p[2]], 'rgba(251,191,36,0.75)', 1.3, [4,4]);
  for (let i=1;i<ballTrail.length;i++) line3D(cam,ballTrail[i-1],ballTrail[i],'rgba(251,191,36,'+((i/ballTrail.length)*0.48).toFixed(2)+')',1.3+(i/ballTrail.length)*2.2);

  // Depth-sorted 3D drawables: 6 Nutrient Boost Pods + 4 Articulated 3D Creatures + Soccer Ball!
  const items = [];

  // 1) Floating 3D Nutrient Boost Pods
  for (const pod of st.pods) {
    line3D(cam, pod.p, [pod.p[0], 1, pod.p[2]], pod.active ? 'rgba(52,211,153,0.28)' : 'rgba(148,163,184,0.10)', 0.9, [3,5]);
    const pr = proj(cam, pod.p);
    if (!pr) continue;
    items.push({ z: pr.z, draw: () => {
      const r = (pod.active ? (11 + Math.sin(st.t * 4.5) * 1.6) : 8) * pr.scale;
      if (pod.active) {
        const gl = ctx.createRadialGradient(pr.sx, pr.sy, r*0.2, pr.sx, pr.sy, r*2.5);
        gl.addColorStop(0, 'rgba(52,211,153,0.95)');
        gl.addColorStop(0.45, 'rgba(16,185,129,0.35)');
        gl.addColorStop(1, 'rgba(16,185,129,0)');
        ctx.fillStyle = gl; ctx.beginPath(); ctx.arc(pr.sx, pr.sy, r*2.5, 0, Math.PI*2); ctx.fill();
        ctx.fillStyle = '#d1fae5'; ctx.beginPath(); ctx.arc(pr.sx, pr.sy, Math.max(2.5, r*0.58), 0, Math.PI*2); ctx.fill();
      } else {
        ctx.strokeStyle = 'rgba(148,163,184,0.35)'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.arc(pr.sx, pr.sy, Math.max(2.5, r*0.75), 0, Math.PI*2); ctx.stroke();
      }
    }});
  }

  // 2) All 4 articulated 3D creatures (tinted cleanly to Blue vs Red while preserving species accent!)
  let bOff = 0;
  for (let ai = 0; ai < 4; ai++) {
    const rSpec = m.roster[ai];
    const ag = st.agents[ai];
    const teamHex = ai < 2 ? '#38bdf8' : '#fb7185';
    const headP = st.bodies[bOff].p;
    // Subtle floor ring under each creature head
    ringFloor(cam, headP[0], headP[2], 13, ai<2 ? 'rgba(56,189,248,0.45)' : 'rgba(251,113,133,0.45)', null);
    line3D(cam, headP, [headP[0], 1, headP[2]], ai<2 ? 'rgba(56,189,248,0.22)' : 'rgba(251,113,133,0.22)', 0.9, [3,5]);

    for (let pi = 0; pi < rSpec.parts.length; pi++) {
      const bd = st.bodies[bOff + pi];
      const pm = rSpec.parts[pi];
      const col = mixHex(pm.color, teamHex, 0.55);
      if (pm.shape === 'sphere') {
        const pr = proj(cam, bd.p);
        if (pr) items.push({ z: pr.z, draw: () => {
          const sr = Math.max(3, pm.r * pr.scale);
          // Bioluminescent light aura driven by agent's 2 light channels!
          const lMag = Math.min(1, Math.hypot(ag.l0, ag.l1));
          if (lMag > 0.25) {
            const isRecharge = ag.l1 > 0.5 && ag.l0 < -0.3;
            const lc = isRecharge ? '251,191,36' : (ai < 2 ? '56,189,248' : '251,113,133');
            const agl = ctx.createRadialGradient(pr.sx, pr.sy, sr*0.5, pr.sx, pr.sy, sr*(1.8 + lMag*0.9));
            agl.addColorStop(0, 'rgba('+lc+','+(0.42*lMag).toFixed(2)+')');
            agl.addColorStop(1, 'rgba('+lc+',0)');
            ctx.fillStyle = agl; ctx.beginPath(); ctx.arc(pr.sx, pr.sy, sr*(1.8 + lMag*0.9), 0, Math.PI*2); ctx.fill();
          }
          const gr = ctx.createRadialGradient(pr.sx-sr*0.3,pr.sy-sr*0.3,sr*0.1,pr.sx,pr.sy,sr);
          gr.addColorStop(0,'#f8fafc'); gr.addColorStop(0.35,col); gr.addColorStop(1,shade(col,0.35));
          ctx.fillStyle=gr; ctx.beginPath(); ctx.arc(pr.sx,pr.sy,sr,0,Math.PI*2); ctx.fill();
          ctx.strokeStyle = teamHex; ctx.lineWidth = 1.1; ctx.stroke();
        }});
      } else {
        const px=pm.lx*0.5, py=pm.ly*0.5, pz=pm.lz*0.5;
        const wv = BV.map(v => vAdd(bd.p, qRot(bd.q, [v[0]*px, v[1]*py, v[2]*pz])));
        const pv = wv.map(v => proj(cam, v));
        for (const f of BF) {
          const wn = qRot(bd.q, f.n);
          const fc = vScale(vAdd(vAdd(wv[f.i[0]],wv[f.i[1]]),vAdd(wv[f.i[2]],wv[f.i[3]])), 0.25);
          const tc = vSub(cam.eye, fc);
          if (vDot(wn, tc) <= 0) continue;
          const p4 = f.i.map(k => pv[k]); if (p4.some(p => !p)) continue;
          const az = (p4[0].z+p4[1].z+p4[2].z+p4[3].z)*0.25;
          const inten = 0.44 + 0.68*Math.max(0,vDot(wn,SUN)) + 0.20*Math.pow(1-Math.max(0,vDot(wn,vNorm(tc))),2);
          const fill = shade(col, inten, 0.96), stroke = shade(teamHex, inten*1.1, 0.48);
          items.push({ z: az, draw: () => {
            ctx.beginPath(); ctx.moveTo(p4[0].sx,p4[0].sy); ctx.lineTo(p4[1].sx,p4[1].sy); ctx.lineTo(p4[2].sx,p4[2].sy); ctx.lineTo(p4[3].sx,p4[3].sy); ctx.closePath();
            ctx.fillStyle=fill; ctx.fill(); ctx.strokeStyle=stroke; ctx.lineWidth=0.7; ctx.stroke();
          }});
        }
      }
    }
    bOff += rSpec.parts.length;
  }

  // 3) Rotating 3D Soccer Ball
  const bpr = proj(cam, st.ball.p);
  if (bpr) items.push({ z: bpr.z, draw: () => drawBall(cam, st.ball.p, st.ball.q, m.tank.ball_r) });

  items.sort((a,b) => b.z - a.z);
  for (const it of items) it.draw();

  // Goal Banner
  if (st.scorer === 0 || st.scorer === 1) {
    ctx.save();
    ctx.fillStyle = st.scorer === 0 ? 'rgba(56,189,248,0.14)' : 'rgba(251,113,133,0.14)';
    ctx.fillRect(0, 0, W, H);
    ctx.font = '900 44px sans-serif'; ctx.textAlign = 'center';
    ctx.fillStyle = st.scorer === 0 ? '#38bdf8' : '#fb7185';
    ctx.fillText(st.scorer === 0 ? 'BLUE 3D GOAL!' : 'RED 3D GOAL!', W*0.5, H*0.23);
    ctx.restore();
  }

  // Update HUD & Energy Cards
  document.getElementById('scB').textContent = st.scB;
  document.getElementById('scR').textContent = st.scR;
  document.getElementById('scT').textContent = st.t.toFixed(1) + 's';
  const scr = document.getElementById('scrub'); scr.max = Math.max(1, m.n - 1); scr.value = frameF;
  for (let ai = 0; ai < 4; ai++) {
    const pct = Math.round(st.agents[ai].energy * 100);
    const limp = pct < 15;
    const isRech = st.agents[ai].l1 > 0.5 && st.agents[ai].l0 < -0.3;
    const elV = document.getElementById('ev' + ai);
    const elB = document.getElementById('eb' + ai);
    if (elV) elV.textContent = pct + '%' + (limp ? ' LIMP' : (isRech ? ' +POD' : ''));
    if (elB) {
      elB.style.width = pct + '%';
      elB.style.background = limp ? '#ef4444' : (pct < 38 ? '#fbbf24' : (ai < 2 ? '#38bdf8' : '#fb7185'));
    }
  }
}

function rebuildEnergyCards() {
  const m = MATCHES[mIdx];
  const g = document.getElementById('energyGrid');
  g.innerHTML = '';
  m.roster.forEach((r, ai) => {
    const c = document.createElement('div');
    c.className = 'ecard';
    c.style.borderColor = ai < 2 ? 'rgba(56,189,248,0.32)' : 'rgba(251,113,133,0.32)';
    c.innerHTML = '<div class="row"><b style="color:'+(ai<2?'#38bdf8':'#fb7185')+'">'+(ai<2?'B':'R')+(ai%2+1)+' · '+r.name+'</b><span id="ev'+ai+'" style="color:#cbd5e1;font-variant-numeric:tabular-nums">100%</span></div><div class="ebar"><div class="efill" id="eb'+ai+'" style="width:100%"></div></div>';
    g.appendChild(c);
  });
}

const tabs = document.getElementById('tabs');
MATCHES.forEach((m, i) => {
  const b = document.createElement('button');
  b.className = 'btn' + (i===0 ? ' active' : '');
  b.textContent = m.label;
  b.onclick = () => { mIdx=i; frameF=0; prevF=-1; document.querySelectorAll('#tabs .btn').forEach((x,k)=>x.classList.toggle('active',k===i)); rebuildEnergyCards(); drawFrame(); };
  tabs.appendChild(b);
});
document.querySelectorAll('[data-cam]').forEach(b => b.onclick = () => { setCam(b.dataset.cam); drawFrame(); });
document.querySelectorAll('[data-spd]').forEach(b => b.onclick = () => { playSpeed=Number(b.dataset.spd); document.querySelectorAll('[data-spd]').forEach(x=>x.classList.toggle('active',x===b)); });
document.getElementById('btnPlay').onclick = () => { playing=!playing; document.getElementById('btnPlay').textContent=playing?'Pause':'Play'; };
document.getElementById('scrub').oninput = e => { frameF=Number(e.target.value); prevF=-1; drawFrame(); };
window.addEventListener('keydown', e => { if (e.code==='Space'){e.preventDefault();document.getElementById('btnPlay').click();} });

let drag=false, lx=0, ly=0;
cv.addEventListener('pointerdown', e => { drag=true; lx=e.clientX; ly=e.clientY; cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointerup', () => drag=false);
cv.addEventListener('pointermove', e => {
  if (!drag) return;
  camYaw -= (e.clientX - lx) * 0.008;
  camPitch = Math.max(-0.45, Math.min(1.48, camPitch + (e.clientY - ly) * 0.007));
  lx = e.clientX; ly = e.clientY; drawFrame();
});
cv.addEventListener('wheel', e => { e.preventDefault(); camDist = Math.max(460, Math.min(1950, camDist + e.deltaY*0.65)); drawFrame(); }, {passive:false});

window.__T3D = {
  pause() { playing = false; document.getElementById('btnPlay').textContent = 'Play'; },
  setMatch(i) { mIdx=i; frameF=0; prevF=-1; rebuildEnergyCards(); drawFrame(); },
  setCam(mode, yaw, pitch, dist) { setCam(mode); if(yaw!==undefined)camYaw=yaw; if(pitch!==undefined)camPitch=pitch; if(dist!==undefined)camDist=dist; drawFrame(); },
  stepTo(f) { frameF = f; drawFrame(); },
  info() { return MATCHES.map((m,i)=>({idx:i,key:m.key,n:m.n,stats:m.stats})); },
  captureJpeg(q=0.88) { return cv.toDataURL('image/jpeg', q); },
};

let lastTs = performance.now();
function loop(ts) {
  const dt = Math.min(0.05, (ts - lastTs) / 1000); lastTs = ts;
  if (playing) {
    const m = MATCHES[mIdx];
    frameF += dt * (20.0 / m.stride) * playSpeed;
    if (frameF >= m.n - 1) { frameF = 0; prevF = -1; }
    drawFrame();
  }
  requestAnimationFrame(loop);
}
rebuildEnergyCards(); setCam('broadcast'); drawFrame(); requestAnimationFrame(loop);
</script>
</body>
</html>`;
}

const fullMatches = packMatches(2, 3);
if (fullMatches.length === 0) {
  console.error('No 2v2 3D match replays found in', REPLAY_DIR);
  process.exit(1);
}
fs.writeFileSync(OUT_FULL, renderHtml(fullMatches, false), 'utf8');
console.log('Built full 2v2 3D viewer ->', OUT_FULL, (fs.statSync(OUT_FULL).size / 1024).toFixed(1), 'KB');

if (fs.existsSync(path.dirname(OUT_INLINE))) {
  const inlineMatches = packMatches(4, 1);
  fs.writeFileSync(OUT_INLINE, renderHtml(inlineMatches, true), 'utf8');
  console.log('Built compact inline 2v2 3D viewer ->', OUT_INLINE, (fs.statSync(OUT_INLINE).size / 1024).toFixed(1), 'KB');
}
