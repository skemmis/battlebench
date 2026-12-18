#!/usr/bin/env node
/**
 * Builds the Zero-CDN Interactive 3D Aquarium Viewer (battlebench_fluid_3d.html)
 * from recorded Rust 3D physics replays in fluid3d/replays/*.json.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const REPLAY_DIR = path.join(ROOT, 'replays');
const TRAINED_DIR = path.join(ROOT, 'trained');
const OUT_HTML = path.join(ROOT, 'battlebench_fluid_3d.html');

const sceneOrder = [
  { key: 'mako3d_drill3d', label: 'Mako3D · 3D Soccer', badge: 'SHARK STRIKER' },
  { key: 'manta3d_drill3d', label: 'Manta3D · 3D Soccer', badge: 'WING STRIKER' },
  { key: 'mako3d_swim3d', label: 'Mako3D · 3D Swim', badge: 'SHARK HUNT' },
  { key: 'manta3d_swim3d', label: 'Manta3D · 3D Flight', badge: 'MANTA FLIGHT' },
];

const scenes = [];
for (const s of sceneOrder) {
  const p = path.join(REPLAY_DIR, `${s.key}.json`);
  if (!fs.existsSync(p)) {
    console.warn(`Skipping missing replay: ${p}`);
    continue;
  }
  const data = JSON.parse(fs.readFileSync(p, 'utf8'));
  if (!data.episodes || data.episodes.length === 0) continue;
  scenes.push({ ...s, data });
}

if (scenes.length === 0) {
  console.error('No 3D replay JSONs found in', REPLAY_DIR);
  process.exit(1);
}

let summary = {};
const sumPath = path.join(TRAINED_DIR, 'summary_3d.json');
if (fs.existsSync(sumPath)) {
  summary = JSON.parse(fs.readFileSync(sumPath, 'utf8'));
}

const embeddedData = JSON.stringify({ scenes, summary });

const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>BattleBench Fluid 3D — Underwater Hydrodynamics & 3D Soccer Prototype</title>
<style>
  :root {
    --bg: #030a14;
    --panel: rgba(8, 20, 38, 0.88);
    --border: rgba(56, 189, 248, 0.22);
    --text: #e2e8f0;
    --muted: #94a3b8;
    --cyan: #38bdf8;
    --purple: #c084fc;
    --amber: #fbbf24;
    --rose: #fb7185;
    --emerald: #34d399;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: radial-gradient(circle at 50% 0%, #0a1f3a 0%, #030a14 72%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    overflow-x: hidden;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 18px;
    background: rgba(4, 12, 24, 0.92);
    border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand-pill {
    background: linear-gradient(135deg, #0284c7, #7c3aed);
    color: #fff; font-weight: 800; font-size: 11px; letter-spacing: .08em;
    padding: 4px 9px; border-radius: 999px;
  }
  .brand h1 { font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
  .brand p { font-size: 12px; color: var(--muted); }
  .scene-tabs { display: flex; flex-wrap: wrap; gap: 6px; }
  .tab {
    background: rgba(15, 31, 56, 0.8);
    color: var(--muted);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 8px;
    padding: 6px 11px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: all .15s;
  }
  .tab:hover { border-color: var(--cyan); color: #fff; }
  .tab.active {
    background: rgba(14, 165, 233, 0.22);
    border-color: var(--cyan);
    color: #fff;
    box-shadow: 0 0 12px rgba(56, 189, 248, 0.25);
  }
  .stage-wrap {
    position: relative;
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 12px 16px 14px;
    gap: 10px;
  }
  .canvas-box {
    position: relative;
    width: 100%;
    max-width: 1180px;
    aspect-ratio: 16 / 9;
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid var(--border);
    box-shadow: 0 20px 60px rgba(0, 0, 0, 0.65), inset 0 0 40px rgba(14, 165, 233, 0.08);
    background: #020812;
    user-select: none;
  }
  canvas {
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
  }
  canvas:active { cursor: grabbing; }
  .hud-top {
    position: absolute; top: 12px; left: 14px; right: 14px;
    display: flex; justify-content: space-between; align-items: flex-start;
    pointer-events: none; gap: 10px;
  }
  .hud-card {
    background: rgba(4, 14, 28, 0.78);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(56, 189, 248, 0.24);
    border-radius: 10px;
    padding: 8px 12px;
  }
  .hud-title { font-size: 13px; font-weight: 700; color: #f8fafc; display: flex; align-items: center; gap: 8px; }
  .hud-sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
  .hud-stats {
    display: flex; gap: 14px; align-items: center;
    font-variant-numeric: tabular-nums;
  }
  .stat { text-align: right; }
  .stat .k { font-size: 10px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }
  .stat .v { font-size: 16px; font-weight: 800; color: #fff; }
  .stat .v.cyan { color: var(--cyan); }
  .stat .v.emerald { color: var(--emerald); }
  .stat .v.amber { color: var(--amber); }
  .hint-pill {
    position: absolute; bottom: 12px; right: 14px;
    background: rgba(4, 14, 28, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 999px;
    padding: 5px 11px;
    font-size: 11px;
    color: #cbd5e1;
    pointer-events: none;
  }
  .controls {
    width: 100%;
    max-width: 1180px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 14px;
  }
  .ctrl-group { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .btn {
    background: rgba(15, 31, 56, 0.9);
    color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 0.26);
    border-radius: 7px;
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  .btn:hover { border-color: var(--cyan); color: #fff; }
  .btn.active { background: rgba(56, 189, 248, 0.24); border-color: var(--cyan); color: #fff; }
  .btn.primary { background: #0284c7; border-color: #38bdf8; color: #fff; }
  .scrubber {
    flex: 1;
    min-width: 160px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  input[type=range] {
    flex: 1;
    accent-color: #38bdf8;
    cursor: pointer;
  }
  .lbl { font-size: 11px; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: .05em; }
  .metrics-bar {
    width: 100%;
    max-width: 1180px;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 10px;
  }
  .metric-card {
    background: rgba(8, 20, 38, 0.78);
    border: 1px solid rgba(56, 189, 248, 0.18);
    border-radius: 10px;
    padding: 10px 12px;
  }
  .metric-card h3 { font-size: 12px; color: var(--cyan); margin-bottom: 4px; }
  .metric-card p { font-size: 12px; color: #cbd5e1; line-height: 1.4; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="brand-pill">FLUID 3D SPIKE</span>
    <div>
      <h1>BattleBench 3D — Emergent Underwater Hydrodynamics &amp; 3D Soccer</h1>
      <p>True 3D articulated rigid bodies · Zero free lunches · Drag to orbit 360°, scroll to zoom</p>
    </div>
  </div>
  <div class="scene-tabs" id="sceneTabs"></div>
</header>

<div class="stage-wrap">
  <div class="canvas-box">
    <canvas id="cv" width="1280" height="720"></canvas>
    <div class="hud-top">
      <div class="hud-card">
        <div class="hud-title" id="hudTitle">Loading 3D Aquarium…</div>
        <div class="hud-sub" id="hudSub"></div>
      </div>
      <div class="hud-card hud-stats">
        <div class="stat"><div class="k">Altitude Y</div><div class="v cyan" id="stAlt">210</div></div>
        <div class="stat"><div class="k">Speed</div><div class="v" id="stSpd">0</div></div>
        <div class="stat"><div class="k" id="stMainK">Goals</div><div class="v emerald" id="stMainV">0</div></div>
        <div class="stat"><div class="k">Time</div><div class="v amber" id="stTime">0.0s</div></div>
      </div>
    </div>
    <div class="hint-pill">Drag to orbit 3D · Scroll to zoom · Space to pause</div>
  </div>

  <div class="controls">
    <div class="ctrl-group">
      <button class="btn primary" id="btnPlay">Pause</button>
      <button class="btn" id="btnPrevEp">Prev Ep</button>
      <button class="btn" id="btnNextEp">Next Ep</button>
      <span class="lbl" id="epLabel">Ep 1/1</span>
    </div>
    <div class="scrubber">
      <input type="range" id="scrub" min="0" max="100" value="0" />
    </div>
    <div class="ctrl-group">
      <span class="lbl">Cam</span>
      <button class="btn active" data-cam="broadcast">Broadcast 3D</button>
      <button class="btn" data-cam="follow">Follow</button>
      <button class="btn" data-cam="side">Side Depth</button>
      <button class="btn" data-cam="top">Top-Down</button>
    </div>
    <div class="ctrl-group">
      <span class="lbl">Speed</span>
      <button class="btn" data-spd="0.5">0.5×</button>
      <button class="btn active" data-spd="1">1×</button>
      <button class="btn" data-spd="1.5">1.5×</button>
      <button class="btn" data-spd="2">2×</button>
    </div>
  </div>

  <div class="metrics-bar" id="metricsBar"></div>
</div>

<script>
const PACK = ${embeddedData};
const SCENES = PACK.scenes;
const SUMMARY = PACK.summary || {};

const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
const W = cv.width, H = cv.height;

// Precompute 12 icosahedron vertices for exact 3D soccer ball black pentagons!
const PHI = (1 + Math.sqrt(5)) / 2;
const ICO_DIRS = [
  [0,1,PHI],[0,-1,PHI],[0,1,-PHI],[0,-1,-PHI],
  [1,PHI,0],[-1,PHI,0],[1,-PHI,0],[-1,-PHI,0],
  [PHI,0,1],[-PHI,0,1],[PHI,0,-1],[-PHI,0,-1],
].map(v => {
  const l = Math.hypot(v[0], v[1], v[2]);
  return [v[0]/l, v[1]/l, v[2]/l];
});

// Subtle decorative floating abyssal plankton motes
const PLANKTON = Array.from({length: 65}, (_, i) => ({
  x: ((i * 197.3) % 860) - 430,
  y: 25 + ((i * 131.7) % 370),
  z: ((i * 251.1) % 500) - 250,
  r: 1.2 + (i % 3) * 0.7,
  ph: i * 0.7,
}));

// Vector & Quaternion math
function qRot(q, v) {
  const [w, x, y, z] = q;
  const [vx, vy, vz] = v;
  const tx = 2 * (y * vz - z * vy);
  const ty = 2 * (z * vx - x * vz);
  const tz = 2 * (x * vy - y * vx);
  return [
    vx + w * tx + (y * tz - z * ty),
    vy + w * ty + (z * tx - x * tz),
    vz + w * tz + (x * ty - y * tx),
  ];
}
function vSub(a, b) { return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }
function vAdd(a, b) { return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]; }
function vScale(a, s) { return [a[0]*s, a[1]*s, a[2]*s]; }
function vDot(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
function vCross(a, b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
function vNorm(a) { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0]/l, a[1]/l, a[2]/l]; }

function hexToRgb(hex) {
  const m = hex.replace('#', '');
  return [parseInt(m.slice(0,2),16), parseInt(m.slice(2,4),16), parseInt(m.slice(4,6),16)];
}
function shadeColor(hex, intensity, alpha = 1) {
  const [r, g, b] = hexToRgb(hex);
  const k = Math.max(0.18, Math.min(1.35, intensity));
  return \`rgba(\${Math.min(255, Math.round(r*k))},\${Math.min(255, Math.round(g*k))},\${Math.min(255, Math.round(b*k))},\${alpha})\`;
}

// Camera state
let camMode = 'broadcast';
let camYaw = -0.58;   // radians around Y
let camPitch = 0.34;  // radians elevation
let camDist = 1120;
let camTarget = [40, 195, 0];
let smoothTarget = [40, 195, 0];

let sceneIdx = 0;
let epIdx = 0;
let frameF = 0;
let prevFi = -1;
let playing = true;
let playSpeed = 1.0;
let tailTrail = [];
let ballTrail = [];
let prevHeadPos = null;
let curSpeed = 0;

function curScene() { return SCENES[sceneIdx]; }
function curEp() { return curScene().data.episodes[epIdx]; }

function applyCamPreset(mode) {
  camMode = mode;
  document.querySelectorAll('[data-cam]').forEach(b => b.classList.toggle('active', b.dataset.cam === mode));
  if (mode === 'broadcast') { camYaw = -0.50; camPitch = 0.34; camDist = 1240; camTarget = [10, 200, 0]; }
  else if (mode === 'follow') { camYaw = -0.28; camPitch = 0.24; camDist = 660; }
  else if (mode === 'side') { camYaw = 0.0; camPitch = 0.04; camDist = 1220; camTarget = [0, 210, 0]; }
  else if (mode === 'top') { camYaw = 0.0; camPitch = 1.42; camDist = 1220; camTarget = [0, 200, 0]; }
}

function buildCamera(target) {
  const cp = Math.cos(camPitch), sp = Math.sin(camPitch);
  const cy = Math.cos(camYaw), sy = Math.sin(camYaw);
  // Camera sits around target looking toward target
  const eye = [
    target[0] + camDist * cp * sy,
    target[1] + camDist * sp,
    target[2] + camDist * cp * cy,
  ];
  const fwd = vNorm(vSub(target, eye));
  const worldUp = [0, 1, 0];
  let right = vCross(fwd, worldUp);
  if (Math.hypot(right[0], right[1], right[2]) < 1e-4) right = [1, 0, 0];
  else right = vNorm(right);
  const up = vNorm(vCross(right, fwd));
  const focal = 900;
  return { eye, fwd, right, up, focal };
}

function project(cam, p) {
  const d = vSub(p, cam.eye);
  const z = vDot(d, cam.fwd);
  if (z < 12) return null;
  const x = vDot(d, cam.right);
  const y = vDot(d, cam.up);
  const s = cam.focal / z;
  return { sx: W * 0.5 + x * s, sy: H * 0.5 - y * s, z, scale: s };
}

function drawLine3D(cam, a, b, color, width = 1, dash = null) {
  const pa = project(cam, a), pb = project(cam, b);
  if (!pa || !pb) return;
  ctx.save();
  if (dash) ctx.setLineDash(dash);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(pa.sx, pa.sy);
  ctx.lineTo(pb.sx, pb.sy);
  ctx.stroke();
  ctx.restore();
}

function drawFloorRing(cam, x, z, radius, stroke, fill) {
  const pts = [];
  for (let i = 0; i <= 20; i++) {
    const a = (i / 20) * Math.PI * 2;
    const pr = project(cam, [x + Math.cos(a) * radius, 1.0, z + Math.sin(a) * radius]);
    if (!pr) return;
    pts.push(pr);
  }
  ctx.beginPath();
  pts.forEach((p, i) => i ? ctx.lineTo(p.sx, p.sy) : ctx.moveTo(p.sx, p.sy));
  ctx.closePath();
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.6; ctx.stroke(); }
}

function drawTank(cam, tank, hasBall, goalFlash, tSec) {
  const hx = tank.x * 0.5, hy = tank.y, hz = tank.z * 0.5;
  const ghy = tank.goal_hy, ghz = tank.goal_hz, gcy = hy * 0.5;

  // Deep ocean gradient background
  const bg = ctx.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, '#072442');
  bg.addColorStop(0.45, '#041428');
  bg.addColorStop(1, '#020914');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  // Volumetric underwater light shafts from the surface
  ctx.save();
  for (let i = 0; i < 6; i++) {
    const rx = W * (0.12 + i * 0.16) + Math.sin(tSec * 0.4 + i) * 22;
    const grd = ctx.createLinearGradient(rx, 0, rx + 70, H * 0.78);
    grd.addColorStop(0, 'rgba(56, 189, 248, 0.085)');
    grd.addColorStop(1, 'rgba(56, 189, 248, 0.0)');
    ctx.fillStyle = grd;
    ctx.beginPath();
    ctx.moveTo(rx - 28, 0);
    ctx.lineTo(rx + 36, 0);
    ctx.lineTo(rx + 125, H * 0.78);
    ctx.lineTo(rx - 12, H * 0.78);
    ctx.closePath();
    ctx.fill();
  }
  ctx.restore();

  // Floor translucent slab
  const flCorners = [[-hx,0,-hz],[hx,0,-hz],[hx,0,hz],[-hx,0,hz]].map(p => project(cam, p));
  if (flCorners.every(Boolean)) {
    ctx.beginPath();
    flCorners.forEach((p,i) => i ? ctx.lineTo(p.sx, p.sy) : ctx.moveTo(p.sx, p.sy));
    ctx.closePath();
    ctx.fillStyle = 'rgba(6, 26, 48, 0.78)';
    ctx.fill();
  }

  // Floor pitch grid (crisp depth cues!)
  for (let x = -hx; x <= hx; x += 90) {
    const isMid = Math.abs(x) < 1;
    drawLine3D(cam, [x, 0.5, -hz], [x, 0.5, hz], isMid ? 'rgba(56, 189, 248, 0.34)' : 'rgba(56, 189, 248, 0.11)', isMid ? 1.8 : 1);
  }
  for (let z = -hz; z <= hz; z += 90) {
    drawLine3D(cam, [-hx, 0.5, z], [hx, 0.5, z], 'rgba(56, 189, 248, 0.11)', 1);
  }
  drawFloorRing(cam, 0, 0, 88, 'rgba(56, 189, 248, 0.28)', null);

  // Subtle water surface grid at Y = hy
  for (let x = -hx; x <= hx; x += 180) {
    drawLine3D(cam, [x, hy, -hz], [x, hy, hz], 'rgba(125, 211, 252, 0.06)', 1);
  }
  for (let z = -hz; z <= hz; z += 180) {
    drawLine3D(cam, [-hx, hy, z], [hx, hy, z], 'rgba(125, 211, 252, 0.06)', 1);
  }

  // Aquarium glass wireframe edges
  const corners = [
    [-hx,0,-hz],[hx,0,-hz],[hx,0,hz],[-hx,0,hz],
    [-hx,hy,-hz],[hx,hy,-hz],[hx,hy,hz],[-hx,hy,hz],
  ];
  const edges = [
    [0,1],[1,2],[2,3],[3,0],
    [4,5],[5,6],[6,7],[7,4],
    [0,4],[1,5],[2,6],[3,7],
  ];
  for (const [a, b] of edges) {
    drawLine3D(cam, corners[a], corners[b], 'rgba(56, 189, 248, 0.30)', 1.3);
  }

  // Mid-altitude subtle reference belt on far wall
  drawLine3D(cam, [-hx, gcy, -hz], [hx, gcy, -hz], 'rgba(148, 163, 184, 0.14)', 1, [6, 6]);

  // 3D Goal cages (especially glowing Red Target Goal on +X!)
  if (hasBall) {
    const drawGoal = (gx, dir, mainCol, glowCol, active) => {
      const gx2 = gx + dir * 58;
      const y0 = gcy - ghy, y1 = gcy + ghy;
      const z0 = -ghz, z1 = ghz;

      // Translucent glowing backplane
      const backQ = [[gx2,y0,z0],[gx2,y1,z0],[gx2,y1,z1],[gx2,y0,z1]].map(p => project(cam, p));
      if (backQ.every(Boolean)) {
        ctx.beginPath();
        backQ.forEach((p,i)=> i ? ctx.lineTo(p.sx,p.sy) : ctx.moveTo(p.sx,p.sy));
        ctx.closePath();
        ctx.fillStyle = active ? 'rgba(52, 211, 153, 0.28)' : glowCol;
        ctx.fill();
      }
      // Net mesh lines
      for (let i = 1; i <= 4; i++) {
        const yy = y0 + (y1 - y0) * (i / 5);
        drawLine3D(cam, [gx, yy, z0], [gx2, yy, z0], mainCol, 0.9);
        drawLine3D(cam, [gx, yy, z1], [gx2, yy, z1], mainCol, 0.9);
        drawLine3D(cam, [gx2, yy, z0], [gx2, yy, z1], mainCol, 0.9);
      }
      for (let i = 1; i <= 4; i++) {
        const zz = z0 + (z1 - z0) * (i / 5);
        drawLine3D(cam, [gx, y0, zz], [gx2, y0, zz], mainCol, 0.9);
        drawLine3D(cam, [gx, y1, zz], [gx2, y1, zz], mainCol, 0.9);
        drawLine3D(cam, [gx2, y0, zz], [gx2, y1, zz], mainCol, 0.9);
      }
      // Bright goal frame
      const lw = active ? 3.8 : 2.6;
      const frameCol = active ? '#34d399' : mainCol;
      const gpts = [
        [gx,y0,z0],[gx,y1,z0],[gx,y1,z1],[gx,y0,z1],
        [gx2,y0,z0],[gx2,y1,z0],[gx2,y1,z1],[gx2,y0,z1],
      ];
      for (const [a,b] of [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]) {
        drawLine3D(cam, gpts[a], gpts[b], frameCol, lw);
      }
      // Floor projection line directly under goal mouth
      drawLine3D(cam, [gx, 1, z0], [gx, 1, z1], frameCol, 2.2);
    };
    drawGoal(hx, 1, 'rgba(251, 113, 133, 0.92)', 'rgba(244, 63, 94, 0.14)', goalFlash);
    drawGoal(-hx, -1, 'rgba(56, 189, 248, 0.42)', 'rgba(14, 165, 233, 0.05)', false);
  }

  // Plankton motes
  for (const m of PLANKTON) {
    const pr = project(cam, [m.x, m.y + Math.sin(tSec + m.ph) * 6, m.z]);
    if (!pr) continue;
    ctx.fillStyle = 'rgba(186, 230, 253, 0.22)';
    ctx.beginPath();
    ctx.arc(pr.sx, pr.sy, Math.max(0.8, m.r * pr.scale * 0.55), 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawDropCue(cam, pos, radius, color, fill, label) {
  const floorPos = [pos[0], 1.5, pos[2]];
  const hFrac = Math.max(0.25, 1.0 - pos[1] / 520);
  drawFloorRing(cam, pos[0], pos[2], radius * (0.75 + 0.55 * hFrac), color, fill);
  drawLine3D(cam, pos, floorPos, color, 1.4, [4, 5]);
  const pf = project(cam, floorPos);
  if (pf && label) {
    ctx.fillStyle = color;
    ctx.font = '700 10px -apple-system, sans-serif';
    ctx.fillText(label, pf.sx + 7, pf.sy + 3);
  }
}

const SUN_DIR = vNorm([0.35, 0.88, 0.32]);
const BOX_VERTS = [
  [-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
  [-1,-1, 1],[1,-1, 1],[1,1, 1],[-1,1, 1],
];
const BOX_FACES = [
  { idx: [0,3,2,1], n: [0,0,-1] },
  { idx: [4,5,6,7], n: [0,0, 1] },
  { idx: [0,1,5,4], n: [0,-1,0] },
  { idx: [3,7,6,2], n: [0, 1,0] },
  { idx: [0,4,7,3], n: [-1,0,0] },
  { idx: [1,2,6,5], n: [ 1,0,0] },
];

function drawSoccerBall3D(cam, pos, quat, r) {
  const pr = project(cam, pos);
  if (!pr) return;
  const sr = Math.max(4, r * pr.scale);

  // Outer glow
  const glow = ctx.createRadialGradient(pr.sx, pr.sy, sr * 0.4, pr.sx, pr.sy, sr * 1.9);
  glow.addColorStop(0, 'rgba(251, 191, 36, 0.34)');
  glow.addColorStop(1, 'rgba(251, 191, 36, 0)');
  ctx.fillStyle = glow;
  ctx.beginPath();
  ctx.arc(pr.sx, pr.sy, sr * 1.9, 0, Math.PI * 2);
  ctx.fill();

  // Base white shaded 3D sphere
  ctx.save();
  ctx.beginPath();
  ctx.arc(pr.sx, pr.sy, sr, 0, Math.PI * 2);
  ctx.clip();

  const grad = ctx.createRadialGradient(pr.sx - sr*0.32, pr.sy - sr*0.35, sr*0.1, pr.sx, pr.sy, sr*1.05);
  grad.addColorStop(0, '#ffffff');
  grad.addColorStop(0.65, '#e2e8f0');
  grad.addColorStop(1, '#64748b');
  ctx.fillStyle = grad;
  ctx.fillRect(pr.sx - sr, pr.sy - sr, sr * 2, sr * 2);

  // 12 exact 3D pentagon patches rotated by Rust quaternion!
  const viewDir = vNorm(vSub(cam.eye, pos));
  for (const dir of ICO_DIRS) {
    const wDir = qRot(quat, dir);
    const facing = vDot(wDir, viewDir);
    if (facing <= 0.08) continue;
    // Build tangent basis around wDir to draw a true 3D pentagon on the sphere surface!
    let t1 = vCross(wDir, [0, 1, 0]);
    if (Math.hypot(t1[0], t1[1], t1[2]) < 0.05) t1 = vCross(wDir, [1, 0, 0]);
    t1 = vNorm(t1);
    const t2 = vNorm(vCross(wDir, t1));
    const pRad = 0.34;
    ctx.beginPath();
    for (let k = 0; k < 5; k++) {
      const ang = (k / 5) * Math.PI * 2;
      const ptDir = vNorm(vAdd(wDir, vAdd(vScale(t1, Math.cos(ang) * pRad), vScale(t2, Math.sin(ang) * pRad))));
      const wp = vAdd(pos, vScale(ptDir, r));
      const pp = project(cam, wp);
      if (!pp) continue;
      if (k === 0) ctx.moveTo(pp.sx, pp.sy);
      else ctx.lineTo(pp.sx, pp.sy);
    }
    ctx.closePath();
    const shade = 0.15 + 0.18 * Math.max(0, vDot(wDir, SUN_DIR));
    const c = Math.round(shade * 120);
    ctx.fillStyle = \`rgb(\${c},\${c+5},\${c+14})\`;
    ctx.fill();
  }
  ctx.restore();

  // Crisp sphere rim
  ctx.strokeStyle = 'rgba(255,255,255,0.65)';
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.arc(pr.sx, pr.sy, sr, 0, Math.PI * 2);
  ctx.stroke();
}

function drawTargetOrb3D(cam, pos, tSec) {
  const pr = project(cam, pos);
  if (!pr) return;
  const r = (18 + Math.sin(tSec * 5.0) * 2.5) * pr.scale;
  const glow = ctx.createRadialGradient(pr.sx, pr.sy, r * 0.2, pr.sx, pr.sy, r * 2.4);
  glow.addColorStop(0, 'rgba(52, 211, 153, 0.95)');
  glow.addColorStop(0.45, 'rgba(16, 185, 129, 0.42)');
  glow.addColorStop(1, 'rgba(16, 185, 129, 0)');
  ctx.fillStyle = glow;
  ctx.beginPath();
  ctx.arc(pr.sx, pr.sy, r * 2.4, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#ecfdf5';
  ctx.beginPath();
  ctx.arc(pr.sx, pr.sy, Math.max(4, r * 0.65), 0, Math.PI * 2);
  ctx.fill();
}

function drawHeadSphere3D(cam, pos, quat, r, color) {
  const pr = project(cam, pos);
  if (!pr) return;
  const sr = Math.max(3, r * pr.scale);
  const grad = ctx.createRadialGradient(pr.sx - sr*0.3, pr.sy - sr*0.35, sr*0.1, pr.sx, pr.sy, sr);
  grad.addColorStop(0, '#f0f9ff');
  grad.addColorStop(0.35, color);
  grad.addColorStop(1, shadeColor(color, 0.35));
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(pr.sx, pr.sy, sr, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = 'rgba(255,255,255,0.35)';
  ctx.lineWidth = 1;
  ctx.stroke();

  // Glowing eyes on front-sides (+X, +Y, +-Z)
  const viewDir = vNorm(vSub(cam.eye, pos));
  for (const s of [-1, 1]) {
    const eDir = qRot(quat, vNorm([0.75, 0.28, s * 0.58]));
    if (vDot(eDir, viewDir) < 0.05) continue;
    const ep = project(cam, vAdd(pos, vScale(eDir, r * 0.95)));
    if (!ep) continue;
    ctx.fillStyle = '#fef08a';
    ctx.beginPath();
    ctx.arc(ep.sx, ep.sy, Math.max(1.8, 2.7 * ep.scale), 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawFrame() {
  const sc = curScene();
  const data = sc.data;
  const ep = curEp();
  const fi = Math.min(ep.frames.length - 1, Math.max(0, Math.floor(frameF)));
  const fr = ep.frames[fi];
  const s = fr.s;
  const nParts = data.parts.length;

  const bodies = [];
  for (let i = 0; i < nParts; i++) {
    const b = i * 7;
    bodies.push({
      p: [s[b], s[b+1], s[b+2]],
      q: [s[b+3], s[b+4], s[b+5], s[b+6]],
      meta: data.parts[i],
    });
  }
  let ball = null;
  if (data.has_ball) {
    const b = nParts * 7;
    ball = { p: [s[b], s[b+1], s[b+2]], q: [s[b+3], s[b+4], s[b+5], s[b+6]] };
  }
  const tBase = (nParts + (data.has_ball ? 1 : 0)) * 7;
  const targetPos = [s[tBase], s[tBase+1], s[tBase+2]];

  const headP = bodies[0].p;
  const tailP = bodies[bodies.length - 1].p;

  if (fi === 0 || prevFi < 0 || Math.abs(fi - prevFi) > 3) { tailTrail = []; ballTrail = []; prevHeadPos = null; }
  prevFi = fi;
  if (prevHeadPos) {
    const sp = Math.hypot(headP[0]-prevHeadPos[0], headP[1]-prevHeadPos[1], headP[2]-prevHeadPos[2]) / 0.05;
    if (sp < 500) curSpeed = curSpeed * 0.8 + sp * 0.2;
  }
  prevHeadPos = headP;
  tailTrail.push(tailP);
  if (tailTrail.length > 36) tailTrail.shift();
  if (ball) {
    ballTrail.push(ball.p);
    if (ballTrail.length > 28) ballTrail.shift();
  }

  // Camera tracking
  if (camMode === 'follow') {
    const aim = ball ? vScale(vAdd(headP, ball.p), 0.5) : headP;
    smoothTarget = [
      smoothTarget[0] + (aim[0] - smoothTarget[0]) * 0.12,
      smoothTarget[1] + (aim[1] - smoothTarget[1]) * 0.12,
      smoothTarget[2] + (aim[2] - smoothTarget[2]) * 0.12,
    ];
  } else {
    smoothTarget = camTarget;
  }
  const cam = buildCamera(smoothTarget);

  // 1. Tank & underwater lighting
  drawTank(cam, data.tank, data.has_ball, !!fr.goal_flash, fr.t);

  // 2. Floor shadows & height drop-lines (instant 3D altitude readability!)
  const isCyan = data.accent === '#38bdf8';
  drawDropCue(cam, headP, 16, isCyan ? 'rgba(56,189,248,0.68)' : 'rgba(192,132,252,0.68)', isCyan ? 'rgba(56,189,248,0.16)' : 'rgba(192,132,252,0.16)', \`Y:\${Math.round(headP[1])}\`);
  if (ball) {
    drawDropCue(cam, ball.p, data.tank.ball_r, 'rgba(251,191,36,0.82)', 'rgba(251,191,36,0.18)', \`BALL Y:\${Math.round(ball.p[1])}\`);
  } else {
    drawDropCue(cam, targetPos, 18, 'rgba(52,211,153,0.78)', 'rgba(52,211,153,0.18)', \`ORB Y:\${Math.round(targetPos[1])}\`);
  }

  // 3. Bioluminescent wake ribbons
  for (let i = 1; i < tailTrail.length; i++) {
    const a = i / tailTrail.length;
    drawLine3D(cam, tailTrail[i-1], tailTrail[i], shadeColor(data.accent, 1.15, a * 0.52), 1.5 + a * 3.0);
  }
  if (ball) {
    for (let i = 1; i < ballTrail.length; i++) {
      const a = i / ballTrail.length;
      drawLine3D(cam, ballTrail[i-1], ballTrail[i], \`rgba(251, 191, 36, \${(a * 0.48).toFixed(3)})\`, 1.4 + a * 2.5);
    }
  }

  // 4. Depth-sorted 3D drawables (all box faces + head sphere + ball/target)
  const drawList = [];
  for (let bi = 0; bi < bodies.length; bi++) {
    const bd = bodies[bi];
    const m = bd.meta;
    if (m.shape === 'sphere') {
      const pr = project(cam, bd.p);
      if (pr) drawList.push({ z: pr.z, draw: () => drawHeadSphere3D(cam, bd.p, bd.q, m.r, m.color) });
    } else {
      const hx = m.lx * 0.5, hy = m.ly * 0.5, hz = m.lz * 0.5;
      const worldVerts = BOX_VERTS.map(v => vAdd(bd.p, qRot(bd.q, [v[0]*hx, v[1]*hy, v[2]*hz])));
      const projVerts = worldVerts.map(v => project(cam, v));
      for (const f of BOX_FACES) {
        const wNorm = qRot(bd.q, f.n);
        const fc = vScale(vAdd(vAdd(worldVerts[f.idx[0]], worldVerts[f.idx[1]]), vAdd(worldVerts[f.idx[2]], worldVerts[f.idx[3]])), 0.25);
        const toCam = vSub(cam.eye, fc);
        if (vDot(wNorm, toCam) <= 0) continue; // Back-face culling
        const pvs = f.idx.map(i => projVerts[i]);
        if (pvs.some(p => !p)) continue;
        const avgZ = (pvs[0].z + pvs[1].z + pvs[2].z + pvs[3].z) * 0.25;
        const diff = Math.max(0, vDot(wNorm, SUN_DIR));
        const rim = 1.0 - Math.max(0, vDot(wNorm, vNorm(toCam)));
        const inten = 0.44 + 0.68 * diff + 0.22 * rim * rim;
        const fill = shadeColor(m.color, inten, 0.96);
        const stroke = shadeColor(m.color, inten * 1.25, 0.55);
        drawList.push({
          z: avgZ,
          draw: () => {
            ctx.beginPath();
            ctx.moveTo(pvs[0].sx, pvs[0].sy);
            ctx.lineTo(pvs[1].sx, pvs[1].sy);
            ctx.lineTo(pvs[2].sx, pvs[2].sy);
            ctx.lineTo(pvs[3].sx, pvs[3].sy);
            ctx.closePath();
            ctx.fillStyle = fill;
            ctx.fill();
            ctx.strokeStyle = stroke;
            ctx.lineWidth = 0.8;
            ctx.stroke();
          },
        });
      }
    }
  }

  if (ball) {
    const pr = project(cam, ball.p);
    if (pr) drawList.push({ z: pr.z, draw: () => drawSoccerBall3D(cam, ball.p, ball.q, data.tank.ball_r) });
  } else {
    const pr = project(cam, targetPos);
    if (pr) drawList.push({ z: pr.z, draw: () => drawTargetOrb3D(cam, targetPos, fr.t) });
  }

  drawList.sort((a, b) => b.z - a.z);
  for (const item of drawList) item.draw();

  // 5. Goal Celebration Banner!
  if (fr.goal_flash) {
    ctx.save();
    ctx.fillStyle = 'rgba(16, 185, 129, 0.16)';
    ctx.fillRect(0, 0, W, H);
    ctx.font = '900 54px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillStyle = '#34d399';
    ctx.shadowColor = 'rgba(52, 211, 153, 0.8)';
    ctx.shadowBlur = 24;
    ctx.fillText('3D GOAL!', W * 0.5, H * 0.22);
    ctx.restore();
  }

  // Update HUD
  document.getElementById('hudTitle').innerHTML = \`\${data.title} <span style="font-size:10px;padding:2px 7px;border-radius:999px;background:rgba(56,189,248,0.2);color:\${data.accent}">\${sc.badge}</span>\`;
  document.getElementById('hudSub').textContent = data.subtitle;
  document.getElementById('stAlt').textContent = \`\${Math.round(headP[1])} / \${data.tank.y}\`;
  document.getElementById('stSpd').textContent = \`\${Math.round(curSpeed)} px/s\`;
  document.getElementById('stMainK').textContent = data.has_ball ? 'Goals' : '3D Orbs';
  document.getElementById('stMainV').textContent = data.has_ball ? fr.sc : fr.tg;
  document.getElementById('stTime').textContent = \`\${fr.t.toFixed(1)}s\`;
  document.getElementById('epLabel').textContent = \`Ep \${epIdx + 1}/\${data.episodes.length}\`;
  const scrub = document.getElementById('scrub');
  scrub.max = Math.max(1, ep.frames.length - 1);
  scrub.value = fi;
}

// Build UI Tabs & Metrics
const tabsEl = document.getElementById('sceneTabs');
SCENES.forEach((s, idx) => {
  const b = document.createElement('button');
  b.className = 'tab' + (idx === 0 ? ' active' : '');
  b.textContent = s.label;
  b.onclick = () => selectScene(idx);
  tabsEl.appendChild(b);
});

function selectScene(idx) {
  sceneIdx = idx;
  epIdx = 0;
  frameF = 0;
  tailTrail = [];
  ballTrail = [];
  prevHeadPos = null;
  document.querySelectorAll('.tab').forEach((t, i) => t.classList.toggle('active', i === idx));
  drawFrame();
}

const metricsEl = document.getElementById('metricsBar');
for (const [spId, m] of Object.entries(SUMMARY)) {
  const name = spId === 'mako3d' ? 'Mako3D (3D Shark-Eel)' : 'Manta3D (3D Flapping Ray)';
  const sw = m.swim || {}, dr = m.drill || {};
  const card = document.createElement('div');
  card.className = 'metric-card';
  card.innerHTML = \`<h3>\${name} — Unseen 24-Seed Eval</h3>
    <p><b>3D Swim Hunt:</b> \${(sw.mean_targets||0).toFixed(2)} orbs/ep · \${(sw.mean_speed||0).toFixed(0)} px/s<br/>
       <b>3D Soccer Drill:</b> \${dr.goals||0}/\${dr.n_eps||24} goals (\${((dr.goal_rate||0)*100).toFixed(0)}%) · \${(dr.mean_speed||0).toFixed(0)} px/s</p>\`;
  metricsEl.appendChild(card);
}

// Mouse orbit & zoom
let dragging = false, lastX = 0, lastY = 0;
cv.addEventListener('mousedown', e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {
  if (!dragging) return;
  camYaw -= (e.clientX - lastX) * 0.007;
  camPitch = Math.max(-0.45, Math.min(1.48, camPitch + (e.clientY - lastY) * 0.006));
  lastX = e.clientX; lastY = e.clientY;
  drawFrame();
});
cv.addEventListener('wheel', e => {
  e.preventDefault();
  camDist = Math.max(420, Math.min(1850, camDist + e.deltaY * 0.65));
  drawFrame();
}, { passive: false });

document.getElementById('btnPlay').onclick = () => {
  playing = !playing;
  document.getElementById('btnPlay').textContent = playing ? 'Pause' : 'Play';
};
document.getElementById('btnPrevEp').onclick = () => {
  const n = curScene().data.episodes.length;
  epIdx = (epIdx - 1 + n) % n; frameF = 0; tailTrail = []; ballTrail = []; drawFrame();
};
document.getElementById('btnNextEp').onclick = () => {
  const n = curScene().data.episodes.length;
  epIdx = (epIdx + 1) % n; frameF = 0; tailTrail = []; ballTrail = []; drawFrame();
};
document.getElementById('scrub').oninput = e => {
  frameF = Number(e.target.value);
  tailTrail = []; ballTrail = [];
  drawFrame();
};
document.querySelectorAll('[data-cam]').forEach(b => {
  b.onclick = () => { applyCamPreset(b.dataset.cam); drawFrame(); };
});
document.querySelectorAll('[data-spd]').forEach(b => {
  b.onclick = () => {
    playSpeed = Number(b.dataset.spd);
    document.querySelectorAll('[data-spd]').forEach(x => x.classList.toggle('active', x === b));
  };
});
window.addEventListener('keydown', e => {
  if (e.code === 'Space') { e.preventDefault(); document.getElementById('btnPlay').click(); }
});

// Animation loop (20Hz recorded physics frames smoothly paced)
let lastTs = performance.now();
function tick(ts) {
  const dt = Math.min(0.05, (ts - lastTs) / 1000);
  lastTs = ts;
  if (playing) {
    frameF += dt * 20.0 * playSpeed;
    const ep = curEp();
    if (frameF >= ep.frames.length) {
      epIdx = (epIdx + 1) % curScene().data.episodes.length;
      frameF = 0;
      tailTrail = [];
      ballTrail = [];
    }
    drawFrame();
  }
  requestAnimationFrame(tick);
}

// Programmatic API for QA & fast video capture
window.__B3D = {
  pause() { playing = false; document.getElementById('btnPlay').textContent = 'Play'; },
  setScene(i, e = 0) { sceneIdx = i; epIdx = e; frameF = 0; tailTrail = []; ballTrail = []; prevHeadPos = null; document.querySelectorAll('.tab').forEach((t, k) => t.classList.toggle('active', k === i)); drawFrame(); },
  setCam(mode, yaw, pitch, dist) {
    applyCamPreset(mode);
    if (yaw !== undefined) camYaw = yaw;
    if (pitch !== undefined) camPitch = pitch;
    if (dist !== undefined) camDist = dist;
    drawFrame();
  },
  stepTo(f) { frameF = f; drawFrame(); },
  info() { return SCENES.map((s, i) => ({ idx: i, key: s.key, label: s.label, eps: s.data.episodes.map(e => ({ n: e.frames.length, sc: e.scored, tg: e.targets })) })); },
  captureJpeg(q = 0.88) { return cv.toDataURL('image/jpeg', q); },
};

applyCamPreset('broadcast');
drawFrame();
requestAnimationFrame(tick);
</script>
</body>
</html>
`;

fs.writeFileSync(OUT_HTML, html, 'utf8');
const kb = (fs.statSync(OUT_HTML).size / 1024).toFixed(1);
console.log(`Built 3D viewer -> ${OUT_HTML} (${kb} KB, ${scenes.length} scenes)`);
