// Builds a self-contained 60 FPS Evolution Timelapse Player & Video Source HTML
// bundling real milestone snapshots recorded during a scratch training run of Serpent!
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const strip = s => s.replace(/^import[\s\S]*?from\s+['"][^'"]+['"];?\s*$/gm, '').replace(/^export /gm, '');
const __dir = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dir, '..');

const snapDir = process.argv[2];
const outHtml = process.argv[3] || path.join(root, 'dist', 'evolution.html');
if (!snapDir || !fs.existsSync(snapDir)) {
  console.error('Usage: node scripts/build_evolution.mjs <snapshot_dir> [out.html]');
  process.exit(1);
}

const files = fs.readdirSync(snapDir)
  .filter(f => /^gen_\d+\.json$/.test(f))
  .sort();

const allSnaps = files.map(f => {
  const data = JSON.parse(fs.readFileSync(path.join(snapDir, f), 'utf8'));
  const m = f.match(/gen_(\d+)\.json/);
  const gen = data.meta?.gen ?? parseInt(m[1], 10);
  return { gen, data };
});

// Pick 6 dramatic milestones spanning Gen 0 -> final Gen (always include Gen 0 and final Gen,
// plus key emergence stages around early wiggle, pre-breakthrough, breakthrough, and polish!)
function pickSix(snaps) {
  if (snaps.length <= 6) return snaps;
  const want = [0, 15, 30, 40, 50, 70];
  const chosen = [];
  const used = new Set();
  for (const wg of want) {
    let best = snaps[0], bestD = 1e9;
    for (const s of snaps) {
      if (used.has(s.gen)) continue;
      const d = Math.abs(s.gen - wg);
      if (d < bestD) { bestD = d; best = s; }
    }
    used.add(best.gen);
    chosen.push(best);
  }
  return chosen.sort((a, b) => a.gen - b.gen);
}

const chosen = pickSix(allSnaps);
const LABELS = [
  'Random Twitching',
  'First Clumsy Bends',
  'Early Wiggles',
  'S-Wave Breakthrough!',
  'Active Hunting',
  'Full 360° Agility',
];

const snapshotsPayload = chosen.map((s, idx) => ({
  gen: s.gen,
  label: LABELS[idx] || `Generation ${s.gen}`,
  meta: s.data.meta || {},
  weights: s.data,
}));

const curvePayload = allSnaps.map(s => ({
  gen: s.gen,
  speed: s.data.meta?.speed ?? 0,
  nutrients: s.data.meta?.nutrients ?? 0,
  ret: s.data.meta?.return ?? 0,
}));

// Write temporary entry script that imports sim.js, localnet.js, organisms.js
const entryCode = `
import { W, H, MARGIN, HZ, DECIDE_EVERY, createDish, buildSegObs, applyFluidActions, stepDish, spawnNutrient } from './src/sim.js';
import { loadLocalPolicy } from './src/localnet.js';
import { ORGANISMS } from './src/organisms.js';

const SNAPSHOTS = globalThis.__SNAPS;
const CURVE = globalThis.__CURVE;
const BOT_IDX = SNAPSHOTS[0]?.meta?.bot ?? 1;
const ORG_BP = ORGANISMS[BOT_IDX];
const MAX_GEN = CURVE[CURVE.length - 1]?.gen || 70;
const MAX_SP = Math.max(120, ...CURVE.map(c => c.speed || 0));

const CW = 1280, CH = 720;
const cv = document.getElementById('cv');
const g = cv.getContext('2d');
cv.width = CW; cv.height = CH;

const MOTES = Array.from({ length: 65 }, (_, i) => ({
  x: (i * 137.5) % W, y: (i * 89.3) % H,
  r: 1 + (i % 3) * 0.7, ph: i * 0.7, sp: 0.4 + (i % 5) * 0.12,
}));

const FACTORIES = SNAPSHOTS.map(s => loadLocalPolicy(s.weights));

function makeSimSlot(snapIdx, seed) {
  const m = createDish(ORG_BP, null, seed, { mode: 1 });
  const net = FACTORIES[snapIdx](m.orgs[0].topo);
  return { snapIdx, snap: SNAPSHOTS[snapIdx], m, net, wakes: [], fx: [], flash: 0, speedSmooth: 0 };
}

function stepSlot(slot) {
  const m = slot.m;
  if (m.tick % DECIDE_EVERY === 0) {
    const a0 = slot.net.step(buildSegObs(m, 0), m.orgs[0].waveMsg);
    applyFluidActions(m, a0, null);
  }
  stepDish(m);
  const c = m.orgs[0].core;
  const sp = Math.hypot(c.vx, c.vy);
  slot.speedSmooth += (sp - slot.speedSmooth) * 0.14;
  if (m.tick % 2 === 0) {
    const col = m.orgs[0].color;
    for (const b of m.orgs[0].bodies) {
      if (b.isCircle || b.wakePush < 16) continue;
      const nx = -Math.sin(b.a), ny = Math.cos(b.a), sign = b.vPerp >= 0 ? 1 : -1;
      slot.wakes.push({
        x: b.x + nx * sign * 4, y: b.y + ny * sign * 4,
        vx: nx * sign * Math.min(48, b.wakePush * 0.18),
        vy: ny * sign * Math.min(48, b.wakePush * 0.18),
        r: 2.2 + Math.min(3.5, b.wakePush * 0.012),
        t: 0, life: 0.48 + Math.min(0.32, b.wakePush * 0.0014), col,
      });
    }
    if (slot.wakes.length > 260) slot.wakes.splice(0, slot.wakes.length - 260);
  }
  for (const ev of m.events) {
    if (ev.e === 'nutrient') {
      slot.fx.push({ x: ev.x, y: ev.y, r: 10, t: 0, life: 0.6, n: ev.n });
      slot.flash = 0.55;
    }
  }
  const dt = 1 / HZ;
  for (let i = slot.wakes.length - 1; i >= 0; i--) {
    const p = slot.wakes[i]; p.t += dt;
    if (p.t >= p.life) { slot.wakes.splice(i, 1); continue; }
    p.x += p.vx * dt; p.y += p.vy * dt; p.vx *= 0.94; p.vy *= 0.94;
  }
  for (let i = slot.fx.length - 1; i >= 0; i--) {
    slot.fx[i].t += dt;
    if (slot.fx[i].t >= slot.fx[i].life) slot.fx.splice(i, 1);
  }
  if (slot.flash > 0) slot.flash = Math.max(0, slot.flash - dt);
}

function drawDishInRect(slot, rx, ry, rw, rh, showWaves, compact) {
  const m = slot.m;
  g.save();
  g.beginPath();
  g.roundRect(rx, ry, rw, rh, compact ? 10 : 12);
  g.clip();

  const sx = rw / W, sy = rh / H;
  g.translate(rx, ry);
  g.scale(sx, sy);

  // Abyssal microscope dish background
  const bg = g.createRadialGradient(W * 0.5, H * 0.5, 40, W * 0.5, H * 0.5, W * 0.65);
  bg.addColorStop(0, '#0a1f32');
  bg.addColorStop(1, '#040b12');
  g.fillStyle = bg;
  g.fillRect(0, 0, W, H);

  // Subtle reticle grid
  g.strokeStyle = 'rgba(56, 189, 248, 0.055)';
  g.lineWidth = 1;
  g.beginPath();
  for (let x = MARGIN; x <= W - MARGIN; x += 64) { g.moveTo(x, MARGIN); g.lineTo(x, H - MARGIN); }
  for (let y = MARGIN; y <= H - MARGIN; y += 64) { g.moveTo(MARGIN, y); g.lineTo(W - MARGIN, y); }
  g.stroke();

  g.strokeStyle = 'rgba(56, 189, 248, 0.13)';
  g.lineWidth = 1.5;
  g.beginPath(); g.arc(W * 0.5, H * 0.5, 78, 0, Math.PI * 2); g.stroke();

  // Drifting plankton specks
  g.fillStyle = 'rgba(186, 230, 253, 0.16)';
  for (const pt of MOTES) {
    const mx = (pt.x + Math.sin(m.t * pt.sp + pt.ph) * 14 + W) % W;
    const my = (pt.y + Math.cos(m.t * pt.sp * 0.8 + pt.ph) * 10 + H) % H;
    g.beginPath(); g.arc(mx, my, pt.r, 0, Math.PI * 2); g.fill();
  }

  // Beveled petri-dish rim
  const BV = 88;
  g.strokeStyle = slot.flash > 0 ? \`rgba(74, 222, 128, \${0.38 + slot.flash})\` : 'rgba(125, 211, 252, 0.30)';
  g.lineWidth = compact ? 5 : 3;
  g.beginPath();
  g.moveTo(MARGIN + BV, MARGIN); g.lineTo(W - MARGIN - BV, MARGIN);
  g.lineTo(W - MARGIN, MARGIN + BV); g.lineTo(W - MARGIN, H - MARGIN - BV);
  g.lineTo(W - MARGIN - BV, H - MARGIN); g.lineTo(MARGIN + BV, H - MARGIN);
  g.lineTo(MARGIN, H - MARGIN - BV); g.lineTo(MARGIN, MARGIN + BV);
  g.closePath(); g.stroke();

  // Fluid vortex wakes
  for (const p of slot.wakes) {
    const k = 1 - p.t / p.life;
    g.fillStyle = p.col;
    g.globalAlpha = k * 0.34;
    g.beginPath(); g.arc(p.x, p.y, p.r * (0.6 + 0.9 * (1 - k)), 0, Math.PI * 2); g.fill();
  }
  g.globalAlpha = 1;

  // Glowing golden nutrient
  if (m.target) {
    const pulse = 1 + 0.16 * Math.sin(m.t * 6.5);
    const rg = g.createRadialGradient(m.target.x, m.target.y, 2, m.target.x, m.target.y, 32 * pulse);
    rg.addColorStop(0, 'rgba(254, 240, 138, 0.95)');
    rg.addColorStop(0.45, 'rgba(250, 204, 21, 0.35)');
    rg.addColorStop(1, 'rgba(250, 204, 21, 0)');
    g.fillStyle = rg;
    g.beginPath(); g.arc(m.target.x, m.target.y, 32 * pulse, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#fef08a';
    g.beginPath(); g.arc(m.target.x, m.target.y, 9.5, 0, Math.PI * 2); g.fill();
  }

  // Organism segments & head cell
  const org = m.orgs[0], baseCol = org.color;
  for (const b of org.bodies) {
    if (b.isCircle) continue;
    g.save();
    g.translate(b.x, b.y); g.rotate(b.a);
    let waveAmt = showWaves && b.motorIdx >= 0 ? (org.waveMsg[b.motorIdx * 2] || 0) : 0;
    const glow = Math.max(0, waveAmt);
    g.fillStyle = glow > 0.15 ? \`rgba(253, 224, 71, \${0.35 + 0.55 * glow})\` : baseCol;
    g.globalAlpha = 0.86;
    g.beginPath(); g.roundRect(-b.hw, -b.hh, b.hw * 2, b.hh * 2, b.hh); g.fill();
    g.globalAlpha = 1;
    g.strokeStyle = 'rgba(255,255,255,0.45)'; g.lineWidth = 1; g.stroke();
    g.restore();
  }
  for (const b of org.bodies) {
    if (!b.isCircle) continue;
    g.save();
    g.translate(b.x, b.y); g.rotate(b.a);
    const rg = g.createRadialGradient(0, 0, 2, 0, 0, b.r * 1.6);
    rg.addColorStop(0, 'rgba(255,255,255,0.75)');
    rg.addColorStop(0.55, baseCol);
    rg.addColorStop(1, 'rgba(15,23,42,0)');
    g.fillStyle = rg;
    g.beginPath(); g.arc(0, 0, b.r * 1.6, 0, Math.PI * 2); g.fill();
    g.fillStyle = baseCol; g.globalAlpha = 0.92;
    g.beginPath(); g.arc(0, 0, b.r, 0, Math.PI * 2); g.fill();
    g.globalAlpha = 1;
    g.strokeStyle = 'rgba(255,255,255,0.75)'; g.lineWidth = 1.6; g.stroke();
    g.fillStyle = '#04101d';
    g.beginPath(); g.arc(b.r * 0.42, -b.r * 0.30, 2.3, 0, Math.PI * 2); g.fill();
    g.beginPath(); g.arc(b.r * 0.42,  b.r * 0.30, 2.3, 0, Math.PI * 2); g.fill();
    g.restore();
  }

  // Nutrient pickup rings
  for (const f of slot.fx) {
    const k = 1 - f.t / f.life;
    g.strokeStyle = '#fde047'; g.lineWidth = 3 * k; g.globalAlpha = k;
    g.beginPath(); g.arc(f.x, f.y, 12 + (1 - k) * 34, 0, Math.PI * 2); g.stroke();
    g.fillStyle = '#fef08a'; g.font = 'bold 20px system-ui'; g.textAlign = 'center';
    g.fillText(\`+1\`, f.x, f.y - 16 - (1 - k) * 26);
    g.globalAlpha = 1;
  }

  g.restore();

  // Crisp tile border & overlay HUD for compact 6-up tiles
  g.strokeStyle = slot.flash > 0 ? '#4ade80' : 'rgba(56, 189, 248, 0.28)';
  g.lineWidth = slot.flash > 0 ? 2.5 : 1.5;
  g.beginPath(); g.roundRect(rx, ry, rw, rh, compact ? 10 : 12); g.stroke();

  if (compact) {
    // Top-left generation badge
    const isChamp = slot.snapIdx === SNAPSHOTS.length - 1;
    g.fillStyle = 'rgba(4, 11, 20, 0.84)';
    g.beginPath(); g.roundRect(rx + 10, ry + 10, 212, 30, 7); g.fill();
    g.strokeStyle = isChamp ? 'rgba(74, 222, 128, 0.65)' : 'rgba(56, 189, 248, 0.32)';
    g.lineWidth = 1; g.stroke();
    g.fillStyle = isChamp ? '#4ade80' : '#7dd3fc';
    g.font = '700 13px system-ui, sans-serif'; g.textAlign = 'left';
    g.fillText(\`GEN \${slot.snap.gen}\`, rx + 19, ry + 30);
    g.fillStyle = '#cbd5e1'; g.font = '500 11.5px system-ui, sans-serif';
    g.fillText(slot.snap.label, rx + 76, ry + 30);

    // Top-right live stats
    g.fillStyle = 'rgba(4, 11, 20, 0.84)';
    g.beginPath(); g.roundRect(rx + rw - 138, ry + 10, 128, 30, 7); g.fill();
    g.fillStyle = '#fde047'; g.font = '700 12.5px system-ui, sans-serif'; g.textAlign = 'right';
    g.fillText(\`\${Math.round(slot.speedSmooth)} px/s · \${m.nutrients}★\`, rx + rw - 18, ry + 30);
  }
}

function drawBottomCurve(activeGen, subTitle) {
  const bx = 24, by = CH - 92, bw = CW - 48, bh = 74;
  g.fillStyle = 'rgba(5, 13, 22, 0.90)';
  g.beginPath(); g.roundRect(bx, by, bw, bh, 12); g.fill();
  g.strokeStyle = 'rgba(56, 189, 248, 0.24)'; g.lineWidth = 1.2; g.stroke();

  // Left label
  g.fillStyle = '#94a3b8'; g.font = '600 11px system-ui, sans-serif'; g.textAlign = 'left';
  g.fillText('EMERGENT SWIMMING SPEED', bx + 18, by + 22);
  g.fillStyle = '#4ade80'; g.font = '700 15px system-ui, sans-serif';
  g.fillText(subTitle, bx + 18, by + 46);
  g.fillStyle = '#64748b'; g.font = '500 11px system-ui, sans-serif';
  g.fillText('25 identical simple parts · zero fins · zero hand-coded strokes', bx + 18, by + 63);

  // Mini speed learning curve on right
  const gx = bx + 436, gy = by + 14, gw = bw - 462, gh = 44;
  g.strokeStyle = 'rgba(56, 189, 248, 0.14)'; g.lineWidth = 1;
  g.beginPath(); g.moveTo(gx, gy + gh); g.lineTo(gx + gw, gy + gh); g.stroke();

  // Full dimmed curve
  g.strokeStyle = 'rgba(74, 222, 128, 0.25)'; g.lineWidth = 2;
  g.beginPath();
  CURVE.forEach((pt, i) => {
    const px = gx + (pt.gen / MAX_GEN) * gw;
    const py = gy + gh - (Math.min(pt.speed, MAX_SP) / MAX_SP) * gh;
    if (i === 0) g.moveTo(px, py); else g.lineTo(px, py);
  });
  g.stroke();

  // Lit progress portion up to activeGen
  g.strokeStyle = '#4ade80'; g.lineWidth = 3;
  g.beginPath();
  let lastPx = gx, lastPy = gy + gh;
  CURVE.forEach((pt, i) => {
    if (pt.gen > activeGen) return;
    const px = gx + (pt.gen / MAX_GEN) * gw;
    const py = gy + gh - (Math.min(pt.speed, MAX_SP) / MAX_SP) * gh;
    if (i === 0) g.moveTo(px, py); else g.lineTo(px, py);
    lastPx = px; lastPy = py;
  });
  g.stroke();

  // Milestone ticks
  for (const s of SNAPSHOTS) {
    const px = gx + (s.gen / MAX_GEN) * gw;
    const isAct = s.gen === activeGen;
    g.fillStyle = isAct ? '#fde047' : (s.gen <= activeGen ? '#4ade80' : '#475569');
    g.beginPath(); g.arc(px, gy + gh, isAct ? 4.5 : 3, 0, Math.PI * 2); g.fill();
    g.fillStyle = isAct ? '#fef08a' : '#64748b';
    g.font = isAct ? '700 10.5px system-ui' : '500 10px system-ui';
    g.textAlign = 'center';
    g.fillText(\`G\${s.gen}\`, px, gy + gh + 14);
  }

  // Active glowing dot on curve
  g.fillStyle = '#fde047';
  g.beginPath(); g.arc(lastPx, lastPy, 5.5, 0, Math.PI * 2); g.fill();
  g.strokeStyle = '#04101d'; g.lineWidth = 1.5; g.stroke();
}

// --- VIEWER & DETERMINISTIC MOVIE CONTROLLER ---
let mode = 'reel'; // 'reel' | 'grid'
let seed = 7, showWaves = true, paused = false;
let reelIdx = 0, reelTimer = 0;
const REEL_DUR = 4.2; // seconds per milestone in Reel mode
let singleSlot = makeSimSlot(0, seed);
let gridSlots = SNAPSHOTS.map((_, i) => makeSimSlot(i, seed));

function resetAll() {
  reelIdx = 0; reelTimer = 0;
  singleSlot = makeSimSlot(0, seed);
  gridSlots = SNAPSHOTS.map((_, i) => makeSimSlot(i, seed));
}

function drawFrame(fadeAlpha = 1) {
  g.fillStyle = '#03080f';
  g.fillRect(0, 0, CW, CH);

  if (mode === 'reel') {
    const dishW = 1040, dishH = 585;
    const dx = (CW - dishW) / 2, dy = 24;
    drawDishInRect(singleSlot, dx, dy, dishW, dishH, showWaves, false);

    // Top HUD banner inside dish
    const snap = singleSlot.snap;
    g.fillStyle = 'rgba(4, 11, 20, 0.86)';
    g.beginPath(); g.roundRect(dx + 20, dy + 16, 360, 44, 10); g.fill();
    g.strokeStyle = 'rgba(74, 222, 128, 0.45)'; g.lineWidth = 1.2; g.stroke();
    g.fillStyle = '#4ade80'; g.font = '800 18px system-ui, sans-serif'; g.textAlign = 'left';
    g.fillText(\`GENERATION \${snap.gen}\`, dx + 36, dy + 38);
    g.fillStyle = '#cbd5e1'; g.font = '600 13px system-ui, sans-serif';
    g.fillText(snap.label, dx + 36, dy + 54);

    // Top-right telemetry
    g.fillStyle = 'rgba(4, 11, 20, 0.86)';
    g.beginPath(); g.roundRect(dx + dishW - 235, dy + 16, 215, 44, 10); g.fill();
    g.strokeStyle = 'rgba(56, 189, 248, 0.35)'; g.lineWidth = 1.2; g.stroke();
    g.fillStyle = '#fde047'; g.font = '700 16px system-ui, sans-serif'; g.textAlign = 'right';
    g.fillText(\`\${Math.round(singleSlot.speedSmooth)} px/s  ·  \${singleSlot.m.nutrients} ★\`, dx + dishW - 34, dy + 44);

    drawBottomCurve(snap.gen, \`Gen \${snap.gen} · \${snap.label} (\${Math.round(snap.meta.speed || 0)} px/s avg)\`);
  } else {
    // Crisp 2x3 Split-Screen Race!
    // Top title bar
    g.fillStyle = '#e0f2fe'; g.font = '800 18px system-ui, sans-serif'; g.textAlign = 'left';
    g.fillText('SERPENT · 6 GENERATIONS RACING SIDE-BY-SIDE', 24, 34);
    g.fillStyle = '#94a3b8'; g.font = '500 13px system-ui, sans-serif'; g.textAlign = 'right';
    g.fillText('Same starting spot · Same glowing nutrients · Pure emergent S-wave propulsion', CW - 24, 34);

    const cols = 3, rows = 2, pad = 14, topY = 50, botPad = 104;
    const cellW = Math.floor((CW - pad * (cols + 1)) / cols);
    const cellH = Math.floor((CH - topY - botPad - pad * (rows - 1)) / rows);
    for (let i = 0; i < gridSlots.length; i++) {
      const r = Math.floor(i / cols), c = i % cols;
      const rx = pad + c * (cellW + pad);
      const ry = topY + r * (cellH + pad);
      drawDishInRect(gridSlots[i], rx, ry, cellW, cellH, showWaves, true);
    }
    drawBottomCurve(MAX_GEN, 'Simultaneous Race: Generation 0 → Generation 70');
  }

  if (fadeAlpha < 1) {
    g.fillStyle = \`rgba(3, 8, 15, \${1 - fadeAlpha})\`;
    g.fillRect(0, 0, CW, CH);
  }
}

function tickSim() {
  if (mode === 'reel') {
    stepSlot(singleSlot);
    reelTimer += 1 / HZ;
    if (reelTimer >= REEL_DUR) {
      reelTimer = 0;
      reelIdx = (reelIdx + 1) % SNAPSHOTS.length;
      if (reelIdx === 0) {
        // After full reel, show 6-up split race automatically!
        mode = 'grid';
        gridSlots = SNAPSHOTS.map((_, i) => makeSimSlot(i, seed));
        syncUI();
      } else {
        singleSlot = makeSimSlot(reelIdx, seed);
      }
    }
  } else {
    for (const s of gridSlots) stepSlot(s);
  }
}

// Deterministic frame renderer for headless MP4 video compositing (30 FPS = 2 physics ticks per frame!)
// Movie structure (36.0s total @ 30 FPS = 1,080 frames):
//   - 6 sequential chapters x 4.2s each = 25.2s (756 frames)
//   - 1 grand finale 6-up split-screen race x 10.8s = 10.8s (324 frames)
const CHAPTER_FRAMES = 126; // 4.2s @ 30fps
const GRID_FRAMES = 324;    // 10.8s @ 30fps
const TOTAL_MOVIE_FRAMES = SNAPSHOTS.length * CHAPTER_FRAMES + GRID_FRAMES;
let movieLastF = -1;

globalThis.__MOVIE_INFO = { totalFrames: TOTAL_MOVIE_FRAMES, fps: 30, width: CW, height: CH };
globalThis.__renderMovieFrame = (fIdx) => {
  paused = true;
  const totalChap = SNAPSHOTS.length * CHAPTER_FRAMES;
  if (fIdx < totalChap) {
    const ci = Math.floor(fIdx / CHAPTER_FRAMES);
    const localF = fIdx % CHAPTER_FRAMES;
    mode = 'reel';
    if (localF === 0 || movieLastF !== fIdx - 1) {
      singleSlot = makeSimSlot(ci, seed);
    }
    stepSlot(singleSlot); stepSlot(singleSlot);
    let fade = 1;
    if (localF < 8) fade = localF / 8;
    else if (localF > CHAPTER_FRAMES - 8) fade = (CHAPTER_FRAMES - localF) / 8;
    drawFrame(fade);
  } else {
    const localF = fIdx - totalChap;
    mode = 'grid';
    if (localF === 0 || movieLastF !== fIdx - 1) {
      gridSlots = SNAPSHOTS.map((_, i) => makeSimSlot(i, seed));
    }
    for (const s of gridSlots) { stepSlot(s); stepSlot(s); }
    let fade = 1;
    if (localF < 10) fade = localF / 10;
    else if (localF > GRID_FRAMES - 12) fade = (GRID_FRAMES - localF) / 12;
    drawFrame(fade);
  }
  movieLastF = fIdx;
  return cv.toDataURL('image/jpeg', 0.93);
};

// Interactive UI controls
const $ = id => document.getElementById(id);
function syncUI() {
  $('btnReel').classList.toggle('active', mode === 'reel');
  $('btnGrid').classList.toggle('active', mode === 'grid');
}
$('btnReel').onclick = () => { mode = 'reel'; reelIdx = 0; reelTimer = 0; singleSlot = makeSimSlot(0, seed); syncUI(); };
$('btnGrid').onclick = () => { mode = 'grid'; gridSlots = SNAPSHOTS.map((_, i) => makeSimSlot(i, seed)); syncUI(); };
$('btnPause').onclick = () => { paused = !paused; $('btnPause').textContent = paused ? 'Resume' : 'Pause'; };
$('btnRestart').onclick = () => { resetAll(); };
$('btnNext').onclick = () => { seed++; $('seedLbl').textContent = '#' + seed; resetAll(); };
$('chkWaves').onchange = () => { showWaves = $('chkWaves').checked; };

// Jump buttons for each generation
const genBar = $('genBtns');
SNAPSHOTS.forEach((s, i) => {
  const b = document.createElement('button');
  b.textContent = \`G\${s.gen}\`;
  b.onclick = () => { mode = 'reel'; reelIdx = i; reelTimer = 0; singleSlot = makeSimSlot(i, seed); syncUI(); };
  genBar.appendChild(b);
});

// Click anywhere on canvas to drop a glowing nutrient in all active dishes!
cv.addEventListener('click', ev => {
  const rect = cv.getBoundingClientRect();
  const cx = ((ev.clientX - rect.left) / rect.width) * CW;
  const cy = ((ev.clientY - rect.top) / rect.height) * CH;
  if (mode === 'reel') {
    const dishW = 1040, dishH = 585, dx = (CW - dishW) / 2, dy = 24;
    const wx = ((cx - dx) / dishW) * W, wy = ((cy - dy) / dishH) * H;
    if (wx > MARGIN && wx < W - MARGIN && wy > MARGIN && wy < H - MARGIN) spawnNutrient(singleSlot.m, wx, wy);
  } else {
    // Drop the exact same nutrient across ALL 6 dishes simultaneously!
    const cols = 3, rows = 2, pad = 14, topY = 50, botPad = 104;
    const cellW = Math.floor((CW - pad * (cols + 1)) / cols);
    const cellH = Math.floor((CH - topY - botPad - pad * (rows - 1)) / rows);
    for (let i = 0; i < gridSlots.length; i++) {
      const r = Math.floor(i / cols), c = i % cols;
      const rx = pad + c * (cellW + pad), ry = topY + r * (cellH + pad);
      if (cx >= rx && cx <= rx + cellW && cy >= ry && cy <= ry + cellH) {
        const wx = ((cx - rx) / cellW) * W, wy = ((cy - ry) / cellH) * H;
        for (const s of gridSlots) spawnNutrient(s.m, wx, wy);
        break;
      }
    }
  }
});

let acc = 0, last = 0;
function loop(ts) {
  const dt = last ? Math.min(0.05, (ts - last) / 1000) : 0;
  last = ts;
  if (!paused) {
    acc += dt;
    while (acc >= 1 / HZ) { tickSim(); acc -= 1 / HZ; }
    drawFrame(1);
  }
  requestAnimationFrame(loop);
}
syncUI();
drawFrame(1);
requestAnimationFrame(loop);
`;

const coreJs = ['sim', 'localnet', 'organisms']
  .map(n => strip(fs.readFileSync(path.join(root, 'src', `${n}.js`), 'utf8')))
  .join('\n');
const js = coreJs + '\n' + strip(entryCode);
const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BattleBench Fluid — Serpent Learning to Swim</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: #03080f; color: #e0f2fe; font-family: system-ui, -apple-system, sans-serif; display: flex; flex-direction: column; align-items: center; padding: 14px; gap: 10px; }
  .bar { width: 100%; max-width: 1120px; display: flex; flex-wrap: wrap; align-items: center; gap: 8px; background: #071320; border: 1px solid #16304b; border-radius: 12px; padding: 10px 14px; }
  .title { font-weight: 800; font-size: 15px; color: #4ade80; margin-right: 6px; letter-spacing: 0.3px; }
  button { background: #0c2238; color: #e0f2fe; border: 1px solid #1e4266; border-radius: 8px; padding: 6px 11px; font-size: 12.5px; font-weight: 600; cursor: pointer; }
  button:hover { border-color: #38bdf8; }
  button.active { background: #14532d; border-color: #4ade80; color: #dcfce7; }
  #genBtns { display: flex; gap: 4px; margin-left: auto; }
  #genBtns button { padding: 5px 8px; font-size: 11.5px; }
  label { font-size: 12px; color: #94a3b8; display: flex; align-items: center; gap: 4px; cursor: pointer; }
  canvas { width: 100%; max-width: 1120px; aspect-ratio: 16 / 9; border-radius: 14px; border: 1px solid #16304b; box-shadow: 0 20px 50px rgba(0,0,0,0.65); cursor: crosshair; background: #03080f; }
  .hint { font-size: 12.5px; color: #94a3b8; max-width: 1120px; text-align: center; }
</style></head><body>
  <div class="bar">
    <span class="title">SERPENT · LEARNING TO SWIM</span>
    <button id="btnReel" class="active">Evolution Reel</button>
    <button id="btnGrid">6-Up Split Race</button>
    <button id="btnPause">Pause</button>
    <button id="btnRestart">Restart</button>
    <button id="btnNext">New Dish <span id="seedLbl">#7</span></button>
    <label><input id="chkWaves" type="checkbox" checked> Wave Glow</label>
    <div id="genBtns"></div>
  </div>
  <canvas id="cv"></canvas>
  <div class="hint">Watch <b>Serpent</b> (25 simple hinged rods, zero fins, zero hand-coded strokes) discover a traveling S-wave purely from scratch across generations. <b>Click anywhere</b> in a dish to drop a glowing nutrient!</div>
  <script>globalThis.__SNAPS=${JSON.stringify(snapshotsPayload)};globalThis.__CURVE=${JSON.stringify(curvePayload)};</script>
  <script>${js}</script>
</body></html>`;

fs.mkdirSync(path.dirname(outHtml), { recursive: true });
fs.writeFileSync(outHtml, html);
console.log(`Built evolution timelapse player: ${outHtml} (${Math.round(html.length / 1024)} KB, ${snapshotsPayload.length} milestones)`);
