// BattleBench Fluid — 60 FPS Bioluminescent Petri-Dish Microscope Viewer.
// Visualizes real hydrodynamic fluid wakes pushed by every cilium/rod AND live traveling neural wave messages!
import {
  W, H, MARGIN, GOAL_HALF_H, ORB_R, HZ, DECIDE_EVERY,
  createDish, buildSegObs, applyFluidActions, stepDish, spawnNutrient,
} from './sim.js';
import { loadLocalPolicy } from './localnet.js';
import { ORGANISMS } from './organisms.js';

const S = 2, cv = document.getElementById('cv'), g = cv.getContext('2d');
cv.width = W * S; cv.height = H * S;
const $ = id => document.getElementById(id);
const TEAM = ['#38bdf8', '#fb7185'];

const POLICIES = {};
{
  const raw = globalThis.__POLICIES || {};
  for (const [k, w] of Object.entries(raw)) POLICIES[k] = loadLocalPolicy(w);
}

// Ambient microscopic plankton motes drifting gently in the dish
const MOTES = Array.from({ length: 70 }, (_, i) => ({
  x: (i * 137.5) % W, y: (i * 89.3) % H,
  r: 1 + (i % 3) * 0.7, ph: i * 0.7, sp: 0.4 + (i % 5) * 0.12,
}));

let mode = 'forage'; // 'forage' (Stage 1) or 'soccer' (Stage 2)
let m = null, nets = [null, null], wakes = [], fx = [], paused = false, speed = 1, acc = 0, last = 0, showWaves = true;

ORGANISMS.forEach((org, i) => {
  for (const sel of [$('solo'), $('a'), $('b')]) {
    const o = document.createElement('option');
    o.value = i; o.textContent = `${org.name} (${org.style})`;
    sel.appendChild(o);
  }
});
$('solo').value = 0; // Paramecium (33 parts, 28 beating cilia!)
$('a').value = 0;    // Paramecium
$('b').value = 1;    // Serpent

function pickNet(org, stageTag) {
  const fac = stageTag === 's2'
    ? (POLICIES[org.name + '_s2'] || POLICIES[org.name + '_s1'] || null)
    : (POLICIES[org.name + '_s1'] || null);
  return fac ? fac(org.topo) : null;
}

function setMode(next) {
  mode = next;
  const isSoc = mode === 'soccer';
  $('tabForage').classList.toggle('active', !isSoc);
  $('tabSoccer').classList.toggle('active', isSoc);
  $('solo').classList.toggle('hidden', isSoc);
  $('a').classList.toggle('hidden', !isSoc);
  $('vsLbl').classList.toggle('hidden', !isSoc);
  $('b').classList.toggle('hidden', !isSoc);
  $('swap').classList.toggle('hidden', !isSoc);
  $('randMatch').classList.toggle('hidden', !isSoc);
  $('go').textContent = isSoc ? 'Kickoff' : 'Restart';
  $('cardB').classList.toggle('hidden', !isSoc);
  $('cardA').className = isSoc ? 'card blue' : 'card gold';
  $('noteBox').innerHTML = isSoc
    ? '<b>Stage 2 · 1v1 Top-Down Fluid Soccer:</b> 360° open-liquid play! Creatures circle behind the drifting orb, flank rivals, and whip shots into the opposing goal membrane using only shared local segment brains. <b>Click anywhere</b> to drop the orb!'
    : '<b>Stage 1 · Emergent Microscopic Swimming (Zero Pre-Built Flippers):</b> Every organism is built from 25–33 identical simple segments obeying real fluid drag—trained from scratch with zero hand-coded strokes, using a shared local brain that passes wave signals between neighbors. <b>Click anywhere in the dish</b> to drop a nutrient!';
  start();
}
globalThis.__setMode = setMode;

function start() {
  const seed = +$('seed').value || 7;
  wakes = []; fx = []; acc = 0;
  const desc = org => {
    const nm = org.parts.filter(p => p.joint === 'servo').length;
    return `<b>${org.name}</b> (${org.style}) — ${org.idea} <span style="opacity:.75">[${org.parts.length} parts · ${nm} shared local muscles]</span>`;
  };
  if (mode === 'forage') {
    const bp = ORGANISMS[+$('solo').value] || ORGANISMS[0];
    m = createDish(bp, null, seed, { mode: 1 });
    nets = [pickNet(m.orgs[0], 's1'), null];
    $('cardA').innerHTML = desc(bp);
    return;
  }
  const A = ORGANISMS[+$('a').value] || ORGANISMS[0];
  const B = ORGANISMS[+$('b').value] || ORGANISMS[1] || ORGANISMS[0];
  m = createDish(A, B, seed, { mode: 2 });
  nets = [pickNet(m.orgs[0], 's2'), pickNet(m.orgs[1], 's2')];
  $('cardA').innerHTML = desc(A);
  $('cardB').innerHTML = desc(B);
}

$('tabForage').onclick = () => setMode('forage');
$('tabSoccer').onclick = () => setMode('soccer');
$('go').onclick = start;
$('next').onclick = () => { $('seed').value = (+$('seed').value || 0) + 1; start(); };
$('swap').onclick = () => { const t = $('a').value; $('a').value = $('b').value; $('b').value = t; start(); };
$('randMatch').onclick = () => {
  const n = ORGANISMS.length;
  const a = Math.floor(Math.random() * n);
  let b = Math.floor(Math.random() * n);
  if (n > 1 && b === a) b = (a + 1 + Math.floor(Math.random() * (n - 1))) % n;
  $('a').value = a; $('b').value = b;
  $('seed').value = Math.floor(Math.random() * 900) + 1;
  start();
};
$('pause').onclick = () => { paused = !paused; $('pause').textContent = paused ? 'Resume' : 'Pause'; };
$('speed').onchange = () => { speed = +$('speed').value; };
$('waves').onchange = () => { showWaves = $('waves').checked; };
for (const id of ['solo', 'a', 'b']) $(id).onchange = start;

cv.addEventListener('click', ev => {
  if (!m) return;
  const rect = cv.getBoundingClientRect();
  const wx = ((ev.clientX - rect.left) / rect.width) * W;
  const wy = ((ev.clientY - rect.top) / rect.height) * H;
  if (m.mode === 1) {
    spawnNutrient(m, wx, wy);
    fx.push({ k: 'ring', x: m.target.x, y: m.target.y, r: 8, t: 0, life: 0.45, col: '#fde047' });
  } else if (m.orb && m.goalPause <= 0) {
    m.orb.x = Math.max(MARGIN + 22, Math.min(W - MARGIN - 22, wx));
    m.orb.y = Math.max(MARGIN + 22, Math.min(H - MARGIN - 22, wy));
    m.orb.vx = 0; m.orb.vy = 0;
    fx.push({ k: 'ring', x: m.orb.x, y: m.orb.y, r: 10, t: 0, life: 0.4, col: '#fef08a' });
  }
});

function spawnFluidWakes() {
  if (m.tick % 2 !== 0) return;
  for (const org of m.orgs) {
    const col = m.mode === 2 ? TEAM[org.side] : org.color;
    for (const b of org.bodies) {
      if (b.isCircle || b.wakePush < 28) continue;
      if (wakes.length > 260) wakes.shift();
      const s = Math.sin(b.a), c = Math.cos(b.a);
      const nx = -s, ny = c;
      const pushDir = b.vPerp >= 0 ? 1 : -1;
      const mag = Math.min(1, b.wakePush / 220);
      wakes.push({
        x: b.x + (Math.random() - 0.5) * 4, y: b.y + (Math.random() - 0.5) * 4,
        vx: nx * pushDir * (22 + 38 * mag), vy: ny * pushDir * (22 + 38 * mag),
        r: 2.2 + 2.8 * mag, t: 0, life: 0.45 + 0.35 * mag, col,
      });
    }
  }
}

function eatEvents(evs) {
  for (const e of evs) {
    if (e.e === 'nutrient') {
      fx.push({ k: 'ring', x: e.x, y: e.y, r: 12, t: 0, life: 0.5, col: '#fde047' });
      fx.push({ k: 'txt', x: e.x, y: e.y - 12, txt: `+1 (${e.n})`, col: '#fde047', t: 0, life: 0.7 });
    } else if (e.e === 'goal') {
      const col = TEAM[e.side];
      fx.push({ k: 'txt', x: W * 0.5, y: 180, txt: e.side === 0 ? 'BLUE GOAL!' : 'RED GOAL!', col, big: true, t: 0, life: 0.9 });
      for (let i = 0; i < 24; i++) {
        const a = Math.random() * Math.PI * 2, sp = 50 + Math.random() * 170;
        wakes.push({ x: e.x, y: e.y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp, r: 4.5, t: 0, life: 0.85, col });
      }
    }
  }
}

function drawDishBackdrop() {
  // Deep bioluminescent microscope fluid backdrop
  const grd = g.createRadialGradient(W * 0.5, H * 0.5, 40, W * 0.5, H * 0.5, W * 0.62);
  grd.addColorStop(0, '#0d2538');
  grd.addColorStop(0.65, '#071724');
  grd.addColorStop(1, '#040d16');
  g.fillStyle = grd;
  g.fillRect(0, 0, W, H);

  // Subtle microscope measurement grid & center ring
  g.strokeStyle = 'rgba(56, 189, 248, 0.065)';
  g.lineWidth = 1;
  g.beginPath();
  for (let x = MARGIN; x <= W - MARGIN; x += 48) { g.moveTo(x, MARGIN); g.lineTo(x, H - MARGIN); }
  for (let y = MARGIN; y <= H - MARGIN; y += 48) { g.moveTo(MARGIN, y); g.lineTo(W - MARGIN, y); }
  g.stroke();

  g.strokeStyle = 'rgba(56, 189, 248, 0.14)';
  g.lineWidth = 1.5;
  g.beginPath(); g.arc(W * 0.5, H * 0.5, 78, 0, Math.PI * 2); g.stroke();
  if (m.mode === 2) {
    g.beginPath(); g.moveTo(W * 0.5, MARGIN); g.lineTo(W * 0.5, H - MARGIN); g.stroke();
  }

  // Drifting ambient plankton specks
  g.fillStyle = 'rgba(186, 230, 253, 0.18)';
  for (const pt of MOTES) {
    const mx = (pt.x + Math.sin(m.t * pt.sp + pt.ph) * 14 + W) % W;
    const my = (pt.y + Math.cos(m.t * pt.sp * 0.8 + pt.ph) * 10 + H) % H;
    g.beginPath(); g.arc(mx, my, pt.r, 0, Math.PI * 2); g.fill();
  }

  // Petri dish beveled glass rim (smooth 45° corners prevent dead-corner traps!)
  const BV = 88;
  g.strokeStyle = 'rgba(125, 211, 252, 0.36)';
  g.lineWidth = 3;
  g.beginPath();
  g.moveTo(MARGIN + BV, MARGIN);
  g.lineTo(W - MARGIN - BV, MARGIN);
  g.lineTo(W - MARGIN, MARGIN + BV);
  g.lineTo(W - MARGIN, H - MARGIN - BV);
  g.lineTo(W - MARGIN - BV, H - MARGIN);
  g.lineTo(MARGIN + BV, H - MARGIN);
  g.lineTo(MARGIN, H - MARGIN - BV);
  g.lineTo(MARGIN, MARGIN + BV);
  g.closePath();
  g.stroke();

  // Glowing top-down goal membranes in Stage 2 Fluid Soccer
  if (m.mode === 2) {
    const gTop = H * 0.5 - GOAL_HALF_H, gH = GOAL_HALF_H * 2;
    // Blue's defended goal (left)
    g.fillStyle = 'rgba(56, 189, 248, 0.16)';
    g.fillRect(4, gTop, MARGIN - 4, gH);
    g.strokeStyle = '#38bdf8'; g.lineWidth = 4;
    g.beginPath(); g.moveTo(MARGIN, gTop); g.lineTo(MARGIN, gTop + gH); g.stroke();
    // Red's defended goal (right)
    g.fillStyle = 'rgba(251, 113, 133, 0.16)';
    g.fillRect(W - MARGIN, gTop, MARGIN - 4, gH);
    g.strokeStyle = '#fb7185'; g.lineWidth = 4;
    g.beginPath(); g.moveTo(W - MARGIN, gTop); g.lineTo(W - MARGIN, gTop + gH); g.stroke();
  }
}

function drawOrganism(org) {
  const baseCol = m.mode === 2 ? TEAM[org.side] : org.color;

  // Draw slim rod segments first (cilia, ribbon fins, spine segments, tentacles)
  for (const b of org.bodies) {
    if (b.isCircle) continue;
    g.save();
    g.translate(b.x, b.y);
    g.rotate(b.a);

    // Optional live neural wave-message glow so you can SEE metachronal waves rippling!
    let waveAmt = 0;
    if (showWaves && b.motorIdx >= 0) {
      waveAmt = org.waveMsg[b.motorIdx * 2] || 0;
    }
    const glow = Math.max(0, waveAmt);
    g.fillStyle = glow > 0.15
      ? `rgba(253, 224, 71, ${0.35 + 0.55 * glow})`
      : baseCol;
    g.globalAlpha = 0.82;
    g.beginPath();
    g.roundRect(-b.hw, -b.hh, b.hw * 2, b.hh * 2, b.hh);
    g.fill();
    g.globalAlpha = 1;
    g.strokeStyle = 'rgba(255,255,255,0.45)';
    g.lineWidth = 1;
    g.stroke();
    g.restore();
  }

  // Draw translucent glowing cell body nodes on top
  for (const b of org.bodies) {
    if (!b.isCircle) continue;
    g.save();
    g.translate(b.x, b.y);
    g.rotate(b.a);
    // Outer soft membrane
    g.fillStyle = baseCol;
    g.globalAlpha = 0.38;
    g.beginPath(); g.arc(0, 0, b.r + 2.5, 0, Math.PI * 2); g.fill();
    g.globalAlpha = 0.88;
    g.beginPath(); g.arc(0, 0, b.r, 0, Math.PI * 2); g.fill();
    g.globalAlpha = 1;
    g.strokeStyle = 'rgba(255,255,255,0.75)'; g.lineWidth = 1.8; g.stroke();
    // Inner organelle nucleus
    g.fillStyle = 'rgba(255,255,255,0.30)';
    g.beginPath(); g.arc(-b.r * 0.2, 0, b.r * 0.42, 0, Math.PI * 2); g.fill();
    // Tiny sensory eyespots on the lead core cell!
    if (b === org.core) {
      for (const ey of [-4.2, 4.2]) {
        g.fillStyle = '#fff'; g.beginPath(); g.arc(b.r * 0.42, ey, 2.8, 0, Math.PI * 2); g.fill();
        g.fillStyle = '#091520'; g.beginPath(); g.arc(b.r * 0.50, ey, 1.4, 0, Math.PI * 2); g.fill();
      }
    }
    g.restore();
  }
}

function drawNutrient(tg) {
  const pulse = 1 + 0.14 * Math.sin(m.t * 7);
  g.save();
  g.translate(tg.x, tg.y);
  g.scale(pulse, pulse);
  g.fillStyle = 'rgba(253, 224, 71, 0.22)';
  g.beginPath(); g.arc(0, 0, 20, 0, Math.PI * 2); g.fill();
  g.fillStyle = '#fde047';
  g.beginPath(); g.arc(0, 0, 9.5, 0, Math.PI * 2); g.fill();
  g.fillStyle = '#ffffff';
  g.beginPath(); g.arc(-2.5, -2.5, 3, 0, Math.PI * 2); g.fill();
  g.restore();
}

function drawOrb(orb) {
  g.save();
  g.translate(orb.x, orb.y);
  g.rotate(orb.a);
  g.fillStyle = 'rgba(253, 224, 71, 0.22)';
  g.beginPath(); g.arc(0, 0, orb.r + 7, 0, Math.PI * 2); g.fill();
  g.fillStyle = '#fef08a';
  g.strokeStyle = '#f59e0b'; g.lineWidth = 2.4;
  g.beginPath(); g.arc(0, 0, orb.r, 0, Math.PI * 2); g.fill(); g.stroke();
  // Spinning cellular ring marks
  g.strokeStyle = 'rgba(180, 83, 9, 0.55)'; g.lineWidth = 2;
  g.beginPath(); g.moveTo(-orb.r * 0.6, 0); g.lineTo(orb.r * 0.6, 0); g.stroke();
  g.beginPath(); g.arc(0, 0, orb.r * 0.45, 0, Math.PI * 2); g.stroke();
  g.restore();
}

function drawHUD() {
  g.save();
  g.fillStyle = 'rgba(6, 15, 24, 0.78)';
  g.beginPath(); g.roundRect(W * 0.5 - 175, 30, 350, 42, 10); g.fill();
  g.textAlign = 'center';
  if (m.mode === 1) {
    const o = m.orgs[0];
    const sp = Math.hypot(o.core.vx, o.core.vy);
    g.font = 'bold 15px system-ui, sans-serif';
    g.fillStyle = '#fde047';
    g.fillText(`${o.name}  ·  ${m.nutrients} NUTRIENTS  ·  ${Math.round(sp)} px/s`, W * 0.5, 50);
    g.font = '11px system-ui, sans-serif';
    g.fillStyle = '#94a3b8';
    g.fillText(`${o.bodies.length} simple parts  ·  Click dish to place nutrient`, W * 0.5, 65);
  } else {
    g.font = 'bold 14px system-ui, sans-serif';
    g.fillStyle = TEAM[0]; g.fillText(m.orgs[0].name.toUpperCase(), W * 0.5 - 102, 50);
    g.fillStyle = TEAM[1]; g.fillText(m.orgs[1].name.toUpperCase(), W * 0.5 + 102, 50);
    g.font = 'bold 22px system-ui, sans-serif';
    g.fillStyle = '#ffffff'; g.fillText(`${m.score[0]}  -  ${m.score[1]}`, W * 0.5, 55);
    g.font = '11px system-ui, sans-serif';
    g.fillStyle = '#94a3b8';
    g.fillText(`${Math.max(0, m.maxT - m.t).toFixed(1)}s  ·  Top-Down 360° Fluid Soccer`, W * 0.5, 67);
  }

  g.font = 'bold 11px system-ui, sans-serif';
  for (const org of m.orgs) {
    g.fillStyle = m.mode === 2 ? TEAM[org.side] : org.color;
    g.fillText(org.name, org.core.x, org.core.y - 26);
  }

  if (m.result) {
    g.fillStyle = 'rgba(6, 15, 24, 0.86)';
    g.beginPath(); g.roundRect(W * 0.5 - 175, 130, 350, 60, 12); g.fill();
    g.fillStyle = m.result.winner >= 0 ? TEAM[m.result.winner] : '#fde047';
    g.font = 'bold 21px system-ui, sans-serif';
    g.fillText(m.result.winner >= 0 ? `${m.orgs[m.result.winner].name.toUpperCase()} WINS!` : 'FULL-TIME DRAW!', W * 0.5, 157);
    g.fillStyle = '#e2e8f0'; g.font = '13px system-ui, sans-serif';
    g.fillText(m.result.reason, W * 0.5, 178);
  }
  g.restore();
}

function drawWakesAndFX(dt) {
  for (let i = wakes.length - 1; i >= 0; i--) {
    const w = wakes[i]; w.t += dt;
    if (w.t >= w.life) { wakes.splice(i, 1); continue; }
    w.x += w.vx * dt; w.y += w.vy * dt; w.vx *= 0.96; w.vy *= 0.96;
    const a = (1 - w.t / w.life) * 0.48;
    g.save(); g.globalAlpha = a; g.fillStyle = w.col;
    g.beginPath(); g.arc(w.x, w.y, w.r * (1 + 0.6 * w.t / w.life), 0, Math.PI * 2); g.fill();
    g.restore();
  }
  for (let i = fx.length - 1; i >= 0; i--) {
    const e = fx[i]; e.t += dt;
    if (e.t >= e.life) { fx.splice(i, 1); continue; }
    const a = 1 - e.t / e.life;
    g.save(); g.globalAlpha = a;
    if (e.k === 'ring') {
      e.r += 65 * dt;
      g.strokeStyle = e.col; g.lineWidth = 2.5 * a;
      g.beginPath(); g.arc(e.x, e.y, e.r, 0, Math.PI * 2); g.stroke();
    } else if (e.k === 'txt') {
      e.y -= 28 * dt;
      g.font = e.big ? 'bold 30px system-ui, sans-serif' : 'bold 15px system-ui, sans-serif';
      g.textAlign = 'center'; g.fillStyle = e.col;
      g.fillText(e.txt, e.x, e.y);
    }
    g.restore();
  }
}

function draw(dt) {
  g.save(); g.scale(S, S);
  drawDishBackdrop();
  drawWakesAndFX(dt);
  if (m.target && m.mode === 1) drawNutrient(m.target);
  if (m.orb && m.mode === 2) drawOrb(m.orb);
  for (const org of m.orgs) drawOrganism(org);
  drawHUD();
  g.restore();
}

function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000 || 0); last = now;
  if (m) {
    if (!paused) {
      acc += dt * speed * HZ; let n = 0;
      while (acc >= 1 && n < 20) {
        acc -= 1; n++;
        if (!m.result) {
          if (m.tick % DECIDE_EVERY === 0 && m.goalPause <= 0) {
            const a0 = nets[0] ? nets[0].step(buildSegObs(m, 0), m.orgs[0].waveMsg) : null;
            const a1 = (m.mode === 2 && nets[1]) ? nets[1].step(buildSegObs(m, 1), m.orgs[1].waveMsg) : null;
            applyFluidActions(m, a0, a1);
          }
          stepDish(m);
          spawnFluidWakes();
          eatEvents(m.events);
        }
      }
    }
    draw(paused ? 0 : dt * Math.min(speed, 2));
  }
  requestAnimationFrame(frame);
}

setMode('forage');
requestAnimationFrame(frame);
