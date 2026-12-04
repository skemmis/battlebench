// BattleBench Soccer — 60 FPS Rough-Papercraft Articulated Physics Soccer Stadium Viewer.
import {
  W, H, FLOOR_Y, CEIL_Y, GOAL_L_X, GOAL_R_X, CROSSBAR_Y, BALL_R, HZ, DECIDE_EVERY,
  PITCHES, createMatch, applyActions, stepMatch, buildInfo, spawnTarget, placeBall,
} from './sim.js';
import { buildObs } from './rlobs.js';
import { loadPolicy } from './rlnet.js';
import { PLAYERS } from './players.js';

const S = 2, cv = document.getElementById('cv'), g = cv.getContext('2d');
cv.width = W * S; cv.height = H * S;
const $ = id => document.getElementById(id);
const TEAM = ['#3b82f6', '#ef4444'];
const MARKER = "'Marker Felt','Comic Sans MS','Chalkboard SE',cursive";

const ART = {};
{
  const src = globalThis.__ART || {};
  for (const [k, v] of Object.entries(src)) { const im = new Image(); im.src = v; ART[k] = im; }
}
const POLICIES = {};
{
  const raw = globalThis.__POLICIES || {};
  for (const [k, w] of Object.entries(raw)) POLICIES[k] = loadPolicy(w);
}

let mode = 'match'; // 'sprint' (Stage 1), 'drill' (Stage 2), 'match' (Stage 3)
let m = null, rlActs = [null, null], fx = [], paused = false, speed = 1, acc = 0, last = 0;

// Populate dropdowns
PLAYERS.forEach((p, i) => {
  for (const sel of [$('solo'), $('a'), $('b')]) {
    const o = document.createElement('option');
    o.value = i; o.textContent = `${p.name} (${p.style})`;
    sel.appendChild(o);
  }
});
PITCHES.forEach(pt => {
  const o = document.createElement('option'); o.value = pt.id; o.textContent = pt.name; $('pitch').appendChild(o);
});
$('solo').value = 1; // Chipper
$('a').value = 1;    // Chipper
$('b').value = 3;    // Keeper
$('pitch').value = 0;

function pickPolicy(name, stageTag) {
  const fac = stageTag === 's3'
    ? (POLICIES[name + '_s3'] || POLICIES[name + '_s2'] || POLICIES[name + '_s1'] || null)
    : stageTag === 's2'
    ? (POLICIES[name + '_s2'] || POLICIES[name + '_s1'] || null)
    : (POLICIES[name + '_s1'] || null);
  return fac ? fac() : null;
}

function setMode(next) {
  mode = next;
  const isMatch = mode === 'match';
  $('tabSprint').classList.toggle('active', mode === 'sprint');
  $('tabDrill').classList.toggle('active', mode === 'drill');
  $('tabMatch').classList.toggle('active', isMatch);
  $('solo').classList.toggle('hidden', isMatch);
  $('a').classList.toggle('hidden', !isMatch);
  $('vsLbl').classList.toggle('hidden', !isMatch);
  $('b').classList.toggle('hidden', !isMatch);
  $('swap').classList.toggle('hidden', !isMatch);
  $('randMatch').classList.toggle('hidden', !isMatch);
  $('go').textContent = isMatch ? 'Kickoff' : 'Restart';
  $('cardB').classList.toggle('hidden', !isMatch);
  $('cardA').className = isMatch ? 'card blue' : 'card gold';
  $('noteBox').innerHTML = mode === 'sprint'
    ? '<b>Stage 1 · Pitch Sprint:</b> Wheel-free soccer bots learning fast upright running, quick reversals, and agility. <b>Click anywhere</b> to place a target!'
    : mode === 'drill'
    ? '<b>Stage 2 · Shooting Drills:</b> Built directly on their Stage 1 running brains—dribbling, getting behind the ball, chipping/lobbing, and scoring into the right net. <b>Click anywhere</b> to drop the ball!'
    : '<b>Stage 3 · 1v1 Articulated Physics Soccer:</b> Pure non-stop stadium soccer with zero arbitrary damage—dribble, chip, catapult, block, and score! First to 5 goals (or 45s full time). <b>Click anywhere</b> to drop the ball!';
  start();
}
globalThis.__setMode = setMode;

function start() {
  const pitch = +$('pitch').value || 0;
  const seed = +$('seed').value || 7;
  fx = []; acc = 0;
  const desc = p => {
    const info = buildInfo(p);
    return `<b>${p.name}</b> (${p.style}) — ${p.idea} <span style="opacity:.75">[${info.parts} parts · ${info.weight} kg]</span>`;
  };
  if (mode === 'sprint') {
    const P = PLAYERS[+$('solo').value] || PLAYERS[0];
    rlActs = [pickPolicy(P.name, 's1'), null];
    m = createMatch(P, null, seed, { pitch, mode: 1 });
    $('cardA').innerHTML = desc(P);
    return;
  }
  if (mode === 'drill') {
    const P = PLAYERS[+$('solo').value] || PLAYERS[0];
    rlActs = [pickPolicy(P.name, 's2'), null];
    m = createMatch(P, null, seed, { pitch, mode: 2 });
    $('cardA').innerHTML = desc(P);
    return;
  }
  const A = PLAYERS[+$('a').value] || PLAYERS[0];
  const B = PLAYERS[+$('b').value] || PLAYERS[1] || PLAYERS[0];
  rlActs = [pickPolicy(A.name, 's3'), pickPolicy(B.name, 's3')];
  m = createMatch(A, B, seed, { pitch, mode: 0 });
  $('cardA').innerHTML = desc(A);
  $('cardB').innerHTML = desc(B);
}

$('tabSprint').onclick = () => setMode('sprint');
$('tabDrill').onclick = () => setMode('drill');
$('tabMatch').onclick = () => setMode('match');
$('go').onclick = start;
$('next').onclick = () => { $('seed').value = (+$('seed').value || 0) + 1; start(); };
$('swap').onclick = () => { const t = $('a').value; $('a').value = $('b').value; $('b').value = t; start(); };
$('randMatch').onclick = () => {
  const n = PLAYERS.length;
  const a = Math.floor(Math.random() * n);
  let b = Math.floor(Math.random() * n);
  if (n > 1 && b === a) b = (a + 1 + Math.floor(Math.random() * (n - 1))) % n;
  $('a').value = a; $('b').value = b;
  $('seed').value = Math.floor(Math.random() * 900) + 1;
  start();
};
$('pause').onclick = () => { paused = !paused; $('pause').textContent = paused ? 'Resume' : 'Pause'; };
$('speed').onchange = () => { speed = +$('speed').value; };
for (const id of ['solo', 'a', 'b', 'pitch']) $(id).onchange = start;

cv.addEventListener('click', ev => {
  if (!m) return;
  const rect = cv.getBoundingClientRect();
  const wx = ((ev.clientX - rect.left) / rect.width) * W;
  const wy = ((ev.clientY - rect.top) / rect.height) * H;
  if (m.mode === 1) {
    spawnTarget(m, wx, wy);
    fx.push({ k: 'ring', x: m.target.x, y: m.target.y, r: 10, t: 0, life: 0.35, col: '#fbbf24' });
  } else if (m.ball && m.goalPause <= 0) {
    placeBall(m, wx, wy, 0, -25);
    m.ballTrail.length = 0;
    fx.push({ k: 'ring', x: m.ball.x, y: m.ball.y, r: 12, t: 0, life: 0.35, col: '#ffffff' });
  }
});

function eatEvents(evs) {
  for (const e of evs) {
    if (e.e === 'kick') {
      const col = TEAM[e.side] || '#fde047';
      const n = 4 + Math.round(e.mag * 6);
      for (let i = 0; i < n; i++) {
        const a = Math.random() * Math.PI * 2, sp = 50 + Math.random() * 140 * e.mag;
        fx.push({ k: 'spark', x: e.x, y: e.y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp - 30, t: 0, life: 0.25 + Math.random() * 0.18, col });
      }
    } else if (e.e === 'target') {
      fx.push({ k: 'txt', x: e.x, y: e.y - 16, vy: -42, txt: `+1 (${e.n})`, col: '#fde047', t: 0, life: 0.7 });
      fx.push({ k: 'ring', x: e.x, y: e.y, r: 14, t: 0, life: 0.4, col: '#fde047' });
    } else if (e.e === 'goal') {
      const col = TEAM[e.side] || '#fde047';
      fx.push({ k: 'txt', x: W * 0.5, y: 170, vy: -18, txt: e.side === 0 ? 'BLUE GOAL!' : 'RED GOAL!', col, big: true, t: 0, life: 0.95 });
      for (let i = 0; i < 28; i++) {
        const a = Math.random() * Math.PI * 2, sp = 70 + Math.random() * 230;
        const cols = [col, '#fde047', '#ffffff', '#34d399'];
        fx.push({ k: 'confetti', x: e.x, y: e.y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp - 90, t: 0, life: 0.75 + Math.random() * 0.4, col: cols[i % cols.length] });
      }
    } else if (e.e === 'own_goal') {
      fx.push({ k: 'txt', x: W * 0.5, y: 175, vy: -18, txt: 'OWN GOAL!', col: '#f87171', big: true, t: 0, life: 0.7 });
    }
  }
}

function drawStadium() {
  // Crisp stadium daytime sky
  if (ART.sky && ART.sky.complete && ART.sky.naturalWidth) {
    g.drawImage(ART.sky, 0, 0, W, H);
    g.fillStyle = 'rgba(215, 240, 255, 0.22)';
    g.fillRect(0, 0, W, H);
  } else {
    const grd = g.createLinearGradient(0, 0, 0, H);
    grd.addColorStop(0, '#78c5f7'); grd.addColorStop(1, '#cbeeff');
    g.fillStyle = grd; g.fillRect(0, 0, W, H);
  }

  // Stadium roof beam & subtle crowd backdrop stands
  g.fillStyle = '#253140';
  g.fillRect(0, 0, W, CEIL_Y);
  g.fillStyle = '#3c4c60';
  g.fillRect(0, CEIL_Y - 4, W, 4);

  // Subtle stadium wall panels on left/right above goals
  g.fillStyle = 'rgba(30, 41, 59, 0.85)';
  g.fillRect(0, CEIL_Y, GOAL_L_X, CROSSBAR_Y - CEIL_Y);
  g.fillRect(GOAL_R_X, CEIL_Y, W - GOAL_R_X, CROSSBAR_Y - CEIL_Y);
  // Team accent banners above each goal
  g.fillStyle = '#2563eb';
  g.fillRect(10, CROSSBAR_Y - 30, GOAL_L_X - 20, 14);
  g.fillStyle = '#dc2626';
  g.fillRect(GOAL_R_X + 10, CROSSBAR_Y - 30, W - GOAL_R_X - 20, 14);

  // Midfield line & center circle (subtle stadium paint)
  g.strokeStyle = 'rgba(255,255,255,0.42)';
  g.lineWidth = 2.5;
  g.beginPath(); g.moveTo(W * 0.5, FLOOR_Y - 12); g.lineTo(W * 0.5, FLOOR_Y); g.stroke();
  g.beginPath(); g.arc(W * 0.5, FLOOR_Y, 64, Math.PI, 0); g.stroke();

  // Mowed grass pitch floor
  const stripes = 12, sw = (GOAL_R_X - GOAL_L_X) / stripes;
  g.fillStyle = '#3b2c1e';
  g.fillRect(0, FLOOR_Y, W, H - FLOOR_Y);
  for (let i = 0; i < stripes; i++) {
    g.fillStyle = i % 2 === 0 ? '#3f9d47' : '#49ae52';
    g.fillRect(GOAL_L_X + i * sw, FLOOR_Y, sw + 1, 20);
  }
  // Goal floor turf
  g.fillStyle = '#34833b';
  g.fillRect(0, FLOOR_Y, GOAL_L_X, 20);
  g.fillRect(GOAL_R_X, FLOOR_Y, W - GOAL_R_X, 20);
  // Crisp white touchline top edge
  g.fillStyle = '#62ca6b';
  g.fillRect(0, FLOOR_Y - 2, W, 5);
  // Goal line ticks
  g.fillStyle = '#ffffff';
  g.fillRect(GOAL_L_X - 2, FLOOR_Y - 2, 4, 22);
  g.fillRect(GOAL_R_X - 2, FLOOR_Y - 2, 4, 22);

  // Turf ramps / mounds (Pitch 1 & Pitch 2) + upper corner bevels
  for (const s of m.stage) {
    if (s.kind === 'turf') {
      g.save(); g.translate(s.x, s.y); g.rotate(s.a);
      g.fillStyle = '#47ab50';
      g.strokeStyle = '#245828'; g.lineWidth = 2;
      g.beginPath(); g.roundRect(-s.hw, -s.hh, s.hw * 2, s.hh * 2, 4); g.fill(); g.stroke();
      g.fillStyle = '#6ad473';
      g.fillRect(-s.hw + 2, -s.hh, s.hw * 2 - 4, 5);
      g.restore();
    } else if (s.kind === 'bevel') {
      g.save(); g.translate(s.x, s.y); g.rotate(s.a);
      g.fillStyle = '#3b4a5e'; g.strokeStyle = '#1e293b'; g.lineWidth = 2;
      g.fillRect(-s.hw, -s.hh, s.hw * 2, s.hh * 2); g.strokeRect(-s.hw, -s.hh, s.hw * 2, s.hh * 2);
      g.restore();
    }
  }

  // Goal pockets & nets (back layer)
  drawGoalNet(12, CROSSBAR_Y, GOAL_L_X - 12, FLOOR_Y - CROSSBAR_Y, '#3b82f6', true);
  drawGoalNet(GOAL_R_X, CROSSBAR_Y, W - 12 - GOAL_R_X, FLOOR_Y - CROSSBAR_Y, '#ef4444', false);
}

function drawGoalNet(x, y, w, h, teamCol, isLeft) {
  g.save();
  g.fillStyle = isLeft ? 'rgba(59,130,246,0.14)' : 'rgba(239,68,68,0.14)';
  g.fillRect(x, y, w, h);
  g.strokeStyle = 'rgba(255,255,255,0.42)';
  g.lineWidth = 1.2;
  g.beginPath();
  for (let gx = x + 12; gx < x + w; gx += 12) { g.moveTo(gx, y); g.lineTo(gx, y + h); }
  for (let gy = y + 14; gy < y + h; gy += 14) { g.moveTo(x, gy); g.lineTo(x + w, gy); }
  g.stroke();
  // Crisp white steel crossbar & back frame
  g.fillStyle = '#f8fafc';
  g.strokeStyle = '#1e293b'; g.lineWidth = 2;
  g.fillRect(isLeft ? 6 : GOAL_R_X, y - 10, w + 6, 10);
  g.strokeRect(isLeft ? 6 : GOAL_R_X, y - 10, w + 6, 10);
  // Post cap
  g.fillStyle = teamCol;
  g.fillRect(isLeft ? GOAL_L_X - 6 : GOAL_R_X, y - 10, 6, 10);
  g.restore();
}

function drawBody(b) {
  g.save();
  g.translate(b.x, b.y);
  g.rotate(b.a);

  if (b.shape === 'core') {
    const hw = b.hw, hh = b.hh;
    g.fillStyle = '#d6a46c';
    g.strokeStyle = '#2b2118'; g.lineWidth = 2.4;
    g.beginPath(); g.roundRect(-hw, -hh, hw * 2, hh * 2, 5); g.fill(); g.stroke();
    // Team headband
    g.fillStyle = TEAM[b.side] || '#3b82f6';
    g.fillRect(-hw + 1, -hh + 1, hw * 2 - 2, 7);
    // Expressive eyes looking toward the soccer ball!
    const lookX = m.ball ? m.ball.x : (m.target ? m.target.x : W * 0.5);
    const lookY = m.ball ? m.ball.y : (m.target ? m.target.y : FLOOR_Y);
    const dx = lookX - b.x, dy = lookY - b.y;
    const ang = Math.atan2(dy, dx) - b.a;
    const px = Math.cos(ang) * 2.0, py = Math.sin(ang) * 2.0;
    const sg = b.side === 0 ? 1 : -1;
    for (const ex of [sg * 4 - 4, sg * 4 + 4]) {
      g.fillStyle = '#fff'; g.beginPath(); g.arc(ex, 2, 4.2, 0, Math.PI * 2); g.fill();
      g.strokeStyle = '#2b2118'; g.lineWidth = 1.4; g.stroke();
      g.fillStyle = '#181411'; g.beginPath(); g.arc(ex + px, 2 + py, 2.0, 0, Math.PI * 2); g.fill();
    }
    g.restore();
    return;
  }

  const col = b.mat === 'iron' ? '#7b8794' : b.mat === 'rubber' ? '#334155' : '#d8a66e';
  g.fillStyle = col;
  g.strokeStyle = '#231c15'; g.lineWidth = 2.1;
  g.beginPath();
  g.moveTo(b.lv[0][0], b.lv[0][1]);
  for (let i = 1; i < b.lv.length; i++) g.lineTo(b.lv[i][0], b.lv[i][1]);
  g.closePath();
  g.fill(); g.stroke();

  // Rubber cleat stripes / wood highlight
  if (b.mat === 'rubber') {
    g.fillStyle = TEAM[b.side] || '#3b82f6';
    g.globalAlpha = 0.45;
    g.fillRect(-b.hw + 2, -b.hh + 1, b.hw * 2 - 4, 2.5);
    g.globalAlpha = 1;
  } else if (b.mat === 'iron') {
    g.fillStyle = 'rgba(255,255,255,0.22)';
    g.fillRect(-b.hw + 2, -b.hh + 1.5, b.hw * 2 - 4, 3);
  }
  g.restore();
}

function drawJointPin(j) {
  const c = Math.cos(j.A.a), s = Math.sin(j.A.a);
  const wx = j.A.x + j.ax * c - j.ay * s;
  const wy = j.A.y + j.ax * s + j.ay * c;
  g.beginPath();
  g.arc(wx, wy, j.type === 'servo' ? 4.0 : 2.6, 0, Math.PI * 2);
  g.fillStyle = j.type === 'servo' ? '#f5c542' : '#475569';
  g.fill();
  g.strokeStyle = '#231c15'; g.lineWidth = 1.4; g.stroke();
}

function drawBall(ball) {
  // Power-shot motion trail
  for (let i = 0; i < m.ballTrail.length; i++) {
    const tr = m.ballTrail[i];
    if (tr.sp < 180) continue;
    const f = (i + 1) / m.ballTrail.length;
    g.fillStyle = `rgba(255, 240, 140, ${f * 0.28})`;
    g.beginPath(); g.arc(tr.x, tr.y, BALL_R * (0.45 + 0.45 * f), 0, Math.PI * 2); g.fill();
  }

  g.save();
  g.translate(ball.x, ball.y);
  g.rotate(ball.a);
  // Crisp classic soccer ball
  g.fillStyle = '#ffffff';
  g.strokeStyle = '#1e293b'; g.lineWidth = 2.4;
  g.beginPath(); g.arc(0, 0, ball.r, 0, Math.PI * 2); g.fill(); g.stroke();
  // Center pentagon + 5 rim patches so spin is super readable!
  g.fillStyle = '#1e293b';
  g.beginPath();
  for (let i = 0; i < 5; i++) {
    const ang = -Math.PI / 2 + i * (Math.PI * 2 / 5);
    const px = Math.cos(ang) * 6.5, py = Math.sin(ang) * 6.5;
    if (i === 0) g.moveTo(px, py); else g.lineTo(px, py);
  }
  g.closePath(); g.fill();
  for (let i = 0; i < 5; i++) {
    const ang = -Math.PI / 2 + i * (Math.PI * 2 / 5);
    g.beginPath();
    g.arc(Math.cos(ang) * 15.5, Math.sin(ang) * 15.5, 4.2, 0, Math.PI * 2);
    g.fill();
  }
  g.restore();
}

function drawTarget(tg) {
  const pulse = 1 + 0.1 * Math.sin(m.t * 8);
  g.save();
  g.translate(tg.x, tg.y);
  g.scale(pulse, pulse);
  g.fillStyle = 'rgba(251,191,36,0.22)';
  g.beginPath(); g.arc(0, 0, 22, 0, Math.PI * 2); g.fill();
  g.fillStyle = '#fbbf24'; g.strokeStyle = '#78350f'; g.lineWidth = 2.5;
  g.beginPath(); g.arc(0, 0, 14, 0, Math.PI * 2); g.fill(); g.stroke();
  g.fillStyle = '#fef3c7';
  g.beginPath(); g.arc(0, 0, 5, 0, Math.PI * 2); g.fill();
  g.restore();
}

function drawHUD() {
  // Top scoreboard bar
  g.save();
  g.fillStyle = 'rgba(18, 22, 28, 0.80)';
  g.beginPath(); g.roundRect(W * 0.5 - 175, 28, 350, 44, 10); g.fill();
  g.textAlign = 'center';
  if (m.mode === 0) {
    g.font = 'bold 14px system-ui, sans-serif';
    g.fillStyle = '#60a5fa'; g.fillText(m.bots[0].name.toUpperCase(), W * 0.5 - 102, 48);
    g.fillStyle = '#f87171'; g.fillText(m.bots[1].name.toUpperCase(), W * 0.5 + 102, 48);
    g.font = 'bold 24px system-ui, sans-serif';
    g.fillStyle = '#ffffff'; g.fillText(`${m.score[0]}  -  ${m.score[1]}`, W * 0.5, 55);
    g.font = '11px system-ui, sans-serif';
    g.fillStyle = '#cbd5e1';
    const rem = Math.max(0, m.maxT - m.t);
    g.fillText(`${rem.toFixed(1)}s  ·  ${PITCHES[m.pitch].name}`, W * 0.5, 67);
  } else if (m.mode === 2) {
    g.font = 'bold 16px system-ui, sans-serif';
    g.fillStyle = '#fde047'; g.fillText(`${m.bots[0].name}  ·  ${m.score[0]} GOALS`, W * 0.5, 49);
    g.font = '11px system-ui, sans-serif';
    g.fillStyle = '#cbd5e1'; g.fillText(`${m.t.toFixed(1)}s  ·  Click pitch to drop ball`, W * 0.5, 65);
  } else {
    g.font = 'bold 16px system-ui, sans-serif';
    g.fillStyle = '#fde047'; g.fillText(`${m.bots[0].name}  ·  ${m.targetsHit} TARGETS`, W * 0.5, 49);
    g.font = '11px system-ui, sans-serif';
    g.fillStyle = '#cbd5e1'; g.fillText(`${m.t.toFixed(1)}s  ·  Click pitch to place target`, W * 0.5, 65);
  }

  // Name tags above bots
  g.font = 'bold 11px system-ui, sans-serif';
  for (const bot of m.bots) {
    g.fillStyle = TEAM[bot.side];
    g.fillText(bot.name, bot.core.x, bot.core.y - 34);
  }

  // Match-end banner
  if (m.result) {
    g.fillStyle = 'rgba(15, 20, 26, 0.84)';
    g.beginPath(); g.roundRect(W * 0.5 - 180, 120, 360, 64, 12); g.fill();
    g.fillStyle = m.result.winner >= 0 ? TEAM[m.result.winner] : '#fde047';
    g.font = 'bold 22px system-ui, sans-serif';
    g.fillText(m.result.winner >= 0 ? `${m.bots[m.result.winner].name.toUpperCase()} WINS!` : 'FULL-TIME DRAW!', W * 0.5, 149);
    g.fillStyle = '#f1f5f9'; g.font = '13px system-ui, sans-serif';
    g.fillText(m.result.reason, W * 0.5, 171);
  }
  g.restore();
}

function drawFX(dt) {
  for (let i = fx.length - 1; i >= 0; i--) {
    const e = fx[i]; e.t += dt;
    if (e.t >= e.life) { fx.splice(i, 1); continue; }
    const a = 1 - e.t / e.life;
    g.save(); g.globalAlpha = a;
    if (e.k === 'spark' || e.k === 'confetti') {
      e.x += e.vx * dt; e.y += e.vy * dt; e.vy += 320 * dt;
      g.fillStyle = e.col;
      const sz = e.k === 'confetti' ? 5 : 3;
      g.fillRect(e.x - sz * 0.5, e.y - sz * 0.5, sz, sz);
    } else if (e.k === 'ring') {
      e.r += 75 * dt;
      g.strokeStyle = e.col; g.lineWidth = 3 * a;
      g.beginPath(); g.arc(e.x, e.y, e.r, 0, Math.PI * 2); g.stroke();
    } else if (e.k === 'txt') {
      e.y += e.vy * dt;
      g.font = e.big ? `bold 34px ${MARKER}` : `bold 16px ${MARKER}`;
      g.textAlign = 'center';
      g.strokeStyle = '#181411'; g.lineWidth = 4; g.strokeText(e.txt, e.x, e.y);
      g.fillStyle = e.col; g.fillText(e.txt, e.x, e.y);
    }
    g.restore();
  }
}

function draw(dt) {
  g.save();
  g.scale(S, S);
  drawStadium();
  if (m.target && m.mode === 1) drawTarget(m.target);
  for (const bot of m.bots) {
    for (const b of bot.bodies) if (b.shape !== 'core') drawBody(b);
    drawBody(bot.core);
    for (const j of bot.joints) drawJointPin(j);
  }
  if (m.ball) drawBall(m.ball);
  drawFX(dt);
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
            const a0 = rlActs[0] ? rlActs[0](buildObs(m, 0)) : null;
            const a1 = (m.mode === 0 && rlActs[1]) ? rlActs[1](buildObs(m, 1)) : null;
            applyActions(m, a0, a1);
          }
          stepMatch(m);
          eatEvents(m.events);
        }
      }
    }
    draw(paused ? 0 : dt * Math.min(speed, 2));
  }
  requestAnimationFrame(frame);
}

setMode('match');
requestAnimationFrame(frame);
