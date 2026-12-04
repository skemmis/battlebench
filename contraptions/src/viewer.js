// BattleBench Contraptions — Smooth 60 FPS Rough-Papercraft Viewer.
// Zero HP bars: every joint pin, spring, piston, clamp, stress glow, and snap is directly visible!
import { W, H, HZ, DECIDE_EVERY, STAGE_TIERS, JOINT_TYPES, createFight, step, decide, validateBuild, spawnNextCoin, spawnNextCrate } from './sim.js';
import { loadPolicy } from './rlnet.js';
import { WALKERS } from './walkers.js';
import { ROSTER } from './bots.js';

const S = 2, cv = document.getElementById('cv'), g = cv.getContext('2d');
cv.width = W * S; cv.height = H * S;
const $ = id => document.getElementById(id);
const TEAM = ['#3b82f6', '#ef4444'];
const MARKER = "'Marker Felt','Comic Sans MS','Chalkboard SE',cursive";

// Load bundled rough papercraft textures & sprites
const ART = {};
{
  const src = globalThis.__ART || {};
  for (const [k, v] of Object.entries(src)) { const im = new Image(); im.src = v; ART[k] = im; }
}
// Load bundled trained RL neural policies (Stage 1 + Stage 2 per creature!)
const POLICIES = {};
{
  const raw = globalThis.__POLICIES || {};
  for (const [k, w] of Object.entries(raw)) POLICIES[k] = loadPolicy(w);
}

const cam = { x: W / 2, y: H / 2, z: 1 };
let mode = 'coins'; // 'coins' (Stage 1), 'crate' (Stage 2a), or 'sumo' (Stage 2b)
let f = null, bots = null, rlActs = [null, null], fx = [], paused = false, speed = 1, acc = 0, last = 0, hitStop = 0;
let upTicks = 0, totTicks = 0;

// Populate UI dropdowns
WALKERS.forEach((b, i) => {
  const o = document.createElement('option'); o.value = i; o.textContent = `${b.name} (${b.style})`; $('walker').appendChild(o);
  for (const sel of [$('a'), $('b')]) {
    const o2 = document.createElement('option'); o2.value = i; o2.textContent = `${b.name} (${b.style})`; sel.appendChild(o2);
  }
});
STAGE_TIERS.slice(0, 5).forEach(t => {
  const o = document.createElement('option'); o.value = t.id; o.textContent = t.name; $('tier').appendChild(o);
});
$('walker').value = Math.min(3, WALKERS.length - 1); // Scorpion
$('a').value = Math.min(3, WALKERS.length - 1); // Scorpion
$('b').value = Math.min(4, WALKERS.length - 1); // Grappler
$('tier').value = 0;   // Start on Tier 0 · Sumo Table for crisp Stage 3 duel showcase!

function setMode(nextMode) {
  mode = nextMode;
  const isSumo = mode === 'sumo';
  $('modeCoins').classList.toggle('active', mode === 'coins');
  $('modeCrate').classList.toggle('active', mode === 'crate');
  $('modeSumo').classList.toggle('active', isSumo);
  $('walker').classList.toggle('hidden', isSumo);
  $('a').classList.toggle('hidden', !isSumo);
  $('vsLbl').classList.toggle('hidden', !isSumo);
  $('b').classList.toggle('hidden', !isSumo);
  $('swap').classList.toggle('hidden', !isSumo);
  if ($('randMatch')) $('randMatch').classList.toggle('hidden', !isSumo);
  $('go').textContent = isSumo ? 'Fight' : 'Restart';
  $('ideaB').classList.toggle('hidden', !isSumo);
  $('ideaA').className = isSumo ? 'card blue' : 'card gold';
  $('noteBox').innerHTML = mode === 'coins'
    ? '<b>Stage 1 · Coin Course:</b> Smooth muscle-servo walkers trained with an explicit speed bonus to sprint, stay upright, and climb every terrain. <b>Click anywhere in the arena</b> to drop a gold coin!'
    : mode === 'crate'
    ? '<b>Stage 2 · Heavy Crate Push:</b> Built directly on their Stage 1 walking brains—learning to sprint up to a 30 kg Sumo Crate, brace, scoop, or grab it, and shove it off the arena edge. <b>Click anywhere</b> to drop a crate!'
    : '<b>Stage 3 · 1v1 Articulated Combat:</b> Five distinct wheel-free fighters (Strider, Raptor, Beetle, Scorpion, Grappler) trained consecutively from walking → pushing → full weaponized combat with overhead strikes, grappling claws, and breakable enemy limbs!';
  start();
}
globalThis.__setMode = setMode;

function pickPolicy(botName, stageTag = 's1') {
  const fac = stageTag === 's3'
    ? (POLICIES[botName + '_s3'] || POLICIES[botName + '_s2b'] || POLICIES[botName + '_s2a'] || POLICIES[botName] || null)
    : stageTag === 's2a'
    ? (POLICIES[botName + '_s2a'] || POLICIES[botName] || null)
    : (POLICIES[botName] || null);
  return fac ? fac() : null;
}

function start() {
  const tier = +$('tier').value || 0;
  upTicks = 0; totTicks = 0;
  fx = []; acc = 0; hitStop = 0;
  const desc = b => {
    const v = validateBuild(b);
    return `<b>${b.name}</b> (${b.style}) — ${b.idea} <span style="opacity:.75">[${v.parts} parts · ${v.weight} kg]</span>`;
  };
  if (mode === 'coins') {
    const Wk = WALKERS[+$('walker').value] || WALKERS[0];
    const pol = pickPolicy(Wk.name, 's1');
    rlActs = [pol, null];
    bots = [pol ? { ...Wk, name: Wk.name + ' [Stage 1]', program: null } : Wk];
    f = createFight(bots[0], null, +$('seed').value || 7, { tier, coinMode: true, maxT: 999 });
    $('ideaA').innerHTML = desc(Wk);
    return;
  }
  if (mode === 'crate') {
    const Wk = WALKERS[+$('walker').value] || WALKERS[0];
    const pol = pickPolicy(Wk.name, 's2a');
    rlActs = [pol, null];
    bots = [pol ? { ...Wk, name: Wk.name + ' [Stage 2]', program: null } : Wk];
    f = createFight(bots[0], null, +$('seed').value || 7, { tier, crateMode: true, maxT: 999 });
    $('ideaA').innerHTML = desc(Wk);
    return;
  }
  const A = WALKERS[+$('a').value] || WALKERS[0];
  const B = WALKERS[+$('b').value] || WALKERS[1] || WALKERS[0];
  const polA = pickPolicy(A.name, 's3');
  const polB = pickPolicy(B.name, 's3');
  rlActs = [polA, polB];
  bots = [
    polA ? { ...A, name: A.name + ' [S3]', program: null } : A,
    polB ? { ...B, name: B.name + ' [S3]', program: null } : B,
  ];
  f = createFight(bots[0], bots[1], +$('seed').value || 7, { tier });
  $('ideaA').innerHTML = desc(A);
  $('ideaB').innerHTML = desc(B);
}

$('modeCoins').onclick = () => setMode('coins');
$('modeCrate').onclick = () => setMode('crate');
$('modeSumo').onclick = () => setMode('sumo');
$('walker').onchange = start;
$('a').onchange = start;
$('b').onchange = start;
$('go').onclick = start;
$('tier').onchange = start;
$('next').onclick = () => { $('seed').value = (+$('seed').value || 0) + 1; start(); };
$('swap').onclick = () => { const t = $('a').value; $('a').value = $('b').value; $('b').value = t; start(); };
if ($('randMatch')) $('randMatch').onclick = () => {
  const n = WALKERS.length;
  const ia = Math.floor(Math.random() * n);
  let ib = Math.floor(Math.random() * (n - 1));
  if (ib >= ia) ib++;
  $('a').value = ia; $('b').value = ib;
  $('tier').value = Math.floor(Math.random() * 5);
  $('seed').value = Math.floor(Math.random() * 900) + 1;
  start();
};
$('pause').onclick = () => { paused = !paused; $('pause').textContent = paused ? 'Resume' : 'Pause'; };
$('speed').onchange = () => { speed = +$('speed').value; };
cv.addEventListener('click', e => {
  if (!f || (!f.coinMode && !f.crateMode) || f.result) return;
  const rect = cv.getBoundingClientRect();
  const sx = ((e.clientX - rect.left) / rect.width) * W;
  const wx = cam.x + (sx - W / 2) / cam.z;
  if (f.coinMode) {
    spawnNextCoin(f, wx);
    fx.push({ k: 'ring', x: f.coinX, y: f.coinY, col: '#fde047', t: 0, life: 0.4 });
  } else if (f.crateMode) {
    spawnNextCrate(f, wx);
    fx.push({ k: 'ring', x: f.crateBody.x, y: f.crateBody.y, col: '#f97316', t: 0, life: 0.45 });
  }
});

function eatEvents(ev) {
  for (const e of ev) {
    if (e.e === 'coin') {
      const fast = e.dt != null && e.dt < 2.6;
      const lbl = fast ? `+1 COIN! ⚡${e.dt.toFixed(1)}s` : '+1 COIN!';
      fx.push({ k: 'ring', x: e.x, y: e.y, col: fast ? '#fef08a' : '#fde047', t: 0, life: 0.45 });
      fx.push({ k: 'txt', x: e.x, y: e.y - 14, s: lbl, col: fast ? '#fef08a' : '#fde047', t: 0, life: 0.9 });
      for (let i = 0; i < 12; i++) {
        const a = Math.random() * Math.PI * 2, sp = 70 + Math.random() * 140;
        fx.push({ k: 'spark', x: e.x, y: e.y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp - 50, t: 0, life: 0.35 + Math.random() * 0.2 });
      }
    } else if (e.e === 'crate_ko') {
      const lbl = e.dt != null && e.dt < 4.5 ? `CRATE KO! ⚡${e.dt.toFixed(1)}s` : 'CRATE KO!';
      fx.push({ k: 'ring', x: e.x, y: e.y, col: '#fb923c', t: 0, life: 0.55 });
      fx.push({ k: 'txt', x: e.x, y: e.y - 16, s: lbl, col: '#fdba74', t: 0, life: 1.1 });
    } else if (e.e === 'spark') {
      const n = 5 + Math.floor(e.mag * 7);
      for (let i = 0; i < n; i++) {
        const a = Math.random() * Math.PI * 2, sp = 70 + Math.random() * 190 * e.mag;
        fx.push({ k: 'spark', x: e.x, y: e.y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp - 40, t: 0, life: 0.25 + Math.random() * 0.18 });
      }
    } else if (e.e === 'snap') {
      hitStop = 0.045;
      fx.push({ k: 'txt', x: e.x, y: e.y - 10, s: 'SNAP!', col: '#ffdf6b', t: 0, life: 0.75 });
      for (let i = 0; i < 10; i++) {
        const a = Math.random() * Math.PI * 2, sp = 60 + Math.random() * 170;
        fx.push({ k: 'scrap', x: e.x, y: e.y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp - 80, a: Math.random() * 6, w: (Math.random() - .5) * 16, col: i % 2 ? '#d6b07c' : '#8a8d94', t: 0, life: 0.9 });
      }
    } else if (e.e === 'grab') {
      fx.push({ k: 'txt', x: e.x, y: e.y - 10, s: 'CLAMP!', col: '#ffe07d', t: 0, life: 0.5 });
    } else if (e.e === 'release') {
      fx.push({ k: 'ring', x: e.x, y: e.y, col: '#fff', t: 0, life: 0.28 });
    } else if (e.e === 'splash') {
      fx.push({ k: 'txt', x: e.x, y: e.y - 16, s: 'SPLOOSH!', col: '#a8ff78', t: 0, life: 1.3 });
    } else if (e.e === 'ko') {
      fx.push({ k: 'txt', x: e.x, y: e.y - 18, s: 'COUNTED OUT!', col: '#ff9070', t: 0, life: 1.4 });
    }
  }
}

function toWorld(b, lx, ly) {
  const c = Math.cos(b.a), s = Math.sin(b.a);
  return [b.x + lx * c - ly * s, b.y + lx * s + ly * c];
}

// ----- Handmade Craft-Table Drawing -----
function drawStage() {
  for (const s of f.stage) {
    g.save(); g.translate(s.x, s.y); g.rotate(s.a);
    const hw = s.hw, hh = s.hh;
    // Soft cardboard drop shadow
    g.fillStyle = 'rgba(25,18,10,.25)'; g.fillRect(-hw + 3, -hh + 4, hw * 2, hh * 2);
    // Corrugated cardboard fill
    g.save();
    g.beginPath(); g.roundRect(-hw, -hh, hw * 2, hh * 2, 4); g.clip();
    if (ART.cardboard && ART.cardboard.complete) {
      const pat = g.createPattern(ART.cardboard, 'repeat');
      g.fillStyle = pat || '#b99363';
    } else g.fillStyle = '#b99363';
    g.fillRect(-hw, -hh, hw * 2, hh * 2);
    // Torn green construction-paper top strip!
    g.fillStyle = '#5da855'; g.fillRect(-hw, -hh, hw * 2, 7);
    g.fillStyle = '#7ec972'; g.fillRect(-hw, -hh + 6, hw * 2, 2);
    g.restore();
    // Hand-inked outline
    g.strokeStyle = '#4e3720'; g.lineWidth = 1.6;
    g.beginPath(); g.roundRect(-hw, -hh, hw * 2, hh * 2, 4); g.stroke();
    // Tape strips on corners
    g.fillStyle = 'rgba(235,222,190,.75)';
    g.fillRect(-hw + 6, -hh - 2, 16, 6);
    g.fillRect(hw - 22, -hh - 2, 16, 6);
    g.restore();
  }
}

function drawBody(b) {
  g.save(); g.translate(b.x, b.y); g.rotate(b.a);
  if (b.detached) g.globalAlpha = 0.85;
  g.shadowColor = 'rgba(25,16,8,.34)'; g.shadowBlur = 4; g.shadowOffsetX = 1.5; g.shadowOffsetY = 2.5;

  if (b.kind === 'plank') {
    const hw = b.hw, hh = b.hh;
    g.save();
    g.beginPath(); g.roundRect(-hw, -hh, hw * 2, hh * 2, 4); g.clip();
    if (ART.cardboard && ART.cardboard.complete) {
      g.fillStyle = g.createPattern(ART.cardboard, 'repeat') || '#b99363';
    } else g.fillStyle = '#b99363';
    g.fillRect(-hw, -hh, hw * 2, hh * 2);
    g.fillStyle = '#5da855'; g.fillRect(-hw, -hh, hw * 2, 6);
    g.fillStyle = '#7ec972'; g.fillRect(-hw, -hh + 5, hw * 2, 2);
    g.restore();
    g.shadowColor = 'transparent';
    g.strokeStyle = '#4e3720'; g.lineWidth = 1.6;
    g.beginPath(); g.roundRect(-hw, -hh, hw * 2, hh * 2, 4); g.stroke();
    g.fillStyle = 'rgba(235,222,190,.75)';
    g.fillRect(-hw + 8, -hh - 2, 16, 6); g.fillRect(hw - 24, -hh - 2, 16, 6);
    g.restore(); return;
  }

  if (b.kind === 'boulder') {
    if (ART.p_boulder && ART.p_boulder.complete) {
      g.drawImage(ART.p_boulder, -b.r * 1.1, -b.r * 1.1, b.r * 2.2, b.r * 2.2);
    } else {
      g.fillStyle = '#8b8f94'; g.beginPath(); g.arc(0, 0, b.r, 0, 7); g.fill();
    }
    g.restore(); return;
  }

  if (b.kind === 'crate') {
    // Heavy iron-banded wooden Sumo Crate!
    const hw = b.hw, hh = b.hh;
    g.fillStyle = '#c48f54';
    g.beginPath(); g.roundRect(-hw, -hh, hw * 2, hh * 2, 4); g.fill();
    g.shadowColor = 'transparent';
    g.strokeStyle = '#7c4d1e'; g.lineWidth = 2;
    g.beginPath();
    g.moveTo(-hw + 4, -hh + 4); g.lineTo(hw - 4, hh - 4);
    g.moveTo(hw - 4, -hh + 4); g.lineTo(-hw + 4, hh - 4);
    g.stroke();
    // Red sumo target band + steel frame border
    g.fillStyle = 'rgba(239,68,68,.82)';
    g.fillRect(-hw + 2, -5, hw * 2 - 4, 10);
    g.fillStyle = '#fef3c7'; g.font = 'bold 8.5px sans-serif'; g.textAlign = 'center';
    g.fillText('30 KG', 0, 3);
    g.strokeStyle = '#374151'; g.lineWidth = 3.2;
    g.beginPath(); g.roundRect(-hw, -hh, hw * 2, hh * 2, 4); g.stroke();
    g.restore(); return;
  }

  if (b.shape === 'core') {
    if (b.side === 1) g.scale(-1, 1);
    if (ART.p_core && ART.p_core.complete) {
      g.drawImage(ART.p_core, -b.hw * 1.12, -b.hh * 1.12, b.hw * 2.24, b.hh * 2.24);
    } else {
      g.fillStyle = '#c89e6c'; g.fillRect(-b.hw, -b.hh, b.hw * 2, b.hh * 2);
    }
    // Team masking-tape headband across top of cardboard core
    g.shadowColor = 'transparent';
    g.fillStyle = TEAM[b.side]; g.globalAlpha = 0.9;
    g.fillRect(-b.hw, -b.hh - 2, b.hw * 2, 5.5);
    g.restore(); return;
  }

  if (b.shape === 'clamp') {
    // Homemade wooden clothespin / gripping jaws
    const open = b.clampOn ? 0.14 : 0.45;
    g.fillStyle = b.clampedJoint && !b.clampedJoint.broken ? '#f5c542' : '#d8b27c';
    g.strokeStyle = '#4a331c'; g.lineWidth = 1.3;
    const sg = b.flipX ? -1 : 1;
    g.save(); g.rotate(-sg * open);
    g.beginPath(); g.roundRect(-8, -7, 20, 6, 2); g.fill(); g.stroke();
    g.restore();
    g.save(); g.rotate(sg * open);
    g.beginPath(); g.roundRect(-8, 1, 20, 6, 2); g.fill(); g.stroke();
    g.restore();
    g.shadowColor = 'transparent';
    g.fillStyle = b.clampOn ? '#ef4444' : '#7a6c5d';
    g.beginPath(); g.arc(0, 0, 3.8, 0, 7); g.fill();
    g.restore(); return;
  }

  if (b.shape === 'wedge') {
    const vs = b.lv;
    g.beginPath(); g.moveTo(vs[0][0], vs[0][1]); g.lineTo(vs[1][0], vs[1][1]); g.lineTo(vs[2][0], vs[2][1]); g.closePath();
    g.fillStyle = b.mat === 'iron' ? '#3d4147' : b.mat === 'rubber' ? '#2c2d31' : '#c99c66';
    g.fill();
    g.shadowColor = 'transparent';
    g.save(); g.clip();
    g.fillStyle = b.mat === 'iron' ? 'rgba(198,205,214,.62)' : 'rgba(236,222,190,.65)';
    g.fillRect(-b.hw * 0.35, -b.hh, b.hw * 0.38, b.hh * 2);
    g.restore();
    g.strokeStyle = '#261c12'; g.lineWidth = 1.5; g.stroke();
    g.restore(); return;
  }

  // Beam or Block: popsicle wood, duct-taped iron brick, or grippy treaded rubber pad!
  const hw = b.hw, hh = b.hh;
  const rad = b.shape === 'beam' ? Math.min(hw, hh) * 0.85 : 3;
  g.beginPath(); g.roundRect(-hw, -hh, hw * 2, hh * 2, rad);
  if (b.mat === 'iron') {
    g.fillStyle = '#36393f'; g.fill();
    g.shadowColor = 'transparent';
    g.save(); g.clip();
    g.fillStyle = 'rgba(200,208,218,.78)';
    if (hw >= hh) {
      g.fillRect(-hw * 0.6, -hh, Math.max(6, hw * 0.28), hh * 2);
      g.fillRect(hw * 0.32, -hh, Math.max(6, hw * 0.28), hh * 2);
    } else {
      g.fillRect(-hw, -hh * 0.55, hw * 2, Math.max(6, hh * 0.26));
      g.fillRect(-hw, hh * 0.3, hw * 2, Math.max(6, hh * 0.26));
    }
    g.restore();
    g.strokeStyle = '#1f2126'; g.lineWidth = 1.4; g.stroke();
  } else if (b.mat === 'rubber') {
    // High-grip rubber sneaker pad with tan tread ridges!
    g.fillStyle = '#27292e'; g.fill();
    g.shadowColor = 'transparent';
    g.strokeStyle = '#d9a441'; g.lineWidth = 1.3;
    g.beginPath();
    for (let x = -hw + 4; x <= hw - 4; x += 5) { g.moveTo(x, hh - 3.5); g.lineTo(x + 2, hh); }
    g.stroke();
    g.strokeStyle = '#525660'; g.lineWidth = 1.3;
    g.beginPath(); g.roundRect(-hw, -hh, hw * 2, hh * 2, rad); g.stroke();
  } else {
    g.fillStyle = '#dfb983'; g.fill();
    g.shadowColor = 'transparent';
    g.strokeStyle = 'rgba(135,92,48,.4)'; g.lineWidth = 0.8;
    g.beginPath();
    if (hw >= hh) { g.moveTo(-hw + 4, -hh * 0.25); g.lineTo(hw - 4, -hh * 0.25); g.moveTo(-hw + 6, hh * 0.3); g.lineTo(hw - 6, hh * 0.3); }
    else { g.moveTo(-hw * 0.25, -hh + 4); g.lineTo(-hw * 0.25, hh - 4); g.moveTo(hw * 0.3, -hh + 6); g.lineTo(hw * 0.3, hh - 6); }
    g.stroke();
    g.strokeStyle = '#6c4924'; g.lineWidth = 1.3;
    g.beginPath(); g.roundRect(-hw, -hh, hw * 2, hh * 2, rad); g.stroke();
  }
  g.restore();
}

function drawJoint(j) {
  if (j.broken) return;
  const [ax, ay] = toWorld(j.A, j.ax, j.ay);
  const [bx, by] = toWorld(j.B, j.bx, j.by);
  const wear = Math.min(1, j.wear || 0);
  const hot = Math.min(1, Math.max(wear, (j.stress || 0) * 0.7));

  if (j.type === 'piston') {
    // Telescoping foil rod between A anchor and B anchor
    g.save();
    g.strokeStyle = '#b9c2cc'; g.lineWidth = 5; g.lineCap = 'round';
    g.beginPath(); g.moveTo(ax, ay); g.lineTo(bx, by); g.stroke();
    g.strokeStyle = '#4e555e'; g.lineWidth = 1.2;
    g.beginPath(); g.moveTo(ax, ay); g.lineTo(bx, by); g.stroke();
    // Cardboard sleeve at base
    const mx = ax + (bx - ax) * 0.45, my = ay + (by - ay) * 0.45;
    g.strokeStyle = wear > 0.25 ? `rgb(${210 + wear * 45},${150 - wear * 110},${70 - wear * 50})` : '#a87d4b';
    g.lineWidth = 8.5; g.beginPath(); g.moveTo(ax, ay); g.lineTo(mx, my); g.stroke();
    g.restore();
    return;
  }

  if (j.type === 'clamp') {
    // Glowing golden tape-latch line when holding target
    g.save();
    g.strokeStyle = 'rgba(255,215,90,.85)'; g.lineWidth = 3; g.setLineDash([4, 3]);
    g.beginPath(); g.moveTo(ax, ay); g.lineTo(bx, by); g.stroke();
    g.restore();
    return;
  }

  if (j.type === 'spring') {
    // Stretched rubber-band coil ring around the brass brad!
    g.save(); g.translate(ax, ay);
    g.strokeStyle = '#e05a47'; g.lineWidth = 2.4;
    g.beginPath(); g.arc(0, 0, 7.2, 0, Math.PI * 2); g.stroke();
    g.strokeStyle = '#f2b84b'; g.lineWidth = 1.6;
    g.beginPath(); g.arc(0, 0, 5.2, 0, Math.PI * 1.5); g.stroke();
    g.restore();
  }

  // Brass brad pin (hinge/spring) or masking-tape tack (fixed)
  g.save(); g.translate(ax, ay);
  if (hot > 0.35) {
    // Visible stress warning glow right before a joint snaps!
    g.fillStyle = `rgba(255,${Math.round(140 * (1 - hot))},30,${0.25 + hot * 0.55})`;
    g.beginPath(); g.arc(0, 0, 7 + hot * 5, 0, Math.PI * 2); g.fill();
  }
  if (j.type === 'fixed') {
    // Small masking tape cross over welded joint
    g.rotate(j.A.a + 0.4);
    g.fillStyle = wear > 0.3 ? '#f59e0b' : 'rgba(235,222,190,.85)';
    g.fillRect(-5, -2.2, 10, 4.4);
  } else {
    // Shiny brass paper-fastener brad!
    g.fillStyle = wear > 0.3 ? `rgb(255,${Math.round(190 * (1 - wear))},40)` : '#e4b84d';
    g.strokeStyle = '#6e4e12'; g.lineWidth = 1.2;
    g.beginPath(); g.arc(0, 0, 4.2, 0, Math.PI * 2); g.fill(); g.stroke();
    g.rotate(j.B.a);
    g.strokeStyle = '#7a5614'; g.lineWidth = 1;
    g.beginPath(); g.moveTo(-2.8, 0); g.lineTo(2.8, 0); g.stroke();
  }
  g.restore();
}

function draw(dt) {
  g.setTransform(S, 0, 0, S, 0, 0);
  // Crayon sky backdrop
  if (ART.sky && ART.sky.complete) g.drawImage(ART.sky, 0, 0, W, H);
  else { const sky = g.createLinearGradient(0, 0, 0, H); sky.addColorStop(0, '#8fd3ff'); sky.addColorStop(1, '#ffe9c4'); g.fillStyle = sky; g.fillRect(0, 0, W, H); }

  // Smooth follow camera
  {
    const live = f.bots.filter(b => b.alive).map(b => b.core);
    let tz = 1, tx = W / 2, ty = H / 2 + 12;
    if ($('zoom').checked && live.length) {
      const xs = live.map(c => c.x), ys = live.map(c => c.y);
      const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
      tz = Math.max(0.95, Math.min(1.65, W / (x1 - x0 + 300), H / (y1 - y0 + 230)));
      tx = (x0 + x1) / 2; ty = (y0 + y1) / 2 - 6;
    }
    cam.z += (tz - cam.z) * 0.08;
    cam.x += (tx - cam.x) * 0.10;
    cam.y += (ty - cam.y) * 0.10;
    g.setTransform(S * cam.z, 0, 0, S * cam.z, S * (W / 2 - cam.x * cam.z), S * (H / 2 - cam.y * cam.z));
  }

  drawStage();

  // Draw pistons & clamps behind bodies, then bodies (core on top), then brass brad pins on top!
  for (const j of f.joints) if (j.type === 'piston' || j.type === 'clamp') drawJoint(j);
  const sorted = [...f.bodies].sort((a, b) => (a.shape === 'core' ? 2 : a.shape === 'wheel' ? 1 : 0) - (b.shape === 'core' ? 2 : b.shape === 'wheel' ? 1 : 0));
  for (const b of sorted) drawBody(b);
  for (const j of f.joints) if (j.type !== 'piston' && j.type !== 'clamp') drawJoint(j);

  // Stage 1 Target Gold Coin (glowing spinning coin with pulsing ring!)
  if (f.coinMode) {
    const cx = f.coinX, cy = f.coinY + Math.sin(f.t * 4.2) * 3.5;
    const pulse = 1 + 0.14 * Math.sin(f.t * 5.0);
    g.save();
    g.strokeStyle = 'rgba(253, 224, 71, 0.55)'; g.lineWidth = 2.5;
    g.beginPath(); g.arc(cx, cy, 18 * pulse, 0, Math.PI * 2); g.stroke();
    const spinW = Math.max(4, Math.abs(Math.cos(f.t * 3.2)) * 12);
    g.fillStyle = '#f59e0b';
    g.beginPath(); g.ellipse(cx, cy, spinW + 1.5, 13, 0, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#fde047';
    g.beginPath(); g.ellipse(cx, cy, spinW, 11.5, 0, 0, Math.PI * 2); g.fill();
    g.strokeStyle = '#92400e'; g.lineWidth = 1.6;
    g.beginPath(); g.ellipse(cx, cy, spinW + 1.5, 13, 0, 0, Math.PI * 2); g.stroke();
    if (spinW > 6) {
      g.fillStyle = '#b45309'; g.font = 'bold 11px sans-serif'; g.textAlign = 'center';
      g.fillText('★', cx, cy + 4);
    }
    g.restore();
  }

  // Bot name tags + live 8-second Immobilization Countdown Ring right over a stuck Core!
  for (const bot of f.bots) {
    if (!bot.alive) continue;
    const c = bot.core;
    g.fillStyle = TEAM[bot.side]; g.font = 'bold 11px sans-serif'; g.textAlign = 'center';
    g.fillText(bot.name, c.x, c.y - 44);
    if (!f.coinMode && bot.stillT > 1.5) {
      const frac = Math.min(1, bot.stillT / 8.0);
      g.strokeStyle = 'rgba(0,0,0,.45)'; g.lineWidth = 4;
      g.beginPath(); g.arc(c.x, c.y, 26, 0, Math.PI * 2); g.stroke();
      g.strokeStyle = frac > 0.7 ? '#ff4d4d' : '#facc15'; g.lineWidth = 4;
      g.beginPath(); g.arc(c.x, c.y, 26, -Math.PI / 2, -Math.PI / 2 + frac * Math.PI * 2); g.stroke();
      g.fillStyle = '#fff'; g.strokeStyle = '#111'; g.lineWidth = 2.5; g.font = 'bold 11px sans-serif';
      const rem = Math.max(0, 8 - bot.stillT).toFixed(1) + 's';
      g.strokeText(rem, c.x, c.y - 30); g.fillText(rem, c.x, c.y - 30);
    }
  }

  // Rising green goo
  g.fillStyle = 'rgba(92,214,58,.90)';
  g.beginPath(); g.moveTo(-200, H + 200);
  for (let x = -200; x <= W + 200; x += 14) g.lineTo(x, f.gooY + Math.sin(x * 0.04 + f.t * 3.4) * 2.2);
  g.lineTo(W + 200, H + 200); g.closePath();
  if (ART.goo && ART.goo.complete) {
    g.save(); g.clip(); g.globalAlpha = 0.92;
    for (let y = f.gooY - 4, r = 0; y < H + 120; y += 54, r++) {
      g.drawImage(ART.goo, -200, y, W + 400, 56);
    }
    g.restore();
  } else g.fill();

  // Visual impact FX (sparks, flying scraps, SNAP! & COIN! callouts)
  const keep = [];
  for (const e of fx) {
    e.t += dt; const u = e.t / e.life; if (u >= 1) continue; keep.push(e);
    g.globalAlpha = 1 - u;
    if (e.k === 'spark') {
      e.x += e.vx * dt; e.y += e.vy * dt; e.vy += 280 * dt;
      g.strokeStyle = '#fff394'; g.lineWidth = 2;
      g.beginPath(); g.moveTo(e.x, e.y); g.lineTo(e.x - e.vx * 0.025, e.y - e.vy * 0.025); g.stroke();
    } else if (e.k === 'scrap') {
      e.x += e.vx * dt; e.y += e.vy * dt; e.vy += 380 * dt; e.a += e.w * dt;
      g.save(); g.translate(e.x, e.y); g.rotate(e.a);
      g.fillStyle = e.col; g.fillRect(-5, -2.5, 10, 5);
      g.restore();
    } else if (e.k === 'ring') {
      g.strokeStyle = e.col; g.lineWidth = 2; g.beginPath(); g.arc(e.x, e.y, 10 + u * 26, 0, Math.PI * 2); g.stroke();
    } else if (e.k === 'txt') {
      g.font = 'bold 14px ' + MARKER; g.textAlign = 'center';
      g.strokeStyle = '#1b140d'; g.lineWidth = 3; g.strokeText(e.s, e.x, e.y - u * 18);
      g.fillStyle = e.col || '#fff'; g.fillText(e.s, e.x, e.y - u * 18);
    }
    g.globalAlpha = 1;
  }
  fx = keep;

  // Clean HUD
  g.setTransform(S, 0, 0, S, 0, 0);
  if (f.coinMode || f.crateMode) {
    const bot = f.bots[0];
    const snapped = bot.joints.filter(j => j.broken).length;
    const upPct = totTicks > 0 ? Math.round(100 * upTicks / totTicks) : 100;
    const accent = f.crateMode ? '#f97316' : '#f59e0b';
    const titleCol = f.crateMode ? '#fdba74' : '#fde047';
    const scoreLbl = f.crateMode ? `${f.coins} Crates KO` : `★ ${f.coins} Coins`;
    g.fillStyle = 'rgba(20,16,12,.68)'; g.beginPath(); g.roundRect(14, 10, 260, 38, 6); g.fill();
    g.fillStyle = accent; g.fillRect(14, 10, 5, 38);
    g.fillStyle = titleCol; g.font = 'bold 13px sans-serif'; g.textAlign = 'left';
    g.fillText(`${bot.name}  ·  ${scoreLbl}`, 26, 25);
    g.fillStyle = '#ddd3c5'; g.font = '10.5px sans-serif';
    g.fillText(`upright ${upPct}% · snapped ${snapped}${f.tier === 2 && f.reachedTopStep ? ' · top step ✓' : ''}`, 26, 41);

    g.fillStyle = 'rgba(20,16,12,.58)'; g.beginPath(); g.roundRect(W - 216, 10, 202, 30, 6); g.fill();
    g.fillStyle = titleCol; g.font = 'bold 11px sans-serif'; g.textAlign = 'center';
    g.fillText(f.crateMode ? 'Click arena to drop crate' : 'Click arena to place coin', W - 115, 29);
  } else {
    f.bots.forEach((bot, s) => {
      const x = s ? W - 215 : 14;
      const intactM = bot.bodies.filter(p => !p.detached).reduce((acc, p) => acc + p.m, 0);
      const intactPct = Math.round(100 * intactM / bot.initMass);
      const snapped = bot.joints.filter(j => j.broken).length;
      g.fillStyle = 'rgba(20,16,12,.58)'; g.beginPath(); g.roundRect(x, 10, 200, 34, 6); g.fill();
      g.fillStyle = TEAM[s]; g.fillRect(x, 10, 5, 34);
      g.fillStyle = '#fff'; g.font = 'bold 12px sans-serif'; g.textAlign = 'left';
      g.fillText(bot.name, x + 12, 24);
      g.fillStyle = '#ddd3c5'; g.font = '10px sans-serif';
      g.fillText(`intact ${intactPct}% · snapped ${snapped} · ${Math.round(bot.initMass)} kg`, x + 12, 38);
    });
  }
  g.textAlign = 'center'; g.fillStyle = '#1c2430'; g.font = 'bold 13px sans-serif';
  g.fillText(`${f.t.toFixed(1)}s`, W / 2, 24);
  g.font = '10px sans-serif';
  g.fillText(STAGE_TIERS[f.tier].name + (!f.coinMode && !f.crateMode && f.t > f.floodAt ? '  ·  GOO RISING!' : ''), W / 2, 38);

  if (f.result) {
    const r = f.result, wn = r.winner < 0 ? null : f.bots[r.winner];
    g.fillStyle = 'rgba(20,16,12,.74)'; g.beginPath(); g.roundRect(W / 2 - 175, 84, 350, 58, 10); g.fill();
    g.fillStyle = (f.coinMode || f.crateMode) ? '#fde047' : (wn ? TEAM[r.winner] : '#fff'); g.font = 'bold 20px sans-serif';
    g.fillText(
      f.coinMode ? (r.winner < 0 ? 'FELL INTO GOO' : `${r.coins} COINS COLLECTED!`)
      : f.crateMode ? (r.winner < 0 ? 'FELL INTO GOO' : `${r.coins} CRATES KNOCKED OFF!`)
      : (wn ? wn.name.toUpperCase() + ' WINS!' : 'DOUBLE KNOCKOUT'),
      W / 2, 110
    );
    g.fillStyle = '#f3ede2'; g.font = '12px sans-serif';
    g.fillText(`${r.reason} at ${r.t.toFixed(1)}s`, W / 2, 130);
  }
}

function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000 || 0); last = now;
  if (f) {
    if (hitStop > 0) {
      hitStop -= dt;
    } else if (!paused) {
      acc += dt * speed * HZ; let n = 0;
      while (acc >= 1 && n < 20) {
        acc -= 1; n++;
        if (!f.result) {
          if (f.tick % DECIDE_EVERY === 0) {
            decide(f, bots);
            if (rlActs[0]) f.bots[0].act = rlActs[0](f, 0);
            if (rlActs[1]) f.bots[1].act = rlActs[1](f, 1);
          }
          step(f); eatEvents(f.events);
          if ((f.coinMode || f.crateMode) && f.bots[0].alive) {
            totTicks++;
            if (Math.abs(f.bots[0].core.a) < 0.65) upTicks++;
          }
        }
      }
    }
    draw(paused ? 0 : dt * Math.min(speed, 2));
  }
  requestAnimationFrame(frame);
}

setMode('sumo');
requestAnimationFrame(frame);
