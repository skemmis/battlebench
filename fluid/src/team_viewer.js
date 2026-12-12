// BattleBench Fluid Team v2 — 60 FPS Interactive 3v3 / 5v5 Microscope Viewer!
// Visualizes armored pincers / whip-tails / bumper-shields, tactile impact sparks,
// limited local vision rings, whole-dish long-range bioluminescent light beams, and fuel pads!
import {
  TW, TH, TMARGIN, TBEVEL, TGOAL_HALF_H, TORB_R, TVISION_R, TLIGHT_THRESH, THZ, TDECIDE_EVERY,
  CORTEX_ACT_DIM, CORTEX_V4_ACT_DIM, MODE_DRILL_1V0,
  createTeamMatch, stepTeamDecision, stepTeamDish,
} from './team_sim.js';
import { loadLocalPolicy } from './localnet.js';
import { loadHeadCortex } from './cortex.js';
import { ORGANISMS } from './organisms.js';

const cv = document.getElementById('cv');
const g = cv.getContext('2d');
cv.width = TW; cv.height = TH;
const $ = id => document.getElementById(id);

const TEAM_COL = ['#38bdf8', '#fb7185'];
const ARMOR_COL = ['#bae6fd', '#fecdd3'];
const FALLBACK_PROP = {
  Mantis: 'Flatworm', Thresher: 'Flatworm', Bulwark: 'Flatworm',
  Barracuda: 'Jellyfish', Kraken: 'Jellyfish', Aegis: 'Jellyfish',
  Moray: 'Serpent', Mako: 'Serpent', Corsair: 'Trident',
};

const LOCAL_POLICIES = {};
{
  const raw = globalThis.__LOCAL_POLICIES || {};
  for (const [k, w] of Object.entries(raw)) LOCAL_POLICIES[k] = loadLocalPolicy(w);
}
const RAW_CHAMP_CORTEX = globalThis.__TEAM_CORTEX || null;
const RAW_BASE_CORTEX = globalThis.__BASELINE_CORTEX || RAW_CHAMP_CORTEX;
const CORTEX_FACTORY = RAW_CHAMP_CORTEX ? loadHeadCortex(RAW_CHAMP_CORTEX) : null;
const BASELINE_FACTORY = RAW_BASE_CORTEX ? loadHeadCortex(RAW_BASE_CORTEX) : CORTEX_FACTORY;

function detectCortexProtocol(rawJson, net) {
  if (net && (net.version === 4 || net.actDim === 11 || net.obsDim === 76)) return 'v4';
  if (rawJson && (rawJson.version === 4 || rawJson.v === 4 || rawJson.act_dim === 11 || rawJson.obs_dim === 76)) return 'v4';
  return 'v2';
}

const MIRROR_CHAMP_PRESETS = new Set([
  'champ_mirror', 'moray', 'corsair', 'trident', 'kraken', 'barracuda', 'manta',
]);
const BASELINE_BOTH_PRESETS = new Set(['specialists', 'clash']);

function getTeamBrainKinds(preset) {
  const blueKind = BASELINE_BOTH_PRESETS.has(preset) ? 'baseline' : 'champion';
  const redKind = MIRROR_CHAMP_PRESETS.has(preset) ? 'champion' : 'baseline';
  return [blueKind, redKind];
}

function pickLocalFactory(agName, protocol) {
  const fb = FALLBACK_PROP[agName] || 'Paramecium';
  if (protocol === 'v4') {
    return LOCAL_POLICIES[agName + '_s1_v2']
      || LOCAL_POLICIES[fb + '_s1_v2']
      || LOCAL_POLICIES[agName + '_s1']
      || LOCAL_POLICIES[fb + '_s1']
      || null;
  }
  return LOCAL_POLICIES[agName + '_s1'] || LOCAL_POLICIES[fb + '_s1'] || null;
}

const MOTES = Array.from({ length: 85 }, (_, i) => ({
  x: (i * 151.7) % TW, y: (i * 97.3) % TH,
  r: 1 + (i % 3) * 0.65, ph: i * 0.7, sp: 0.35 + (i % 5) * 0.11,
}));

let m = null, cortexNets = [], localNets = [];
let currentPreset = 'champ_vs_spec';
let blueBrainKind = 'champion';
let redBrainKind = 'baseline';
let wakes = [], fx = [], lightRings = [];
let paused = false, speed = 1, acc = 0, last = 0;
let showWaves = true, showLights = true, showFuel = true, showVision = false;

function buildSquadIds(nPerTeam, preset) {
  // 0=Paramecium, 1=Serpent, 2=Flatworm, 3=Jellyfish, 4=Mantis, 5=Thresher, 6=Bulwark
  // 7=Viper, 8=Hammerhead, 9=Scorpion, 10=Squid, 11=Manta, 12=Trident, 13=Barracuda, 14=Kraken, 15=Aegis
  // 16=Moray, 17=Mako, 18=Corsair
  const pick = (arr) => Array.from({ length: nPerTeam }, (_, i) => arr[i % arr.length]);
  if (preset === 'champ_vs_spec') return [...pick([16, 18, 12, 16, 18]), ...pick([5, 4, 6, 5, 4])];
  if (preset === 'champ_vs_swim') return [...pick([16, 18, 12, 16, 18]), ...pick([1, 0, 3, 2, 1])];
  if (preset === 'champ_mirror')  return [...pick([16, 18, 12, 16, 18]), ...pick([16, 18, 12, 16, 18])];
  if (preset === 'apex_heavy')    return [...pick([16, 16, 18, 12, 14]), ...pick([5, 4, 6, 1, 3])];
  if (preset === 'specialists')   return [...pick([5, 4, 6, 1, 0]), ...pick([5, 4, 6, 1, 0])];
  if (preset === 'clash')         return [...pick([5, 4, 6, 5, 4]), ...pick([1, 0, 3, 2, 1])];
  if (preset === 'moray')         return Array(nPerTeam * 2).fill(16);
  if (preset === 'corsair')       return Array(nPerTeam * 2).fill(18);
  if (preset === 'trident')       return Array(nPerTeam * 2).fill(12);
  if (preset === 'kraken')        return Array(nPerTeam * 2).fill(14);
  if (preset === 'barracuda')     return Array(nPerTeam * 2).fill(13);
  if (preset === 'manta')         return Array(nPerTeam * 2).fill(11);
  return [...pick([16, 18, 12, 16, 18]), ...pick([5, 4, 6, 1, 3])];
}

function initNets(preset = currentPreset) {
  currentPreset = preset || 'champ_vs_spec';
  const [bKind, rKind] = getTeamBrainKinds(currentPreset);
  blueBrainKind = bKind;
  redBrainKind = rKind;

  cortexNets = m.agents.map(ag => {
    const kind = ag.team === 0 ? blueBrainKind : redBrainKind;
    const fac = kind === 'baseline' ? BASELINE_FACTORY : CORTEX_FACTORY;
    const raw = kind === 'baseline' ? RAW_BASE_CORTEX : RAW_CHAMP_CORTEX;
    if (fac) return fac();
    const dim = detectCortexProtocol(raw, null) === 'v4' ? CORTEX_V4_ACT_DIM : CORTEX_ACT_DIM;
    return { reset() {}, step() { return new Float32Array(dim); } };
  });

  const blueNet = cortexNets.find((_, i) => m.agents[i].team === 0) || null;
  const redNet = cortexNets.find((_, i) => m.agents[i].team === 1) || null;
  const blueRaw = blueBrainKind === 'baseline' ? RAW_BASE_CORTEX : RAW_CHAMP_CORTEX;
  const redRaw = redBrainKind === 'baseline' ? RAW_BASE_CORTEX : RAW_CHAMP_CORTEX;
  m.protocols = [
    detectCortexProtocol(blueRaw, blueNet),
    detectCortexProtocol(redRaw, redNet),
  ];
  for (const ag of m.agents) ag.protocol = m.protocols[ag.team];

  localNets = m.agents.map(ag => {
    const fac = pickLocalFactory(ag.name, ag.protocol);
    return fac ? fac(ag.topo) : { reset() {}, step() { return new Float32Array(28); } };
  });
}

function start(opts = {}) {
  const domSize = $('modeSize') ? +$('modeSize').value : 2;
  const domPreset = $('preset') ? $('preset').value : 'champ_vs_spec';
  const domSeed = $('seed') ? +$('seed').value : 7;
  const nPerTeam = opts.size != null ? +opts.size : (domSize || 2);
  const preset = opts.preset != null ? String(opts.preset) : (domPreset || 'champ_vs_spec');
  const seed = opts.seed != null ? +opts.seed : (domSeed || 7);
  wakes = []; fx = []; lightRings = []; acc = 0;

  const isDrill1v0 = opts.mode === MODE_DRILL_1V0;
  const squadIds = isDrill1v0
    ? buildSquadIds(1, preset).slice(0, 1)
    : buildSquadIds(nPerTeam, preset);
  const [bKind, rKind] = getTeamBrainKinds(preset);
  const initProtos = [
    detectCortexProtocol(bKind === 'baseline' ? RAW_BASE_CORTEX : RAW_CHAMP_CORTEX, null),
    detectCortexProtocol(rKind === 'baseline' ? RAW_BASE_CORTEX : RAW_CHAMP_CORTEX, null),
  ];
  const matchOpts = { ...opts, protocols: opts.protocols ?? opts.teamProto ?? initProtos };
  m = createTeamMatch(ORGANISMS, squadIds, isDrill1v0 ? 1 : nPerTeam, seed, matchOpts);
  initNets(preset);

  const bNames = m.agents.filter(a => a.team === 0).map(a => a.name).join(' · ');
  const rNames = m.agents.filter(a => a.team === 1).map(a => a.name).join(' · ');
  const bTag = blueBrainKind === 'baseline' ? 'Baseline v2' : (m.protocols[0] === 'v4' ? 'Champion v4' : 'Apex Evolved');
  const rTag = redBrainKind === 'baseline' ? 'Baseline v2' : (m.protocols[1] === 'v4' ? 'Champion v4' : 'Apex Evolved');
  if ($('squadInfo')) {
    $('squadInfo').innerHTML = `<span style="color:#38bdf8"><b>Blue (${bTag}):</b> ${bNames}</span> &nbsp;|&nbsp; <span style="color:#fb7185"><b>Red (${rTag}):</b> ${rNames || '—'}</span>`;
  }
}

if ($('go')) $('go').onclick = () => start();
if ($('next')) $('next').onclick = () => { if ($('seed')) $('seed').value = (+$('seed').value || 0) + 1; start(); };
if ($('pause')) $('pause').onclick = () => { paused = !paused; $('pause').textContent = paused ? 'Resume' : 'Pause'; };
if ($('speed')) $('speed').onchange = () => { speed = +$('speed').value; };
if ($('modeSize')) $('modeSize').onchange = () => start();
if ($('preset')) $('preset').onchange = () => start();
if ($('chkWaves')) $('chkWaves').onchange = () => { showWaves = $('chkWaves').checked; };
if ($('chkLights')) $('chkLights').onchange = () => { showLights = $('chkLights').checked; };
if ($('chkFuel')) $('chkFuel').onchange = () => { showFuel = $('chkFuel').checked; };
if ($('chkVision')) $('chkVision').onchange = () => { showVision = $('chkVision').checked; };

cv.addEventListener('click', ev => {
  if (!m || !m.orb || m.goalPause > 0) return;
  const rect = cv.getBoundingClientRect();
  const wx = ((ev.clientX - rect.left) / rect.width) * TW;
  const wy = ((ev.clientY - rect.top) / rect.height) * TH;
  m.orb.x = Math.max(TMARGIN + 26, Math.min(TW - TMARGIN - 26, wx));
  m.orb.y = Math.max(TMARGIN + 26, Math.min(TH - TMARGIN - 26, wy));
  m.orb.vx = 0; m.orb.vy = 0;
  fx.push({ k: 'ring', x: m.orb.x, y: m.orb.y, r: 12, t: 0, life: 0.45, col: '#fef08a' });
});

function lightToColor(la, lb) {
  const ang = Math.atan2(lb, la);
  const hue = ((ang / (2 * Math.PI)) * 360 + 360) % 360;
  return `hsl(${Math.round(hue)}, 95%, 64%)`;
}

function spawnWakesAndSignals() {
  if (m.tick % 3 === 0) {
    for (const ag of m.agents) {
      const col = TEAM_COL[ag.team];
      for (const b of ag.bodies) {
        if (b.isCircle || b.wakePush < 22) continue;
        const nx = -Math.sin(b.a), ny = Math.cos(b.a), sign = b.vPerp >= 0 ? 1 : -1;
        wakes.push({
          x: b.x + nx * sign * 4, y: b.y + ny * sign * 4,
          vx: nx * sign * Math.min(44, b.wakePush * 0.16),
          vy: ny * sign * Math.min(44, b.wakePush * 0.16),
          r: 2.0 + Math.min(3.2, b.wakePush * 0.011),
          t: 0, life: 0.42 + Math.min(0.28, b.wakePush * 0.0012), col,
        });
      }
    }
    if (wakes.length > 420) wakes.splice(0, wakes.length - 420);
  }
  if (showLights && m.tick % 10 === 0) {
    for (const ag of m.agents) {
      const mag = Math.hypot(ag.light[0], ag.light[1]);
      if (mag > 0.16) {
        lightRings.push({
          x: ag.core.x, y: ag.core.y,
          col: lightToColor(ag.light[0], ag.light[1]),
          mag: Math.min(1, mag * 2.0), t: 0, life: 0.65,
        });
      }
    }
    if (lightRings.length > 70) lightRings.splice(0, lightRings.length - 70);
  }
}

function eatEvents(evs) {
  for (const e of evs) {
    if (e.e === 'kickoff') {
      if (cortexNets.length === m.agents.length && localNets.length === m.agents.length) {
        for (const net of cortexNets) if (net && net.reset) net.reset();
        for (const ln of localNets) if (ln && ln.reset) ln.reset();
      } else {
        initNets(currentPreset);
      }
    } else if (e.e === 'fuel') {
      fx.push({ k: 'ring', x: e.x, y: e.y, r: e.big ? 16 : 12, t: 0, life: 0.55, col: '#fde047' });
      fx.push({ k: 'txt', x: e.x, y: e.y - 12, t: 0, life: 0.75, txt: e.big ? '+FUEL!' : '+fuel', col: '#fef08a' });
    } else if (e.e === 'hit') {
      fx.push({
        k: 'spark', x: e.x, y: e.y,
        r: Math.min(18, 5 + e.imp * 0.04),
        t: 0, life: 0.28,
        col: e.kind === 'orb' ? '#fef08a' : '#f472b6',
      });
    } else if (e.e === 'goal') {
      fx.push({ k: 'ring', x: e.x, y: e.y, r: 22, t: 0, life: 0.9, col: TEAM_COL[e.side] });
      fx.push({ k: 'txt', x: TW * 0.5, y: TH * 0.44, t: 0, life: 1.0, txt: e.side === 0 ? 'BLUE GOAL!' : 'RED GOAL!', col: TEAM_COL[e.side], big: true });
    }
  }
}

function drawDish() {
  const bg = g.createRadialGradient(TW * 0.5, TH * 0.5, 60, TW * 0.5, TH * 0.5, TW * 0.65);
  bg.addColorStop(0, '#091f32');
  bg.addColorStop(1, '#040a12');
  g.fillStyle = bg;
  g.fillRect(0, 0, TW, TH);

  g.strokeStyle = 'rgba(56, 189, 248, 0.05)';
  g.lineWidth = 1;
  g.beginPath();
  for (let x = TMARGIN; x <= TW - TMARGIN; x += 64) { g.moveTo(x, TMARGIN); g.lineTo(x, TH - TMARGIN); }
  for (let y = TMARGIN; y <= TH - TMARGIN; y += 64) { g.moveTo(TMARGIN, y); g.lineTo(TW - TMARGIN, y); }
  g.stroke();

  g.strokeStyle = 'rgba(56, 189, 248, 0.13)';
  g.lineWidth = 1.6;
  g.beginPath(); g.arc(TW * 0.5, TH * 0.5, 96, 0, Math.PI * 2); g.stroke();
  g.beginPath(); g.moveTo(TW * 0.5, TMARGIN); g.lineTo(TW * 0.5, TH - TMARGIN); g.stroke();

  g.fillStyle = 'rgba(186, 230, 253, 0.15)';
  for (const pt of MOTES) {
    const mx = (pt.x + Math.sin(m.t * pt.sp + pt.ph) * 14 + TW) % TW;
    const my = (pt.y + Math.cos(m.t * pt.sp * 0.8 + pt.ph) * 10 + TH) % TH;
    g.beginPath(); g.arc(mx, my, pt.r, 0, Math.PI * 2); g.fill();
  }

  g.strokeStyle = 'rgba(125, 211, 252, 0.36)';
  g.lineWidth = 3;
  g.beginPath();
  g.moveTo(TMARGIN + TBEVEL, TMARGIN); g.lineTo(TW - TMARGIN - TBEVEL, TMARGIN);
  g.lineTo(TW - TMARGIN, TMARGIN + TBEVEL); g.lineTo(TW - TMARGIN, TH - TMARGIN - TBEVEL);
  g.lineTo(TW - TMARGIN - TBEVEL, TH - TMARGIN); g.lineTo(TMARGIN + TBEVEL, TH - TMARGIN);
  g.lineTo(TMARGIN, TH - TMARGIN - TBEVEL); g.lineTo(TMARGIN, TMARGIN + TBEVEL);
  g.closePath(); g.stroke();

  const gTop = TH * 0.5 - TGOAL_HALF_H, gH = TGOAL_HALF_H * 2;
  g.fillStyle = 'rgba(56, 189, 248, 0.15)'; g.fillRect(5, gTop, TMARGIN - 5, gH);
  g.strokeStyle = '#38bdf8'; g.lineWidth = 4.5;
  g.beginPath(); g.moveTo(TMARGIN, gTop); g.lineTo(TMARGIN, gTop + gH); g.stroke();

  g.fillStyle = 'rgba(251, 113, 133, 0.15)'; g.fillRect(TW - TMARGIN, gTop, TMARGIN - 5, gH);
  g.strokeStyle = '#fb7185'; g.lineWidth = 4.5;
  g.beginPath(); g.moveTo(TW - TMARGIN, gTop); g.lineTo(TW - TMARGIN, gTop + gH); g.stroke();

  // Nutrient fuel pads
  for (const pad of m.pads) {
    if (pad.cooldown <= 0) {
      const pulse = 1 + 0.14 * Math.sin(m.t * 5.5 + pad.x * 0.02);
      const rg = g.createRadialGradient(pad.x, pad.y, 2, pad.x, pad.y, pad.r * 2.5 * pulse);
      rg.addColorStop(0, 'rgba(254, 240, 138, 0.92)');
      rg.addColorStop(0.45, pad.big ? 'rgba(250, 204, 21, 0.36)' : 'rgba(134, 239, 172, 0.32)');
      rg.addColorStop(1, 'rgba(250, 204, 21, 0)');
      g.fillStyle = rg;
      g.beginPath(); g.arc(pad.x, pad.y, pad.r * 2.5 * pulse, 0, Math.PI * 2); g.fill();
      g.fillStyle = pad.big ? '#fde047' : '#86efac';
      g.beginPath(); g.arc(pad.x, pad.y, pad.r * 0.62, 0, Math.PI * 2); g.fill();
      g.strokeStyle = 'rgba(255,255,255,0.75)'; g.lineWidth = 1.5;
      g.beginPath(); g.arc(pad.x, pad.y, pad.r, 0, Math.PI * 2); g.stroke();
    } else {
      const prog = 1 - pad.cooldown / pad.respawnDur;
      g.strokeStyle = 'rgba(148, 163, 184, 0.22)'; g.lineWidth = 2;
      g.beginPath(); g.arc(pad.x, pad.y, pad.r, 0, Math.PI * 2); g.stroke();
      g.strokeStyle = 'rgba(253, 224, 71, 0.65)'; g.lineWidth = 2.6;
      g.beginPath(); g.arc(pad.x, pad.y, pad.r, -Math.PI / 2, -Math.PI / 2 + prog * Math.PI * 2); g.stroke();
    }
  }
}

function drawLongRangeLightLinks() {
  if (!showLights) return;
  // Subtle glowing sight-rays when a teammate broadcasts strongly from BEYOND direct local vision range!
  for (let i = 0; i < m.agents.length; i++) {
    const a = m.agents[i];
    const mag = Math.hypot(a.light[0], a.light[1]);
    if (mag < 0.22) continue;
    const col = lightToColor(a.light[0], a.light[1]);
    for (let j = 0; j < m.agents.length; j++) {
      if (i === j || m.agents[j].team !== a.team) continue;
      const b = m.agents[j];
      const d = Math.hypot(a.core.x - b.core.x, a.core.y - b.core.y);
      if (d > TVISION_R * 0.85) {
        g.save();
        g.strokeStyle = col;
        g.globalAlpha = Math.min(0.26, mag * 0.28);
        g.lineWidth = 1.4;
        g.setLineDash([6, 8]);
        g.beginPath(); g.moveTo(a.core.x, a.core.y); g.lineTo(b.core.x, b.core.y); g.stroke();
        g.restore();
      }
    }
  }
}

function drawAgent(ag) {
  const baseCol = TEAM_COL[ag.team];
  const armorCol = ARMOR_COL[ag.team];
  const isLimp = ag.fuel < 0.15;

  // Optional local vision radius ring (420px)
  if (showVision) {
    g.save();
    g.strokeStyle = baseCol; g.globalAlpha = 0.11; g.lineWidth = 1.2;
    g.setLineDash([4, 6]);
    g.beginPath(); g.arc(ag.core.x, ag.core.y, TVISION_R, 0, Math.PI * 2); g.stroke();
    g.restore();
  }

  // Bioluminescent light signal halo radiating from core!
  if (showLights) {
    const rawMag = Math.hypot(ag.light[0], ag.light[1]);
    const mag = Math.min(1, rawMag * 2.0);
    if (mag > 0.12) {
      const lCol = lightToColor(ag.light[0], ag.light[1]);
      const rad = 20 + mag * 34;
      g.save();
      g.globalAlpha = 0.14 + mag * 0.28;
      g.fillStyle = lCol;
      g.beginPath(); g.arc(ag.core.x, ag.core.y, rad, 0, Math.PI * 2); g.fill();
      g.globalAlpha = 0.45 + mag * 0.45;
      g.strokeStyle = lCol; g.lineWidth = 2.2;
      g.beginPath(); g.arc(ag.core.x, ag.core.y, 15 + mag * 10, 0, Math.PI * 2); g.stroke();
      g.restore();
    }
  }

  // 1) Thin propulsion rods (role 0) first
  for (const b of ag.bodies) {
    if (b.isCircle || b.role === 1) continue;
    g.save();
    g.translate(b.x, b.y); g.rotate(b.a);
    const waveAmt = showWaves && b.motorIdx >= 0 ? (ag.waveMsg[b.motorIdx * 2] || 0) : 0;
    const glow = Math.max(0, waveAmt);
    g.fillStyle = glow > 0.18 ? `rgba(253, 224, 71, ${0.32 + 0.52 * glow})` : baseCol;
    g.globalAlpha = isLimp ? 0.50 : 0.82;
    g.beginPath(); g.roundRect(-b.hw, -b.hh, b.hw * 2, b.hh * 2, b.hh); g.fill();
    g.globalAlpha = isLimp ? 0.4 : 0.85;
    g.strokeStyle = 'rgba(255,255,255,0.42)'; g.lineWidth = 0.9; g.stroke();
    g.restore();
  }

  // 2) Heavy armored manipulator appendages (role 1: Mantis pincers, Thresher whip-tail, Bulwark bumper-shields!)
  for (const b of ag.bodies) {
    if (b.isCircle || b.role !== 1) continue;
    g.save();
    g.translate(b.x, b.y); g.rotate(b.a);
    // Distinct armored styling: grippy pincers get golden-amber inner edge; bouncy strikers get bright metallic white trim!
    g.fillStyle = armorCol;
    g.globalAlpha = isLimp ? 0.65 : 0.95;
    g.beginPath(); g.roundRect(-b.hw, -b.hh, b.hw * 2, b.hh * 2, b.hh * 0.85); g.fill();
    g.globalAlpha = 1;
    g.strokeStyle = b.grip > 0.65 ? '#fde047' : (b.bounce > 1.0 ? '#2dd4bf' : '#ffffff');
    g.lineWidth = 2.0; g.stroke();
    g.restore();
  }

  // 3) Body cells
  for (const b of ag.bodies) {
    if (!b.isCircle) continue;
    g.save();
    g.translate(b.x, b.y); g.rotate(b.a);
    g.fillStyle = baseCol; g.globalAlpha = isLimp ? 0.62 : 0.94;
    g.beginPath(); g.arc(0, 0, b.r, 0, Math.PI * 2); g.fill();
    g.globalAlpha = 1;
    g.strokeStyle = isLimp ? '#fb923c' : (b.density > 1.8 ? '#e2e8f0' : 'rgba(255,255,255,0.75)');
    g.lineWidth = isLimp ? 2.1 : (b.density > 1.8 ? 2.4 : 1.4); g.stroke();
    if (b === ag.core) {
      const mag = Math.hypot(ag.light[0], ag.light[1]);
      if (showLights && mag > TLIGHT_THRESH) {
        g.fillStyle = lightToColor(ag.light[0], ag.light[1]);
        g.beginPath(); g.arc(-b.r * 0.18, 0, 3.2 + Math.min(4, mag * 4.5), 0, Math.PI * 2); g.fill();
      }
      g.fillStyle = '#04101d';
      g.beginPath(); g.arc(b.r * 0.42, -b.r * 0.28, 2.0, 0, Math.PI * 2); g.fill();
      g.beginPath(); g.arc(b.r * 0.42,  b.r * 0.28, 2.0, 0, Math.PI * 2); g.fill();
    }
    g.restore();
  }

  // Fuel gauge arc + Limp-Home warning
  if (showFuel) {
    const cx = ag.core.x, cy = ag.core.y, fr = ag.core.r + 6.5;
    g.strokeStyle = 'rgba(15, 23, 42, 0.72)'; g.lineWidth = 3.2;
    g.beginPath(); g.arc(cx, cy, fr, 0, Math.PI * 2); g.stroke();
    const fCol = ag.fuel > 0.42 ? '#4ade80' : (ag.fuel > 0.15 ? '#facc15' : '#f97316');
    g.strokeStyle = fCol; g.lineWidth = 3.0;
    g.beginPath(); g.arc(cx, cy, fr, -Math.PI / 2, -Math.PI / 2 + ag.fuel * Math.PI * 2); g.stroke();
    if (isLimp && Math.sin(m.t * 14) > 0) {
      g.fillStyle = '#fb923c'; g.font = '700 9.5px system-ui'; g.textAlign = 'center';
      g.fillText('LOW FUEL', cx, cy - fr - 5);
    }
  }
}

function drawOrb() {
  const o = m.orb;
  if (!o) return;
  const r = TORB_R;

  // Subtle cool-white outer glow (distinct from warm golden-amber nutrient pads!)
  const halo = g.createRadialGradient(o.x, o.y, r * 0.7, o.x, o.y, r * 1.9);
  halo.addColorStop(0, 'rgba(224, 242, 254, 0.36)');
  halo.addColorStop(0.55, 'rgba(186, 230, 253, 0.14)');
  halo.addColorStop(1, 'rgba(186, 230, 253, 0)');
  g.fillStyle = halo;
  g.beginPath(); g.arc(o.x, o.y, r * 1.9, 0, Math.PI * 2); g.fill();

  g.save();
  g.translate(o.x, o.y);

  // Clip to ball circle for crisp 3D sphere shading + rotating soccer panels
  g.beginPath();
  g.arc(0, 0, r, 0, Math.PI * 2);
  g.save();
  g.clip();

  // Bright pearl-white sphere gradient
  const sph = g.createRadialGradient(-r * 0.3, -r * 0.32, r * 0.12, 0, 0, r * 1.05);
  sph.addColorStop(0, '#ffffff');
  sph.addColorStop(0.62, '#f1f5f9');
  sph.addColorStop(1, '#94a3b8');
  g.fillStyle = sph;
  g.fillRect(-r, -r, r * 2, r * 2);

  // Rotate panels & seams with physical ball spin o.a
  g.rotate(o.a || 0);
  const drawPent = (cx, cy, pr, rot) => {
    g.beginPath();
    for (let i = 0; i < 5; i++) {
      const ang = rot + (i * Math.PI * 2) / 5;
      const px = cx + Math.cos(ang) * pr;
      const py = cy + Math.sin(ang) * pr;
      if (i === 0) g.moveTo(px, py);
      else g.lineTo(px, py);
    }
    g.closePath();
    g.fill();
  };

  // Seam lines radiating from center pentagon vertices to outer pentagons
  const cr = r * 0.37;
  g.strokeStyle = 'rgba(51, 65, 85, 0.72)';
  g.lineWidth = 1.25;
  for (let i = 0; i < 5; i++) {
    const ang = -Math.PI / 2 + (i * Math.PI * 2) / 5;
    g.beginPath();
    g.moveTo(Math.cos(ang) * cr, Math.sin(ang) * cr);
    g.lineTo(Math.cos(ang) * r * 0.86, Math.sin(ang) * r * 0.86);
    g.stroke();
  }

  // Classic dark charcoal center pentagon + 5 surrounding edge pentagons
  g.fillStyle = '#0f172a';
  drawPent(0, 0, cr, -Math.PI / 2);
  for (let i = 0; i < 5; i++) {
    const ang = -Math.PI / 2 + (i * Math.PI * 2) / 5;
    drawPent(Math.cos(ang) * r * 0.96, Math.sin(ang) * r * 0.96, r * 0.34, ang + Math.PI);
  }

  // Subtle top-left specular sheen so the ball pops on dark water
  g.rotate(-(o.a || 0));
  const spec = g.createRadialGradient(-r * 0.36, -r * 0.38, 1, -r * 0.32, -r * 0.34, r * 0.55);
  spec.addColorStop(0, 'rgba(255, 255, 255, 0.55)');
  spec.addColorStop(1, 'rgba(255, 255, 255, 0)');
  g.fillStyle = spec;
  g.beginPath(); g.arc(0, 0, r, 0, Math.PI * 2); g.fill();

  g.restore();

  // Crisp outer rim
  g.beginPath();
  g.arc(0, 0, r, 0, Math.PI * 2);
  g.strokeStyle = '#f8fafc';
  g.lineWidth = 1.8;
  g.stroke();
  g.restore();
}

function drawHud() {
  g.fillStyle = 'rgba(4, 11, 20, 0.85)';
  g.beginPath(); g.roundRect(TW * 0.5 - 205, 10, 410, 44, 10); g.fill();
  g.strokeStyle = 'rgba(56, 189, 248, 0.34)'; g.lineWidth = 1.2; g.stroke();

  const bAgents = m.agents.filter(a => a.team === 0);
  const rAgents = m.agents.filter(a => a.team === 1);
  const modeLabel = m.mode === MODE_DRILL_1V0 ? '1v0 DRILL' : `${m.nPerTeam}v${m.nPerTeam}`;

  g.font = '800 17px system-ui, sans-serif'; g.textAlign = 'right';
  g.fillStyle = '#38bdf8'; g.fillText(`BLUE ${modeLabel}`, TW * 0.5 - 42, 32);
  g.textAlign = 'center'; g.fillStyle = '#f8fafc';
  g.fillText(`${m.score[0]}  -  ${m.score[1]}`, TW * 0.5, 32);
  g.textAlign = 'left'; g.fillStyle = '#fb7185';
  g.fillText(`RED`, TW * 0.5 + 42, 32);

  const rem = Math.max(0, m.maxT - m.t).toFixed(1);
  const bFuel = bAgents.length ? Math.round(100 * bAgents.reduce((s, a) => s + a.fuel, 0) / bAgents.length) : 0;
  const rFuel = rAgents.length ? Math.round(100 * rAgents.reduce((s, a) => s + a.fuel, 0) / rAgents.length) : 0;
  g.textAlign = 'center'; g.fillStyle = '#94a3b8'; g.font = '600 11.5px system-ui';
  g.fillText(`Fuel: Blue ${bFuel}% · Red ${rFuel}%  |  ${rem}s  ·  Click dish to drop orb`, TW * 0.5, 48);

  if (m.result) {
    const isDraw = m.result.winner === -1;
    const bw = isDraw ? 440 : 380;
    const bh = isDraw ? 92 : 76;
    g.fillStyle = isDraw ? 'rgba(30, 10, 14, 0.92)' : 'rgba(4, 11, 20, 0.88)';
    g.beginPath(); g.roundRect(TW * 0.5 - bw * 0.5, TH * 0.5 - bh * 0.5, bw, bh, 14); g.fill();
    g.strokeStyle = isDraw ? '#f97316' : (m.result.winner === 0 ? '#38bdf8' : '#fb7185');
    g.lineWidth = 2.5; g.stroke();
    g.textAlign = 'center';
    if (isDraw) {
      g.fillStyle = '#fb923c'; g.font = '800 24px system-ui';
      g.fillText('DRAW — BOTH LOSE', TW * 0.5, TH * 0.5 - 4);
      g.fillStyle = '#cbd5e1'; g.font = '600 14px system-ui';
      g.fillText(`Full time ${m.score[0]}-${m.score[1]} · Strict Win-Only Rules`, TW * 0.5, TH * 0.5 + 24);
    } else {
      g.fillStyle = '#f8fafc'; g.font = '800 24px system-ui';
      g.fillText(m.result.reason, TW * 0.5, TH * 0.5 + 8);
    }
  }
}

function draw(dt) {
  drawDish();
  drawLongRangeLightLinks();

  for (let i = wakes.length - 1; i >= 0; i--) {
    const p = wakes[i]; p.t += dt;
    if (p.t >= p.life) { wakes.splice(i, 1); continue; }
    p.x += p.vx * dt; p.y += p.vy * dt; p.vx *= 0.94; p.vy *= 0.94;
    const k = 1 - p.t / p.life;
    g.fillStyle = p.col; g.globalAlpha = k * 0.30;
    g.beginPath(); g.arc(p.x, p.y, p.r * (0.6 + 0.9 * (1 - k)), 0, Math.PI * 2); g.fill();
  }
  g.globalAlpha = 1;

  for (let i = lightRings.length - 1; i >= 0; i--) {
    const lr = lightRings[i]; lr.t += dt;
    if (lr.t >= lr.life) { lightRings.splice(i, 1); continue; }
    const k = 1 - lr.t / lr.life;
    g.strokeStyle = lr.col; g.globalAlpha = k * 0.45 * lr.mag; g.lineWidth = 2.2 * k;
    g.beginPath(); g.arc(lr.x, lr.y, 18 + (1 - k) * 58, 0, Math.PI * 2); g.stroke();
  }
  g.globalAlpha = 1;

  for (const ag of m.agents) drawAgent(ag);
  drawOrb();

  for (let i = fx.length - 1; i >= 0; i--) {
    const f = fx[i]; f.t += dt;
    if (f.t >= f.life) { fx.splice(i, 1); continue; }
    const k = 1 - f.t / f.life;
    g.globalAlpha = k;
    if (f.k === 'ring') {
      g.strokeStyle = f.col; g.lineWidth = 3.2 * k;
      g.beginPath(); g.arc(f.x, f.y, f.r + (1 - k) * 44, 0, Math.PI * 2); g.stroke();
    } else if (f.k === 'spark') {
      g.fillStyle = f.col;
      g.beginPath(); g.arc(f.x, f.y, f.r * k, 0, Math.PI * 2); g.fill();
      g.strokeStyle = '#ffffff'; g.lineWidth = 1.6 * k;
      g.beginPath(); g.arc(f.x, f.y, f.r * (1.8 - k), 0, Math.PI * 2); g.stroke();
    } else if (f.k === 'txt') {
      g.fillStyle = f.col; g.font = f.big ? '800 32px system-ui' : '700 13px system-ui'; g.textAlign = 'center';
      g.fillText(f.txt, f.x, f.y - (1 - k) * 26);
    }
    g.globalAlpha = 1;
  }
  drawHud();
}

globalThis.__stepTeamTick = () => {
  if (!m.result) {
    if (m.tick % TDECIDE_EVERY === 0 && m.goalPause <= 0) stepTeamDecision(m, cortexNets, localNets);
    stepTeamDish(m);
    spawnWakesAndSignals();
    eatEvents(m.events);
  }
  draw(1 / THZ);
};
globalThis.__restartTeam = (size, preset, seed, opts = {}) => {
  if ($('modeSize') && size != null) $('modeSize').value = String(size);
  if ($('preset') && preset != null) $('preset').value = String(preset);
  if ($('seed') && seed != null) $('seed').value = String(seed);
  paused = true;
  start({ ...opts, size, preset, seed });
  draw(0);
};
globalThis.__getTeamState = () => {
  const bSp = m.spacingSamples > 0 ? m.spacingSum[0] / m.spacingSamples : 0;
  const rSp = m.spacingSamples > 0 ? m.spacingSum[1] / m.spacingSamples : 0;
  return {
    // Preserved legacy fields required by scripts/team_strip.py:
    score: [m.score[0], m.score[1]],
    t: m.t,
    nPerTeam: m.nPerTeam,
    // Expanded M1 QA & parity fields:
    maxT: m.maxT,
    mode: m.mode,
    preset: currentPreset,
    result: m.result ? { winner: m.result.winner, reason: m.result.reason } : null,
    orb: m.orb ? { x: m.orb.x, y: m.orb.y, vx: m.orb.vx, vy: m.orb.vy } : null,
    agents: m.agents.map((ag, idx) => ({
      idx,
      team: ag.team,
      slot: ag.slot,
      bodyId: ag.botId,
      botId: ag.botId,
      name: ag.name,
      protocol: ag.protocol,
      isBaseline: (ag.team === 0 ? blueBrainKind : redBrainKind) === 'baseline',
      x: ag.core.x,
      y: ag.core.y,
      vx: ag.core.vx,
      vy: ag.core.vy,
      a: ag.core.a,
      w: ag.core.w,
      fuel: ag.fuel,
      light: [ag.light[0], ag.light[1]],
      touchWall: ag.touchWall,
      stuckTicks: ag.stuckTicks,
      stuckConsec: ag.stuckConsec,
      orbHits: ag.orbHits,
    })),
    teammateSpacing: bSp,
    teammateSpacingByTeam: [bSp, rSp],
    shotsOnTarget: [m.shotsOnTarget[0], m.shotsOnTarget[1]],
    blueBrainKind,
    redBrainKind,
  };
};

function loop(ts) {
  const dt = last ? Math.min(0.05, (ts - last) / 1000) : 0;
  last = ts;
  if (!paused && m) {
    acc += dt * speed;
    while (acc >= 1 / THZ) {
      if (!m.result) {
        if (m.tick % TDECIDE_EVERY === 0 && m.goalPause <= 0) stepTeamDecision(m, cortexNets, localNets);
        stepTeamDish(m);
        spawnWakesAndSignals();
        eatEvents(m.events);
      }
      acc -= 1 / THZ;
    }
    draw(dt * speed);
  }
  requestAnimationFrame(loop);
}

start();
draw(0);
requestAnimationFrame(loop);
