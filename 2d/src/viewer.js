// Browser viewer. Paper cut-out look built from texture swatches in art/ (flat placeholder shapes if they are missing).
import { W, H, PR, PARTS, DECIDE_EVERY, MAP_TYPES, MAX_SPECIAL, createFight, step, decide, validateBuild } from './sim.js';
import { ROSTER } from './bots.js';
const ALL = ROSTER;

const S = 3, cv = document.getElementById('cv'), g = cv.getContext('2d');
cv.width = W * S; cv.height = H * S;
const tcv = document.createElement('canvas'); tcv.width = W; tcv.height = H; let tg = tcv.getContext('2d');
// ----- paper look -----
const ART = {}, TEXD = {}, TR = 3; let PAPER = false, stopFrame = 0, lastFi = -1, accDraw = 0;
{ const src = globalThis.__ART || {}, names = Object.keys(src); let left = names.length;
  for (const n of names) { const im = new Image(); im.onload = () => { ART[n] = im; const c = document.createElement('canvas'); c.width = im.width; c.height = im.height; const x = c.getContext('2d'); x.drawImage(im, 0, 0); TEXD[n] = x.getImageData(0, 0, im.width, im.height);
    if (--left === 0) { PAPER = true; tcv.width = W * TR; tcv.height = H * TR; tg = tcv.getContext('2d'); if (f) f.terrainDirty = true; } }; im.src = src[n]; } }
const hash = n => { n = Math.imul(n ^ (n >>> 15), 0x2c1b3c6d); n = Math.imul(n ^ (n >>> 12), 0x297a2d39); return (n ^ (n >>> 15)) >>> 0; };
const MARKER = "'Marker Felt','Comic Sans MS','Chalkboard SE',cursive";
function partShape(t, ox, oy) {
  g.beginPath();
  if (t === 'wheel' || t === 'balloon' || t === 'bumper') g.arc(ox, oy, t === 'balloon' ? 3.7 : 3.2, 0, 7);
  else if (t === 'spike') { for (let k = 0; k < 8; k++) { const a = k * Math.PI / 4, r = k % 2 ? 1.7 : 3.8; g.lineTo(ox + Math.cos(a) * r, oy + Math.sin(a) * r); } g.closePath(); }
  else g.roundRect(ox - 3.1, oy - 3.1, 6.2, 6.2, 0.7);
}
const SPR_UP = { glove: 1, grenade: 1, flamer: 1 };
// drawn width and height of each cut-out, in arena units (a grid cell is 6)
const SPR_WH = { balloon: [19, 19], core: [8.8, 8.8], lobber: [15, 15], thruster: [14.5, 9], girder: [14.5, 8.6], armor: [8.4, 14.4], bubble: [14.5, 14.5], spike: [9, 9], plate: [7.5, 13.5], leg: [9, 14], scoop: [14, 12], battery: [8.6, 14.4], hook: [15, 10], flamer: [8.6, 15], icer: [9, 14.4], ballast: [14.4, 8.4] };
const PART_TEX = { wheel: 'cap', leg: 'cork', frame: 'wood', girder: 'wood', scoop: 'wood', core: 'box' };
// One part as a glued-on paper piece: its own slight tilt, a per-frame wobble, a soft shadow, a texture and a wash of its colour.
function paperPart(b, p, x, y, t) {
  const spr = ART['p_' + t]; x += p.sx; y += p.sy;
  if (t === 'drill') {
    const a = p.dir, w = p.on ? ((stopFrame & 1) ? .5 : -.5) : 0;
    g.save(); g.translate(x, y); g.rotate(a); g.globalAlpha = .7 + .3 * Math.max(0, p.hp / p.def.hp);
    g.shadowColor = 'rgba(30,18,6,.45)'; g.shadowBlur = 2; g.shadowOffsetX = 1.2; g.shadowOffsetY = 2;
    g.fillStyle = '#8a6a48'; g.fillRect(-6.2, -3.4, 4.4, 6.8); g.fillStyle = '#c9ced6'; g.beginPath(); g.moveTo(-2, -3.6 + w); g.lineTo(6.6, 0); g.lineTo(-2, 3.6 + w); g.closePath(); g.fill();
    g.shadowColor = 'transparent'; g.strokeStyle = 'rgba(58,34,14,.8)'; g.lineWidth = .45; g.stroke(); g.beginPath(); for (let i = 0; i < 3; i++) { const u = -1 + i * 2.6 + (p.on ? (stopFrame % 3) * .8 : 0); g.moveTo(u, -3 * (1 - (u + 2) / 8.6)); g.lineTo(u + 1.4, 3 * (1 - (u + 3.4) / 8.6)); } g.stroke();
    g.restore(); g.globalAlpha = 1; return;
  }
  if (spr) {
    const h = hash(p.i * 31 + b.side * 977 + stopFrame * 7919), k = hash(p.i * 131 + b.side * 53 + 7);
    const jx = ((h & 255) / 255 - .5) * .3, jy = ((h >> 8 & 255) / 255 - .5) * .3; let r = ((h >> 16 & 255) / 255 - .5) * .06 + ((k & 255) / 255 - .5) * .12, flip = false, mirror = false;
    const [sw, sh] = SPR_WH[t] || [8.4, 8.4];
    if (t === 'plate' || t === 'scoop') { const c = Math.cos(p.dir), sn = Math.sin(p.dir); if (Math.abs(c) >= Math.abs(sn)) mirror = t === 'scoop' ? c > 0 : c < 0; else r += sn > 0 ? Math.PI / 2 : -Math.PI / 2; }
    else if (p.def.dir) { const a = (p.ang !== undefined && p.on ? p.ang - b.a : p.dir); if (SPR_UP[t]) r += a + Math.PI / 2; else { r += a; flip = Math.cos(a) < 0; } }
    else if (t === 'wheel') r = b.x / 3; else if (t === 'gyro') r = f.tick / 9;
    g.save(); g.translate(x + jx, y + jy); g.rotate(r); if (flip) g.scale(1, -1); if (mirror) g.scale(-1, 1);
    g.globalAlpha = .7 + .3 * Math.max(0, p.hp / p.def.hp);
    g.shadowColor = 'rgba(30,18,6,.45)'; g.shadowBlur = 2; g.shadowOffsetX = 1.2; g.shadowOffsetY = 2;
    g.imageSmoothingEnabled = true; g.drawImage(spr, -sw / 2, -sh / 2, sw, sh);
    g.restore(); g.globalAlpha = 1; return;
  }
  const h = hash(p.i * 31 + b.side * 977 + stopFrame * 7919), k = hash(p.i * 131 + b.side * 53 + 7);
  const jx = ((h & 255) / 255 - .5) * .3, jy = ((h >> 8 & 255) / 255 - .5) * .3, jr = ((h >> 16 & 255) / 255 - .5) * .06 + ((k & 255) / 255 - .5) * .2;
  g.save(); g.translate(x + jx, y + jy); if (t !== 'wheel') g.rotate(jr); else g.rotate(b.x / 3);
  g.globalAlpha = .3; g.fillStyle = '#2a1a0a'; partShape(t, .5, .8); g.fill(); g.globalAlpha = 1;
  const tex = ART[PART_TEX[t] || 'box'];
  g.save(); partShape(t, 0, 0); g.clip();
  if (t === 'balloon') { g.fillStyle = COL[t]; g.fillRect(-4, -4, 8, 8); g.fillStyle = 'rgba(255,255,255,.5)'; g.beginPath(); g.arc(-1.2, -1.4, 1, 0, 7); g.fill(); }
  else { const sw = Math.min(tex.width, 56), sh = Math.min(tex.height, 56), sx = (k >> 8) % (tex.width - sw + 1), sy = (k >> 16) % (tex.height - sh + 1);
    if (t === 'wheel' || t === 'leg') g.drawImage(tex, -3.4, -3.4, 6.8, 6.8); else g.drawImage(tex, sx, sy, sw, sh, -3.4, -3.4, 6.8, 6.8);
    if (!PART_TEX[t]) { g.globalAlpha = .5; g.fillStyle = COL[t] || '#888'; g.fillRect(-4, -4, 8, 8); } }
  const hurt = 1 - Math.max(0, p.hp / p.def.hp); if (hurt > .05) { g.globalAlpha = hurt * .55; g.fillStyle = '#1a0f05'; g.fillRect(-4, -4, 8, 8); }
  g.restore(); g.globalAlpha = 1;
  g.strokeStyle = 'rgba(58,34,14,.75)'; g.lineWidth = .4; partShape(t, 0, 0); g.stroke();
  g.restore();
}
function paperTerrain() {
  const R = TR, w = W * R, h = H * R, img = tg.createImageData(w, h), d = img.data, T = f.terrain, cb = TEXD.cardboard, wd = TEXD.wood;
  const dep = new Uint8Array(W * H); for (let i = 0; i < W * H; i++) dep[i] = T[i] ? Math.min(60, (i >= W ? dep[i - W] : 0) + 1) : 0;
  const gn = new Uint8Array(w); let v = 10; for (let X = 0; X < w; X++) { v += (hash(X * 7 + f.seed) % 5 - 2) * .5; v = v < 6 ? 6 : v > 15 ? 15 : v; gn[X] = v; }
  for (let Y = 0; Y < h; Y++) { const y = (Y / R) | 0; for (let X = 0; X < w; X++) {
    const x = (X / R) | 0, i = y * W + x, t = T[i], o = (Y * w + X) * 4; if (!t) continue;
    const dp = (dep[i] - 1) * R + (Y % R), n = (hash(X * 73856093 ^ Y * 19349663) & 15) - 8; let r, gg, b;
    if (t === 2) { const s = 168 + n * 2 + ((X + Y * 2) % 23 < 2 ? 40 : 0) + (dp < 3 ? 35 : 0); r = s - 6; gg = s; b = s + 8; }
    else if (t === 3) { const q = ((Y % wd.height) * wd.width + (X % wd.width)) * 4; r = wd.data[q]; gg = wd.data[q + 1]; b = wd.data[q + 2]; }
    else if (t === 4) { const k = ((X * 3 + Y) % 31 < 3 ? 26 : 0) + ((X - Y * 2 + 4000) % 47 < 2 ? 18 : 0) + n; r = 178 + k; gg = 218 + k * .6; b = 240 + k * .3; }
    else if (dp < gn[X]) { if (dp > gn[X] - 3) { r = 150 + n; gg = 208 + n; b = 132 + n; } else { r = 84 + n; gg = 168 + n; b = 84 + n; } }
    else { let yy = Y % (cb.height * 2); if (yy >= cb.height) yy = cb.height * 2 - 1 - yy; const q = (yy * cb.width + (X % cb.width)) * 4, sh = dp < gn[X] + 4 ? .72 : 1; r = cb.data[q] * sh; gg = cb.data[q + 1] * sh; b = cb.data[q + 2] * sh; }
    if (t !== 2 && (t === 4 || dp >= gn[X]) && (x === 0 || x === W - 1 || !T[i - 1] || !T[i + 1] || (y < H - 1 && !T[i + W]))) { r *= .7; gg *= .7; b *= .7; }
    d[o] = r; d[o + 1] = gg; d[o + 2] = b; d[o + 3] = 255;
  } }
  tg.putImageData(img, 0, 0); f.terrainDirty = false;
}
function paperCloud(x, y, s) {
  for (const pass of [0, 1]) { g.fillStyle = pass ? '#fbfbf7' : 'rgba(40,60,90,.22)'; const o = pass ? 0 : 1.6; g.beginPath();
    g.ellipse(x + o, y + o, 22 * s, 8 * s, 0, 0, 7); g.ellipse(x - 9 * s + o, y - 6 * s + o, 10 * s, 8 * s, 0, 0, 7); g.ellipse(x + 6 * s + o, y - 8 * s + o, 12 * s, 10 * s, 0, 0, 7); g.fill(); }
}
function paperBoom(x, y, r, u) {
  for (const [col, k] of [['#e8622a', 1], ['#f6b83c', .68], ['#fff1b8', .38]]) { g.fillStyle = col; g.beginPath(); const n = 11, rot = (stopFrame % 4) * .5 + k;
    for (let j = 0; j < n * 2; j++) { const a = rot + j * Math.PI / n, rr = r * k * (0.55 + u * 0.75) * (j % 2 ? .62 : 1) * (.85 + (hash(j * 17 + stopFrame) & 15) / 50); g.lineTo(x + Math.cos(a) * rr, y + Math.sin(a) * rr); }
    g.closePath(); g.fill(); }
}
const $ = id => document.getElementById(id);
const TEAM = ['#3d8bff', '#ff5a4d'];
const COL = { core: '#f4e7c5', frame: '#9aa3ad', armor: '#5d6876', ballast: '#3a3f47', balloon: '#ff7fb0', spike: '#d9dde2', scoop: '#c9a46a', wheel: '#2b2b2b', leg: '#7bd389', thruster: '#ff8a3d', gyro: '#8e7dff', drill: '#b0b7bf',
  lobber: '#4a5d3a', grenade: '#3f7d4f', glove: '#e23d3d', bubble: '#9fe3ff', plate: '#e9eef5', girder: '#d98b2b', battery: '#f2c230', hook: '#6ab7c9', flamer: '#d96b2b', icer: '#bfe9ff' };
const GLYPH = { ballast: 'B', gyro: 'G', lobber: 'L', grenade: 'N', bubble: 'o', girder: '=', drill: 'D', battery: '+', hook: 'H', flamer: 'F', icer: '*' };

const cam = { x: W / 2, y: H / 2, z: 1 };
let f = null, bots = null, fx = [], paused = false, speed = 1, acc = 0, last = 0, human = false;
const keys = {}, mouseRaw = { x: 0, y: 0, down: false };

function fill(sel, sel2) { ALL.forEach((b, i) => { for (const s of [sel, sel2]) { const o = document.createElement('option'); o.value = i; o.textContent = b.name; s.appendChild(o); } }); }
fill($('a'), $('b')); MAP_TYPES.forEach(m => { const o = document.createElement('option'); o.value = m; o.textContent = m; $('map').appendChild(o); }); $('a').value = 0; $('b').value = 1;

function start() {
  const A = ALL[+$('a').value], B = ALL[+$('b').value];
  human = $('human').checked;
  bots = [human ? { name: A.name + ' (you)', parts: A.parts } : A, B];
  f = createFight(bots[0], bots[1], +$('seed').value || 1, { map: $('map').value || undefined }); fx = []; acc = 0;
  const tag = B => { const v = validateBuild(B); return B.name + ' (' + B.style + '): ' + B.idea + ' [' + v.cost + ' of 100 points, ' + v.special + ' of ' + MAX_SPECIAL + ' specialty parts]'; };
  $('ideaA').textContent = tag(A);
  $('ideaB').textContent = tag(B);
}
$('go').onclick = start;
$('next').onclick = () => { $('seed').value = (+$('seed').value || 0) + 1; start(); };
$('pause').onclick = () => { paused = !paused; $('pause').textContent = paused ? 'Resume' : 'Pause'; };
$('speed').onchange = () => { speed = +$('speed').value; };
addEventListener('keydown', e => { keys[e.key.toLowerCase()] = true; if (human && [' ', 'arrowup', 'arrowleft', 'arrowright'].includes(e.key.toLowerCase())) e.preventDefault(); });
addEventListener('keyup', e => { keys[e.key.toLowerCase()] = false; });
cv.addEventListener('mousemove', e => { const r = cv.getBoundingClientRect(); mouseRaw.x = (e.clientX - r.left) / r.width * W; mouseRaw.y = (e.clientY - r.top) / r.height * H; });
cv.addEventListener('mousedown', () => { mouseRaw.down = true; }); addEventListener('mouseup', () => { mouseRaw.down = false; });

function humanAct() {
  const mouse = { x: (mouseRaw.x - W / 2) / cam.z + cam.x, y: (mouseRaw.y - H / 2) / cam.z + cam.y, down: mouseRaw.down };
  const b = f.bots[0], act = { use: {}, drive: (keys.d || keys.arrowright ? 1 : 0) - (keys.a || keys.arrowleft ? 1 : 0), jump: !!(keys.w || keys.arrowup), tilt: (keys.e ? 0.5 : 0) - (keys.q ? 0.5 : 0) };
  for (const p of b.parts) {
    if (!p.alive || p.root) continue; const d = p.def, aim = Math.atan2(mouse.y - p.wy, mouse.x - p.wx), dist = Math.hypot(mouse.x - p.wx, mouse.y - p.wy);
    if ((d.group === 'shoot' || p.t === 'glove' || p.t === 'flamer') && mouse.down) act.use[p.i] = { aim, power: Math.min(1, dist / 220) };
    if ((p.t === 'bubble' || p.t === 'thruster' || p.t === 'drill') && keys.shift) act.use[p.i] = true;
    if ((p.t === 'girder' || p.t === 'icer') && keys[' ']) act.use[p.i] = { aim, power: 1 };
  }
  return act;
}

function drawTerrain() {
  if (PAPER) return paperTerrain();
  const img = tg.createImageData(W, H), d = img.data, T = f.terrain;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x, t = T[i]; if (!t) continue;
    const n = ((x * 7919 + y * 104729) % 17) - 8, top = y > 0 && !T[i - W], top2 = y > 2 && !T[i - 3 * W];
    let r, gg, b;
    if (t === 2) { r = 118 + n; gg = 128 + n; b = 140 + n; if (top) { r += 40; gg += 40; b += 40; } }
    else if (t === 3) { r = 214; gg = 140 + n; b = 50; }
    else if (t === 4) { r = 190 + n; gg = 228 + n; b = 250; }
    else if (top || top2) { r = 108 + n; gg = 168 + n; b = 62; }
    else { r = 128 + n; gg = 88 + n; b = 56 + (n >> 1); }
    d[i * 4] = r; d[i * 4 + 1] = gg; d[i * 4 + 2] = b; d[i * 4 + 3] = 255;
  }
  tg.putImageData(img, 0, 0); f.terrainDirty = false;
}

function eat(ev) {
  for (const e of ev) {
    if (e.e === 'boom') fx.push({ k: 'boom', x: e.x, y: e.y, r: e.r, t: 0, life: 0.35 });
    else if (e.e === 'break') fx.push({ k: 'bit', x: e.x, y: e.y, vx: (Math.random() - .5) * 120, vy: -60 - Math.random() * 80, c: COL[e.t], t: 0, life: 1 });
    else if (e.e === 'punch') fx.push({ k: 'txt', x: e.x, y: e.y - 6, s: e.hit ? 'POW!' : '', t: 0, life: 0.5 });
    else if (e.e === 'boing') fx.push({ k: 'txt', x: e.x, y: e.y - 6, s: 'boing', t: 0, life: 0.4 });
    else if (e.e === 'ice') fx.push({ k: 'txt', x: e.x, y: e.y - 16, s: 'crackle', t: 0, life: 0.5 });
    else if (e.e === 'zap') fx.push({ k: 'zap', x: e.x, y: e.y, t: 0, life: 0.25 });
    else if (e.e === 'beam' || e.e === 'yank' || e.e === 'blink') fx.push({ k: 'line', x: e.x, y: e.y, x2: e.x2, y2: e.y2, c: e.e === 'beam' ? '#ff3df0' : e.e === 'yank' ? '#7a5a36' : '#b98cff', t: 0, life: e.e === 'beam' ? 0.1 : 0.3 });
    else if (e.e === 'stomp') fx.push({ k: 'ring', x: e.x, y: e.y, t: 0, life: 0.35 });
    else if (e.e === 'splash') fx.push({ k: 'txt', x: e.x, y: e.y - 10, s: 'SPLOOSH', t: 0, life: 1.2 });
    else if (e.e === 'pickup') fx.push({ k: 'txt', x: e.x, y: e.y - 10, s: { health: '+health', energy: 'recharged!' }[e.kind], t: 0, life: 1 });
    else if (e.e === 'patch') fx.push({ k: 'txt', x: e.x, y: e.y - 10, s: '+', t: 0, life: 0.6 });
    else if (e.e === 'flare') fx.push({ k: 'mark', x: e.x, y: e.y, t: 0, life: 1.2 });
  }
}

function drawBot(b) {
  if (!b.alive && b.cause === 'ring-out') return;
  g.save(); g.translate(b.x, b.y); g.rotate(b.a);
  const rank = p => p.t === 'core' ? 2 : p.t === 'frame' || p.t === 'armor' || p.t === 'ballast' || p.t === 'girder' ? 0 : 1;
  for (const p of PAPER ? [...b.parts].sort((u, v) => rank(u) - rank(v)) : b.parts) {
    if (!p.alive) continue; const x = p.lx, y = p.ly, t = p.t;
    if (PAPER && p.root && (ART['p_' + t] || t === 'drill')) continue;
    g.fillStyle = COL[t] || '#888'; g.strokeStyle = '#1b1b1f'; g.lineWidth = 0.7;
    g.globalAlpha = 0.55 + 0.45 * Math.max(0, p.hp / p.def.hp);
    if (PAPER) paperPart(b, p, x, y, t);
    else if (t === 'wheel' || t === 'balloon' || t === 'bumper') { g.beginPath(); g.arc(x, y, t === 'balloon' ? 3.6 : 3, 0, 7); g.fill(); g.stroke(); if (t === 'wheel') { g.fillStyle = '#888'; g.beginPath(); g.arc(x, y, 1, 0, 7); g.fill(); } }
    else if (t === 'spike') { g.beginPath(); for (let k = 0; k < 8; k++) { const a = k * Math.PI / 4, r = k % 2 ? 1.6 : 3.6; g.lineTo(x + Math.cos(a) * r, y + Math.sin(a) * r); } g.closePath(); g.fill(); g.stroke(); }
    else { g.beginPath(); g.roundRect(x - 3, y - 3, 6, 6, 1.2); g.fill(); g.stroke(); }
    g.globalAlpha = 1;
    const spr = PAPER && (ART['p_' + t] || t === 'drill'); if (p.root) continue;
    if (p.def.dir && !spr) { const a = (p.ang !== undefined && p.on ? p.ang - b.a : p.dir); g.strokeStyle = '#111'; g.lineWidth = 1.4; g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(a) * 5, y + Math.sin(a) * 5); g.stroke(); }
    if (t === 'core' && b.jet) { g.fillStyle = '#ffb02e'; g.beginPath(); g.moveTo(x - 2.2, y + 3); g.lineTo(x, y + 9 + (f.tick % 4)); g.lineTo(x + 2.2, y + 3); g.fill(); }
    if (t === 'core' && spr) { g.strokeStyle = TEAM[b.side]; g.lineWidth = .9; g.strokeRect(x - 3.9, y - 3.9, 7.8, 7.8); }
    else if (t === 'core') { g.fillStyle = '#fff'; g.beginPath(); g.arc(x - 1.2, y - .5, 1.1, 0, 7); g.arc(x + 1.2, y - .5, 1.1, 0, 7); g.fill(); g.fillStyle = '#111'; g.beginPath(); g.arc(x - 1.2 + (b.side ? -.3 : .3), y - .5, .5, 0, 7); g.arc(x + 1.2 + (b.side ? -.3 : .3), y - .5, .5, 0, 7); g.fill(); g.strokeStyle = TEAM[b.side]; g.lineWidth = 1; g.strokeRect(x - 3, y - 3, 6, 6); }
    else if (GLYPH[t] && !spr) { g.fillStyle = PAPER ? '#2a1a0a' : '#fff'; g.font = PAPER ? 'bold 4.2px ' + MARKER : 'bold 4px sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(GLYPH[t], x, y + .3); }
    if (p.on && t === 'thruster') { g.fillStyle = '#ffd23d'; g.beginPath(); g.moveTo(x - Math.cos(p.dir) * 3, y - Math.sin(p.dir) * 3 - 1.5); g.lineTo(x - Math.cos(p.dir) * 9, y - Math.sin(p.dir) * 9); g.lineTo(x - Math.cos(p.dir) * 3, y - Math.sin(p.dir) * 3 + 1.5); g.fill(); }
  }
  g.restore();
  for (const p of b.parts) if (p.alive && p.on && p.t === 'flamer') { const a = p.ang, fl = (hash(stopFrame * 13 + p.i) & 7); g.fillStyle = 'rgba(255,150,40,.55)'; g.beginPath(); g.moveTo(p.wx, p.wy); g.arc(p.wx, p.wy, 32 + fl, a - .38, a + .38); g.fill(); g.fillStyle = 'rgba(255,225,90,.7)'; g.beginPath(); g.moveTo(p.wx, p.wy); g.arc(p.wx, p.wy, 20 + fl, a - .22, a + .22); g.fill(); }
  if (!b.shieldOn && b.shieldT > 0 && b.shield > 0) { g.strokeStyle = 'rgba(160,230,255,.6)'; g.lineWidth = .7; g.setLineDash([2, 3]); g.beginPath(); g.arc(b.x, b.y, (b.rad + 3) * Math.min(1, b.shieldT / 0.7), 0, 7); g.stroke(); g.setLineDash([]); }
  if (b.shieldOn) { g.strokeStyle = 'rgba(160,230,255,.9)'; g.fillStyle = 'rgba(160,230,255,.18)'; g.lineWidth = 1; g.beginPath(); g.arc(b.x, b.y, b.rad + 3, 0, 7); g.fill(); g.stroke(); }
  g.fillStyle = TEAM[b.side]; g.font = 'bold 6px sans-serif'; g.textAlign = 'center'; g.fillText(b.name, b.x, b.y - b.rad - 6);
}

function draw(dt) {
  if (f.terrainDirty) drawTerrain();
  g.setTransform(S, 0, 0, S, 0, 0);
  const sky = g.createLinearGradient(0, 0, 0, H); sky.addColorStop(0, '#8fd3ff'); sky.addColorStop(1, '#ffe9c4'); g.fillStyle = sky; g.fillRect(0, 0, W, H);
  if (PAPER) { g.imageSmoothingEnabled = true; g.drawImage(ART.sky, 0, 0, W, H); for (let c = 0; c < 4; c++) { const k = hash(f.seed * 13 + c * 101); paperCloud(60 + c * 170 + (k & 63), 34 + (k >> 8 & 31), .8 + (k >> 16 & 7) / 10); } }
  // camera: frame both bots, closer when they are close together
  { const a = f.bots[0], b = f.bots[1], live = [a, b].filter(q => q.alive || q.cause !== 'ring-out'), xs = live.map(q => q.x), ys = live.map(q => q.y);
    let tz = 1, tx = W / 2, ty = H / 2;
    if ($('zoom') && $('zoom').checked && live.length) { const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
      tz = Math.max(1, Math.min(2.6, W / (x1 - x0 + 230), H / (y1 - y0 + 190))); tx = (x0 + x1) / 2; ty = (y0 + y1) / 2 - 12; }
    cam.z += (tz - cam.z) * .1; const hw = W / 2 / cam.z, hh = H / 2 / cam.z; tx = Math.max(hw, Math.min(W - hw, tx)); ty = Math.max(hh, Math.min(H - hh, ty));
    cam.x += (tx - cam.x) * .12; cam.y += (ty - cam.y) * .12; cam.x = Math.max(hw, Math.min(W - hw, cam.x)); cam.y = Math.max(hh, Math.min(H - hh, cam.y));
    g.setTransform(S * cam.z, 0, 0, S * cam.z, S * (W / 2 - cam.x * cam.z), S * (H / 2 - cam.y * cam.z)); }
  for (const z of f.fans) { g.fillStyle = 'rgba(255,255,255,.16)'; g.fillRect(z.x0, z.y0, z.x1 - z.x0, z.y1 - z.y0); g.fillStyle = 'rgba(255,255,255,.7)'; g.font = '10px sans-serif'; g.textAlign = 'center'; for (let y = 60; y < 200; y += 40) g.fillText(z.ax > 0 ? '→ → →' : '← ← ←', (z.x0 + z.x1) / 2 + ((f.t * 40 * Math.sign(z.ax)) % 12), y); }
  g.imageSmoothingEnabled = PAPER; if (PAPER) { g.globalAlpha = .25; g.filter = 'brightness(0)'; g.drawImage(tcv, 1.2, 1.8, W, H); g.filter = 'none'; g.globalAlpha = 1; } g.drawImage(tcv, 0, 0, W, H);
  for (const p of f.pads) { g.fillStyle = '#e23d3d'; g.fillRect(p.x - p.w / 2, p.y - 3, p.w, 3); g.fillStyle = '#fff'; g.fillRect(p.x - p.w / 2 + 2, p.y - 3, p.w - 4, 1); }
  for (const v of f.vents) { g.fillStyle = '#444'; g.fillRect(v.x - 5, v.y - 2, 10, 3); if (v.on) { g.fillStyle = 'rgba(255,255,255,.55)'; g.fillRect(v.x - 8, v.y - 110, 16, 108); } }
  for (const m of f.mines) if (!m.dead) { g.fillStyle = m.owner < 0 ? '#333' : TEAM[m.owner]; g.beginPath(); g.arc(m.x, m.y, 2.5, 0, 7); g.fill(); if (m.age > 1 && (f.tick >> 3) % 2) { g.fillStyle = '#ff2'; g.fillRect(m.x - .6, m.y - 4, 1.2, 1.2); } }
  for (const c of f.crates) if (!c.dead) { const kc = { health: '#e23d3d', energy: '#f2c230' }[c.kind]; if (c.drop && !f.terrain[((c.y + 5) | 0) * W + (c.x | 0)]) { g.strokeStyle = '#555'; g.lineWidth = .5; g.beginPath(); g.moveTo(c.x - 4, c.y - 4); g.lineTo(c.x - 7, c.y - 14); g.moveTo(c.x + 4, c.y - 4); g.lineTo(c.x + 7, c.y - 14); g.stroke(); if (PAPER && ART.p_chute) g.drawImage(ART.p_chute, c.x - 9, c.y - 24, 18, 18); else { g.fillStyle = '#fff'; g.beginPath(); g.arc(c.x, c.y - 14, 8, Math.PI, 0); g.fill(); } } g.fillStyle = '#c9965a'; g.fillRect(c.x - 4, c.y - 4, 8, 8); g.strokeStyle = '#6b4a22'; g.strokeRect(c.x - 4, c.y - 4, 8, 8); g.fillStyle = kc; g.fillRect(c.x - 1, c.y - 3, 2, 6); g.fillRect(c.x - 3, c.y - 1, 6, 2); }
  for (const q of f.props) if (q.alive) { g.save(); g.translate(q.x, q.y); g.rotate(q.a); g.fillStyle = q.kind === 'keg' ? '#a6532a' : '#7d7f86'; g.strokeStyle = '#222'; g.lineWidth = .8; g.beginPath(); g.arc(0, 0, q.r, 0, 7); g.fill(); if (PAPER) { g.save(); g.clip(); if (q.kind === 'keg') { g.drawImage(ART.wood, -q.r, -q.r, q.r * 2, q.r * 2); g.fillStyle = '#c0392b'; g.fillRect(-q.r, -1.2, q.r * 2, 2.4); } else g.drawImage(ART.ball, -q.r - 1, -q.r - 1, q.r * 2 + 2, q.r * 2 + 2); g.restore(); g.strokeStyle = 'rgba(58,34,14,.7)'; g.lineWidth = .5; g.stroke(); } else { g.stroke(); g.beginPath(); g.moveTo(-q.r, 0); g.lineTo(q.r, 0); g.stroke(); } g.restore(); }
  for (const b of f.bots) drawBot(b);
  for (const q of f.shells) { g.fillStyle = q.kind === 'anvil' ? '#222' : q.kind === 'flare' ? '#ff3d6e' : q.kind === 'hook' ? '#6ab7c9' : '#1c1c1c'; const r = q.kind === 'anvil' ? 5 : q.kind === 'bomblet' ? 1.5 : 2.3; if (q.kind === 'anvil') g.fillRect(q.x - 5, q.y - 4, 10, 7); else if (PAPER && (q.kind === 'shell' || q.kind === 'popcorn' || q.kind === 'grenade' || q.kind === 'bomblet')) { g.save(); g.beginPath(); g.arc(q.x, q.y, r + .6, 0, 7); g.clip(); g.drawImage(ART.ball, q.x - r - 1, q.y - r - 1, r * 2 + 2, r * 2 + 2); if (q.kind === 'grenade') { g.globalAlpha = .45; g.fillStyle = '#3f7d4f'; g.fillRect(q.x - 4, q.y - 4, 8, 8); } g.restore(); g.globalAlpha = 1; } else { g.beginPath(); g.arc(q.x, q.y, r, 0, 7); g.fill(); } }
  for (const pd of f.pending) if (!pd.done) { g.strokeStyle = '#ff3d6e'; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(pd.x, 0); g.lineTo(pd.x, H); g.stroke(); g.setLineDash([]); }
  // goo
  g.fillStyle = 'rgba(96,214,60,.92)'; g.beginPath(); g.moveTo(0, H); for (let x = 0; x <= W; x += 8) g.lineTo(x, f.gooY + (PAPER ? ((hash(x + stopFrame * 31) & 7) - 3.5) * .5 : Math.sin(x * .05 + f.t * 3) * 1.5)); g.lineTo(W, H);
  if (PAPER) { g.save(); g.clip(); g.globalAlpha = .93; const gh = 44; for (let y = f.gooY - 4, r = 0; y < H; y += gh, r++) { g.save(); if (r % 2) { g.translate(0, 2 * y + gh); g.scale(1, -1); } g.drawImage(ART.goo, 0, y, W, gh); g.restore(); } g.restore(); g.globalAlpha = 1; } else g.fill();
  // effects
  const keep = [];
  for (const e of fx) {
    e.t += dt; const u = e.t / e.life; if (u >= 1) continue; keep.push(e); g.globalAlpha = 1 - u;
    if (e.k === 'boom' && PAPER) paperBoom(e.x, e.y, e.r, u);
    else if (e.k === 'boom') { g.fillStyle = '#fff3b0'; g.beginPath(); g.arc(e.x, e.y, e.r * (0.5 + u * 0.7), 0, 7); g.fill(); g.strokeStyle = '#ff7b00'; g.lineWidth = 2; g.stroke(); }
    else if (e.k === 'bit') { e.x += e.vx * dt; e.y += e.vy * dt; e.vy += 220 * dt; g.fillStyle = e.c; g.fillRect(e.x - 2, e.y - 2, 4, 4); }
    else if (e.k === 'txt') { g.fillStyle = '#fff'; g.strokeStyle = '#111'; g.lineWidth = 1.5; g.font = 'bold 9px ' + (PAPER ? MARKER : 'sans-serif'); g.textAlign = 'center'; g.strokeText(e.s, e.x, e.y - u * 10); g.fillText(e.s, e.x, e.y - u * 10); }
    else if (e.k === 'zap') { g.strokeStyle = '#fff86b'; g.lineWidth = 2; g.beginPath(); g.moveTo(e.x + 10, 0); g.lineTo(e.x - 6, e.y * .4); g.lineTo(e.x + 5, e.y * .7); g.lineTo(e.x, e.y); g.stroke(); }
    else if (e.k === 'line') { g.strokeStyle = e.c; g.lineWidth = 1.5; g.beginPath(); g.moveTo(e.x, e.y); g.lineTo(e.x2, e.y2); g.stroke(); }
    else if (e.k === 'ring') { g.strokeStyle = '#fff'; g.lineWidth = 2; g.beginPath(); g.arc(e.x, e.y, 48 * u, 0, 7); g.stroke(); }
    else if (e.k === 'mark') { g.fillStyle = '#ff3d6e'; g.beginPath(); g.arc(e.x, e.y, 3, 0, 7); g.fill(); }
    g.globalAlpha = 1;
  }
  fx = keep;
  // HUD
  g.setTransform(S, 0, 0, S, 0, 0);
  g.font = 'bold 8px sans-serif'; g.textBaseline = 'alphabetic';
  f.bots.forEach((b, s) => {
    const x = s ? W - 170 : 10; g.fillStyle = 'rgba(0,0,0,.35)'; g.fillRect(x, 8, 160, 9); g.fillStyle = TEAM[s]; g.fillRect(x, 8, 160 * Math.max(0, b.core.hp) / 100, 9);
    g.fillStyle = '#fff'; g.textAlign = s ? 'right' : 'left'; g.fillText(b.name + '  ' + Math.max(0, Math.round(b.core.hp)), s ? x + 157 : x + 3, 15.5);
    g.fillStyle = 'rgba(0,0,0,.3)'; g.fillRect(x, 18.5, 160, 3); g.fillStyle = '#f2c230'; const ew = 160 * b.energy / Math.max(150, b.energyMax); g.fillRect(s ? x + 160 - ew : x, 18.5, ew, 3); g.fillStyle = 'rgba(0,0,0,.45)'; const mw = 160 * b.energyMax / Math.max(150, b.energyMax); g.fillRect(s ? x + 160 - mw - .5 : x + mw, 18, .7, 4);
    const roots = b.parts.filter(p => !p.root), n = roots.filter(p => p.alive).length; g.fillStyle = '#123'; g.font = '6px sans-serif'; g.fillText('battery ' + Math.round(b.energy) + ' of ' + b.energyMax + ', ' + n + ' of ' + roots.length + ' parts, weighs ' + Math.round(b.m0) + (b.shieldMax ? ', bubble ' + Math.round(b.shield) : ''), s ? x + 160 : x, 29); g.font = 'bold 8px sans-serif';
  });
  g.textAlign = 'center'; g.fillStyle = '#123'; g.fillText(f.t.toFixed(1) + ' s', W / 2, 15);
  g.font = '6px sans-serif'; { const hz = f.hazards[0], label = { wind: 'wind ' + (f.wind > 0 ? '→ ' : '← ') + Math.abs(f.wind), kegs: 'powder kegs', boulder: 'boulders', mines: 'mines', fan: 'crosswind fan', vent: 'steam vents', storm: 'lightning hits the highest bot' }[hz] || 'calm'; g.fillText(f.mapType + '  ·  ' + label + (f.t > f.floodAt ? '  ·  GOO RISING' : ''), W / 2, 24); }
  if (f.result) {
    const r = f.result, wn = r.winner < 0 ? null : f.bots[r.winner], ls = r.winner < 0 ? null : f.bots[1 - r.winner];
    const why = r.winner < 0 ? 'Both went down together' : r.reason === 'ring-out' ? ls.name + (r.how === 'knocked out' ? ' was knocked out of the arena' : r.how === 'caught by the flood' ? ' was caught by the rising goo' : ' fell in the goo') : r.reason === 'destroyed' ? ls.name + "'s core was destroyed" : 'Time ran out, more health left';
    g.fillStyle = 'rgba(0,0,0,.55)'; g.fillRect(W / 2 - 130, 60, 260, 40); g.fillStyle = wn ? TEAM[r.winner] : '#fff'; g.font = 'bold 16px sans-serif'; g.fillText(wn ? wn.name.toUpperCase() + ' WINS' : 'DRAW', W / 2, 79);
    g.fillStyle = '#fff'; g.font = '8px sans-serif'; g.fillText(why + ' at ' + r.t.toFixed(1) + ' s', W / 2, 92);
  }
}

function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000 || 0); last = now;
  if (f) {
    if (!paused) { acc += dt * speed * 60; let n = 0; while (acc >= 1 && n < 40) { acc -= 1; n++;
      if (!f.result) { if (f.tick % DECIDE_EVERY === 0) decide(f, bots); if (human) f.bots[0].act = humanAct(); step(f); eat(f.events); } } }
    accDraw += paused ? 0 : dt * Math.min(speed, 2); const fi = Math.floor(now / (1000 / 12));
    if (!(PAPER && $('stop') && $('stop').checked) || fi !== lastFi) { lastFi = fi; stopFrame = fi; draw(accDraw); accDraw = 0; }
  }
  requestAnimationFrame(frame);
}
// parts table
$('parts').innerHTML = Object.entries(PARTS).map(([k, d]) => `<tr><td><span class="sw" style="background:${COL[k]}"></span>${k}</td><td>${d.group}</td><td>${d.cost}</td><td>${d.mass}</td><td>${d.hp}</td><td>${d.drain ? d.drain + ' a second' : d.energy ? d.energy + ' a shot' : ''}</td><td>${{ big: '2 by 2', long: '2 long', tall: '2 wide', down: '2 tall' }[d.shape] || ''}</td><td>${d.what}</td></tr>`).join('');
window.__bb = { get f() { return f; }, start, set paused(v) { paused = v; }, step: n => { for (let i = 0; i < n && !f.result; i++) { if (f.tick % DECIDE_EVERY === 0) decide(f, bots); step(f); eat(f.events); } } };
start(); requestAnimationFrame(frame);
