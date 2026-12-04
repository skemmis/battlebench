// Bundles BattleBench Soccer physics, 4 articulated soccer bots, trained neural weights, and stadium viewer into one HTML file.
import { readFileSync, writeFileSync, mkdirSync, existsSync, readdirSync } from 'node:fs';

const strip = s => s.replace(/^import[\s\S]*?from\s+['"][^'"]+['"];?\s*$/gm, '').replace(/^export /gm, '');
const artDir = new URL('../../2d/art/', import.meta.url);
const art = {};
for (const fn of ['sky.jpg']) {
  const p = new URL(fn, artDir);
  if (existsSync(p)) {
    art[fn.replace(/\.(jpg|png)$/, '')] = 'data:image/jpeg;base64,' + readFileSync(p).toString('base64');
  }
}
const trainedDir = new URL('../trained/', import.meta.url);
const policies = {};
if (existsSync(trainedDir)) {
  for (const fn of readdirSync(trainedDir)) {
    if (fn.endsWith('.json')) {
      policies[fn.replace(/\.json$/, '')] = JSON.parse(readFileSync(new URL(fn, trainedDir), 'utf8'));
    }
  }
}

const js =
  'globalThis.__ART = ' + JSON.stringify(art) + ';\n' +
  'globalThis.__POLICIES = ' + JSON.stringify(policies) + ';\n' +
  ['sim', 'rlobs', 'rlnet', 'players', 'viewer'].map(n => strip(readFileSync(new URL(`../src/${n}.js`, import.meta.url), 'utf8'))).join('\n');

const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BattleBench Soccer — Articulated Physics Stadium</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;background:#161b22;color:#f3f4f6;font:14px/1.45 system-ui,-apple-system,sans-serif}
  main{max-width:1160px;margin:0 auto;padding:12px 16px 32px}
  canvas{width:100%;height:auto;border-radius:10px;display:block;background:#8fd3ff;box-shadow:0 8px 28px rgba(0,0,0,.45);cursor:crosshair}
  .bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0 10px}
  .brand{font-weight:800;font-size:16px;color:#4ade80;margin-right:4px}
  select,input,button{font:inherit;padding:5px 10px;border-radius:7px;border:1px solid #374151;background:#21262d;color:inherit}
  button{cursor:pointer}button:hover{background:#30363d}
  button.primary{background:#16a34a;border-color:#22c55e;color:#fff;font-weight:600}
  button.primary:hover{background:#15803d}
  button.tab{border-color:#4b5563}
  button.tab.active{background:#f59e0b;border-color:#fbbf24;color:#111827;font-weight:700}
  input[type=number]{width:62px}
  .cards{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:10px 0 6px}
  .card{background:#1f242c;border:1px solid #30363d;border-radius:8px;padding:9px 12px;font-size:13px;color:#d1d5db}
  .card.blue{border-left:4px solid #3b82f6}.card.red{border-left:4px solid #ef4444}
  .card.gold{border-left:4px solid #f59e0b;grid-column:1 / -1}
  .note{color:#9ca3af;font-size:12.5px;margin:6px 0}
  .hidden{display:none!important}
  @media(max-width:820px){.cards{grid-template-columns:1fr}}
</style></head><body><main>
<div class="bar">
  <span class="brand">BattleBench Soccer</span>
  <button id="tabSprint" class="tab">Stage 1 · Pitch Sprint</button>
  <button id="tabDrill" class="tab">Stage 2 · Shooting Drills</button>
  <button id="tabMatch" class="tab active">Stage 3 · 1v1 Soccer</button>
  <select id="solo" class="hidden"></select>
  <select id="a"></select> <span id="vsLbl">vs</span> <select id="b"></select>
  <button id="swap" title="Swap sides">⇄</button>
  <button id="randMatch" title="Random matchup">🎲</button>
  <select id="pitch"></select>
  <span>seed</span> <input id="seed" type="number" value="7">
  <button id="go" class="primary">Kickoff</button>
  <button id="next">Next seed</button>
  <button id="pause">Pause</button>
  <select id="speed"><option value="1">1x</option><option value="0.25">0.25x</option><option value="0.5">0.5x</option><option value="2">2x</option></select>
</div>
<canvas id="cv"></canvas>
<div class="cards"><div class="card blue" id="cardA"></div><div class="card red" id="cardB"></div></div>
<div class="note" id="noteBox"></div>
</main><script>${js}</script></body></html>`;

mkdirSync(new URL('../dist/', import.meta.url), { recursive: true });
writeFileSync(new URL('../dist/soccer.html', import.meta.url), html);
console.log('built dist/soccer.html', (html.length / 1024).toFixed(0) + ' KB', `(bundled ${Object.keys(policies).length} trained policies)`);
