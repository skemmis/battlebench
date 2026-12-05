// Bundles BattleBench Fluid top-down hydrodynamics, 4 many-part organisms, shared local segment brains, and microscope viewer.
import { readFileSync, writeFileSync, mkdirSync, existsSync, readdirSync } from 'node:fs';

const strip = s => s.replace(/^import[\s\S]*?from\s+['"][^'"]+['"];?\s*$/gm, '').replace(/^export /gm, '');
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
  'globalThis.__POLICIES = ' + JSON.stringify(policies) + ';\n' +
  ['sim', 'localnet', 'organisms', 'viewer'].map(n => strip(readFileSync(new URL(`../src/${n}.js`, import.meta.url), 'utf8'))).join('\n');

const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BattleBench Fluid — Emergent Microscopic Swimmers</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;background:#060e17;color:#e2e8f0;font:14px/1.45 system-ui,-apple-system,sans-serif}
  main{max-width:1160px;margin:0 auto;padding:12px 16px 32px}
  canvas{width:100%;height:auto;border-radius:12px;display:block;background:#071724;box-shadow:0 10px 34px rgba(0,0,0,.6);cursor:crosshair}
  .bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0 10px}
  .brand{font-weight:800;font-size:16px;color:#38bdf8;margin-right:4px}
  select,input,button{font:inherit;padding:5px 10px;border-radius:7px;border:1px solid #1e3a52;background:#0d2133;color:inherit}
  button{cursor:pointer}button:hover{background:#16344f}
  button.primary{background:#0284c7;border-color:#38bdf8;color:#fff;font-weight:600}
  button.primary:hover{background:#0369a1}
  button.tab{border-color:#264663}
  button.tab.active{background:#f59e0b;border-color:#fbbf24;color:#0b1220;font-weight:700}
  input[type=number]{width:62px}
  label{display:inline-flex;align-items:center;gap:5px;cursor:pointer;user-select:none;font-size:13px;color:#bae6fd}
  .cards{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:10px 0 6px}
  .card{background:#0b1b2b;border:1px solid #1b364d;border-radius:8px;padding:9px 12px;font-size:13px;color:#cbd5e1}
  .card.blue{border-left:4px solid #38bdf8}.card.red{border-left:4px solid #fb7185}
  .card.gold{border-left:4px solid #fbbf24;grid-column:1 / -1}
  .note{color:#94a3b8;font-size:12.5px;margin:6px 0}
  .hidden{display:none!important}
  @media(max-width:820px){.cards{grid-template-columns:1fr}}
</style></head><body><main>
<div class="bar">
  <span class="brand">BattleBench Fluid</span>
  <button id="tabForage" class="tab active">Stage 1 · Emergent Foraging</button>
  <button id="tabSoccer" class="tab">Stage 2 · 1v1 Fluid Soccer</button>
  <select id="solo"></select>
  <select id="a" class="hidden"></select> <span id="vsLbl" class="hidden">vs</span> <select id="b" class="hidden"></select>
  <button id="swap" class="hidden" title="Swap sides">⇄</button>
  <button id="randMatch" class="hidden" title="Random matchup">🎲</button>
  <span>seed</span> <input id="seed" type="number" value="7">
  <button id="go" class="primary">Restart</button>
  <button id="next">Next seed</button>
  <button id="pause">Pause</button>
  <select id="speed"><option value="1">1x</option><option value="0.25">0.25x</option><option value="0.5">0.5x</option><option value="2">2x</option></select>
  <label><input id="waves" type="checkbox" checked> neural wave glow</label>
</div>
<canvas id="cv"></canvas>
<div class="cards"><div class="card gold" id="cardA"></div><div class="card red hidden" id="cardB"></div></div>
<div class="note" id="noteBox"></div>
</main><script>${js}</script></body></html>`;

mkdirSync(new URL('../dist/', import.meta.url), { recursive: true });
writeFileSync(new URL('../dist/fluid.html', import.meta.url), html);
console.log('built dist/fluid.html', (html.length / 1024).toFixed(0) + ' KB', `(bundled ${Object.keys(policies).length} local segment brains)`);
