// Bundles the articulated contraptions sim, 7 wheel-free creatures, RL policy runner, any trained neural weights,
// rough-papercraft textures, and smooth 60 FPS viewer into one self-contained HTML page.
import { readFileSync, writeFileSync, mkdirSync, existsSync, readdirSync } from 'node:fs';

const strip = s => s.replace(/^import .*$/gm, '').replace(/^export /gm, '');
const artDir = new URL('../../2d/art/', import.meta.url);
const art = {};
for (const fn of ['sky.jpg', 'cardboard.jpg', 'goo.jpg', 'p_core.png', 'p_boulder.png']) {
  const p = new URL(fn, artDir);
  if (existsSync(p)) {
    art[fn.replace(/\.(jpg|png)$/, '')] = 'data:image/' + (fn.endsWith('.png') ? 'png' : 'jpeg') + ';base64,' + readFileSync(p).toString('base64');
  }
}
const activePrefixes = ['Strider', 'Raptor', 'Beetle', 'Scorpion', 'Grappler'];
const trainedDir = new URL('../trained/', import.meta.url);
const policies = {};
if (existsSync(trainedDir)) {
  for (const fn of readdirSync(trainedDir)) {
    if (fn.endsWith('.json')) {
      const key = fn.replace(/\.json$/, '');
      if (activePrefixes.some(p => key === p || key.startsWith(p + '_'))) {
        policies[key] = JSON.parse(readFileSync(new URL(fn, trainedDir), 'utf8'));
      }
    }
  }
}
const js =
  'globalThis.__ART = ' + JSON.stringify(art) + ';\n' +
  'globalThis.__POLICIES = ' + JSON.stringify(policies) + ';\n' +
  ['sim', 'rlobs', 'rlnet', 'walkers', 'bots', 'viewer'].map(n => strip(readFileSync(new URL(`../src/${n}.js`, import.meta.url), 'utf8'))).join('\n');

const hasPolicies = Object.keys(policies).length > 0;
const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BattleBench Contraptions — Walk, Push &amp; 1v1 Combat Arena</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;background:#1b1815;color:#f3ede2;font:14px/1.45 system-ui,-apple-system,sans-serif}
  main{max-width:1160px;margin:0 auto;padding:12px 16px 32px}
  canvas{width:100%;height:auto;border-radius:10px;display:block;background:#8fd3ff;box-shadow:0 8px 28px rgba(0,0,0,.45);cursor:crosshair}
  .bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0 10px}
  .brand{font-weight:800;font-size:16px;color:#ffd27d;margin-right:4px}
  select,input,button{font:inherit;padding:5px 10px;border-radius:7px;border:1px solid #4d4339;background:#2a2520;color:inherit}
  button{cursor:pointer}button:hover{background:#3a332b}
  button.primary{background:#d46b2c;border-color:#e5884a;color:#fff;font-weight:600}
  button.primary:hover{background:#e37a3a}
  button.tab{border-color:#625649}
  button.tab.active{background:#f59e0b;border-color:#fbbf24;color:#1b140d;font-weight:700}
  input[type=number]{width:62px}
  label{display:inline-flex;align-items:center;gap:5px;cursor:pointer;user-select:none}
  .cards{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:10px 0 6px}
  .card{background:#26211c;border:1px solid #3c342b;border-radius:8px;padding:9px 12px;font-size:13px;color:#d8cfc2}
  .card.blue{border-left:4px solid #3b82f6}.card.red{border-left:4px solid #ef4444}
  .card.gold{border-left:4px solid #f59e0b;grid-column:1 / -1}
  .note{color:#a89e90;font-size:12.5px;margin:6px 0}
  .hidden{display:none!important}
  @media(max-width:820px){.cards{grid-template-columns:1fr}}
</style></head><body><main>
<div class="bar">
  <span class="brand">BattleBench Contraptions</span>
  <button id="modeCoins" class="tab active">Stage 1 · Coin Course</button>
  <button id="modeCrate" class="tab">Stage 2 · Crate Push</button>
  <button id="modeSumo" class="tab">Stage 3 · 1v1 Combat</button>
  <select id="walker"></select>
  <select id="a" class="hidden"></select> <span id="vsLbl" class="hidden">vs</span> <select id="b" class="hidden"></select>
  <button id="swap" class="hidden" title="Swap sides">⇄</button>
  <button id="randMatch" class="hidden" title="Random matchup">🎲</button>
  <select id="tier"></select>
  <span>seed</span> <input id="seed" type="number" value="7">
  <button id="go" class="primary">Restart</button>
  <button id="next">Next seed</button>
  <button id="pause">Pause</button>
  <select id="speed"><option value="1">1x</option><option value="0.25">0.25x</option><option value="0.5">0.5x</option><option value="2">2x</option></select>
  <label><input id="zoom" type="checkbox"> follow cam</label>
</div>
<canvas id="cv"></canvas>
<div class="cards"><div class="card gold" id="ideaA"></div><div class="card red hidden" id="ideaB"></div></div>
<div class="note" id="noteBox"><b>Stage 1 · Coin Course:</b> Smooth muscle-servo walkers trained with an explicit speed bonus to sprint, stay upright, and climb every terrain. <b>Click anywhere in the arena</b> to drop a gold coin!</div>
</main><script>${js}</script></body></html>`;

mkdirSync(new URL('../dist/', import.meta.url), { recursive: true });
writeFileSync(new URL('../dist/contraptions.html', import.meta.url), html);
console.log('built dist/contraptions.html', (html.length / 1024).toFixed(0) + ' KB', hasPolicies ? `(bundled ${Object.keys(policies).length} trained policies)` : '(starter scripts)');
