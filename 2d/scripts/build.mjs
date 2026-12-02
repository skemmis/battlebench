// Bundles the source files, rough papercraft art, and latest model-designed challengers into one self-contained playable page.
import { readFileSync, writeFileSync, mkdirSync, readdirSync, existsSync } from 'node:fs';
import { PARTS } from '../src/sim.js';
const strip = s => s.replace(/^import .*$/gm, '').replace(/^export /gm, '');
const adir = new URL('../art/', import.meta.url), art = {};
if (existsSync(adir) && !process.env.NO_ART) for (const fn of readdirSync(adir)) if ((fn.endsWith('.jpg') || fn.endsWith('.png')) && (!fn.startsWith('p_') || PARTS[fn.slice(2, -4)] || fn === 'p_chute.png' || fn === 'p_keg.png' || fn === 'p_boulder.png')) art[fn.slice(0, -4)] = 'data:image/' + (fn.endsWith('.png') ? 'png' : 'jpeg') + ';base64,' + readFileSync(new URL(fn, adir)).toString('base64');
const subPath = new URL('../submissions/latest.json', import.meta.url);
const challengers = existsSync(subPath) ? JSON.parse(readFileSync(subPath, 'utf8')) : [];
const leaguePath = new URL('../trained/league/main.json', import.meta.url);
const rlNet = existsSync(leaguePath) ? JSON.parse(readFileSync(leaguePath, 'utf8')) : null;
const srcs = rlNet ? ['sim', 'bots', 'rlobs', 'rlact', 'rlnet', 'viewer'] : ['sim', 'bots', 'viewer'];
const js = 'globalThis.__ART = ' + JSON.stringify(art) + ';\nglobalThis.__CHALLENGERS = ' + JSON.stringify(challengers) + ';\nglobalThis.__RLNET = ' + JSON.stringify(rlNet) + ';\n' + srcs.map(n => strip(readFileSync(new URL(`../src/${n}.js`, import.meta.url), 'utf8'))).join('\n');
const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BattleBench 2D — Papercraft Arena</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;background:#1b1815;color:#f3ede2;font:14px/1.45 system-ui,-apple-system,sans-serif}
  main{max-width:1180px;margin:0 auto;padding:12px 16px 36px}
  canvas{width:100%;height:auto;border-radius:10px;display:block;background:#8fd3ff;box-shadow:0 8px 28px rgba(0,0,0,.45)}
  .bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0 10px}
  .brand{font-weight:800;letter-spacing:.3px;font-size:16px;color:#ffd27d;margin-right:4px}
  select,input,button{font:inherit;padding:5px 10px;border-radius:7px;border:1px solid #4d4339;background:#2a2520;color:inherit}
  button{cursor:pointer;transition:background .12s,transform .08s}
  button:hover{background:#3a332b}
  button.primary{background:#d46b2c;border-color:#e5884a;color:#fff;font-weight:600}
  button.primary:hover{background:#e37a3a}
  input[type=number]{width:66px}
  label{display:inline-flex;align-items:center;gap:5px;cursor:pointer;user-select:none}
  .cards{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:10px 0 6px}
  .card{background:#26211c;border:1px solid #3c342b;border-radius:8px;padding:8px 12px;font-size:13px;color:#d8cfc2}
  .card.blue{border-left:4px solid #3d8bff}.card.red{border-left:4px solid #ff5a4d}
  .controls{color:#a89e90;font-size:12.5px;margin:4px 0 14px}
  details.workshop{background:#24201b;border:1px solid #3f372e;border-radius:10px;padding:10px 14px;margin:12px 0}
  details.workshop summary{cursor:pointer;font-weight:700;font-size:15px;color:#ffd27d;list-style:none;display:flex;align-items:center;justify-content:space-between}
  .ws-wrap{display:grid;grid-template-columns:1.25fr 1fr;gap:16px;margin-top:12px;align-items:start}
  .grid{display:grid;grid-template-columns:repeat(9,1fr);gap:4px;background:#191613;padding:8px;border-radius:8px;border:1px solid #3b332a}
  .cell{aspect-ratio:1;background:#2b2620;border:1px dashed #463d33;border-radius:5px;display:flex;align-items:center;justify-content:center;position:relative;cursor:pointer;overflow:hidden}
  .cell:hover{border-color:#ffd27d;background:#362f28}
  .cell.occ{border-style:solid;border-color:#685b4c;background:#342e27}
  .cell.core{border-color:#3d8bff;background:#263244}
  .cell img{max-width:90%;max-height:90%;object-fit:contain;pointer-events:none}
  .cell .tag{position:absolute;bottom:1px;right:2px;font-size:9px;color:#d7ccb8;background:rgba(0,0,0,.55);padding:0 2px;border-radius:2px}
  .palette{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;max-height:270px;overflow:auto;padding-right:2px}
  .pbtn{display:flex;flex-direction:column;align-items:center;gap:2px;padding:5px 4px;font-size:11px;border-radius:6px;border:1px solid #443b31;background:#2c2722;text-align:center}
  .pbtn.sel{border-color:#ffd27d;background:#443829;box-shadow:0 0 0 1px #ffd27d}
  .pbtn img{width:28px;height:28px;object-fit:contain}
  .ws-bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:8px 0}
  .ws-status{font-size:12.5px;padding:6px 10px;border-radius:6px;background:#1c1915;margin-top:6px}
  .ws-status.bad{color:#ff8a80;border:1px solid #6b2e2a}.ws-status.ok{color:#a8e6a3;border:1px solid #2e5c2c}
  table{border-collapse:collapse;width:100%;margin-top:8px;font-size:13px}
  td,th{text-align:left;padding:4px 8px;border-bottom:1px solid #332d26}
  .sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}
  h2{font-size:15px;margin:18px 0 4px;color:#ffd27d}
  @media(max-width:860px){.cards,.ws-wrap{grid-template-columns:1fr}}
</style></head><body><main>
<div class="bar">
  <span class="brand">BattleBench 2D</span>
  <select id="a"></select> <span>vs</span> <select id="b"></select>
  <span>on</span> <select id="map"><option value="">random map</option></select>
  <span>seed</span> <input id="seed" type="number" value="1">
  <button id="go" class="primary">Fight</button>
  <button id="next">Next map</button>
  <button id="pause">Pause</button>
  <select id="speed"><option value="1">1x</option><option value="0.25">0.25x</option><option value="2">2x</option><option value="4">4x</option></select>
  <label><input id="human" type="checkbox"> <b>Play (drive Blue)</b></label>
  <label><input id="zoom" type="checkbox" checked> follow cam</label>
</div>
<canvas id="cv"></canvas>
<div class="cards"><div class="card blue" id="ideaA"></div><div class="card red" id="ideaB"></div></div>
<div class="controls"><b>Controls when driving Blue:</b> A/D move · W hop &amp; mid-air boosters · Q/E tilt · Mouse aims, hold click to fire (farther = more power) · Shift = shield / thrusters / drill · Space = place girder (angled by aim) or ice wall / floor ice patch.</div>
<details class="workshop"><summary><span>Homemade Bot Workshop — Click to Build or Tweak a Bot</span><span style="font-size:12px;color:#b8ad9e">9×5 blueprint grid</span></summary>
  <div class="ws-wrap">
    <div>
      <div class="ws-bar">
        <input id="ws-name" value="My Bot" style="width:130px">
        <button id="ws-copy">Copy Blue Bot</button>
        <button id="ws-clear">Reset to Core</button>
        <button id="ws-fight" class="primary">Send to Arena (Blue)</button>
      </div>
      <div class="grid" id="ws-grid"></div>
      <div class="ws-status ok" id="ws-status"></div>
    </div>
    <div>
      <div class="ws-bar">
        <span style="font-size:12px;color:#b8ad9e">Facing:</span>
        <button class="dirbtn" data-d="0">→ 0°</button>
        <button class="dirbtn" data-d="-90">↑ -90°</button>
        <button class="dirbtn" data-d="180">← 180°</button>
        <button class="dirbtn" data-d="90">↓ 90°</button>
        <button class="dirbtn" data-d="-30">↗ -30°</button>
        <button class="dirbtn" data-d="erase">Eraser</button>
      </div>
      <div class="palette" id="ws-pal"></div>
      <div id="ws-tip" style="font-size:12px;color:#c9bfb0;margin-top:8px"></div>
    </div>
  </div>
</details>
<details style="margin-top:12px"><summary style="cursor:pointer;color:#ffd27d;font-weight:700">Parts Reference (22 parts)</summary>
<table><thead><tr><th>Part</th><th>Kind</th><th>Cost</th><th>Mass</th><th>HP</th><th>Battery</th><th>Size</th><th>What it does</th></tr></thead><tbody id="parts"></tbody></table>
</details>
</main><script>${js}</script></body></html>`;
mkdirSync(new URL('../dist/', import.meta.url), { recursive: true });
writeFileSync(new URL('../dist/battlebench-2d.html', import.meta.url), html);
console.log('built dist/battlebench-2d.html', (html.length / 1024).toFixed(0) + ' KB (with', challengers.length, 'challengers)');
