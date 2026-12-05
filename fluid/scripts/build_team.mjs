// Bundles BattleBench Fluid Team v2 (3v3/5v5 Interactive Pincers/Whip-Tails/Shields + Fuel + Limited Vision + Lights!)
import { readFileSync, writeFileSync, mkdirSync, existsSync, readdirSync } from 'node:fs';

const strip = s => s.replace(/^import[\s\S]*?from\s+['"][^'"]+['"];?\s*$/gm, '').replace(/^export /gm, '');
const trainedDir = new URL('../trained/', import.meta.url);
const localPolicies = {};
let teamCortex = null;
let baselineCortex = null;

if (existsSync(trainedDir)) {
  for (const fn of readdirSync(trainedDir)) {
    if (fn.endsWith('_s1.json')) {
      localPolicies[fn.replace(/\.json$/, '')] = JSON.parse(readFileSync(new URL(fn, trainedDir), 'utf8'));
    } else if (fn === 'team_cortex_3v3.json') {
      teamCortex = JSON.parse(readFileSync(new URL(fn, trainedDir), 'utf8'));
    } else if (fn === 'baseline_v2_cortex.json') {
      baselineCortex = JSON.parse(readFileSync(new URL(fn, trainedDir), 'utf8'));
    }
  }
}

const js =
  'globalThis.__LOCAL_POLICIES = ' + JSON.stringify(localPolicies) + ';\n' +
  'globalThis.__TEAM_CORTEX = ' + JSON.stringify(teamCortex) + ';\n' +
  'globalThis.__BASELINE_CORTEX = ' + JSON.stringify(baselineCortex) + ';\n' +
  ['sim', 'localnet', 'organisms', 'cortex', 'team_sim', 'team_viewer']
    .map(n => strip(readFileSync(new URL(`../src/${n}.js`, import.meta.url), 'utf8')))
    .join('\n');

const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BattleBench Fluid 3v3 — Apex Evolution Champions vs Baseline Arena</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;background:#040a12;color:#e2e8f0;font:14px/1.45 system-ui,-apple-system,sans-serif}
  main{max-width:1240px;margin:0 auto;padding:12px 16px 28px}
  canvas{width:100%;height:auto;border-radius:14px;display:block;background:#061422;box-shadow:0 14px 44px rgba(0,0,0,.65);cursor:crosshair;border:1px solid #16304b}
  .bar{display:flex;flex-wrap:wrap;gap:7px;align-items:center;margin:6px 0 10px;background:#071320;border:1px solid #16304b;border-radius:11px;padding:8px 12px}
  .brand{font-weight:800;font-size:15px;color:#38bdf8;margin-right:4px}
  select,input,button{font:inherit;padding:5px 8px;border-radius:7px;border:1px solid #1e3a52;background:#0d2133;color:inherit;font-size:12.5px}
  button{cursor:pointer}button:hover{background:#16344f}
  button.primary{background:#0284c7;border-color:#38bdf8;color:#fff;font-weight:600}
  input[type=number]{width:56px}
  label{display:inline-flex;align-items:center;gap:4px;cursor:pointer;user-select:none;font-size:12px;color:#bae6fd}
  .info{display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;margin-top:8px;padding:9px 12px;background:#081624;border:1px solid #16304b;border-radius:9px;font-size:12.5px;color:#cbd5e1}
  .legend{color:#94a3b8;font-size:12px;margin-top:6px}
</style></head><body><main>
<div class="bar">
  <span class="brand">BattleBench Fluid · 3v3 Evolution Arena</span>
  <select id="modeSize">
    <option value="3" selected>3v3 Team Soccer</option>
    <option value="5">5v5 Swarm</option>
    <option value="2">2v2 Duo</option>
    <option value="1">1v1 Fuel Duel</option>
  </select>
  <select id="preset">
    <option value="champ_vs_spec" selected>Gen-3 Champions vs Old Specialists (v2)</option>
    <option value="champ_vs_swim">Gen-3 Champions vs Pure Swimmers (v2)</option>
    <option value="champ_mirror">Gen-3 Champions Mirror (Moray · Corsair · Trident)</option>
    <option value="apex_heavy">Turbo Striker Squad (Moray · Moray · Corsair)</option>
    <option value="specialists">Old Specialists (Thresher · Mantis · Bulwark)</option>
    <option value="clash">Old Specialists vs Pure Swimmers</option>
    <option value="moray">All Moray (Supersonic Whip-Eel)</option>
    <option value="corsair">All Corsair (Twin-Javelin Oar-Striker)</option>
    <option value="trident">All Trident (3-Prong Oar-Sniper)</option>
    <option value="kraken">All Kraken (Tentacle Grappler)</option>
  </select>
  <span>seed</span><input id="seed" type="number" value="5">
  <button id="go" class="primary">Kickoff</button>
  <button id="next">Next</button>
  <button id="pause">Pause</button>
  <select id="speed"><option value="1">1x</option><option value="0.5">0.5x</option><option value="2">2x</option></select>
  <label><input id="chkLights" type="checkbox" checked> Lights</label>
  <label><input id="chkFuel" type="checkbox" checked> Fuel</label>
  <label><input id="chkWaves" type="checkbox" checked> Waves</label>
  <label><input id="chkVision" type="checkbox"> Vision Rings</label>
</div>
<canvas id="cv"></canvas>
<div class="info">
  <div id="squadInfo"></div>
  <div><b style="color:#22d3ee">Moray:</b> supersonic whip-eel &nbsp;·&nbsp; <b style="color:#f43f5e">Corsair:</b> twin-javelin oar-striker &nbsp;·&nbsp; <b style="color:#a78bfa">Trident:</b> 3-prong trap-sniper</div>
</div>
<div class="legend">Blue runs the newly evolved <b>Compact Optic-Tectum (992-param)</b> brain; in vs-Baseline presets Red runs the frozen original v2 brain for live head-to-head comparison. <b>Click anywhere</b> to drop the orb!</div>
<script>${js}</script></body></html>`;

mkdirSync(new URL('../dist/', import.meta.url), { recursive: true });
writeFileSync(new URL('../dist/fluid_team.html', import.meta.url), html);
console.log(`built dist/fluid_team.html ${Math.round(html.length / 1024)} KB (local brains: ${Object.keys(localPolicies).length}, champ arch: ${teamCortex?.arch || 'flat'}, baseline: ${baselineCortex ? 'YES' : 'NO'})`);
