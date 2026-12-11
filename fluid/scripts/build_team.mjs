// Bundles BattleBench Fluid Team Arena (V4 2v2 + Legacy v2 Baseline Compatibility!)
import { readFileSync, writeFileSync, mkdirSync, existsSync, readdirSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const fluidDir = path.resolve(__dirname, '..');

function usage() {
  return [
    'Usage: node fluid/scripts/build_team.mjs [options]',
    '',
    'Options:',
    '  --brain <path>        Champion cortex JSON path (default: fluid/trained/team_cortex_3v3.json)',
    '  --baseline <path>     Baseline opponent cortex JSON path (default: fluid/trained/baseline_v2_cortex.json)',
    '  --out <path>          Output HTML path (default: fluid/dist/fluid_team.html)',
    '  --trained-dir <path>  Directory to scan for *_s1_v2.json and *_s1.json swimmers (default: fluid/trained)',
    '  -h, --help            Show this help message',
  ].join('\n');
}

function fail(msg) {
  console.error(`build_team.mjs error: ${msg}`);
  process.exit(1);
}

function parseArgs(argv) {
  const opts = {
    brain: null,
    baseline: null,
    out: null,
    trainedDir: null,
    help: false,
  };
  const valueFlags = new Map([
    ['--brain', 'brain'],
    ['--baseline', 'baseline'],
    ['--out', 'out'],
    ['--trained-dir', 'trainedDir'],
  ]);

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--help' || arg === '-h') {
      opts.help = true;
      continue;
    }
    if (!arg.startsWith('--')) {
      fail(`unexpected positional argument: ${arg}`);
    }
    const eqIdx = arg.indexOf('=');
    let flag = arg;
    let val = null;
    if (eqIdx !== -1) {
      flag = arg.slice(0, eqIdx);
      val = arg.slice(eqIdx + 1);
      if (!valueFlags.has(flag)) fail(`unknown option: ${flag}`);
      if (!val) fail(`missing value for ${flag}`);
    } else {
      if (!valueFlags.has(flag)) fail(`unknown option: ${flag}`);
      if (i + 1 >= argv.length) fail(`missing value for ${flag}`);
      val = argv[++i];
      if (!val || val.startsWith('--')) fail(`missing value for ${flag}`);
    }
    opts[valueFlags.get(flag)] = val;
  }
  return opts;
}

function loadJsonFile(filePath, label) {
  if (!existsSync(filePath)) {
    fail(`${label} file not found: ${filePath}`);
  }
  try {
    return JSON.parse(readFileSync(filePath, 'utf8'));
  } catch (err) {
    fail(`failed to parse ${label} JSON (${filePath}): ${err.message}`);
  }
}

const cli = parseArgs(process.argv.slice(2));
if (cli.help) {
  console.log(usage());
  process.exit(0);
}

const trainedDir = cli.trainedDir
  ? path.resolve(process.cwd(), cli.trainedDir)
  : path.join(fluidDir, 'trained');

if (cli.trainedDir && !existsSync(trainedDir)) {
  fail(`--trained-dir directory not found: ${trainedDir}`);
}
if (existsSync(trainedDir) && !statSync(trainedDir).isDirectory()) {
  fail(`--trained-dir is not a directory: ${trainedDir}`);
}

const outPath = cli.out
  ? path.resolve(process.cwd(), cli.out)
  : path.join(fluidDir, 'dist', 'fluid_team.html');

// Load local swimmers (both certified *_s1_v2.json and legacy *_s1.json; exclude *_s2.json)
const localPolicies = {};
let nV1 = 0;
let nV2 = 0;
if (existsSync(trainedDir)) {
  for (const fn of readdirSync(trainedDir).sort()) {
    if (fn.endsWith('_s1_v2.json')) {
      localPolicies[fn.replace(/\.json$/, '')] = loadJsonFile(path.join(trainedDir, fn), fn);
      nV2++;
    } else if (fn.endsWith('_s1.json')) {
      localPolicies[fn.replace(/\.json$/, '')] = loadJsonFile(path.join(trainedDir, fn), fn);
      nV1++;
    }
  }
}

// Load champion & baseline cortices (explicit flags fail fast; defaults remain optional if absent)
let teamCortex = null;
if (cli.brain) {
  teamCortex = loadJsonFile(path.resolve(process.cwd(), cli.brain), '--brain');
} else {
  const defaultBrain = path.join(trainedDir, 'team_cortex_3v3.json');
  if (existsSync(defaultBrain)) teamCortex = loadJsonFile(defaultBrain, 'default brain');
}

let baselineCortex = null;
if (cli.baseline) {
  baselineCortex = loadJsonFile(path.resolve(process.cwd(), cli.baseline), '--baseline');
} else {
  const defaultBase = path.join(trainedDir, 'baseline_v2_cortex.json');
  if (existsSync(defaultBase)) baselineCortex = loadJsonFile(defaultBase, 'default baseline');
}

const strip = s => s.replace(/^import[\s\S]*?from\s+['"][^'"]+['"];?\s*$/gm, '').replace(/^export /gm, '');
const safeJson = v => JSON.stringify(v)
  .replace(/</g, '\\u003c')
  .replace(/>/g, '\\u003e')
  .replace(/\u2028/g, '\\u2028')
  .replace(/\u2029/g, '\\u2029');

const js =
  'globalThis.__LOCAL_POLICIES = ' + safeJson(localPolicies) + ';\n' +
  'globalThis.__TEAM_CORTEX = ' + safeJson(teamCortex) + ';\n' +
  'globalThis.__BASELINE_CORTEX = ' + safeJson(baselineCortex) + ';\n' +
  ['sim', 'localnet', 'organisms', 'cortex', 'team_sim', 'team_viewer']
    .map(n => strip(readFileSync(path.join(fluidDir, 'src', `${n}.js`), 'utf8')))
    .join('\n');

const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BattleBench Fluid 2v2 — Full-Field Evolution Arena</title>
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
  <span class="brand">BattleBench Fluid · 2v2 Full-Field Arena</span>
  <select id="modeSize">
    <option value="2" selected>2v2 Duo Soccer</option>
    <option value="3">3v3 Team Soccer</option>
    <option value="1">1v1 Fuel Duel</option>
    <option value="5">5v5 Swarm</option>
  </select>
  <select id="preset">
    <option value="champ_vs_spec" selected>Gen-3 Champions vs Old Specialists (v2)</option>
    <option value="champ_vs_swim">Gen-3 Champions vs Pure Swimmers (v2)</option>
    <option value="champ_mirror">Gen-3 Champions Mirror (Moray · Corsair)</option>
    <option value="apex_heavy">Twin-Eel Striker Duo (Moray · Moray)</option>
    <option value="specialists">Old Specialists (Thresher · Mantis)</option>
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
</div>
<canvas id="cv"></canvas>
<div class="info">
  <div id="squadInfo"></div>
  <div><b style="color:#22d3ee">Moray:</b> supersonic whip-eel &nbsp;·&nbsp; <b style="color:#f43f5e">Corsair:</b> twin-javelin oar-striker &nbsp;·&nbsp; <b style="color:#a78bfa">Trident:</b> 3-prong trap-sniper</div>
</div>
<div class="legend"><b>Full-Field 2v2 Mode:</b> Every creature senses the full board (ball, both goals, nearest fuel pad, teammate, and both opponents) plus bioluminescent intent lights. <b>Click anywhere</b> to drop the orb!</div>
<script>${js}</script></body></html>`;

mkdirSync(path.dirname(outPath), { recursive: true });
writeFileSync(outPath, html);
const champDesc = teamCortex ? `${teamCortex.arch || 'flat'} (v${teamCortex.version ?? teamCortex.v ?? '?'})` : 'NONE';
const baseDesc = baselineCortex ? `${baselineCortex.arch || 'flat'} (v${baselineCortex.version ?? baselineCortex.v ?? '?'})` : 'NONE';
console.log(`built ${outPath} ${Math.round(html.length / 1024)} KB (local brains: ${nV1} v1 + ${nV2} v2, champ: ${champDesc}, baseline: ${baseDesc})`);
