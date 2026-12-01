// Bundles the three source files into one self-contained page.
import { readFileSync, writeFileSync, mkdirSync, readdirSync, existsSync } from 'node:fs';
const strip = s => s.replace(/^import .*$/gm, '').replace(/^export /gm, '');
const tdir = new URL('../trained/', import.meta.url), trained = {};
if (existsSync(tdir) && !process.env.NO_TRAINED) for (const fn of readdirSync(tdir)) if (fn.endsWith('.json')) { const t = JSON.parse(readFileSync(new URL(fn, tdir), 'utf8')); trained[t.base] = { base: t.base, gens: t.gens, theta: t.theta }; }
const lfile = new URL('../trained/league/main.json', import.meta.url), league = existsSync(lfile) && !process.env.NO_TRAINED ? readFileSync(lfile, 'utf8') : 'null';
const adir = new URL('../art/', import.meta.url), art = {};
if (existsSync(adir) && !process.env.NO_ART) for (const fn of readdirSync(adir)) if (fn.endsWith('.jpg') || fn.endsWith('.png')) art[fn.slice(0, -4)] = 'data:image/' + (fn.endsWith('.png') ? 'png' : 'jpeg') + ';base64,' + readFileSync(new URL(fn, adir)).toString('base64');
const js = 'globalThis.__ART = ' + JSON.stringify(art) + ';\nglobalThis.__TRAINED = ' + JSON.stringify(trained) + ';\nglobalThis.__LEAGUE = ' + league + ';\n' + ['sim', 'bots', 'policy', 'rlact', 'rlobs', 'rlnet', 'viewer'].map(n => strip(readFileSync(new URL(`../src/${n}.js`, import.meta.url), 'utf8'))).join('\n');
const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BattleBench 2D</title>
<style>body{margin:0;background:#16181d;color:#e8e8ea;font:14px/1.45 system-ui,sans-serif}main{max-width:1280px;margin:0 auto;padding:12px 16px}
canvas{width:100%;height:auto;border-radius:8px;display:block;background:#8fd3ff}.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:10px 0}
select,input,button{font:inherit;padding:4px 8px;border-radius:6px;border:1px solid #444;background:#23262d;color:inherit}button{cursor:pointer}input[type=number]{width:70px}
.idea{color:#b9bcc4;margin:2px 0}table{border-collapse:collapse;width:100%;margin-top:8px;font-size:13px}td,th{text-align:left;padding:3px 8px;border-bottom:1px solid #2c3038}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}h2{font-size:15px;margin:18px 0 4px}small{color:#9a9da6}</style></head><body><main>
<div class="bar"><b>BattleBench 2D</b><select id="a"></select> vs <select id="b"></select> on <select id="map"><option value="">random map</option></select> seed <input id="seed" type="number" value="1">
<button id="go">Fight</button><button id="next">Next map</button><button id="pause">Pause</button>
<select id="speed"><option value="1">1x</option><option value="0.25">0.25x</option><option value="2">2x</option><option value="4">4x</option></select>
<label><input id="human" type="checkbox"> I drive the blue bot</label><label><input id="stop" type="checkbox" checked> stop-motion</label><label><input id="zoom" type="checkbox" checked> follow camera</label></div>
<canvas id="cv"></canvas>
<p class="idea" id="ideaA"></p><p class="idea" id="ideaB"></p>
<small>Driving: A and D move, W hops, Q and E lean, mouse aims, hold the mouse button to fire weapons (farther cursor is more power), Shift holds shields and thrusters, Space uses powers. Press Fight after ticking the box.</small>
<h2>The parts</h2><table><thead><tr><th>Part</th><th>Kind</th><th>Cost</th><th>Mass</th><th>Health</th><th>What it does</th></tr></thead><tbody id="parts"></tbody></table>
</main><script>${js}</script></body></html>`;
mkdirSync(new URL('../dist/', import.meta.url), { recursive: true });
writeFileSync(new URL('../dist/battlebench-2d.html', import.meta.url), html);
console.log('built dist/battlebench-2d.html', (html.length / 1024).toFixed(0) + ' KB');
