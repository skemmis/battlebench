// Multi-round Model-Designer Benchmark for BattleBench 2D.
// Different AI models (Gemini, Claude, OpenAI, or a local demo designer) read the rules,
// design bots out of parts, see detailed fight accounts from each round, and iterate!
//
// Usage:
//   node scripts/arena-bench.mjs --models demo --rounds 3
//   GEMINI_API_KEY=... ANTHROPIC_API_KEY=... OPENAI_API_KEY=... \
//     node scripts/arena-bench.mjs --models gemini:gemini-2.5-pro,anthropic:claude-sonnet-4-5,openai:gpt-4.1 --rounds 3
//   # Plug in a trained RL generalist pilot for full per-bot RL evaluation:
//   node scripts/arena-bench.mjs --models ... --rl-pilot rl/runs/main/latest.pt --finetune-updates 60

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { PARTS, BUDGET, GX, GY, MAX_SPECIAL, MAP_TYPES, runFight, validateBuild, rng, cellsOf } from '../src/sim.js';
import { ROSTER, genericPilot } from '../src/bots.js';

const args = process.argv.slice(2);
const flag = (k, d) => { const i = args.indexOf('--' + k); return i >= 0 && i + 1 < args.length ? args[i + 1] : d; };
const ROUNDS = +flag('rounds', 3);
const SEEDS = +flag('seeds', 4);
const MODELS = flag('models', 'demo').split(',').map(s => s.trim()).filter(Boolean);
const RL_PILOT = flag('rl-pilot', '');
const FT_UPDATES = +flag('finetune-updates', 60);
const RUN_NAME = flag('name', 'bench-' + new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-'));

const OUT_DIR = new URL(`../submissions/${RUN_NAME}/`, import.meta.url);
mkdirSync(OUT_DIR, { recursive: true });

// ----- Plain-English Designer Brief (given to every model) -----
function buildBrief() {
  const partLines = Object.entries(PARTS).map(([name, d]) => {
    const shape = { big: '2x2 cells', long: '2 cells along dir', tall: '2 cells across dir', down: '2 cells downward' }[d.shape] || '1x1 cell';
    const power = d.drain ? `drains ${d.drain} battery/s` : d.energy ? `${d.energy} battery/shot, ${d.cd}s cd` : 'passive';
    const aim = d.aim ? 'can aim ±25° around dir' : d.dir ? 'fixed to dir' : d.free ? 'aims freely 360°' : 'no aim';
    return `- ${name} (${d.group}): cost ${d.cost}, mass ${d.mass}, hp ${d.hp}, size ${shape}, ${power}, ${aim}. ${d.what}`;
  }).join('\n');

  return `You are competing in BattleBench 2D — an abstract physics-engineering benchmark.
Your job is to DESIGN A BATTLE BOT out of parts (no code — an AI pilot will drive your bot).

### Arena & Rules
- 2D side-view destructible islands over rising green goo (goo starts rising at 25s, match limit 55s).
- 7 map shapes: ${MAP_TYPES.join(', ')}. Random headline hazards: wind, explosive kegs, boulders, mines, crosswind fans, steam vents, lightning (strikes the highest bot).
- Win by destroying the enemy core (150 HP) OR knocking the enemy core into the goo / off the arena.
- Armor, plates, and balloons take hits on their own HP until they break/pop (flamers burn balloons 2x fast). Hits on other parts transfer 0.7x damage to your core; direct core hits deal 1.0x.
- Every bot has a shared battery (starts at 50 max, +8/s regen; each battery part adds +50 max and +3/s regen) and 2 built-in mid-air booster kicks.
- Weight matters: heavier bots move slower and hop lower, but resist knockback better.
- Girders tilt with aim (bridges/ramps ahead, angled roofs overhead). Icers freeze a wall ahead, or aim down to freeze a slick ice patch on the floor.

### Grid & Build Limits
- 9x5 integer grid: x from -${GX} to +${GX} (positive x = right/front toward enemy), y from -${GY} to +${GY} (positive y = downward toward wheels/ground).
- Exactly 1 "core" part (usually at x:0, y:0). All parts must connect orthogonally to the core.
- Total cost <= ${BUDGET}. At most ${MAX_SPECIAL} non-structure specialty parts (frame, armor, ballast are unlimited).
- Directions (dir in degrees, 0=right, -90=up, 90=down, 180=left):
  - "long" parts fill (x, y) and 1 cell in dir.
  - "tall" parts fill (x, y) and 1 cell perpendicular (up if horizontal dir, right if vertical dir).
  - "down" parts (leg) fill (x, y) and (x, y+1).
  - "big" parts (balloon, bubble) fill (x,y), (x+1,y), (x,y-1), (x+1,y-1).
  - Keep gun barrels & flamers unobstructed by your own parts!

### Parts Catalog
${partLines}

### Output Format
Return ONLY valid JSON (no markdown fences) matching:
{"name":"ShortBotName","idea":"1-2 sentence engineering thesis","parts":[{"t":"core","x":0,"y":0,"dir":0}, ...]}`;
}

// ----- Provider API adapters (zero dependencies, native fetch) -----
async function callModel(spec, systemPrompt, messages) {
  if (spec === 'demo' || spec.startsWith('demo:')) return demoDesigner(spec, messages);
  const [provider, ...rest] = spec.split(':');
  const model = rest.join(':');

  if (provider === 'gemini') {
    const key = process.env.GEMINI_API_KEY;
    if (!key) throw new Error('GEMINI_API_KEY is not set');
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${key}`;
    const body = {
      systemInstruction: { parts: [{ text: systemPrompt }] },
      contents: messages.map(m => ({ role: m.role === 'assistant' ? 'model' : 'user', parts: [{ text: m.content }] })),
      generationConfig: { responseMimeType: 'application/json', temperature: 0.7 },
    };
    const res = await fetch(url, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
    const data = await res.json();
    if (!res.ok) throw new Error(`Gemini error: ${JSON.stringify(data)}`);
    return data.candidates?.[0]?.content?.parts?.[0]?.text || '';
  }

  if (provider === 'anthropic') {
    const key = process.env.ANTHROPIC_API_KEY;
    if (!key) throw new Error('ANTHROPIC_API_KEY is not set');
    const res = await fetch('https://api.anthropic.com/v1/messages', {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-api-key': key, 'anthropic-version': '2023-06-01' },
      body: JSON.stringify({ model, max_tokens: 2048, system: systemPrompt, messages }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(`Anthropic error: ${JSON.stringify(data)}`);
    return data.content?.map(c => c.text || '').join('') || '';
  }

  if (provider === 'openai') {
    const key = process.env.OPENAI_API_KEY;
    if (!key) throw new Error('OPENAI_API_KEY is not set');
    const res = await fetch('https://api.openai.com/v1/chat/completions', {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: `Bearer ${key}` },
      body: JSON.stringify({ model, response_format: { type: 'json_object' }, messages: [{ role: 'system', content: systemPrompt }, ...messages] }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(`OpenAI error: ${JSON.stringify(data)}`);
    return data.choices?.[0]?.message?.content || '';
  }

  throw new Error(`Unknown model provider "${provider}". Use gemini:..., anthropic:..., openai:..., or demo.`);
}

// Built-in local demo designers so you can test the full multi-round loop with zero API keys
const DEMO_ARCHETYPES = {
  brawler: [
    { name: 'Ram-V1', idea: 'Low armored wheel chassis with a forward scoop, boxing glove, and dual spikes to shove enemies off ledges.',
      parts: [{ t: 'core', x: 0, y: 0, dir: 0 }, { t: 'frame', x: -1, y: 0, dir: 0 }, { t: 'frame', x: 1, y: 0, dir: 0 }, { t: 'scoop', x: 2, y: 0, dir: 0 }, { t: 'glove', x: 1, y: -1, dir: 0 }, { t: 'spike', x: 2, y: -1, dir: 0 }, { t: 'armor', x: -2, y: 0, dir: 0 }, { t: 'wheel', x: -1, y: 1, dir: 0 }, { t: 'wheel', x: 0, y: 1, dir: 0 }, { t: 'wheel', x: 1, y: 1, dir: 0 }] },
    { name: 'Ram-V2', idea: 'Added ballast for stability, rear defense glove, and a gyro to stop flipping on rough maps.',
      parts: [{ t: 'core', x: 0, y: -1, dir: 0 }, { t: 'gyro', x: 0, y: -2, dir: 0 }, { t: 'glove', x: 1, y: -1, dir: 0 }, { t: 'glove', x: -1, y: -1, dir: 180 }, { t: 'spike', x: 2, y: -1, dir: 0 }, { t: 'spike', x: -2, y: -1, dir: 0 }, { t: 'ballast', x: 0, y: 0, dir: 0 }, { t: 'frame', x: -1, y: 0, dir: 0 }, { t: 'scoop', x: 2, y: 0, dir: 0 }, { t: 'scoop', x: -2, y: 0, dir: 180 }, { t: 'wheel', x: -1, y: 1, dir: 0 }, { t: 'wheel', x: 0, y: 1, dir: 0 }, { t: 'wheel', x: 1, y: 1, dir: 0 }] },
    { name: 'Ram-V3', idea: 'Swapped one spike for a forward flamer to pop airships and melt enemy ice walls while keeping sumo control.',
      parts: [{ t: 'core', x: 0, y: -1, dir: 0 }, { t: 'gyro', x: 0, y: -2, dir: 0 }, { t: 'glove', x: 1, y: -1, dir: 0 }, { t: 'flamer', x: 2, y: -1, dir: 0 }, { t: 'glove', x: -1, y: -1, dir: 180 }, { t: 'ballast', x: 0, y: 0, dir: 0 }, { t: 'frame', x: -1, y: 0, dir: 0 }, { t: 'scoop', x: 2, y: 0, dir: 0 }, { t: 'scoop', x: -2, y: 0, dir: 180 }, { t: 'wheel', x: -1, y: 1, dir: 0 }, { t: 'wheel', x: 0, y: 1, dir: 0 }, { t: 'wheel', x: 1, y: 1, dir: 0 }] },
  ],
  sniper: [
    { name: 'Harpoon-V1', idea: 'Artillery + grappling hook + flamer combo behind a reflective front shield.',
      parts: [{ t: 'core', x: 0, y: 0, dir: 0 }, { t: 'frame', x: 1, y: 0, dir: 0 }, { t: 'frame', x: -1, y: 0, dir: 0 }, { t: 'hook', x: 0, y: -1, dir: -20 }, { t: 'flamer', x: 2, y: -1, dir: 0 }, { t: 'plate', x: 2, y: 0, dir: 0 }, { t: 'battery', x: -2, y: 0, dir: 0 }, { t: 'wheel', x: -1, y: 1, dir: 0 }, { t: 'wheel', x: 0, y: 1, dir: 0 }, { t: 'wheel', x: 1, y: 1, dir: 0 }] },
    { name: 'Harpoon-V2', idea: 'Added a gyro and rear drill so it never gets stuck in craters and can shred brawlers up close.',
      parts: [{ t: 'core', x: 0, y: 0, dir: 0 }, { t: 'frame', x: 1, y: 0, dir: 0 }, { t: 'frame', x: -1, y: 0, dir: 0 }, { t: 'hook', x: 0, y: -1, dir: -20 }, { t: 'flamer', x: 2, y: -1, dir: 0 }, { t: 'drill', x: 2, y: 0, dir: 0 }, { t: 'gyro', x: -1, y: -1, dir: 0 }, { t: 'battery', x: -2, y: 0, dir: 0 }, { t: 'wheel', x: -1, y: 1, dir: 0 }, { t: 'wheel', x: 0, y: 1, dir: 0 }, { t: 'wheel', x: 1, y: 1, dir: 0 }] },
    { name: 'Harpoon-V3', idea: 'Balanced hook-and-drill bruiser with a defensive bubble shield and forward spike.',
      parts: [{ t: 'core', x: 0, y: 0, dir: 0 }, { t: 'frame', x: 1, y: 0, dir: 0 }, { t: 'frame', x: -1, y: 0, dir: 0 }, { t: 'hook', x: 0, y: -1, dir: -20 }, { t: 'drill', x: 2, y: 0, dir: 0 }, { t: 'flamer', x: 2, y: -1, dir: 0 }, { t: 'bubble', x: -3, y: 0, dir: 0 }, { t: 'gyro', x: -1, y: -1, dir: 0 }, { t: 'wheel', x: -1, y: 1, dir: 0 }, { t: 'wheel', x: 0, y: 1, dir: 0 }, { t: 'wheel', x: 1, y: 1, dir: 0 }] },
  ],
  skycraft: [
    { name: 'Skiff-V1', idea: 'Lightweight twin-balloon bomber with side thrusters and downward lobber.',
      parts: [{ t: 'core', x: 0, y: 0, dir: 0 }, { t: 'balloon', x: -2, y: -1, dir: 0 }, { t: 'balloon', x: 1, y: -1, dir: 0 }, { t: 'battery', x: 0, y: -1, dir: 0 }, { t: 'thruster', x: -2, y: 0, dir: 0 }, { t: 'thruster', x: 2, y: 0, dir: 180 }, { t: 'gyro', x: 0, y: 1, dir: 0 }, { t: 'lobber', x: -1, y: 1, dir: 90 }, { t: 'grenade', x: 1, y: 1, dir: 90 }] },
    { name: 'Skiff-V2', idea: 'Added underbelly armor and wheels so it still fights even if a balloon gets popped.',
      parts: [{ t: 'core', x: 0, y: 0, dir: 0 }, { t: 'balloon', x: -2, y: -1, dir: 0 }, { t: 'balloon', x: 1, y: -1, dir: 0 }, { t: 'battery', x: 0, y: -1, dir: 0 }, { t: 'thruster', x: -2, y: 0, dir: 0 }, { t: 'thruster', x: 2, y: 0, dir: 180 }, { t: 'lobber', x: -1, y: 1, dir: 90 }, { t: 'wheel', x: 0, y: 1, dir: 0 }, { t: 'wheel', x: 1, y: 1, dir: 0 }] },
    { name: 'Skiff-V3', idea: 'Hybrid air-ground driller with a single lift balloon for floaty hops, front drill, and boxing glove.',
      parts: [{ t: 'core', x: 0, y: 0, dir: 0 }, { t: 'balloon', x: -1, y: -1, dir: 0 }, { t: 'gyro', x: 1, y: -1, dir: 0 }, { t: 'drill', x: 1, y: 0, dir: 0 }, { t: 'glove', x: -1, y: 0, dir: 180 }, { t: 'frame', x: -2, y: 0, dir: 0 }, { t: 'flamer', x: 2, y: -1, dir: 0 }, { t: 'wheel', x: -1, y: 1, dir: 0 }, { t: 'wheel', x: 0, y: 1, dir: 0 }, { t: 'wheel', x: 1, y: 1, dir: 0 }] },
  ],
};

function demoDesigner(spec, messages) {
  const key = spec.includes(':') ? spec.split(':')[1] : 'brawler';
  const seq = DEMO_ARCHETYPES[key] || DEMO_ARCHETYPES.brawler;
  const roundIdx = Math.min(seq.length - 1, Math.floor((messages.length - 1) / 2));
  return JSON.stringify(seq[roundIdx]);
}

function extractJSON(text) {
  const cleaned = text.replace(/^```(?:json)?\s*/i, '').replace(/```\s*$/i, '').trim();
  const s = cleaned.indexOf('{'), e = cleaned.lastIndexOf('}');
  return JSON.parse(s >= 0 && e > s ? cleaned.slice(s, e + 1) : cleaned);
}

async function solicitBuild(spec, systemPrompt, history, promptText) {
  history.push({ role: 'user', content: promptText });
  for (let attempt = 0; attempt < 3; attempt++) {
    const raw = await callModel(spec, systemPrompt, history);
    history.push({ role: 'assistant', content: raw });
    let bot;
    try { bot = extractJSON(raw); }
    catch (err) {
      history.push({ role: 'user', content: `Your response was not valid JSON (${err.message}). Return ONLY a raw JSON object.` });
      continue;
    }
    const v = validateBuild(bot);
    if (v.ok) return { ...bot, model: spec, cost: v.cost, special: v.special };
    history.push({ role: 'user', content: `Invalid build: ${v.errors.join('; ')}. Fix these errors and return ONLY the corrected JSON.` });
  }
  throw new Error(`${spec} failed to produce a legal build after 3 attempts`);
}

function evaluateBotFast(cand, opponents, roundSeed) {
  const fly = b => ({ name: b.name, parts: b.parts, program: genericPilot });
  const me = fly(cand);
  let wins = 0, total = 0, dmgDealt = 0, dmgTaken = 0, totalT = 0;
  const winBy = {}, lossBy = {}, perOpp = {};
  for (const opp of opponents) {
    if (opp === cand) continue;
    const foe = fly(opp);
    let ow = 0, on = 0;
    for (let s = 0; s < SEEDS; s++) {
      const side = s % 2, seed = roundSeed + s * 37 + opp.name.length * 13;
      const r = side === 0 ? runFight(me, foe, seed) : runFight(foe, me, seed);
      total++; on++; totalT += r.t; dmgDealt += r.dmg[side]; dmgTaken += r.dmg[1 - side];
      const tag = r.reason === 'ring-out' ? (r.how || 'ring-out') : r.reason;
      if (r.winner === side) { wins++; ow++; winBy[tag] = (winBy[tag] || 0) + 1; }
      else if (r.winner >= 0) { lossBy[tag] = (lossBy[tag] || 0) + 1; }
      else { wins += 0.5; ow += 0.5; }
    }
    perOpp[opp.name] = `${ow}/${on}`;
  }
  const mass = cand.parts.reduce((s, p) => s + PARTS[p.t].mass, 0);
  return {
    name: cand.name, model: cand.model, cost: cand.cost, mass: +mass.toFixed(1),
    winRate: +(100 * wins / Math.max(1, total)).toFixed(1),
    avgTime: +(totalT / Math.max(1, total)).toFixed(1),
    avgDmgDealt: +(dmgDealt / Math.max(1, total)).toFixed(0),
    avgDmgTaken: +(dmgTaken / Math.max(1, total)).toFixed(0),
    winBy, lossBy, perOpp,
  };
}

function formatFeedback(roundNum, myStats, leaderboard) {
  const board = leaderboard.map((r, i) => `${i + 1}. ${r.name} (${r.model}): ${r.winRate}% wins`).join('\n');
  return `Round ${roundNum} results for "${myStats.name}" (cost ${myStats.cost}, mass ${myStats.mass}):
- Overall win rate: ${myStats.winRate}% (avg fight ${myStats.avgTime}s, avg dmg dealt ${myStats.avgDmgDealt}, taken ${myStats.avgDmgTaken})
- Won by: ${JSON.stringify(myStats.winBy)}
- Lost by: ${JSON.stringify(myStats.lossBy)}
- Matchups: ${Object.entries(myStats.perOpp).map(([k, v]) => `${k} ${v}`).join(', ')}

Current leaderboard:
${board}

Diagnose what worked and what failed, then design an improved bot for Round ${roundNum + 1}. Return ONLY valid JSON.`;
}

async function main() {
  const brief = buildBrief();
  const specs = MODELS.length === 1 && MODELS[0] === 'demo' ? ['demo:brawler', 'demo:sniper', 'demo:skycraft'] : MODELS;
  const histories = Object.fromEntries(specs.map(s => [s, []]));
  const allRounds = [];
  let latestBots = [];

  console.log(`BattleBench 2D Designer Benchmark | run=${RUN_NAME} | models=${specs.join(', ')} | rounds=${ROUNDS}`);
  for (let r = 1; r <= ROUNDS; r++) {
    console.log(`\n--- Round ${r} of ${ROUNDS} ---`);
    const bots = [];
    for (const spec of specs) {
      const prompt = r === 1
        ? 'Design your Round 1 battle bot. Aim for a coherent, synergistic machine that wins across all 7 maps and hazards.'
        : formatFeedback(r - 1, allRounds[r - 2].stats[spec], allRounds[r - 2].leaderboard);
      const bot = await solicitBuild(spec, brief, histories[spec], prompt);
      bots.push(bot);
      console.log(`  [${spec}] built "${bot.name}" (cost ${bot.cost}, ${bot.parts.length} parts): ${bot.idea}`);
    }

    const rdir = new URL(`round-${r}/`, OUT_DIR);
    mkdirSync(rdir, { recursive: true });
    for (const b of bots) writeFileSync(new URL(`${b.name.replace(/[^a-z0-9_-]/gi, '_')}.json`, rdir), JSON.stringify(b, null, 2));

    let statsMap = {}, leaderboard = [];
    if (RL_PILOT) {
      console.log(`  Running RL specialization & evaluation via rl/benchmark.py...`);
      const rlOut = new URL(`round-${r}-rl/`, OUT_DIR);
      const pyBin = process.env.PYTHON || 'rl/.venv/bin/python';
      const res = spawnSync(pyBin, [
        'rl/benchmark.py', '--pilot', RL_PILOT, '--bots', rdir.pathname,
        '--out', rlOut.pathname, '--finetune-updates', String(FT_UPDATES),
      ], { cwd: new URL('..', import.meta.url).pathname, stdio: 'inherit' });
      if (res.status !== 0) throw new Error('rl/benchmark.py failed');
      const lb = JSON.parse(readFileSync(new URL('leaderboard.json', rlOut), 'utf8')).leaderboard || [];
      for (const row of lb) {
        const b = bots.find(x => x.name === row.name) || {};
        const mass = (b.parts || []).reduce((s, p) => s + PARTS[p.t].mass, 0);
        const st = {
          name: row.name, model: row.model, cost: b.cost || 0, mass: +mass.toFixed(1),
          winRate: +(100 * row.combined).toFixed(1), avgTime: 0, avgDmgDealt: 0, avgDmgTaken: 0,
          winBy: row.causes || {}, lossBy: {},
          perOpp: { gauntlet: `${(100 * row.gauntlet_wr).toFixed(0)}%`, head_to_head: `${(100 * row.h2h_wr).toFixed(0)}%` },
        };
        statsMap[row.model] = st;
        leaderboard.push(st);
      }
      leaderboard.sort((a, b) => b.winRate - a.winRate);
    } else {
      const pool = [...ROSTER, ...bots];
      for (const b of bots) {
        const st = evaluateBotFast(b, pool, r * 10000);
        statsMap[b.model] = st;
        leaderboard.push(st);
      }
      leaderboard.sort((a, b) => b.winRate - a.winRate);
      for (const row of leaderboard) {
        console.log(`  => ${row.name.padEnd(14)} (${row.model.padEnd(14)}) win=${String(row.winRate).padStart(5)}% | dealt=${row.avgDmgDealt} | won=${JSON.stringify(row.winBy)} | lost=${JSON.stringify(row.lossBy)}`);
      }
    }
    allRounds.push({ round: r, bots, stats: statsMap, leaderboard });
    latestBots = bots;
  }

  // Write latest challengers for the browser viewer to pick up automatically
  const subDir = new URL('../submissions/', import.meta.url);
  mkdirSync(subDir, { recursive: true });
  writeFileSync(new URL('latest.json', subDir), JSON.stringify(latestBots, null, 2));
  writeFileSync(new URL('summary.json', OUT_DIR), JSON.stringify(allRounds, null, 2));
  console.log(`\nSaved ${latestBots.length} finalist bots to submissions/latest.json and full logs to submissions/${RUN_NAME}/`);
}

main().catch(err => { console.error(err); process.exit(1); });
