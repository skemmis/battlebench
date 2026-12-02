// BattleBench Contraptions — Frontier-Model Mechanical Design Benchmark Harness.
// Prompts frontier LLMs to design WHEEL-FREE articulated battle creatures (pure sticks, iron weights,
// rubber grip pads, hinges, pistons, springs, and clamps — ZERO wheels, ZERO pre-made weapons),
// validates every tree design, optionally trains a dedicated RL pilot per creature (via rl/train.py),
// runs multi-arena leagues across Tiers 0..6, feeds back plain-English telemetry across rounds,
// and saves a leaderboard + submissions bundle!
//
// Usage:
//   OPENROUTER_API_KEY=... node scripts/arena-bench.mjs --models anthropic/claude-sonnet-4,openai/gpt-4.1,google/gemini-2.5-pro --rounds 2
//   node scripts/arena-bench.mjs --local-only   (runs a full multi-tier benchmark on the 7 built-in creatures)

import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { validateBuild, runFight, STAGE_TIERS, MAX_PARTS, MAX_WEIGHT } from '../src/sim.js';
import { ROSTER } from '../src/bots.js';

const args = process.argv.slice(2);
const argVal = (flag, def) => {
  const i = args.indexOf(flag);
  return i >= 0 && args[i + 1] ? args[i + 1] : def;
};
const localOnly = args.includes('--local-only');
const trainRL = args.includes('--train-rl');
const models = argVal('--models', 'anthropic/claude-sonnet-4,openai/gpt-4.1,google/gemini-2.5-pro').split(',').map(s => s.trim()).filter(Boolean);
const rounds = +argVal('--rounds', '2');
const rlSteps = +argVal('--rl-steps', '1500000');
const tiers = argVal('--tiers', '0,1,3,4,5,6').split(',').map(Number);

const SYSTEM_PROMPT = `You are a mechanical engineer competing in BattleBench Contraptions — a pure 2D articulated-physics arena with ZERO wheels, ZERO HP bars, and ZERO pre-made weapons.

BUILD RULES:
- Return ONLY a JSON object: { "name": "...", "style": "...", "idea": "...", "parts": [ ... ], "program": "function(me, foe, w, mem) { ... }" }
- Every contraption is a TREE of rigid parts starting from exactly one "core" part (id: "core", shape: "core", mat: "wood").
- Allowed shapes (NO wheels!): "core", "beam" (w, h), "block" (w, h), "wedge" (w, h — right-facing ramp), "clamp" (pinching gripper that grabs enemies, boulders, OR the cardboard stage!).
- Allowed materials: "wood" (light), "iron" (3x denser, 1.75x stronger joints), "rubber" (very high ground grip mu=2.60 for feet/pads!).
- Allowed joints: "fixed", "hinge" (rotary motor, optional minA/maxA deg, torque, speed), "piston" (telescoping linear motor, axis deg, minLen, maxLen, force, speed), "spring" (elastic rotary joint, restOffset deg, k, torque).
- Clamps can optionally pre-hold a throwable boulder at spawn ("carry": "boulder").
- Limits: max ${MAX_PARTS} parts, max ${MAX_WEIGHT} kg total weight.
- Win condition: knock the opponent's indestructible Core into the rising green goo OR immobilize them for 8 seconds. Heavy impacts visibly stress and snap joints!
- Arenas tested: Sumo Table, Rolling Ridge, Stepped Arena, Boulder Yard, live pivoting Seesaw Bridge, Twin Islands (gap jumps), and Crater Bowl.
- Control program (used if no RL pilot is trained): JS function body returning { motors: { jointId: -1..1 }, clamps: { clampId: true|false } }. Written as if facing RIGHT (sim auto-mirrors for side 1).`;

async function callModel(model, messages) {
  const key = process.env.OPENROUTER_API_KEY;
  if (!key) throw new Error('Set OPENROUTER_API_KEY (or pass --local-only to benchmark the built-in roster)');
  const res = await fetch('https://openrouter.ai/api/v1/chat/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${key}` },
    body: JSON.stringify({ model, messages, temperature: 0.7 }),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  const data = await res.json();
  return data.choices?.[0]?.message?.content || '';
}

function parseDesign(text) {
  const m = text.match(/\{[\s\S]*\}/);
  if (!m) throw new Error('No JSON object found in model output');
  const obj = JSON.parse(m[0]);
  const v = validateBuild(obj);
  if (!v.ok) throw new Error('Invalid contraption: ' + v.errors.join('; '));
  let program = () => ({});
  if (typeof obj.program === 'string') {
    program = new Function('me', 'foe', 'w', 'mem', obj.program.replace(/^function\s*\([^)]*\)\s*\{/, '').replace(/\}\s*$/, ''));
  }
  return { ...obj, program, weight: v.weight, partCount: v.parts };
}

function evalLeague(entrants, tierList) {
  const stats = entrants.map(e => ({ name: e.name, model: e.model || 'starter', wins: 0, games: 0, koGoo: 0, snapsDealt: 0, snapsTaken: 0, byTier: {} }));
  for (const tier of tierList) {
    for (let i = 0; i < entrants.length; i++) {
      for (let j = i + 1; j < entrants.length; j++) {
        for (const [a, b] of [[i, j], [j, i]]) {
          const r = runFight(entrants[a], entrants[b], 1 + tier * 31 + a * 7 + b, { tier });
          stats[a].games++; stats[b].games++;
          stats[a].snapsTaken += r.snaps[0]; stats[a].snapsDealt += r.snaps[1];
          stats[b].snapsTaken += r.snaps[1]; stats[b].snapsDealt += r.snaps[0];
          if (r.winner === 0) { stats[a].wins++; if (r.reason.includes('goo')) stats[a].koGoo++; }
          else if (r.winner === 1) { stats[b].wins++; if (r.reason.includes('goo')) stats[b].koGoo++; }
          else { stats[a].wins += 0.5; stats[b].wins += 0.5; }
        }
      }
    }
  }
  return stats.sort((x, y) => (y.wins / Math.max(1, y.games)) - (x.wins / Math.max(1, x.games)));
}

function printBoard(stats, title) {
  console.log(`\n=== ${title} ===`);
  for (const s of stats) {
    const pct = (100 * s.wins / Math.max(1, s.games)).toFixed(1).padStart(5);
    console.log(`  ${s.name.padEnd(18)} (${s.model.padEnd(26)})  win ${pct}%  (${s.wins}/${s.games})  ring-outs=${s.koGoo}  snaps=${s.snapsDealt}/${s.snapsTaken}`);
  }
}

async function main() {
  if (localOnly) {
    const stats = evalLeague(ROSTER, tiers);
    printBoard(stats, `Wheel-Free Contraptions Multi-Arena Benchmark (Tiers ${tiers.join(',')})`);
    return;
  }

  mkdirSync(new URL('../submissions/', import.meta.url), { recursive: true });
  const histories = Object.fromEntries(models.map(m => [m, [{ role: 'system', content: SYSTEM_PROMPT }]]));
  let latest = [];

  for (let rd = 1; rd <= rounds; rd++) {
    console.log(`\n--- Round ${rd}/${rounds} ---`);
    const roundBots = [];
    for (const model of models) {
      const prompt = rd === 1
        ? `Design your wheel-free contraption for BattleBench Contraptions! Think carefully about how it moves without wheels (hopping, inching with floor clamps, tumbling, striding), stays balanced or self-rights, and knocks rivals off cliffs or snaps their joints.`
        : `Round ${rd}: Based on the match telemetry above, redesign or improve your contraption's mechanics, locomotion, and combat effectiveness!`;
      histories[model].push({ role: 'user', content: prompt });
      try {
        const raw = await callModel(model, histories[model]);
        histories[model].push({ role: 'assistant', content: raw });
        const bot = parseDesign(raw);
        bot.model = model;
        roundBots.push(bot);
        console.log(`  [OK] ${model} -> "${bot.name}" (${bot.partCount} parts, ${bot.weight} kg)`);
      } catch (err) {
        console.log(`  [ERR] ${model}: ${err.message}`);
      }
    }
    if (!roundBots.length) break;
    latest = [...roundBots, ...ROSTER.slice(0, 3).map(b => ({ ...b, model: 'baseline' }))];

    if (trainRL) {
      const buildsPath = new URL(`../submissions/round${rd}_builds.json`, import.meta.url);
      writeFileSync(buildsPath, JSON.stringify(latest.map(({ name, style, idea, parts }) => ({ name, style, idea, parts })), null, 2));
      const py = existsSync(new URL('../rl/.venv/bin/python', import.meta.url)) ? 'rl/.venv/bin/python' : 'python3';
      for (let i = 0; i < roundBots.length; i++) {
        console.log(`  Training dedicated RL pilot for ${roundBots[i].name} (${rlSteps} steps)...`);
        execFileSync(py, ['rl/train.py', '--builds', buildsPath.pathname, '--bot', String(i), '--steps', String(rlSteps), '--out', `trained/${roundBots[i].name.replace(/\W+/g, '_')}.json`], { stdio: 'inherit' });
      }
    }

    const board = evalLeague(latest, tiers);
    printBoard(board, `Round ${rd} Multi-Arena Standings`);
    const summary = board.map(s => `${s.name} (${s.model}): ${(100 * s.wins / s.games).toFixed(0)}% winrate, ${s.koGoo} ring-outs, ${s.snapsDealt} enemy joints snapped vs ${s.snapsTaken} own snapped`).join('\n');
    for (const model of models) {
      histories[model].push({ role: 'user', content: `Round ${rd} results across Tiers ${tiers.join(', ')}:\n${summary}` });
    }
    writeFileSync(new URL(`../submissions/round${rd}_standings.json`, import.meta.url), JSON.stringify(board, null, 2));
  }
}

main().catch(err => { console.error(err); process.exit(1); });
