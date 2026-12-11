#!/usr/bin/env node
/**
 * Reusable Node v22 ESM bridge for opaque-box E2E tests against fluid/src/*.js.
 * Reads a single JSON payload from stdin: { action: string, ... }
 * Writes a single JSON response to stdout: { ok: true, result: ... } or { ok: false, error: ... }
 */

import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FLUID_DIR = path.resolve(__dirname, '../..');
const SRC_DIR = path.join(FLUID_DIR, 'src');

async function importSrc(name) {
  return import(pathToFileURL(path.join(SRC_DIR, name)).href);
}

async function readStdinJson() {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  const raw = Buffer.concat(chunks).toString('utf8').trim();
  if (!raw) return {};
  return JSON.parse(raw);
}

function getBuildCortexObsFn(teamSim, protocolV) {
  if (protocolV === 4 && typeof teamSim.buildCortexObsV4 === 'function') {
    return (m, ai) => teamSim.buildCortexObsV4(m, ai);
  }
  if (typeof teamSim.buildCortexObs === 'function') {
    return (m, ai) => teamSim.buildCortexObs(m, ai);
  }
  throw new Error('team_sim.js exports neither buildCortexObsV4 nor buildCortexObs');
}

function createV4Match(teamSim, ORGANISMS, opts) {
  const nPerTeam = opts.nPerTeam ?? 2;
  const blueIds = opts.blueIds ?? [16, 18];
  const redIds = opts.redIds ?? [12, 16];
  const squadIds = [...blueIds, ...redIds];
  const seed = opts.seed ?? 12345;
  if (typeof teamSim.createTeamMatchV4 === 'function') {
    return teamSim.createTeamMatchV4(ORGANISMS, squadIds, nPerTeam, seed, opts);
  }
  if (typeof teamSim.createTeamMatch === 'function') {
    return teamSim.createTeamMatch(ORGANISMS, squadIds, nPerTeam, seed, opts);
  }
  throw new Error('team_sim.js exports neither createTeamMatchV4 nor createTeamMatch');
}

async function handleAction(req) {
  const action = req.action;

  if (action === 'ping') {
    const organisms = await importSrc('organisms.js');
    const sim = await importSrc('sim.js');
    const localnet = await importSrc('localnet.js');
    const cortex = await importSrc('cortex.js');
    const teamSim = await importSrc('team_sim.js');
    return {
      nodeVersion: process.version,
      numOrganisms: Array.isArray(organisms.ORGANISMS) ? organisms.ORGANISMS.length : 0,
      teamSimExports: Object.keys(teamSim).sort(),
      cortexExports: Object.keys(cortex).sort(),
      localnetExports: Object.keys(localnet).sort(),
      simExportsCount: Object.keys(sim).length,
    };
  }

  if (action === 'organisms') {
    const { ORGANISMS } = await importSrc('organisms.js');
    return { organisms: ORGANISMS };
  }

  if (action === 'team_sim_constants') {
    const teamSim = await importSrc('team_sim.js');
    const out = {};
    for (const [k, v] of Object.entries(teamSim)) {
      if (typeof v === 'number' || typeof v === 'string' || typeof v === 'boolean') {
        out[k] = v;
      }
    }
    out._exports = Object.keys(teamSim).sort();
    return out;
  }

  if (action === 'cortex_rollout') {
    const { loadHeadCortex } = await importSrc('cortex.js');
    const weights = req.weightsPath
      ? JSON.parse(fs.readFileSync(req.weightsPath, 'utf8'))
      : req.weights;
    const factory = loadHeadCortex(weights);
    if (typeof factory !== 'function') {
      throw new Error(`loadHeadCortex did not return a factory function (got ${typeof factory})`);
    }
    const inst = factory();
    if (typeof inst.reset === 'function') inst.reset();
    const resetAt = new Set(req.resetAt || []);
    const outputs = [];
    for (let t = 0; t < req.obsSeq.length; t++) {
      if (resetAt.has(t) && typeof inst.reset === 'function') inst.reset();
      const obs = Float32Array.from(req.obsSeq[t]);
      const act = inst.step(obs);
      outputs.push(Array.from(act, Number));
    }
    return { actions: outputs };
  }

  if (action === 'localnet_rollout') {
    const { ORGANISMS } = await importSrc('organisms.js');
    const { buildTopologyJS } = await importSrc('sim.js');
    const { loadLocalPolicy } = await importSrc('localnet.js');
    const weights = req.weightsPath
      ? JSON.parse(fs.readFileSync(req.weightsPath, 'utf8'))
      : req.weights;
    const org = ORGANISMS[req.speciesId];
    if (!org) throw new Error(`Unknown speciesId: ${req.speciesId}`);
    const topo = buildTopologyJS(org);
    const nMotors = topo.M ?? topo.nMotors ?? topo.nProp ?? 0;
    const msgDim = Number(weights.msg_dim || 2);
    const factory = loadLocalPolicy(weights);
    const inst = factory(topo);
    if (typeof inst.reset === 'function') inst.reset();
    const outWaveBuf = new Float32Array(28 * msgDim);
    const outputs = [];
    for (const stepSegObs of req.segObsSeq) {
      const flat = Float32Array.from(stepSegObs);
      const res = inst.step(flat, outWaveBuf);
      const arr = res && res.length ? res : outWaveBuf;
      const sliced = nMotors > 0 && arr.length > nMotors ? arr.subarray(0, nMotors) : arr;
      outputs.push(Array.from(sliced, Number));
    }
    return {
      speciesName: org.name,
      nMotors,
      outputs,
    };
  }

  if (action === 'sim_v2_rollout') {
    const { ORGANISMS } = await importSrc('organisms.js');
    const { loadLocalPolicy } = await importSrc('localnet.js');
    const { loadHeadCortex } = await importSrc('cortex.js');
    const teamSim = await importSrc('team_sim.js');
    const nPerTeam = req.nPerTeam ?? 2;
    const blueIds = req.blueIds ?? [1, 0];
    const redIds = req.redIds ?? [1, 0];
    const squadIds = [...blueIds, ...redIds];
    const seed = req.seed ?? 42;
    const steps = req.steps ?? 100;
    const cortexWeights = JSON.parse(fs.readFileSync(req.cortexPath, 'utf8'));
    const cortexFactory = loadHeadCortex(cortexWeights);
    const localFactories = {};
    for (const [name, p] of Object.entries(req.swimmerPaths)) {
      localFactories[name] = loadLocalPolicy(JSON.parse(fs.readFileSync(p, 'utf8')));
    }
    const m = teamSim.createTeamMatch(ORGANISMS, squadIds, nPerTeam, seed);
    const agents = m.agents || [];
    const cortexes = agents.map(() => {
      const c = cortexFactory();
      c.reset();
      return c;
    });
    const locals = agents.map((ag, ai) => {
      const bid = ag.bodyId ?? ag.bid ?? squadIds[ai];
      const orgName = ORGANISMS[bid]?.name || 'Paramecium';
      const lf = localFactories[orgName] || Object.values(localFactories)[0];
      const inst = lf(ag.topo);
      if (inst && typeof inst.reset === 'function') inst.reset();
      return inst;
    });

    const getPos = (ag) => {
      const c = ag.core || ag;
      return [c.x ?? 0, c.y ?? 0];
    };
    const startPositions = agents.map(getPos);
    let obsDim = 0;
    let actDim = 0;
    let allFinite = true;
    const decideEvery = teamSim.TDECIDE_EVERY ?? 3;

    const wrappedCortexes = cortexes.map((c) => ({
      reset: () => c.reset(),
      step: (obs) => {
        obsDim = obs.length;
        for (let k = 0; k < obs.length; k++) {
          if (!Number.isFinite(obs[k])) allFinite = false;
        }
        const act = c.step(obs);
        actDim = act.length;
        for (let k = 0; k < act.length; k++) {
          if (!Number.isFinite(act[k])) allFinite = false;
        }
        return act;
      },
    }));

    for (let s = 0; s < steps; s++) {
      teamSim.stepTeamDecision(m, wrappedCortexes, locals);
      for (let sub = 0; sub < decideEvery; sub++) {
        teamSim.stepTeamDish(m);
      }
    }

    const endPositions = agents.map(getPos);
    let maxDisp = 0;
    for (let i = 0; i < agents.length; i++) {
      const dx = endPositions[i][0] - startPositions[i][0];
      const dy = endPositions[i][1] - startPositions[i][1];
      maxDisp = Math.max(maxDisp, Math.hypot(dx, dy));
    }
    return {
      obsDim,
      actDim,
      allFinite,
      maxDisp,
      t: m.t,
      score: m.score,
    };
  }

  if (action === 'sim_v4_rollout') {
    const { ORGANISMS } = await importSrc('organisms.js');
    const { loadLocalPolicy } = await importSrc('localnet.js');
    const { loadHeadCortex } = await importSrc('cortex.js');
    const teamSim = await importSrc('team_sim.js');

    const nPerTeam = req.nPerTeam ?? 2;
    const mode = req.mode ?? 3;
    const blueIds = req.blueIds ?? [16, 18];
    const redIds = req.redIds ?? [12, 16];
    const squadIds = [...blueIds, ...redIds];
    const seed = req.seed ?? 1001;
    const steps = req.steps ?? 240;
    const protocolBlue = req.protocolBlue ?? 4;
    const protocolRed = req.protocolRed ?? 4;

    const m = createV4Match(teamSim, ORGANISMS, {
      nPerTeam,
      mode,
      blueIds,
      redIds,
      seed,
      protocols: [protocolBlue, protocolRed],
      protocolV: [protocolBlue, protocolRed],
      protocolBlue,
      protocolRed,
      protocol: protocolBlue === 4 && protocolRed === 4 ? 4 : undefined,
      instantKickoff: req.instantKickoff ?? true,
      ...(req.scenarioId !== undefined ? { scenarioId: req.scenarioId } : {}),
    });

    const localFactoriesV2 = {};
    for (const [name, p] of Object.entries(req.swimmerPathsV2 || {})) {
      localFactoriesV2[name] = loadLocalPolicy(JSON.parse(fs.readFileSync(p, 'utf8')));
    }
    const localFactoriesV1 = {};
    for (const [name, p] of Object.entries(req.swimmerPathsV1 || {})) {
      localFactoriesV1[name] = loadLocalPolicy(JSON.parse(fs.readFileSync(p, 'utf8')));
    }

    const agents = m.agents || [];
    const locals = agents.map((ag, ai) => {
      const isBlue = ai < nPerTeam;
      const proto = isBlue ? protocolBlue : protocolRed;
      const bid = ag.bodyId ?? ag.bid ?? squadIds[ai];
      const orgName = ORGANISMS[bid]?.name || 'Moray';
      const map = proto === 4 ? localFactoriesV2 : localFactoriesV1;
      const lf = map[orgName] || Object.values(map)[0];
      const inst = lf(ag.topo);
      if (inst && typeof inst.reset === 'function') inst.reset();
      return inst;
    });

    let cortexBlue = null;
    let cortexRed = null;
    if (req.cortexBluePath) {
      cortexBlue = loadHeadCortex(JSON.parse(fs.readFileSync(req.cortexBluePath, 'utf8')));
    }
    if (req.cortexRedPath) {
      cortexRed = loadHeadCortex(JSON.parse(fs.readFileSync(req.cortexRedPath, 'utf8')));
    }
    const cortexes = agents.map((_, ai) => {
      const isBlue = ai < nPerTeam;
      const fac = isBlue ? cortexBlue : cortexRed;
      if (!fac) return null;
      const inst = fac();
      if (inst && typeof inst.reset === 'function') inst.reset();
      return inst;
    });

    const buildObsBlue = getBuildCortexObsFn(teamSim, protocolBlue);
    const buildObsRed = getBuildCortexObsFn(teamSim, protocolRed);
    const decideEvery = teamSim.TDECIDE_EVERY ?? 3;

    const obsHistory = [];
    const scoreHistory = [];
    const tHistory = [];
    let padPickups = 0;
    let goalCount = 0;
    let doneStep = -1;

    for (let s = 0; s < steps; s++) {
      const stepObs = [];
      const stepActs = [];
      for (let ai = 0; ai < agents.length; ai++) {
        const isBlue = ai < nPerTeam;
        const obs = Array.from((isBlue ? buildObsBlue : buildObsRed)(m, ai), Number);
        stepObs.push(obs);
        if (req.actionSchedule && req.actionSchedule[s] && req.actionSchedule[s][ai]) {
          stepActs.push(Float32Array.from(req.actionSchedule[s][ai]));
        } else if (cortexes[ai]) {
          stepActs.push(cortexes[ai].step(Float32Array.from(obs)));
        } else {
          const adim = (isBlue ? protocolBlue : protocolRed) === 4 ? 11 : 8;
          stepActs.push(new Float32Array(adim));
        }
      }
      if (req.recordObs !== false) obsHistory.push(stepObs);

      if (typeof teamSim.applyTeamActions === 'function') {
        teamSim.applyTeamActions(m, stepActs, locals);
      } else if (typeof teamSim.stepTeamDecisionV4 === 'function' && (protocolBlue === 4 || protocolRed === 4)) {
        teamSim.stepTeamDecisionV4(m, stepActs, locals);
      } else if (typeof teamSim.stepTeamDecision === 'function') {
        const actProviders = stepActs.map((a) => ({ reset: () => {}, step: () => a }));
        teamSim.stepTeamDecision(m, actProviders, locals);
      }

      const prevScore = m.score ? [m.score[0], m.score[1]] : [0, 0];
      for (let sub = 0; sub < decideEvery; sub++) {
        teamSim.stepTeamDish(m);
        if (Array.isArray(m.events)) {
          for (const ev of m.events) {
            if (ev && (ev.e === 'pad' || ev.type === 'pad' || ev.e === 'fuel')) padPickups++;
          }
        }
      }
      const curScore = m.score ? [m.score[0], m.score[1]] : [0, 0];
      if (curScore[0] + curScore[1] > prevScore[0] + prevScore[1]) {
        goalCount += (curScore[0] + curScore[1]) - (prevScore[0] + prevScore[1]);
      }
      scoreHistory.push(curScore);
      tHistory.push(Number(m.t ?? 0));
      if ((m.done || m.over || m.finished || m.result != null) && doneStep === -1) {
        doneStep = s + 1;
        if (req.stopOnDone) break;
      }
    }

    return {
      stepsRun: tHistory.length,
      doneStep,
      finalT: m.t ?? 0,
      finalScore: m.score ?? [0, 0],
      maxT: m.maxT ?? m.regulationS ?? null,
      mercyGoals: m.mercyGoals ?? null,
      protocols: m.protocols ?? null,
      goalCount,
      padPickups,
      obsHistory,
      scoreHistory,
      tHistory,
    };
  }

  if (action === 'bench_60fps') {
    const { ORGANISMS } = await importSrc('organisms.js');
    const { loadLocalPolicy } = await importSrc('localnet.js');
    const { loadHeadCortex } = await importSrc('cortex.js');
    const teamSim = await importSrc('team_sim.js');

    const weights = JSON.parse(fs.readFileSync(req.brainPath, 'utf8'));
    const cortexFactory = loadHeadCortex(weights);
    const localFactories = {};
    for (const [name, p] of Object.entries(req.swimmerPaths)) {
      localFactories[name] = loadLocalPolicy(JSON.parse(fs.readFileSync(p, 'utf8')));
    }

    const nPerTeam = req.nPerTeam ?? 2;
    const blueIds = req.blueIds ?? [16, 18];
    const redIds = req.redIds ?? [12, 16];
    const squadIds = [...blueIds, ...redIds];
    const warmup = req.warmupFrames ?? 30;
    const benchFrames = req.benchFrames ?? 300;
    const decideEvery = teamSim.TDECIDE_EVERY ?? 3;

    const m = createV4Match(teamSim, ORGANISMS, {
      nPerTeam,
      mode: 3,
      blueIds,
      redIds,
      seed: req.seed ?? 777,
      protocols: [4, 4],
      protocolV: [4, 4],
      protocol: 4,
      protocolBlue: 4,
      protocolRed: 4,
      instantKickoff: req.instantKickoff ?? true,
    });
    const agents = m.agents || [];
    const cortexes = agents.map(() => {
      const c = cortexFactory();
      if (c.reset) c.reset();
      return c;
    });
    const locals = agents.map((ag, ai) => {
      const bid = ag.bodyId ?? ag.bid ?? squadIds[ai];
      const orgName = ORGANISMS[bid]?.name || 'Moray';
      const lf = localFactories[orgName] || Object.values(localFactories)[0];
      const inst = lf(ag.topo);
      if (inst && inst.reset) inst.reset();
      return inst;
    });
    const buildObs = getBuildCortexObsFn(teamSim, 4);

    const stepOneFrame = (frameIdx) => {
      if (frameIdx % decideEvery === 0) {
        if (typeof teamSim.applyTeamActions === 'function') {
          const acts = agents.map((_, ai) => cortexes[ai].step(buildObs(m, ai)));
          teamSim.applyTeamActions(m, acts, locals);
        } else if (typeof teamSim.stepTeamDecisionV4 === 'function') {
          const acts = agents.map((_, ai) => cortexes[ai].step(buildObs(m, ai)));
          teamSim.stepTeamDecisionV4(m, acts, locals);
        } else {
          teamSim.stepTeamDecision(m, cortexes, locals);
        }
      }
      teamSim.stepTeamDish(m);
    };

    for (let i = 0; i < warmup; i++) stepOneFrame(i);

    const frameTimes = [];
    for (let i = 0; i < benchFrames; i++) {
      const t0 = performance.now();
      stepOneFrame(warmup + i);
      frameTimes.push(performance.now() - t0);
    }
    frameTimes.sort((a, b) => a - b);
    const meanMs = frameTimes.reduce((a, b) => a + b, 0) / frameTimes.length;
    const p95Ms = frameTimes[Math.min(frameTimes.length - 1, Math.floor(0.95 * frameTimes.length))];
    const maxMs = frameTimes[frameTimes.length - 1];
    return {
      arch: weights.arch,
      frames: benchFrames,
      meanMs,
      p95Ms,
      maxMs,
    };
  }

  throw new Error(`Unknown node_bridge action: ${action}`);
}

try {
  const req = await readStdinJson();
  const result = await handleAction(req);
  process.stdout.write(JSON.stringify({ ok: true, result }));
} catch (err) {
  process.stdout.write(
    JSON.stringify({
      ok: false,
      error: err && err.message ? err.message : String(err),
      stack: err && err.stack ? err.stack : '',
    })
  );
  process.exitCode = 1;
}
