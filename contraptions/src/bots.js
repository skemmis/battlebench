// Seven distinct WHEEL-FREE starter contraptions built strictly from pure mechanical primitives:
//   core, beam, block, wedge, clamp — joined by fixed, hinge, piston, spring (ZERO wheels!).
// Every program outputs ONLY raw forces (-1..+1 or 0 to coast) on controllable joints + clamp on/off.
// Programs are written as if facing RIGHT (sim mirrors forces automatically for side 1).

import { clamp, wrap } from './sim.js';

function steerDir(me, world, targetX, margin = 62) {
  const sg = me.side === 0 ? 1 : -1;
  const [e0, e1] = world.edges;
  if (me.x < e0 + margin) return sg > 0 ? 1 : -1;
  if (me.x > e1 - margin) return sg > 0 ? -1 : 1;
  const dx = targetX - me.x;
  if (Math.abs(dx) < 18) return 0;
  return (dx > 0 ? 1 : -1) * sg;
}

export const ROSTER = [
  {
    name: 'Starfish',
    style: 'piston-tumbleweed',
    idea: 'Four diagonal telescoping piston legs tipped with grippy rubber pads and iron weights. Extends whichever leg is behind it and tucks the front leg to cartwheel relentlessly — impossible to flip upside down!',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      // 4 diagonal radial pistons (45°, 135°, 225°, 315°) -> bottom-rear leg immediately pushes up & forward!
      { id: 'p0', parent: 'core', shape: 'beam', mat: 'wood', w: 28, h: 9, joint: 'piston', ax: 11, ay: 11, bx: -9, by: 0, angle: 45, axis: 45, minLen: -8, maxLen: 40, force: 1.85, speed: 1.55, strength: 2.3 },
      { id: 't0', parent: 'p0', shape: 'block', mat: 'rubber', w: 14, h: 14, joint: 'fixed', ax: 15, ay: 0, bx: 0, by: 0, strength: 2.2 },
      { id: 'p1', parent: 'core', shape: 'beam', mat: 'wood', w: 28, h: 9, joint: 'piston', ax: -11, ay: 11, bx: -9, by: 0, angle: 135, axis: 135, minLen: -8, maxLen: 40, force: 1.85, speed: 1.55, strength: 2.3 },
      { id: 't1', parent: 'p1', shape: 'block', mat: 'iron', w: 14, h: 14, joint: 'fixed', ax: 15, ay: 0, bx: 0, by: 0, strength: 2.2 },
      { id: 'p2', parent: 'core', shape: 'beam', mat: 'wood', w: 28, h: 9, joint: 'piston', ax: -11, ay: -11, bx: -9, by: 0, angle: -135, axis: -135, minLen: -8, maxLen: 40, force: 1.85, speed: 1.55, strength: 2.3 },
      { id: 't2', parent: 'p2', shape: 'block', mat: 'rubber', w: 14, h: 14, joint: 'fixed', ax: 15, ay: 0, bx: 0, by: 0, strength: 2.2 },
      { id: 'p3', parent: 'core', shape: 'beam', mat: 'wood', w: 28, h: 9, joint: 'piston', ax: 11, ay: -11, bx: -9, by: 0, angle: -45, axis: -45, minLen: -8, maxLen: 40, force: 1.85, speed: 1.55, strength: 2.3 },
      { id: 't3', parent: 'p3', shape: 'block', mat: 'iron', w: 14, h: 14, joint: 'fixed', ax: 15, ay: 0, bx: 0, by: 0, strength: 2.2 },
    ],
    program(me, foe, w) {
      const sg = me.side === 0 ? 1 : -1;
      const want = steerDir(me, w, foe.x, 58) || 1;
      const dir = want * sg;
      const motors = {};
      for (let i = 0; i < 4; i++) {
        const id = 'p' + i;
        const p = me.parts[id];
        if (!p || p.detached) continue;
        const dx = p.x - me.x, dy = p.y - me.y;
        // If clinched/stuck, fire all pistons in a bouncy pop-hop to vault over the enemy!
        if (me.stillT > 1.5) {
          motors[id] = (w.t * 3.0) % 1 < 0.45 ? 1 : -1;
        } else if (dy > -2 && dx * dir < 4) motors[id] = 1;
        else if (dx * dir > 8 && Math.abs(dy) < 28 && Math.abs(foe.x - me.x) < 95) motors[id] = 1;
        else motors[id] = -1;
      }
      return { motors };
    },
  },
  {
    name: 'Inchworm',
    style: 'clamp-piston crawler',
    idea: 'True mechanical inchworm: clamps its back clothespin to the cardboard, shoots its telescoping iron ram forward, clamps the front (or the enemy!), releases the back, and reels itself in.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'rear', parent: 'core', shape: 'beam', mat: 'wood', w: 34, h: 10, joint: 'fixed', ax: -4, ay: 14, bx: 0, by: 0, strength: 2.5 },
      { id: 'footB', parent: 'rear', shape: 'clamp', mat: 'rubber', joint: 'fixed', ax: -12, ay: 12, bx: 0, by: -2, strength: 2.3 },
      { id: 'spine', parent: 'rear', shape: 'beam', mat: 'iron', w: 46, h: 10, joint: 'piston', ax: 14, ay: 0, bx: -16, by: 0, axis: 0, minLen: -18, maxLen: 64, force: 1.9, speed: 1.65, strength: 2.4 },
      { id: 'nose', parent: 'spine', shape: 'wedge', mat: 'iron', w: 30, h: 22, joint: 'fixed', ax: 22, ay: -7, bx: -10, by: 2, strength: 2.3 },
      { id: 'footF', parent: 'spine', shape: 'clamp', mat: 'rubber', joint: 'fixed', ax: 16, ay: 12, bx: 0, by: -2, strength: 2.3 },
      { id: 'fin', parent: 'core', shape: 'beam', mat: 'wood', w: 48, h: 8, joint: 'spring', ax: 0, ay: -15, bx: -18, by: 0, angle: -40, restOffset: 20, minA: -115, maxA: 105, torque: 1.5, strength: 2.0 },
    ],
    program(me, foe, w) {
      const want = steerDir(me, w, foe.x, 54) || 1;
      const flipped = Math.abs(me.a) > 1.2;
      const cyc = (w.t * 2.7) % 1;
      let spine = 0, clampB = false, clampF = false;
      if (want > 0) {
        if (cyc < 0.44) { clampB = true; clampF = false; spine = 1; }
        else if (cyc < 0.50) { clampB = true; clampF = true; spine = 0; }
        else if (cyc < 0.94) { clampB = false; clampF = true; spine = -1; }
        else { clampB = true; clampF = true; spine = 0; }
      } else {
        if (cyc < 0.44) { clampF = true; clampB = false; spine = 1; }
        else if (cyc < 0.50) { clampB = true; clampF = true; spine = 0; }
        else if (cyc < 0.94) { clampF = false; clampB = true; spine = -1; }
        else { clampB = true; clampF = true; spine = 0; }
      }
      // If front clamp grabbed the enemy, plant rear foot, ram hard forward, then release to launch them!
      if (me.parts.footF?.holdingEnemy) {
        clampB = true;
        clampF = cyc < 0.55;
        spine = cyc < 0.65 ? 1 : -1;
      }
      const fin = flipped ? (Math.sin(w.t * 7) > 0 ? 1 : -1) : (Math.abs(foe.x - me.x) < 120 ? (cyc < 0.45 ? 1 : -0.7) : -0.35);
      return { motors: { spine, fin }, clamps: { footB: clampB, footF: clampF } };
    },
  },
  {
    name: 'Hopper',
    style: 'spring pogo-leaper',
    idea: 'Compact iron-bellied jumper with a rear diagonal pogo leg and a spring-loaded slamming horn. Fires into big forward frog-leaps to vault obstacles and body-slam rivals!',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'belly', parent: 'core', shape: 'beam', mat: 'iron', w: 54, h: 12, joint: 'fixed', ax: 4, ay: 15, bx: 0, by: 0, strength: 2.6 },
      { id: 'chin', parent: 'belly', shape: 'block', mat: 'iron', w: 16, h: 12, joint: 'fixed', ax: 24, ay: -8, bx: 0, by: 0, strength: 2.3 },
      { id: 'pogo', parent: 'belly', shape: 'beam', mat: 'wood', w: 11, h: 28, joint: 'piston', ax: -20, ay: 2, bx: 0, by: -8, axis: 148, minLen: -10, maxLen: 44, force: 1.9, speed: 1.6, strength: 2.3 },
      { id: 'shoe', parent: 'pogo', shape: 'block', mat: 'rubber', w: 22, h: 8, joint: 'fixed', ax: 0, ay: 14, bx: 0, by: 0, strength: 2.2 },
      { id: 'horn', parent: 'core', shape: 'beam', mat: 'wood', w: 50, h: 8, joint: 'spring', ax: 12, ay: -7, bx: -20, by: 0, angle: -48, restOffset: 32, minA: -60, maxA: 115, torque: 1.65, strength: 2.0 },
      { id: 'tip', parent: 'horn', shape: 'block', mat: 'iron', w: 15, h: 15, joint: 'fixed', ax: 24, ay: 0, bx: 0, by: 0, strength: 2.1 },
    ],
    program(me, foe, w) {
      const want = steerDir(me, w, foe.x, 66) || 1;
      const flipped = Math.abs(me.a) > 1.05;
      const cyc = (w.t * 1.9) % 1;
      let pogo = cyc < 0.36 ? 1 : -0.95;
      let horn = Math.abs(foe.x - me.x) < 130 ? (cyc < 0.45 ? 1 : -0.8) : -0.45;
      if (flipped) {
        horn = Math.sin(w.t * 7.5) > 0 ? 1 : -1;
        pogo = Math.cos(w.t * 7.5) > 0 ? 1 : -1;
      } else if (want < 0) {
        horn = cyc < 0.45 ? 1 : -0.95;
        pogo = -0.9;
      }
      return { motors: { pogo, horn } };
    },
  },
  {
    name: 'Crab',
    style: 'four-legged grappler',
    idea: 'Low-slung four-legged rubber-footed crab walker (staggered alternating stride pairs march briskly over boulders without tipping) carrying a strong two-joint overhead grappling pincer.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'shell', parent: 'core', shape: 'beam', mat: 'iron', w: 88, h: 13, joint: 'fixed', ax: 0, ay: 15, bx: 0, by: 0, strength: 2.7 },
      // Staggered alternating RHex stride pairs (60/-120 rear, 120/-60 front) -> crisp, stable forward march!
      { id: 'legB1', parent: 'shell', shape: 'beam', mat: 'wood', w: 32, h: 7, joint: 'hinge', ax: -30, ay: 6, bx: -12, by: 0, angle: 60, torque: 2.15, speed: 1.65, strength: 2.3 },
      { id: 'fB1', parent: 'legB1', shape: 'block', mat: 'rubber', w: 12, h: 10, joint: 'fixed', ax: 15, ay: 0, bx: 0, by: 0, strength: 2.2 },
      { id: 'legB2', parent: 'shell', shape: 'beam', mat: 'wood', w: 32, h: 7, joint: 'hinge', ax: -30, ay: 6, bx: -12, by: 0, angle: -120, torque: 2.15, speed: 1.65, strength: 2.3 },
      { id: 'fB2', parent: 'legB2', shape: 'block', mat: 'rubber', w: 12, h: 10, joint: 'fixed', ax: 15, ay: 0, bx: 0, by: 0, strength: 2.2 },
      { id: 'legF1', parent: 'shell', shape: 'beam', mat: 'wood', w: 32, h: 7, joint: 'hinge', ax: 30, ay: 6, bx: -12, by: 0, angle: 120, torque: 2.15, speed: 1.65, strength: 2.3 },
      { id: 'fF1', parent: 'legF1', shape: 'block', mat: 'rubber', w: 12, h: 10, joint: 'fixed', ax: 15, ay: 0, bx: 0, by: 0, strength: 2.2 },
      { id: 'legF2', parent: 'shell', shape: 'beam', mat: 'wood', w: 32, h: 7, joint: 'hinge', ax: 30, ay: 6, bx: -12, by: 0, angle: -60, torque: 2.15, speed: 1.65, strength: 2.3 },
      { id: 'fF2', parent: 'legF2', shape: 'block', mat: 'rubber', w: 12, h: 10, joint: 'fixed', ax: 15, ay: 0, bx: 0, by: 0, strength: 2.2 },
      // Two-joint overhead grappler pincer
      { id: 'upper', parent: 'core', shape: 'beam', mat: 'wood', w: 46, h: 9, joint: 'hinge', ax: 10, ay: -14, bx: -19, by: 0, angle: -25, minA: -100, maxA: 80, torque: 2.1, speed: 1.35, strength: 2.2 },
      { id: 'fore', parent: 'upper', shape: 'beam', mat: 'wood', w: 36, h: 8, joint: 'hinge', ax: 19, ay: 0, bx: -15, by: 0, angle: 30, minA: -80, maxA: 85, torque: 1.6, speed: 1.35, strength: 2.1 },
      { id: 'claw', parent: 'fore', shape: 'clamp', mat: 'rubber', joint: 'fixed', ax: 18, ay: 0, bx: -6, by: 0, strength: 2.1 },
    ],
    program(me, foe, w, mem) {
      const sg = me.side === 0 ? 1 : -1;
      const dist = Math.abs(foe.x - me.x);
      let want = steerDir(me, w, foe.x - sg * 56, 56);
      const flipped = Math.abs(me.a) > 1.2;
      const holding = me.parts.claw?.holdingEnemy;
      let up = 0, fr = 0, grab = dist < 135;
      if (flipped) {
        up = Math.sin(w.t * 6) > 0 ? 1 : -1; fr = -up; grab = false;
        want = 1;
      } else if (holding) {
        mem.holdT = (mem.holdT || 0) + 1;
        up = -1; fr = -0.8;
        const nearL = me.x - w.edges[0], nearR = w.edges[1] - me.x;
        want = nearL < nearR ? -sg : sg;
        if (mem.holdT > 28) { grab = false; mem.holdT = 0; }
      } else {
        mem.holdT = 0;
        const ua = me.joints.upper ? sg * me.joints.upper.relA : 0;
        const fa = me.joints.fore ? sg * me.joints.fore.relA : 0;
        up = ua < 0.25 ? 0.6 : -0.35;
        fr = fa > -0.1 ? -0.45 : 0.35;
      }
      return { motors: { legB1: want, legB2: want, legF1: want, legF2: want, upper: up, fore: fr }, clamps: { claw: grab } };
    },
  },
  {
    name: 'Hammerhead',
    style: 'four-legged smasher',
    idea: 'Heavy armored four-legged siege walker with staggered rubber-tipped stride pairs and a forward-balanced overhead iron hammer that smashes rivals without tipping backward.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'hip', parent: 'core', shape: 'beam', mat: 'iron', w: 96, h: 13, joint: 'fixed', ax: 4, ay: 15, bx: 0, by: 0, strength: 2.8 },
      { id: 'frontWt', parent: 'hip', shape: 'block', mat: 'iron', w: 28, h: 15, joint: 'fixed', ax: 36, ay: -10, bx: 0, by: 0, strength: 2.6 },
      { id: 'legB1', parent: 'hip', shape: 'beam', mat: 'wood', w: 32, h: 7, joint: 'hinge', ax: -34, ay: 6, bx: -12, by: 0, angle: 60, torque: 2.25, speed: 1.65, strength: 2.3 },
      { id: 'fB1', parent: 'legB1', shape: 'block', mat: 'rubber', w: 12, h: 10, joint: 'fixed', ax: 15, ay: 0, bx: 0, by: 0, strength: 2.2 },
      { id: 'legB2', parent: 'hip', shape: 'beam', mat: 'wood', w: 32, h: 7, joint: 'hinge', ax: -34, ay: 6, bx: -12, by: 0, angle: -120, torque: 2.25, speed: 1.65, strength: 2.3 },
      { id: 'fB2', parent: 'legB2', shape: 'block', mat: 'rubber', w: 12, h: 10, joint: 'fixed', ax: 15, ay: 0, bx: 0, by: 0, strength: 2.2 },
      { id: 'legF1', parent: 'hip', shape: 'beam', mat: 'wood', w: 32, h: 7, joint: 'hinge', ax: 32, ay: 6, bx: -12, by: 0, angle: 120, torque: 2.25, speed: 1.65, strength: 2.3 },
      { id: 'fF1', parent: 'legF1', shape: 'block', mat: 'rubber', w: 12, h: 10, joint: 'fixed', ax: 15, ay: 0, bx: 0, by: 0, strength: 2.2 },
      { id: 'legF2', parent: 'hip', shape: 'beam', mat: 'wood', w: 32, h: 7, joint: 'hinge', ax: 32, ay: 6, bx: -12, by: 0, angle: -60, torque: 2.25, speed: 1.65, strength: 2.3 },
      { id: 'fF2', parent: 'legF2', shape: 'block', mat: 'rubber', w: 12, h: 10, joint: 'fixed', ax: 15, ay: 0, bx: 0, by: 0, strength: 2.2 },
      { id: 'mast', parent: 'core', shape: 'beam', mat: 'iron', w: 11, h: 24, joint: 'fixed', ax: 10, ay: -14, bx: 0, by: 10, strength: 2.6 },
      { id: 'arm', parent: 'mast', shape: 'beam', mat: 'wood', w: 68, h: 9, joint: 'hinge', ax: 0, ay: -10, bx: -29, by: 0, angle: -55, minA: -10, maxA: 120, torque: 2.4, speed: 1.4, strength: 2.2 },
      { id: 'head', parent: 'arm', shape: 'block', mat: 'iron', w: 20, h: 18, joint: 'fixed', ax: 33, ay: 0, bx: 0, by: 0, strength: 2.2 },
    ],
    program(me, foe, w, mem) {
      const sg = me.side === 0 ? 1 : -1;
      const dist = Math.abs(foe.x - me.x);
      const want = steerDir(me, w, foe.x - sg * 68, 56);
      const flipped = Math.abs(me.a) > 1.15;
      const arm = me.joints.arm;
      let swing = 0;
      if (arm && !arm.broken) {
        if (flipped) {
          swing = Math.sin(w.t * 6.5) > 0 ? 1 : -1;
        } else {
          const rel = sg * arm.relA;
          if (dist < 145) {
            if (!mem.striking && rel < -0.05) mem.striking = true;
            if (mem.striking && rel > 1.35) mem.striking = false;
            swing = mem.striking ? 1 : -0.8;
          } else {
            mem.striking = false;
            swing = rel > -0.05 ? -0.55 : 0;
          }
        }
      }
      return { motors: { legB1: want, legB2: want, legF1: want, legF2: want, arm: swing } };
    },
  },
  {
    name: 'Flipfrog',
    style: 'kicking wedge-flipper',
    idea: 'Low armored iron ramp propelled by a frog-kick rear piston leg that lunges across the cardboard, armed with a strong upward flipping paddle up front.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 72, h: 12, joint: 'fixed', ax: 0, ay: 16, bx: 0, by: 0, strength: 2.7 },
      { id: 'nose', parent: 'chassis', shape: 'wedge', mat: 'iron', w: 36, h: 18, joint: 'fixed', ax: 44, ay: -1, bx: -6, by: 2, strength: 2.3 },
      { id: 'kick', parent: 'chassis', shape: 'beam', mat: 'wood', w: 11, h: 28, joint: 'piston', ax: -26, ay: 2, bx: 0, by: -8, axis: 148, minLen: -10, maxLen: 40, force: 1.5, speed: 1.3, strength: 2.2 },
      { id: 'pad', parent: 'kick', shape: 'block', mat: 'rubber', w: 20, h: 8, joint: 'fixed', ax: 0, ay: 14, bx: 0, by: 0, strength: 2.2 },
      { id: 'lifter', parent: 'core', shape: 'beam', mat: 'wood', w: 50, h: 9, joint: 'piston', ax: 20, ay: 2, bx: -14, by: 0, axis: -65, minLen: -8, maxLen: 46, force: 1.55, speed: 1.15, strength: 2.0 },
    ],
    program(me, foe, w, mem) {
      const sg = me.side === 0 ? 1 : -1;
      const dx = (foe.x - me.x) * sg;
      const want = steerDir(me, w, foe.x - sg * 24, 56);
      const flipped = Math.abs(me.a) > 1.2;
      const cyc = (w.t * 2.1) % 1;
      let kick = want >= 0 ? (cyc < 0.42 ? 1 : -0.95) : -0.8;
      let lift = -0.7;
      if (flipped) {
        lift = cyc < 0.5 ? 1 : -1;
        kick = cyc < 0.5 ? -1 : 1;
      } else if (dx > -10 && dx < 102 && Math.abs(foe.y - me.y) < 82) {
        mem.fireT = (mem.fireT || 0) + 1;
        lift = (mem.fireT % 16) < 8 ? 1 : -1;
      } else {
        mem.fireT = 0;
      }
      return { motors: { kick, lifter: lift } };
    },
  },
  {
    name: 'Scorpion',
    style: 'walking catapult',
    idea: 'Four-legged siege walker with a coiled rubber-band scorpion tail holding a heavy boulder in its clothespin clamp. Hurls its stone in a high forward arc across the tabletop, then marches in whipping its tail!',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'body', parent: 'core', shape: 'beam', mat: 'iron', w: 90, h: 12, joint: 'fixed', ax: 4, ay: 14, bx: 0, by: 0, strength: 2.8 },
      { id: 'anchor', parent: 'body', shape: 'block', mat: 'iron', w: 20, h: 12, joint: 'fixed', ax: 32, ay: -9, bx: 0, by: 0, strength: 2.6 },
      { id: 'legB1', parent: 'body', shape: 'beam', mat: 'wood', w: 34, h: 7, joint: 'hinge', ax: -32, ay: 6, bx: -12, by: 0, angle: 60, torque: 2.35, speed: 1.7, strength: 2.3 },
      { id: 'fB1', parent: 'legB1', shape: 'block', mat: 'rubber', w: 12, h: 10, joint: 'fixed', ax: 16, ay: 0, bx: 0, by: 0, strength: 2.2 },
      { id: 'legB2', parent: 'body', shape: 'beam', mat: 'wood', w: 34, h: 7, joint: 'hinge', ax: -32, ay: 6, bx: -12, by: 0, angle: -120, torque: 2.35, speed: 1.7, strength: 2.3 },
      { id: 'fB2', parent: 'legB2', shape: 'block', mat: 'rubber', w: 12, h: 10, joint: 'fixed', ax: 16, ay: 0, bx: 0, by: 0, strength: 2.2 },
      { id: 'legF1', parent: 'body', shape: 'beam', mat: 'wood', w: 34, h: 7, joint: 'hinge', ax: 32, ay: 6, bx: -12, by: 0, angle: 120, torque: 2.35, speed: 1.7, strength: 2.3 },
      { id: 'fF1', parent: 'legF1', shape: 'block', mat: 'rubber', w: 12, h: 10, joint: 'fixed', ax: 16, ay: 0, bx: 0, by: 0, strength: 2.2 },
      { id: 'legF2', parent: 'body', shape: 'beam', mat: 'wood', w: 34, h: 7, joint: 'hinge', ax: 32, ay: 6, bx: -12, by: 0, angle: -60, torque: 2.35, speed: 1.7, strength: 2.3 },
      { id: 'fF2', parent: 'legF2', shape: 'block', mat: 'rubber', w: 12, h: 10, joint: 'fixed', ax: 16, ay: 0, bx: 0, by: 0, strength: 2.2 },
      { id: 'mast', parent: 'core', shape: 'beam', mat: 'iron', w: 10, h: 26, joint: 'fixed', ax: -4, ay: -15, bx: 0, by: 11, strength: 2.6 },
      { id: 'tail', parent: 'mast', shape: 'beam', mat: 'wood', w: 68, h: 8, joint: 'spring', ax: 0, ay: -11, bx: -29, by: 0, angle: -105, restOffset: 95, minA: -8, maxA: 125, torque: 2.35, speed: 1.45, k: 155000, strength: 2.2 },
      { id: 'cup', parent: 'tail', shape: 'clamp', mat: 'rubber', joint: 'fixed', ax: 33, ay: 0, bx: -4, by: 0, carry: 'boulder', strength: 2.0 },
    ],
    program(me, foe, w, mem) {
      const sg = me.side === 0 ? 1 : -1;
      const cup = me.parts.cup;
      const holding = cup && !cup.detached && cup.holdingEnemy;
      const tail = me.joints.tail;
      const rel = tail ? sg * tail.relA : 0;
      const dist = Math.abs(foe.x - me.x);
      const want = holding ? 0 : steerDir(me, w, foe.x - sg * 68, 56);
      let motor = 0, grab = holding;
      if (holding) {
        if (w.t < 0.45) { motor = -0.25; grab = true; }
        else {
          motor = 1;
          if (rel > 1.02) grab = false;
        }
      } else {
        if (!mem.striking && rel < 0.05) mem.striking = true;
        if (mem.striking && rel > 1.35) mem.striking = false;
        motor = dist < 145 ? (mem.striking ? 1 : -0.8) : -0.4;
      }
      return { motors: { legB1: want, legB2: want, legF1: want, legF2: want, tail: motor }, clamps: { cup: grab } };
    },
  },
];
