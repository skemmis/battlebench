// Seven distinct starter contraptions built strictly from the 6 mechanical primitives:
//   core, beam, block, wedge, wheel, clamp — joined by fixed, hinge, piston, spring.
// Every program outputs ONLY raw forces (-1..+1 or 0 to coast) on controllable joints + clamp on/off.
// Programs are written as if facing RIGHT (sim mirrors forces automatically for side 1).

import { clamp, wrap } from './sim.js';

// Helper: keep wheeled bots from blindly driving off the tabletop edge
function steerTo(me, world, targetX, margin = 52) {
  const sg = me.side === 0 ? 1 : -1;
  const [e0, e1] = world.edges;
  if (me.x < e0 + margin) return sg > 0 ? 1 : -1;
  if (me.x > e1 - margin) return sg > 0 ? -1 : 1;
  const dx = targetX - me.x;
  if (Math.abs(dx) < 12) return 0;
  return (dx > 0 ? 1 : -1) * sg;
}

export const ROSTER = [
  {
    name: 'Whacker',
    style: 'pendulum hammer',
    idea: 'A wheeled cart with a tall mast and a heavy iron block on a long motorized wooden arm. Winds back and whips the hammer overhead to snap enemy joints.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 76, h: 11, joint: 'fixed', ax: 0, ay: 18, bx: 0, by: 0, strength: 2.3 },
      { id: 'counter', parent: 'chassis', shape: 'block', mat: 'iron', w: 20, h: 16, joint: 'fixed', ax: -28, ay: -12, bx: 0, by: 0, strength: 2.0 },
      { id: 'wL', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: -26, ay: 6, bx: 0, by: 0, torque: 0.9, strength: 1.7 },
      { id: 'wR', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: 26, ay: 6, bx: 0, by: 0, torque: 0.9, strength: 1.7 },
      { id: 'mast', parent: 'core', shape: 'beam', mat: 'wood', w: 10, h: 38, joint: 'fixed', ax: 4, ay: -16, bx: 0, by: 16, strength: 1.9 },
      { id: 'arm', parent: 'mast', shape: 'beam', mat: 'wood', w: 74, h: 9, joint: 'hinge', ax: 0, ay: -15, bx: -32, by: 0, angle: -115, minA: -135, maxA: 120, torque: 1.65, strength: 1.55 },
      { id: 'head', parent: 'arm', shape: 'block', mat: 'iron', w: 20, h: 20, joint: 'fixed', ax: 36, ay: 0, bx: 0, by: 0, strength: 1.7 },
    ],
    program(me, foe, w, mem) {
      const sg = me.side === 0 ? 1 : -1;
      const dist = Math.abs(foe.x - me.x);
      const drv = steerTo(me, w, foe.x - sg * 76, 56);
      // Wind-up and smash rhythm using raw hinge torque
      const arm = me.joints.arm;
      let swing = 0;
      if (arm && !arm.broken) {
        const rel = sg * arm.relA; // normalized so positive = swinging forward toward enemy
        if (dist < 135) {
          if (!mem.striking && rel < -0.45) mem.striking = true;
          if (mem.striking && rel > 1.25) mem.striking = false;
          swing = mem.striking ? 1 : -0.75;
        } else {
          // Cock hammer high & back while closing in
          mem.striking = false;
          swing = rel > -0.7 ? -0.65 : 0;
        }
      }
      return { motors: { wL: drv, wR: drv, arm: swing } };
    },
  },
  {
    name: 'Flipper',
    style: 'piston launcher',
    idea: 'Low armored wedge with a high-force telescoping piston paddle up front. Slides underneath opponents and violently launches them skyward.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 72, h: 11, joint: 'fixed', ax: 0, ay: 17, bx: 0, by: 0, strength: 2.4 },
      { id: 'wL', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 13, joint: 'hinge', ax: -26, ay: 6, bx: 0, by: 0, torque: 0.9, strength: 1.6 },
      { id: 'wR', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 13, joint: 'hinge', ax: 20, ay: 6, bx: 0, by: 0, torque: 0.9, strength: 1.6 },
      { id: 'nose', parent: 'chassis', shape: 'wedge', mat: 'iron', w: 34, h: 16, joint: 'fixed', ax: 44, ay: 0, bx: -6, by: 2, strength: 2.0 },
      { id: 'lifter', parent: 'core', shape: 'beam', mat: 'wood', w: 46, h: 9, joint: 'piston', ax: 20, ay: 2, bx: -14, by: 0, axis: -72, minLen: -8, maxLen: 42, force: 1.25, strength: 1.6 },
    ],
    program(me, foe, w, mem) {
      const sg = me.side === 0 ? 1 : -1;
      const dx = (foe.x - me.x) * sg;
      const drv = steerTo(me, w, foe.x - sg * 24, 52);
      let lift = -0.6; // keep piston cocked low
      if (dx > 0 && dx < 92 && Math.abs(foe.y - me.y) < 70) {
        mem.fireT = (mem.fireT || 0) + 1;
        lift = (mem.fireT % 14) < 7 ? 1 : -1;
      } else {
        mem.fireT = 0;
      }
      return { motors: { wL: drv, wR: drv, lifter: lift } };
    },
  },
  {
    name: 'Wrestler',
    style: 'articulated grappler',
    idea: 'Heavy iron-weighted grappler with a two-joint articulated arm and a pinching tape clamp. Grabs the enemy (or their limbs!), lifts them up, and hurls them toward the edge.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 74, h: 12, joint: 'fixed', ax: 0, ay: 17, bx: 0, by: 0, strength: 2.4 },
      { id: 'wL', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: -26, ay: 6, bx: 0, by: 0, torque: 0.95, strength: 1.7 },
      { id: 'wR', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: 26, ay: 6, bx: 0, by: 0, torque: 0.95, strength: 1.7 },
      { id: 'mast', parent: 'core', shape: 'beam', mat: 'wood', w: 10, h: 28, joint: 'fixed', ax: 10, ay: -12, bx: 0, by: 12, strength: 2.0 },
      { id: 'upper', parent: 'mast', shape: 'beam', mat: 'wood', w: 46, h: 9, joint: 'hinge', ax: 0, ay: -10, bx: -20, by: 0, angle: -20, minA: -115, maxA: 75, torque: 1.35, strength: 1.6 },
      { id: 'fore', parent: 'upper', shape: 'beam', mat: 'wood', w: 38, h: 8, joint: 'hinge', ax: 20, ay: 0, bx: -16, by: 0, angle: 28, minA: -80, maxA: 85, torque: 1.0, strength: 1.5 },
      { id: 'claw', parent: 'fore', shape: 'clamp', mat: 'rubber', joint: 'fixed', ax: 20, ay: 0, bx: -6, by: 0, strength: 1.6 },
    ],
    program(me, foe, w, mem) {
      const sg = me.side === 0 ? 1 : -1;
      const claw = me.parts.claw;
      const holding = claw && !claw.detached && claw.holding;
      const dist = Math.abs(foe.x - me.x);
      let drv = steerTo(me, w, foe.x - sg * 62, 52);
      let up = 0, fr = 0, grab = dist < 130;
      if (holding) {
        mem.holdT = (mem.holdT || 0) + 1;
        // Lift enemy high and yank backward/forward to toss them off!
        up = -1; fr = -0.8;
        const nearLeft = me.x - w.edges[0], nearRight = w.edges[1] - me.x;
        // Carry toward nearest cliff edge, then release at peak swing!
        drv = nearLeft < nearRight ? -sg : sg;
        if (mem.holdT > 22) { grab = false; mem.holdT = 0; }
      } else {
        mem.holdT = 0;
        const ua = me.joints.upper ? sg * me.joints.upper.relA : 0;
        const fa = me.joints.fore ? sg * me.joints.fore.relA : 0;
        up = ua < 0.25 ? 0.5 : -0.3;
        fr = fa > -0.1 ? -0.4 : 0.3;
      }
      return { motors: { wL: drv, wR: drv, upper: up, fore: fr }, clamps: { claw: grab } };
    },
  },
  {
    name: 'Whirligig',
    style: 'spinning flail',
    idea: 'Low wide wheel base carrying a free-spinning 360-degree brass-brad rotor with two opposing iron-tipped wooden beams.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 80, h: 11, joint: 'fixed', ax: 0, ay: 17, bx: 0, by: 0, strength: 2.4 },
      { id: 'wL', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 13, joint: 'hinge', ax: -30, ay: 6, bx: 0, by: 0, torque: 0.85, strength: 1.7 },
      { id: 'wR', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 13, joint: 'hinge', ax: 30, ay: 6, bx: 0, by: 0, torque: 0.85, strength: 1.7 },
      { id: 'mast', parent: 'core', shape: 'beam', mat: 'iron', w: 10, h: 48, joint: 'fixed', ax: 0, ay: -16, bx: 0, by: 22, strength: 2.2 },
      { id: 'bar', parent: 'mast', shape: 'beam', mat: 'wood', w: 88, h: 8, joint: 'hinge', ax: 0, ay: -22, bx: 0, by: 0, torque: 1.45, strength: 1.6 },
      { id: 'tipA', parent: 'bar', shape: 'block', mat: 'iron', w: 14, h: 14, joint: 'fixed', ax: 43, ay: 0, bx: 0, by: 0, strength: 1.6 },
      { id: 'tipB', parent: 'bar', shape: 'block', mat: 'iron', w: 14, h: 14, joint: 'fixed', ax: -43, ay: 0, bx: 0, by: 0, strength: 1.6 },
    ],
    program(me, foe, w) {
      const sg = me.side === 0 ? 1 : -1;
      const drv = steerTo(me, w, foe.x - sg * 54, 58);
      return { motors: { wL: drv, wR: drv, bar: 1 } };
    },
  },
  {
    name: 'Dozer',
    style: 'battering ram',
    idea: 'Low-slung heavy iron bulldozer on three grippy wheels with a telescoping front battering piston that shoves enemies straight into the goo.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 82, h: 13, joint: 'fixed', ax: 0, ay: 17, bx: 0, by: 0, strength: 2.6 },
      { id: 'ballast', parent: 'chassis', shape: 'block', mat: 'iron', w: 26, h: 18, joint: 'fixed', ax: -26, ay: -14, bx: 0, by: 0, strength: 2.2 },
      { id: 'wL', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: -30, ay: 7, bx: 0, by: 0, torque: 1.0, strength: 1.8 },
      { id: 'wM', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: 0, ay: 7, bx: 0, by: 0, torque: 1.0, strength: 1.8 },
      { id: 'wR', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: 30, ay: 7, bx: 0, by: 0, torque: 1.0, strength: 1.8 },
      { id: 'ram', parent: 'core', shape: 'wedge', mat: 'iron', w: 34, h: 26, joint: 'piston', ax: 24, ay: 4, bx: -14, by: 0, axis: 0, minLen: -6, maxLen: 46, force: 2.4, strength: 2.0 },
    ],
    program(me, foe, w, mem) {
      const sg = me.side === 0 ? 1 : -1;
      const dist = Math.abs(foe.x - me.x);
      const drv = steerTo(me, w, foe.x, 42);
      let ram = -0.5;
      if (dist < 115) {
        mem.p = (mem.p || 0) + 1;
        ram = (mem.p % 18) < 10 ? 1 : -1;
      }
      return { motors: { wL: drv, wM: drv, wR: drv, ram } };
    },
  },
  {
    name: 'Stomper',
    style: 'clumsy walker',
    idea: 'Two-legged wooden strider powered by motorized hip hinges and rubber feet, swinging a rubber-band spring club out front.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'body', parent: 'core', shape: 'beam', mat: 'wood', w: 58, h: 12, joint: 'fixed', ax: 0, ay: 14, bx: 0, by: 0, strength: 2.2 },
      { id: 'legL', parent: 'body', shape: 'beam', mat: 'wood', w: 10, h: 38, joint: 'hinge', ax: -20, ay: 4, bx: 0, by: -15, minA: -55, maxA: 55, torque: 1.15, strength: 1.8 },
      { id: 'footL', parent: 'legL', shape: 'block', mat: 'rubber', w: 24, h: 8, joint: 'fixed', ax: 4, ay: 19, bx: 0, by: 0, strength: 1.8 },
      { id: 'legR', parent: 'body', shape: 'beam', mat: 'wood', w: 10, h: 38, joint: 'hinge', ax: 20, ay: 4, bx: 0, by: -15, minA: -55, maxA: 55, torque: 1.15, strength: 1.8 },
      { id: 'footR', parent: 'legR', shape: 'block', mat: 'rubber', w: 24, h: 8, joint: 'fixed', ax: 4, ay: 19, bx: 0, by: 0, strength: 1.8 },
      { id: 'club', parent: 'core', shape: 'beam', mat: 'wood', w: 62, h: 9, joint: 'spring', ax: 12, ay: -8, bx: -26, by: 0, angle: -55, restOffset: 45, minA: -100, maxA: 90, torque: 1.2, strength: 1.5 },
      { id: 'knob', parent: 'club', shape: 'block', mat: 'iron', w: 18, h: 18, joint: 'fixed', ax: 30, ay: 0, bx: 0, by: 0, strength: 1.6 },
    ],
    program(me, foe, w) {
      const sg = me.side === 0 ? 1 : -1;
      const wantDir = steerTo(me, w, foe.x - sg * 50, 56);
      // Alternating scissoring gait
      const phase = Math.sin(w.t * 6.5);
      const legL = wantDir * (phase > 0 ? 1 : -0.9);
      const legR = wantDir * (phase > 0 ? -0.9 : 1);
      const dist = Math.abs(foe.x - me.x);
      // Cock spring-club back, then release to snap forward!
      const club = dist < 130 ? (Math.sin(w.t * 5.0) > 0.2 ? 1 : -0.9) : -0.5;
      return { motors: { legL, legR, club } };
    },
  },
  {
    name: 'Trebuchet',
    style: 'homemade catapult',
    idea: 'A real working stone-hurling catapult built from sticks, a rubber-band spring arm, and a release clamp pre-holding a heavy iron boulder. Whips the arm up and lets go at the apex!',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 78, h: 12, joint: 'fixed', ax: 0, ay: 17, bx: 0, by: 0, strength: 2.5 },
      { id: 'wL', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: -28, ay: 6, bx: 0, by: 0, torque: 0.85, strength: 1.7 },
      { id: 'wR', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: 28, ay: 6, bx: 0, by: 0, torque: 0.85, strength: 1.7 },
      { id: 'mast', parent: 'core', shape: 'beam', mat: 'wood', w: 11, h: 42, joint: 'fixed', ax: -4, ay: -18, bx: 0, by: 18, strength: 2.1 },
      { id: 'sling', parent: 'mast', shape: 'beam', mat: 'wood', w: 78, h: 8, joint: 'spring', ax: 0, ay: -16, bx: -34, by: 0, angle: -150, restOffset: 110, minA: -165, maxA: 125, torque: 1.55, k: 280000, strength: 1.55 },
      { id: 'cup', parent: 'sling', shape: 'clamp', mat: 'rubber', joint: 'fixed', ax: 38, ay: 0, bx: -4, by: 0, carry: 'boulder', strength: 1.5 },
    ],
    program(me, foe, w, mem) {
      const sg = me.side === 0 ? 1 : -1;
      const cup = me.parts.cup;
      const holding = cup && !cup.detached && cup.holding;
      const sling = me.joints.sling;
      const rel = sling ? sg * sling.relA : 0;
      const dist = Math.abs(foe.x - me.x);
      let drv = steerTo(me, w, holding ? foe.x - sg * 240 : foe.x - sg * 68, 56);
      let motor = 0, grab = holding;
      if (holding) {
        // Brief cocking beat, then whip forward and release clamp at the apex (~45 deg forward)!
        if (w.t < 1.3) { motor = -0.8; grab = true; }
        else {
          motor = 1;
          if (rel > 0.85) grab = false; // RELEASE THE BOULDER!!
        }
      } else {
        // After throwing, charge in and use the spring-arm as a giant overhead smasher!
        if (!mem.striking && rel < -0.25) mem.striking = true;
        if (mem.striking && rel > 1.35) mem.striking = false;
        motor = dist < 140 ? (mem.striking ? 1 : -0.8) : -0.5;
        // On Tier 3 (Boulder Yard), grab nearby loose boulders if empty!
        if (w.loose.length && dist > 140) grab = true;
      }
      return { motors: { wL: drv, wR: drv, sling: motor }, clamps: { cup: grab } };
    },
  },
];
