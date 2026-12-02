// Seven distinct starter contraptions built strictly from the 6 mechanical primitives:
//   core, beam, block, wedge, wheel, clamp — joined by fixed, hinge, piston, spring.
// Every program outputs ONLY raw forces (-1..+1 or 0 to coast) on controllable joints + clamp on/off.
// Programs are written as if facing RIGHT (sim mirrors forces automatically for side 1).

import { clamp, wrap } from './sim.js';

// Helper: keep wheeled bots from blindly driving off the tabletop edge
function steerTo(me, world, targetX, margin = 54) {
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
    idea: 'A low wheeled cart with an overhead iron hammer on a motorized wooden arm. Cocks high overhead and slams down repeatedly to crack enemy joints.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 84, h: 11, joint: 'fixed', ax: 0, ay: 18, bx: 0, by: 0, strength: 2.6 },
      { id: 'counter', parent: 'chassis', shape: 'block', mat: 'iron', w: 22, h: 16, joint: 'fixed', ax: -30, ay: -12, bx: 0, by: 0, strength: 2.2 },
      { id: 'wL', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: -32, ay: 6, bx: 0, by: 0, torque: 1.0, strength: 1.9 },
      { id: 'wR', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: 30, ay: 6, bx: 0, by: 0, torque: 1.0, strength: 1.9 },
      { id: 'mast', parent: 'core', shape: 'beam', mat: 'iron', w: 10, h: 36, joint: 'fixed', ax: 8, ay: -16, bx: 0, by: 16, strength: 2.4 },
      // Starts cocked up-back (-95 deg), backstop prevents flopping onto rear floor, swings forward to +115 deg!
      { id: 'arm', parent: 'mast', shape: 'beam', mat: 'wood', w: 70, h: 9, joint: 'hinge', ax: 0, ay: -14, bx: -30, by: 0, angle: -95, minA: -30, maxA: 120, torque: 2.1, speed: 1.15, strength: 1.85 },
      { id: 'head', parent: 'arm', shape: 'block', mat: 'iron', w: 20, h: 18, joint: 'fixed', ax: 34, ay: 0, bx: 0, by: 0, strength: 2.1 },
    ],
    program(me, foe, w, mem) {
      const sg = me.side === 0 ? 1 : -1;
      const dist = Math.abs(foe.x - me.x);
      // Slight back-and-forth if stuck nose-to-nose so the hammer keeps finding clean angles
      const stuck = me.stillT > 2.2 && (Math.floor(w.t * 2) % 2 === 0);
      const drv = stuck ? -sg : steerTo(me, w, foe.x - sg * 68, 56);
      const arm = me.joints.arm;
      let swing = 0;
      if (arm && !arm.broken) {
        const rel = sg * arm.relA;
        if (dist < 140) {
          if (!mem.striking && rel < -0.15) mem.striking = true;
          if (mem.striking && rel > 1.35) mem.striking = false;
          swing = mem.striking ? 1 : -0.85;
        } else {
          mem.striking = false;
          swing = rel > -0.2 ? -0.6 : 0;
        }
      }
      return { motors: { wL: drv, wR: drv, arm: swing } };
    },
  },
  {
    name: 'Flipper',
    style: 'piston launcher',
    idea: 'Low armored wedge with a strong telescoping piston paddle up front. Slides underneath opponents and heaves them skyward to flip or ring them out.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 74, h: 11, joint: 'fixed', ax: 0, ay: 17, bx: 0, by: 0, strength: 2.5 },
      { id: 'wL', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 13, joint: 'hinge', ax: -27, ay: 6, bx: 0, by: 0, torque: 1.0, strength: 1.8 },
      { id: 'wR', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 13, joint: 'hinge', ax: 21, ay: 6, bx: 0, by: 0, torque: 1.0, strength: 1.8 },
      { id: 'nose', parent: 'chassis', shape: 'wedge', mat: 'iron', w: 34, h: 16, joint: 'fixed', ax: 44, ay: 0, bx: -6, by: 2, strength: 2.2 },
      { id: 'lifter', parent: 'core', shape: 'beam', mat: 'wood', w: 48, h: 9, joint: 'piston', ax: 20, ay: 3, bx: -14, by: 0, axis: -68, minLen: -8, maxLen: 44, force: 1.5, speed: 1.1, strength: 1.8 },
    ],
    program(me, foe, w, mem) {
      const sg = me.side === 0 ? 1 : -1;
      const dx = (foe.x - me.x) * sg;
      const drv = steerTo(me, w, foe.x - sg * 24, 52);
      let lift = -0.65;
      if (dx > -10 && dx < 98 && Math.abs(foe.y - me.y) < 75) {
        mem.fireT = (mem.fireT || 0) + 1;
        lift = (mem.fireT % 16) < 8 ? 1 : -1;
      } else {
        mem.fireT = 0;
      }
      return { motors: { wL: drv, wR: drv, lifter: lift } };
    },
  },
  {
    name: 'Wrestler',
    style: 'articulated grappler',
    idea: 'Heavy iron-weighted grappler with a two-joint articulated arm and a pinching clothespin clamp. Grabs the enemy, hoists them up, and hauls them toward the edge.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 76, h: 12, joint: 'fixed', ax: 0, ay: 17, bx: 0, by: 0, strength: 2.5 },
      { id: 'wL', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: -27, ay: 6, bx: 0, by: 0, torque: 1.05, strength: 1.9 },
      { id: 'wR', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: 27, ay: 6, bx: 0, by: 0, torque: 1.05, strength: 1.9 },
      { id: 'mast', parent: 'core', shape: 'beam', mat: 'wood', w: 10, h: 28, joint: 'fixed', ax: 10, ay: -12, bx: 0, by: 12, strength: 2.2 },
      { id: 'upper', parent: 'mast', shape: 'beam', mat: 'wood', w: 46, h: 9, joint: 'hinge', ax: 0, ay: -10, bx: -20, by: 0, angle: -25, minA: -105, maxA: 65, torque: 1.5, strength: 2.1 },
      { id: 'fore', parent: 'upper', shape: 'beam', mat: 'wood', w: 36, h: 8, joint: 'hinge', ax: 20, ay: 0, bx: -15, by: 0, angle: 28, minA: -75, maxA: 80, torque: 1.15, strength: 2.0 },
      { id: 'claw', parent: 'fore', shape: 'clamp', mat: 'rubber', joint: 'fixed', ax: 19, ay: 0, bx: -6, by: 0, strength: 1.9 },
    ],
    program(me, foe, w, mem) {
      const sg = me.side === 0 ? 1 : -1;
      const claw = me.parts.claw;
      const holding = claw && !claw.detached && claw.holding;
      const dist = Math.abs(foe.x - me.x);
      let drv = steerTo(me, w, foe.x - sg * 60, 52);
      let up = 0, fr = 0, grab = dist < 135;
      if (holding) {
        mem.holdT = (mem.holdT || 0) + 1;
        up = -1; fr = -0.8;
        const nearLeft = me.x - w.edges[0], nearRight = w.edges[1] - me.x;
        drv = nearLeft < nearRight ? -sg : sg;
        if (mem.holdT > 26) { grab = false; mem.holdT = 0; }
      } else {
        mem.holdT = 0;
        const ua = me.joints.upper ? sg * me.joints.upper.relA : 0;
        const fa = me.joints.fore ? sg * me.joints.fore.relA : 0;
        up = ua < 0.2 ? 0.55 : -0.35;
        fr = fa > -0.1 ? -0.45 : 0.35;
        if (me.stillT > 2.4) drv = -sg;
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
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 84, h: 11, joint: 'fixed', ax: 0, ay: 17, bx: 0, by: 0, strength: 2.5 },
      { id: 'wL', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 13, joint: 'hinge', ax: -32, ay: 6, bx: 0, by: 0, torque: 0.95, strength: 1.9 },
      { id: 'wR', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 13, joint: 'hinge', ax: 32, ay: 6, bx: 0, by: 0, torque: 0.95, strength: 1.9 },
      { id: 'mast', parent: 'core', shape: 'beam', mat: 'iron', w: 10, h: 48, joint: 'fixed', ax: 0, ay: -16, bx: 0, by: 22, strength: 2.4 },
      { id: 'bar', parent: 'mast', shape: 'beam', mat: 'wood', w: 86, h: 8, joint: 'hinge', ax: 0, ay: -22, bx: 0, by: 0, torque: 2.1, speed: 1.35, strength: 1.9 },
      { id: 'tipA', parent: 'bar', shape: 'block', mat: 'iron', w: 14, h: 14, joint: 'fixed', ax: 42, ay: 0, bx: 0, by: 0, strength: 1.9 },
      { id: 'tipB', parent: 'bar', shape: 'block', mat: 'iron', w: 14, h: 14, joint: 'fixed', ax: -42, ay: 0, bx: 0, by: 0, strength: 1.9 },
    ],
    program(me, foe, w, mem) {
      const sg = me.side === 0 ? 1 : -1;
      const bar = me.joints.bar;
      // If rotor jams against an opponent, back up slightly and flip spin direction to break free!
      if (bar && !bar.broken && Math.abs(bar.relW) < 1.4 && Math.abs(foe.x - me.x) < 110) {
        mem.jamT = (mem.jamT || 0) + 1;
        if (mem.jamT > 10) { mem.dir = -(mem.dir || 1); mem.jamT = 0; mem.backT = 10; }
      } else {
        mem.jamT = 0;
      }
      let drv = steerTo(me, w, foe.x - sg * 62, 58);
      if (mem.backT > 0) { mem.backT--; drv = -sg; }
      return { motors: { wL: drv, wR: drv, bar: mem.dir || 1 } };
    },
  },
  {
    name: 'Dozer',
    style: 'battering ram',
    idea: 'Low-slung heavy iron bulldozer on three grippy wheels with a telescoping front battering piston that shoves enemies straight into the goo.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 82, h: 13, joint: 'fixed', ax: 0, ay: 17, bx: 0, by: 0, strength: 2.7 },
      { id: 'ballast', parent: 'chassis', shape: 'block', mat: 'iron', w: 26, h: 18, joint: 'fixed', ax: -26, ay: -14, bx: 0, by: 0, strength: 2.4 },
      { id: 'wL', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: -30, ay: 7, bx: 0, by: 0, torque: 1.05, strength: 2.0 },
      { id: 'wM', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: 0, ay: 7, bx: 0, by: 0, torque: 1.05, strength: 2.0 },
      { id: 'wR', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: 30, ay: 7, bx: 0, by: 0, torque: 1.05, strength: 2.0 },
      { id: 'ram', parent: 'core', shape: 'wedge', mat: 'iron', w: 34, h: 26, joint: 'piston', ax: 24, ay: 4, bx: -14, by: 0, axis: 0, minLen: -6, maxLen: 44, force: 1.4, speed: 1.05, strength: 2.1 },
    ],
    program(me, foe, w, mem) {
      const dist = Math.abs(foe.x - me.x);
      const drv = steerTo(me, w, foe.x, 44);
      let ram = -0.5;
      if (dist < 115) {
        mem.p = (mem.p || 0) + 1;
        ram = (mem.p % 20) < 11 ? 1 : -1;
      }
      return { motors: { wL: drv, wM: drv, wR: drv, ram } };
    },
  },
  {
    name: 'Stomper',
    style: 'clumsy walker',
    idea: 'Low, wide-stance wooden walker with sturdy motorized legs, big rubber feet, and a snappy rubber-band club out front. Waddles steadily and climbs over loose boulders.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'body', parent: 'core', shape: 'beam', mat: 'iron', w: 80, h: 12, joint: 'fixed', ax: 0, ay: 15, bx: 0, by: 0, strength: 2.6 },
      { id: 'tail', parent: 'body', shape: 'block', mat: 'iron', w: 20, h: 12, joint: 'fixed', ax: -30, ay: -8, bx: 0, by: 0, strength: 2.3 },
      { id: 'legL', parent: 'body', shape: 'beam', mat: 'wood', w: 10, h: 24, joint: 'hinge', ax: -28, ay: 5, bx: 0, by: -9, minA: -30, maxA: 30, torque: 0.9, speed: 0.75, strength: 2.1 },
      { id: 'footL', parent: 'legL', shape: 'block', mat: 'rubber', w: 26, h: 8, joint: 'fixed', ax: 3, ay: 12, bx: 0, by: 0, strength: 2.1 },
      { id: 'legR', parent: 'body', shape: 'beam', mat: 'wood', w: 10, h: 24, joint: 'hinge', ax: 28, ay: 5, bx: 0, by: -9, minA: -30, maxA: 30, torque: 0.9, speed: 0.75, strength: 2.1 },
      { id: 'footR', parent: 'legR', shape: 'block', mat: 'rubber', w: 26, h: 8, joint: 'fixed', ax: 3, ay: 12, bx: 0, by: 0, strength: 2.1 },
      { id: 'club', parent: 'core', shape: 'beam', mat: 'wood', w: 54, h: 8, joint: 'spring', ax: 12, ay: -10, bx: -23, by: 0, angle: -65, restOffset: 35, minA: -25, maxA: 95, torque: 1.15, strength: 1.9 },
      { id: 'knob', parent: 'club', shape: 'block', mat: 'iron', w: 14, h: 14, joint: 'fixed', ax: 26, ay: 0, bx: 0, by: 0, strength: 2.0 },
    ],
    program(me, foe, w) {
      const sg = me.side === 0 ? 1 : -1;
      const wantDir = steerTo(me, w, foe.x - sg * 54, 56);
      // Asymmetric stick-slip shuffle gait: fast swing back, steady push forward!
      const p = (w.t * 2.2) % 1;
      const legL = wantDir * (p < 0.35 ? -1 : 0.65);
      const legR = wantDir * (p < 0.5 ? 0.65 : (p < 0.85 ? -1 : 0.65));
      const dist = Math.abs(foe.x - me.x);
      const club = dist < 135 ? (Math.sin(w.t * 4.2) > 0 ? 1 : -0.75) : -0.3;
      return { motors: { legL, legR, club } };
    },
  },
  {
    name: 'Trebuchet',
    style: 'homemade catapult',
    idea: 'A real working stone-hurling catapult with a heavy front counterweight, a rubber-band spring arm, and a clothespin clamp holding a boulder. Whips up and flings its stone high across the tabletop!',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 94, h: 13, joint: 'fixed', ax: 4, ay: 17, bx: 0, by: 0, strength: 2.7 },
      // Heavy front iron ballast keeps the catapult planted on the table during launch!
      { id: 'anchor', parent: 'chassis', shape: 'block', mat: 'iron', w: 28, h: 16, joint: 'fixed', ax: 32, ay: -11, bx: 0, by: 0, strength: 2.5 },
      { id: 'wL', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: -36, ay: 6, bx: 0, by: 0, torque: 1.0, strength: 2.0 },
      { id: 'wR', parent: 'chassis', shape: 'wheel', mat: 'rubber', r: 14, joint: 'hinge', ax: 36, ay: 6, bx: 0, by: 0, torque: 1.0, strength: 2.0 },
      { id: 'mast', parent: 'core', shape: 'beam', mat: 'iron', w: 11, h: 42, joint: 'fixed', ax: -6, ay: -18, bx: 0, by: 18, strength: 2.5 },
      // Cocked high up-back (-130 deg) with hard backstop (minA: -12) so it whips cleanly overhead!
      { id: 'sling', parent: 'mast', shape: 'beam', mat: 'wood', w: 72, h: 8, joint: 'spring', ax: 0, ay: -17, bx: -31, by: 0, angle: -130, restOffset: 85, minA: -12, maxA: 125, torque: 1.65, speed: 1.25, k: 130000, strength: 2.0 },
      { id: 'cup', parent: 'sling', shape: 'clamp', mat: 'rubber', joint: 'fixed', ax: 35, ay: 0, bx: -4, by: 0, carry: 'boulder', strength: 1.9 },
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
        if (w.t < 0.7) { motor = -0.25; grab = true; }
        else {
          motor = 1;
          // Release right at ~45° forward-up so the stone arcs clean across the tabletop!
          if (rel > 0.78) grab = false;
        }
      } else {
        if (!mem.striking && rel < 0.05) mem.striking = true;
        if (mem.striking && rel > 1.35) mem.striking = false;
        motor = dist < 145 ? (mem.striking ? 1 : -0.8) : -0.4;
      }
      return { motors: { wL: drv, wR: drv, sling: motor }, clamps: { cup: grab } };
    },
  },
];
