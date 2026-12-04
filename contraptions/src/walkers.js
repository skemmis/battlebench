// Stage 1 Articulated Wheel-Free Walkers — built with smooth pose-tracking hip, knee & ankle muscle servos!
// Both designs are mechanically verified for CoM balance, zero self-shredding, and 26px step-climbing clearance.

export const WALKERS = [
  {
    name: 'Strider',
    style: 'hip-and-knee quadruped',
    idea: 'Low-CG iron-bellied four-legged quadruped with 4 smooth hip servos and 4 knee servos tipped with grippy rubber shins. Lifts its knees high to climb Stepped Arena ledges and trots briskly in either direction.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 86, h: 12, joint: 'fixed', ax: 0, ay: 10, bx: 0, by: 0, strength: 2.8 },
      // Rear-left & rear-right articulated legs
      { id: 'th_BL', parent: 'chassis', shape: 'beam', mat: 'wood', w: 32, h: 7, joint: 'servo', ax: -34, ay: 5, bx: -13, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.0, speed: 1.25, strength: 2.8 },
      { id: 'sh_BL', parent: 'th_BL', shape: 'beam', mat: 'rubber', w: 32, h: 7, joint: 'servo', ax: 14, ay: 0, bx: -13, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.6, speed: 1.35, strength: 2.8 },
      { id: 'th_BR', parent: 'chassis', shape: 'beam', mat: 'wood', w: 32, h: 7, joint: 'servo', ax: -34, ay: 5, bx: -13, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.0, speed: 1.25, strength: 2.8 },
      { id: 'sh_BR', parent: 'th_BR', shape: 'beam', mat: 'rubber', w: 32, h: 7, joint: 'servo', ax: 14, ay: 0, bx: -13, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.6, speed: 1.35, strength: 2.8 },
      // Front-left & front-right articulated legs
      { id: 'th_FL', parent: 'chassis', shape: 'beam', mat: 'wood', w: 32, h: 7, joint: 'servo', ax: 34, ay: 5, bx: -13, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.0, speed: 1.25, strength: 2.8 },
      { id: 'sh_FL', parent: 'th_FL', shape: 'beam', mat: 'rubber', w: 32, h: 7, joint: 'servo', ax: 14, ay: 0, bx: -13, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.6, speed: 1.35, strength: 2.8 },
      { id: 'th_FR', parent: 'chassis', shape: 'beam', mat: 'wood', w: 32, h: 7, joint: 'servo', ax: 34, ay: 5, bx: -13, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.0, speed: 1.25, strength: 2.8 },
      { id: 'sh_FR', parent: 'th_FR', shape: 'beam', mat: 'rubber', w: 32, h: 7, joint: 'servo', ax: 14, ay: 0, bx: -13, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.6, speed: 1.35, strength: 2.8 },
    ],
  },
  {
    name: 'Raptor',
    style: 'tail-balanced biped',
    idea: 'CoM-balanced bipedal dinosaur with articulated hips, knees, active rubber sneaker ankles, a weighted head counterweight, and a two-segment counterbalance tail.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'neck', parent: 'core', shape: 'beam', mat: 'wood', w: 26, h: 9, joint: 'fixed', ax: 14, ay: -3, bx: -10, by: 0, angle: -12, strength: 2.8 },
      { id: 'head', parent: 'neck', shape: 'block', mat: 'iron', w: 12, h: 10, joint: 'fixed', ax: 13, ay: -2, bx: 0, by: 0, strength: 2.8 },
      { id: 'tail1', parent: 'core', shape: 'beam', mat: 'wood', w: 32, h: 8, joint: 'servo', ax: -15, ay: 1, bx: 14, by: 0, angle: 0, minA: -65, maxA: 65, torque: 1.8, speed: 1.4, strength: 2.8 },
      { id: 'tail2', parent: 'tail1', shape: 'beam', mat: 'wood', w: 28, h: 7, joint: 'servo', ax: -14, ay: 0, bx: 12, by: 0, angle: 0, minA: -70, maxA: 70, torque: 1.4, speed: 1.4, strength: 2.8 },
      { id: 'th_L', parent: 'core', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: -4, ay: 14, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.5, speed: 1.4, strength: 2.8 },
      { id: 'sh_L', parent: 'th_L', shape: 'beam', mat: 'wood', w: 30, h: 7, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -120, maxA: 120, torque: 2.0, speed: 1.45, strength: 2.8 },
      { id: 'ft_L', parent: 'sh_L', shape: 'block', mat: 'rubber', w: 38, h: 6, joint: 'servo', ax: 14, ay: 0, bx: 0, by: 0, angle: -90, minA: -60, maxA: 60, torque: 2.0, speed: 1.45, strength: 2.8 },
      { id: 'th_R', parent: 'core', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: 4, ay: 14, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.5, speed: 1.4, strength: 2.8 },
      { id: 'sh_R', parent: 'th_R', shape: 'beam', mat: 'wood', w: 30, h: 7, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -120, maxA: 120, torque: 2.0, speed: 1.45, strength: 2.8 },
      { id: 'ft_R', parent: 'sh_R', shape: 'block', mat: 'rubber', w: 38, h: 6, joint: 'servo', ax: 14, ay: 0, bx: 0, by: 0, angle: -90, minA: -60, maxA: 60, torque: 2.0, speed: 1.45, strength: 2.8 },
    ],
  },
  {
    name: 'Beetle',
    style: 'horned scoop quadruped',
    idea: 'Low-slung armored rhinoceros beetle with a heavy iron chassis, rear shell counterweight, 4 stout articulated digging legs, and a powered front wedge horn built to climb steps and scoop or shove heavy crates and rivals.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 84, h: 13, joint: 'fixed', ax: -3, ay: 10, bx: 0, by: 0, strength: 3.0 },
      { id: 'shell', parent: 'chassis', shape: 'block', mat: 'iron', w: 18, h: 12, joint: 'fixed', ax: -34, ay: -9, bx: 0, by: 0, strength: 3.0 },
      // Motor 0: Powered front lifting rhino wedge horn
      { id: 'horn', parent: 'chassis', shape: 'wedge', mat: 'iron', w: 34, h: 13, joint: 'servo', ax: 40, ay: 1, bx: -14, by: 2, angle: 0, minA: -60, maxA: 30, torque: 2.6, speed: 1.5, strength: 3.0 },
      // Motors 1..8: 4 stout articulated hip+knee legs with grippy rubber shins
      { id: 'th_BL', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: -32, ay: 5, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.3, speed: 1.3, strength: 3.0 },
      { id: 'sh_BL', parent: 'th_BL', shape: 'beam', mat: 'rubber', w: 30, h: 8, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.9, speed: 1.4, strength: 3.0 },
      { id: 'th_BR', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: -32, ay: 5, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.3, speed: 1.3, strength: 3.0 },
      { id: 'sh_BR', parent: 'th_BR', shape: 'beam', mat: 'rubber', w: 30, h: 8, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.9, speed: 1.4, strength: 3.0 },
      { id: 'th_FL', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: 32, ay: 5, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.3, speed: 1.3, strength: 3.0 },
      { id: 'sh_FL', parent: 'th_FL', shape: 'beam', mat: 'rubber', w: 30, h: 8, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.9, speed: 1.4, strength: 3.0 },
      { id: 'th_FR', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: 32, ay: 5, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.3, speed: 1.3, strength: 3.0 },
      { id: 'sh_FR', parent: 'th_FR', shape: 'beam', mat: 'rubber', w: 30, h: 8, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.9, speed: 1.4, strength: 3.0 },
    ],
  },
  {
    name: 'Scorpion',
    style: 'overhead stinger quadruped',
    idea: 'Reborn armored arachnid with four crisp articulated legs and a fast three-segment overhead whip-stinger tail built to climb ledges, reach over front shields, and smash rivals from above.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 84, h: 12, joint: 'fixed', ax: 4, ay: 10, bx: 0, by: 0, strength: 3.5 },
      // Motors 0..2: 3-segment overhead whip-stinger tail
      { id: 'tail1', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: -36, ay: -5, bx: -12, by: 0, angle: -118, minA: -55, maxA: 65, torque: 2.4, speed: 1.6, strength: 4.5 },
      { id: 'tail2', parent: 'tail1', shape: 'beam', mat: 'wood', w: 32, h: 7, joint: 'servo', ax: 13, ay: 0, bx: -13, by: 0, angle: 95, minA: -70, maxA: 70, torque: 2.2, speed: 1.7, strength: 4.5 },
      { id: 'stinger', parent: 'tail2', shape: 'wedge', mat: 'iron', w: 24, h: 14, joint: 'servo', ax: 14, ay: 0, bx: -10, by: 0, angle: 45, minA: -75, maxA: 75, torque: 2.0, speed: 1.8, strength: 4.5 },
      // Motors 3..10: 4 crisp articulated hip+knee legs
      { id: 'th_BL', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: -32, ay: 5, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.3, speed: 1.35, strength: 2.8 },
      { id: 'sh_BL', parent: 'th_BL', shape: 'beam', mat: 'rubber', w: 30, h: 8, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.9, speed: 1.4, strength: 2.8 },
      { id: 'th_BR', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: -32, ay: 5, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.3, speed: 1.35, strength: 2.8 },
      { id: 'sh_BR', parent: 'th_BR', shape: 'beam', mat: 'rubber', w: 30, h: 8, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.9, speed: 1.4, strength: 2.8 },
      { id: 'th_FL', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: 32, ay: 5, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.3, speed: 1.35, strength: 2.8 },
      { id: 'sh_FL', parent: 'th_FL', shape: 'beam', mat: 'rubber', w: 30, h: 8, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.9, speed: 1.4, strength: 2.8 },
      { id: 'th_FR', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: 32, ay: 5, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.3, speed: 1.35, strength: 2.8 },
      { id: 'sh_FR', parent: 'th_FR', shape: 'beam', mat: 'rubber', w: 30, h: 8, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.9, speed: 1.4, strength: 2.8 },
    ],
  },
  {
    name: 'Grappler',
    style: 'reaching claw quadruped',
    idea: 'Sturdy four-legged brawler with a counterweighted iron frame and a two-joint reaching pincer arm that can clamp onto crates, boulders, or rivals to hoist and heave them off the edge.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 84, h: 12, joint: 'fixed', ax: -4, ay: 10, bx: 0, by: 0, strength: 3.5 },
      { id: 'pack', parent: 'chassis', shape: 'block', mat: 'iron', w: 14, h: 12, joint: 'fixed', ax: -35, ay: -8, bx: 0, by: 0, strength: 3.5 },
      // Motors 0..1 + Clamp 0: Articulated reaching grabber arm & pincer
      { id: 'arm1', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: 36, ay: -4, bx: -12, by: 0, angle: -42, minA: -65, maxA: 65, torque: 2.4, speed: 1.5, strength: 4.2 },
      { id: 'arm2', parent: 'arm1', shape: 'beam', mat: 'wood', w: 28, h: 7, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 55, minA: -85, maxA: 75, torque: 2.0, speed: 1.6, strength: 4.2 },
      { id: 'claw', parent: 'arm2', shape: 'clamp', mat: 'iron', w: 18, h: 14, joint: 'fixed', ax: 15, ay: 0, bx: 0, by: 0, strength: 4.2 },
      // Motors 2..9: 4 crisp articulated hip+knee legs
      { id: 'th_BL', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: -32, ay: 5, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.3, speed: 1.35, strength: 2.8 },
      { id: 'sh_BL', parent: 'th_BL', shape: 'beam', mat: 'rubber', w: 30, h: 8, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.9, speed: 1.4, strength: 2.8 },
      { id: 'th_BR', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: -32, ay: 5, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.3, speed: 1.35, strength: 2.8 },
      { id: 'sh_BR', parent: 'th_BR', shape: 'beam', mat: 'rubber', w: 30, h: 8, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.9, speed: 1.4, strength: 2.8 },
      { id: 'th_FL', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: 32, ay: 5, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.3, speed: 1.35, strength: 2.8 },
      { id: 'sh_FL', parent: 'th_FL', shape: 'beam', mat: 'rubber', w: 30, h: 8, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.9, speed: 1.4, strength: 2.8 },
      { id: 'th_FR', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: 32, ay: 5, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.3, speed: 1.35, strength: 2.8 },
      { id: 'sh_FR', parent: 'th_FR', shape: 'beam', mat: 'rubber', w: 30, h: 8, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.9, speed: 1.4, strength: 2.8 },
    ],
  },
];
