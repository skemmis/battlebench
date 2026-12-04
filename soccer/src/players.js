// BattleBench Soccer — 4 Purpose-Built Wheel-Free Articulated Soccer Bots.
// Zero wheels, zero arbitrary damage: pure physical footwork, dribbling, chipping, lobbing, and shot-blocking!

export const PLAYERS = [
  {
    name: 'Striker',
    style: 'kicking biped',
    idea: 'Fast, counterbalanced two-legged striker with long articulated legs and rubber cleats built to sprint across the pitch and hammer crisp line-drive kicks.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'neck', parent: 'core', shape: 'beam', mat: 'wood', w: 26, h: 9, joint: 'fixed', ax: 14, ay: -3, bx: -10, by: 0, angle: -12 },
      { id: 'head', parent: 'neck', shape: 'block', mat: 'iron', w: 12, h: 10, joint: 'fixed', ax: 13, ay: -2, bx: 0, by: 0 },
      // Motors 0..1: Two-segment counterbalance tail for upright sprinting & high-kick stability
      { id: 'tail1', parent: 'core', shape: 'beam', mat: 'wood', w: 32, h: 8, joint: 'servo', ax: -15, ay: 1, bx: 14, by: 0, angle: 0, minA: -65, maxA: 65, torque: 1.9, speed: 1.5 },
      { id: 'tail2', parent: 'tail1', shape: 'beam', mat: 'wood', w: 28, h: 7, joint: 'servo', ax: -14, ay: 0, bx: 12, by: 0, angle: 0, minA: -70, maxA: 70, torque: 1.5, speed: 1.5 },
      // Motors 2..7: Two fast articulated kicking legs with big rubber soccer cleats
      { id: 'th_L', parent: 'core', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: -4, ay: 14, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.6, speed: 1.55 },
      { id: 'sh_L', parent: 'th_L', shape: 'beam', mat: 'wood', w: 30, h: 7, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -120, maxA: 120, torque: 2.2, speed: 1.65 },
      { id: 'ft_L', parent: 'sh_L', shape: 'block', mat: 'rubber', w: 38, h: 6, joint: 'servo', ax: 14, ay: 0, bx: 0, by: 0, angle: -90, minA: -60, maxA: 60, torque: 2.1, speed: 1.65 },
      { id: 'th_R', parent: 'core', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: 4, ay: 14, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.6, speed: 1.55 },
      { id: 'sh_R', parent: 'th_R', shape: 'beam', mat: 'wood', w: 30, h: 7, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -120, maxA: 120, torque: 2.2, speed: 1.65 },
      { id: 'ft_R', parent: 'sh_R', shape: 'block', mat: 'rubber', w: 38, h: 6, joint: 'servo', ax: 14, ay: 0, bx: 0, by: 0, angle: -90, minA: -60, maxA: 60, torque: 2.1, speed: 1.65 },
    ],
  },
  {
    name: 'Chipper',
    style: 'dribbler & flick scoop',
    idea: 'Low, agile four-legged dribbler with a fast hinged front cradle-paddle that cups the ball on the run and snaps upward to chip shots over defenders.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 80, h: 11, joint: 'fixed', ax: -2, ay: 10, bx: 0, by: 0 },
      // Motors 0..1: Fast low front cradle-scoop & flicking lip
      { id: 'scoop1', parent: 'chassis', shape: 'beam', mat: 'wood', w: 28, h: 7, joint: 'servo', ax: 36, ay: 4, bx: -11, by: 0, angle: 28, minA: -78, maxA: 52, torque: 2.6, speed: 2.1 },
      { id: 'scoop2', parent: 'scoop1', shape: 'wedge', mat: 'rubber', w: 24, h: 11, joint: 'servo', ax: 13, ay: 0, bx: -9, by: 0, angle: -24, minA: -65, maxA: 65, torque: 2.4, speed: 2.2 },
      // Motors 2..9: Four brisk low-slung articulated legs
      { id: 'th_BL', parent: 'chassis', shape: 'beam', mat: 'wood', w: 26, h: 8, joint: 'servo', ax: -30, ay: 5, bx: -10, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.3, speed: 1.5 },
      { id: 'sh_BL', parent: 'th_BL', shape: 'beam', mat: 'rubber', w: 26, h: 8, joint: 'servo', ax: 11, ay: 0, bx: -10, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.9, speed: 1.55 },
      { id: 'th_BR', parent: 'chassis', shape: 'beam', mat: 'wood', w: 26, h: 8, joint: 'servo', ax: -30, ay: 5, bx: -10, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.3, speed: 1.5 },
      { id: 'sh_BR', parent: 'th_BR', shape: 'beam', mat: 'rubber', w: 26, h: 8, joint: 'servo', ax: 11, ay: 0, bx: -10, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.9, speed: 1.55 },
      { id: 'th_FL', parent: 'chassis', shape: 'beam', mat: 'wood', w: 26, h: 8, joint: 'servo', ax: 30, ay: 5, bx: -10, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.3, speed: 1.5 },
      { id: 'sh_FL', parent: 'th_FL', shape: 'beam', mat: 'rubber', w: 26, h: 8, joint: 'servo', ax: 11, ay: 0, bx: -10, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.9, speed: 1.55 },
      { id: 'th_FR', parent: 'chassis', shape: 'beam', mat: 'wood', w: 26, h: 8, joint: 'servo', ax: 30, ay: 5, bx: -10, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.3, speed: 1.5 },
      { id: 'sh_FR', parent: 'th_FR', shape: 'beam', mat: 'rubber', w: 26, h: 8, joint: 'servo', ax: 11, ay: 0, bx: -10, by: 0, angle: 0, minA: -125, maxA: 125, torque: 1.9, speed: 1.55 },
    ],
  },
  {
    name: 'Lobber',
    style: 'overhead catapult',
    idea: 'Sturdy four-legged midfielder with a whip-fast overhead launching arm and spoon head built to volley bouncing balls and loft soaring long-range shots.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 88, h: 13, joint: 'fixed', ax: 3, ay: 11, bx: 0, by: 0 },
      // Motors 0..2: Sleek, whip-fast overhead catapult & volley spoon arm
      { id: 'cat1', parent: 'chassis', shape: 'beam', mat: 'wood', w: 28, h: 6, joint: 'servo', ax: -34, ay: -5, bx: -11, by: 0, angle: -112, minA: -55, maxA: 65, torque: 2.3, speed: 1.85 },
      { id: 'cat2', parent: 'cat1', shape: 'beam', mat: 'wood', w: 28, h: 6, joint: 'servo', ax: 12, ay: 0, bx: -11, by: 0, angle: 86, minA: -68, maxA: 68, torque: 2.1, speed: 1.95 },
      { id: 'spoon', parent: 'cat2', shape: 'beam', mat: 'rubber', w: 24, h: 8, joint: 'servo', ax: 12, ay: 0, bx: -9, by: 0, angle: 35, minA: -70, maxA: 70, torque: 1.9, speed: 2.0 },
      // Motors 3..10: Four wide, planted articulated legs
      { id: 'th_BL', parent: 'chassis', shape: 'beam', mat: 'wood', w: 28, h: 8, joint: 'servo', ax: -34, ay: 5, bx: -11, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.5, speed: 1.45 },
      { id: 'sh_BL', parent: 'th_BL', shape: 'beam', mat: 'rubber', w: 28, h: 8, joint: 'servo', ax: 12, ay: 0, bx: -11, by: 0, angle: 0, minA: -125, maxA: 125, torque: 2.1, speed: 1.5 },
      { id: 'th_BR', parent: 'chassis', shape: 'beam', mat: 'wood', w: 28, h: 8, joint: 'servo', ax: -34, ay: 5, bx: -11, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.5, speed: 1.45 },
      { id: 'sh_BR', parent: 'th_BR', shape: 'beam', mat: 'rubber', w: 28, h: 8, joint: 'servo', ax: 12, ay: 0, bx: -11, by: 0, angle: 0, minA: -125, maxA: 125, torque: 2.1, speed: 1.5 },
      { id: 'th_FL', parent: 'chassis', shape: 'beam', mat: 'wood', w: 28, h: 8, joint: 'servo', ax: 34, ay: 5, bx: -11, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.5, speed: 1.45 },
      { id: 'sh_FL', parent: 'th_FL', shape: 'beam', mat: 'rubber', w: 28, h: 8, joint: 'servo', ax: 12, ay: 0, bx: -11, by: 0, angle: 0, minA: -125, maxA: 125, torque: 2.1, speed: 1.5 },
      { id: 'th_FR', parent: 'chassis', shape: 'beam', mat: 'wood', w: 28, h: 8, joint: 'servo', ax: 34, ay: 5, bx: -11, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.5, speed: 1.45 },
      { id: 'sh_FR', parent: 'th_FR', shape: 'beam', mat: 'rubber', w: 28, h: 8, joint: 'servo', ax: 12, ay: 0, bx: -11, by: 0, angle: 0, minA: -125, maxA: 125, torque: 2.1, speed: 1.5 },
    ],
  },
  {
    name: 'Keeper',
    style: 'wide blocker & sweeper',
    idea: 'Broad, counterweighted four-legged goalkeeper with a tall extendable blocking shield built to swat high lobs, wall off low shots, and clear the ball full-field.',
    parts: [
      { id: 'core', shape: 'core', mat: 'wood' },
      { id: 'chassis', parent: 'core', shape: 'beam', mat: 'iron', w: 88, h: 12, joint: 'fixed', ax: -4, ay: 10, bx: 0, by: 0 },
      { id: 'pack', parent: 'chassis', shape: 'block', mat: 'iron', w: 16, h: 12, joint: 'fixed', ax: -36, ay: -8, bx: 0, by: 0 },
      // Motors 0..1: Extendable blocking arm + tall rubber clearing paddle
      { id: 'arm1', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: 36, ay: -5, bx: -12, by: 0, angle: -52, minA: -75, maxA: 82, torque: 2.7, speed: 1.9 },
      { id: 'paddle', parent: 'arm1', shape: 'beam', mat: 'rubber', w: 11, h: 46, joint: 'servo', ax: 14, ay: 0, bx: 0, by: 10, angle: 52, minA: -75, maxA: 75, torque: 2.5, speed: 2.0 },
      // Motors 2..9: Four sturdy high-traction sweeping legs
      { id: 'th_BL', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: -34, ay: 5, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.5, speed: 1.45 },
      { id: 'sh_BL', parent: 'th_BL', shape: 'beam', mat: 'rubber', w: 30, h: 8, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -125, maxA: 125, torque: 2.1, speed: 1.5 },
      { id: 'th_BR', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: -34, ay: 5, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.5, speed: 1.45 },
      { id: 'sh_BR', parent: 'th_BR', shape: 'beam', mat: 'rubber', w: 30, h: 8, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -125, maxA: 125, torque: 2.1, speed: 1.5 },
      { id: 'th_FL', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: 34, ay: 5, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.5, speed: 1.45 },
      { id: 'sh_FL', parent: 'th_FL', shape: 'beam', mat: 'rubber', w: 30, h: 8, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -125, maxA: 125, torque: 2.1, speed: 1.5 },
      { id: 'th_FR', parent: 'chassis', shape: 'beam', mat: 'wood', w: 30, h: 8, joint: 'servo', ax: 34, ay: 5, bx: -12, by: 0, angle: 90, minA: -78, maxA: 78, torque: 2.5, speed: 1.45 },
      { id: 'sh_FR', parent: 'th_FR', shape: 'beam', mat: 'rubber', w: 30, h: 8, joint: 'servo', ax: 13, ay: 0, bx: -12, by: 0, angle: 0, minA: -125, maxA: 125, torque: 2.1, speed: 1.5 },
    ],
  },
];
