// BattleBench Fluid — 4 Elaborate Many-Part Microscopic Organisms (25–33 simple parts each!).
// ZERO pre-built flippers, ZERO thrusters, ZERO hand-coded strokes:
// Every organism is constructed purely from round body cells + identical slim hinged segments
// obeying universal directional fluid drag, controlled by a shared local neighbor-signaling brain!

function makeParamecium() {
  // 33 parts: 5-node pill body + 14 two-joint cilia filaments (7 left, 7 right = 28 cilia segments!)
  // Each cilium has a base + tip hinge so it can discover real non-reciprocal power+tuck strokes
  // and pass metachronal traveling waves front-to-back along both flanks!
  const parts = [
    { id: 'c0', parent: null, shape: 'cell', r: 11, x: 0, y: 0, joint: 'none', flank: 0, chainPos: 0, rowPos: 0, depth: 0 },
    { id: 'c_f1', parent: 'c0', shape: 'cell', r: 10, ax: 13, ay: 0, bx: 0, by: 0, joint: 'fixed', flank: 0, chainPos: 0, rowPos: 0.5, depth: 0 },
    { id: 'c_f2', parent: 'c_f1', shape: 'cell', r: 8, ax: 11, ay: 0, bx: 0, by: 0, joint: 'fixed', flank: 0, chainPos: 0, rowPos: 1.0, depth: 0 },
    { id: 'c_b1', parent: 'c0', shape: 'cell', r: 10, ax: -13, ay: 0, bx: 0, by: 0, joint: 'fixed', flank: 0, chainPos: 0, rowPos: -0.5, depth: 0 },
    { id: 'c_b2', parent: 'c_b1', shape: 'cell', r: 8, ax: -11, ay: 0, bx: 0, by: 0, joint: 'fixed', flank: 0, chainPos: 0, rowPos: -1.0, depth: 0 },
  ];
  const anchors = [
    { par: 'c_f2', ax: 2,  ry: 8,  row:  1.00 },
    { par: 'c_f1', ax: 4,  ry: 10, row:  0.67 },
    { par: 'c_f1', ax: -4, ry: 10, row:  0.33 },
    { par: 'c0',   ax: 0,  ry: 11, row:  0.00 },
    { par: 'c_b1', ax: 4,  ry: 10, row: -0.33 },
    { par: 'c_b1', ax: -4, ry: 10, row: -0.67 },
    { par: 'c_b2', ax: -2, ry: 8,  row: -1.00 },
  ];
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    anchors.forEach((an, idx) => {
      const baseId = `cil_${tag}${idx}_a`;
      const tipId  = `cil_${tag}${idx}_b`;
      const prevBase = idx > 0 ? `cil_${tag}${idx - 1}_a` : null;
      const nextBase = idx < anchors.length - 1 ? `cil_${tag}${idx + 1}_a` : null;
      parts.push({
        id: baseId, parent: an.par, shape: 'rod', w: 20, h: 3.4,
        ax: an.ax, ay: flank * an.ry, bx: -9, by: 0,
        angle: flank * 90, minA: -78, maxA: 78, torque: 1.85, speed: 4.2,
        joint: 'servo', flank, chainPos: 0.25, rowPos: an.row, depth: 0,
        upNeighbor: prevBase, dnNeighbor: tipId,
      });
      parts.push({
        id: tipId, parent: baseId, shape: 'rod', w: 19, h: 2.8,
        ax: 9.5, ay: 0, bx: -8.5, by: 0,
        angle: 0, minA: -95, maxA: 95, torque: 1.55, speed: 4.6,
        joint: 'servo', flank, chainPos: 0.90, rowPos: an.row, depth: 1,
        upNeighbor: baseId, dnNeighbor: nextBase,
      });
    });
  }
  return {
    name: 'Paramecium',
    style: '33-part ciliate (28 beating cilia)',
    idea: 'Microscopic pill-cell fringed with 14 articulated two-joint cilia along both flanks—must discover asymmetric power-and-tuck strokes and metachronal waves to swim and steer.',
    color: '#38bdf8',
    parts,
  };
}

function makeSerpent() {
  // 25 parts: 1 sensory head cell + 24 identical thin rod segments in a single undulating spine!
  // Zero fins—propulsion can ONLY come from discovering a genuine traveling sinusoidal S-wave!
  const N = 24;
  const parts = [
    { id: 'head', parent: null, shape: 'cell', r: 10, x: 0, y: 0, joint: 'none', flank: 0, chainPos: 0, rowPos: 1.0, depth: 0 },
  ];
  for (let i = 0; i < N; i++) {
    const id = `seg_${i}`;
    const par = i === 0 ? 'head' : `seg_${i - 1}`;
    const frac = i / (N - 1);
    const w = 13.5 - 3.5 * frac;
    const h = 4.8 - 2.0 * frac;
    parts.push({
      id, parent: par, shape: 'rod', w, h,
      ax: i === 0 ? -9 : -(13.5 - 3.5 * ((i - 1) / (N - 1))) * 0.48, ay: 0,
      bx: w * 0.48, by: 0,
      angle: 0, minA: -52, maxA: 52, torque: 1.15 - 0.45 * frac, speed: 2.1,
      joint: 'servo', flank: 0, chainPos: frac, rowPos: 1.0 - 2.0 * frac, depth: i % 2,
      upNeighbor: i > 0 ? `seg_${i - 1}` : null,
      dnNeighbor: i < N - 1 ? `seg_${i + 1}` : null,
    });
  }
  return {
    name: 'Serpent',
    style: '25-part flagellate / nematode',
    idea: 'Sleek 25-segment chain of identical slim rods with zero fins—can only propel itself by inventing a self-sustaining traveling S-wave from head to tail.',
    color: '#4ade80',
    parts,
  };
}

function makeFlatworm() {
  // 27 parts: sleek 3-cell leaf body + 12 tapering two-joint lateral ribbon fin-rays (6 per side = 24 muscles!)
  // Connected front-to-back along both ribbon margins so rippling side-skirt waves drive agile 360° hovering & turns.
  const parts = [
    { id: 'head', parent: null, shape: 'cell', r: 12, x: 0, y: 0, joint: 'none', flank: 0, chainPos: 0, rowPos: 1.0, depth: 0 },
    { id: 'mid',  parent: 'head', shape: 'cell', r: 13, ax: -18, ay: 0, bx: 0, by: 0, joint: 'fixed', flank: 0, chainPos: 0.5, rowPos: 0.0, depth: 0 },
    { id: 'tail', parent: 'mid',  shape: 'cell', r: 9,  ax: -17, ay: 0, bx: 0, by: 0, joint: 'fixed', flank: 0, chainPos: 1.0, rowPos: -1.0, depth: 0 },
  ];
  const rays = [
    { par: 'head', ax:  4, ry: 11, row:  1.00, w1: 18, w2: 17 },
    { par: 'head', ax: -6, ry: 12, row:  0.60, w1: 23, w2: 21 },
    { par: 'mid',  ax:  4, ry: 12, row:  0.20, w1: 25, w2: 23 },
    { par: 'mid',  ax: -6, ry: 12, row: -0.20, w1: 23, w2: 21 },
    { par: 'tail', ax:  3, ry:  9, row: -0.60, w1: 19, w2: 18 },
    { par: 'tail', ax: -6, ry:  8, row: -1.00, w1: 15, w2: 14 },
  ];
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    rays.forEach((ry, idx) => {
      const aId = `fin_${tag}${idx}_a`;
      const bId = `fin_${tag}${idx}_b`;
      const prevA = idx > 0 ? `fin_${tag}${idx - 1}_a` : null;
      const nextA = idx < rays.length - 1 ? `fin_${tag}${idx + 1}_a` : null;
      parts.push({
        id: aId, parent: ry.par, shape: 'rod', w: ry.w1, h: 4.0,
        ax: ry.ax, ay: flank * ry.ry, bx: -ry.w1 * 0.45, by: 0,
        angle: flank * 92, minA: -76, maxA: 76, torque: 1.95, speed: 4.2,
        joint: 'servo', flank, chainPos: 0.28, rowPos: ry.row, depth: 0,
        upNeighbor: prevA, dnNeighbor: bId,
      });
      parts.push({
        id: bId, parent: aId, shape: 'rod', w: ry.w2, h: 3.2,
        ax: ry.w1 * 0.48, ay: 0, bx: -ry.w2 * 0.45, by: 0,
        angle: 0, minA: -92, maxA: 92, torque: 1.60, speed: 4.6,
        joint: 'servo', flank, chainPos: 0.90, rowPos: ry.row, depth: 1,
        upNeighbor: aId, dnNeighbor: nextA,
      });
    });
  }
  return {
    name: 'Flatworm',
    style: '27-part ribbon-fin swimmer',
    idea: 'Leaf-shaped marine flatworm skirted with 12 tapering two-joint lateral fin-rays—ripples wide side-ribbon waves for agile hovering and tight 360° maneuvering.',
    color: '#c084fc',
    parts,
  };
}

function makeJellyfish() {
  // 29 parts: 1 dome core + 2 long 5-segment pulsing bell-wings (10 segments) + 6 trailing 3-segment tendrils (18 segments)!
  const parts = [
    { id: 'dome', parent: null, shape: 'cell', r: 11, x: 0, y: 0, joint: 'none', flank: 0, chainPos: 0, rowPos: 1.0, depth: 0 },
  ];
  // Two 5-segment flexible bell-wings sweeping back from the dome
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    for (let i = 0; i < 5; i++) {
      const id = `bell_${tag}${i}`;
      const par = i === 0 ? 'dome' : `bell_${tag}${i - 1}`;
      const frac = i / 4;
      const w = 19 - 2 * frac;
      parts.push({
        id, parent: par, shape: 'rod', w, h: 4.0 - 0.8 * frac,
        ax: i === 0 ? 2 : (19 - 2 * ((i - 1) / 4)) * 0.46,
        ay: i === 0 ? flank * 10 : 0,
        bx: -w * 0.46, by: 0,
        angle: i === 0 ? flank * 92 : flank * 14,
        minA: -72, maxA: 72, torque: 2.3 - 0.35 * frac, speed: 4.2,
        joint: 'servo', flank, chainPos: frac, rowPos: 0.9 - 0.8 * frac, depth: 0,
        upNeighbor: i > 0 ? `bell_${tag}${i - 1}` : null,
        dnNeighbor: i < 4 ? `bell_${tag}${i + 1}` : null,
      });
    }
  }
  // Six 3-segment trailing oral tentacles (3 left, 3 right) for steering, drag trim, and propulsion
  const tAngles = [-150, -165, -176, 176, 165, 150];
  tAngles.forEach((ang, ti) => {
    const flank = ti < 3 ? -1 : 1;
    const rowOff = -0.3 - 0.25 * (ti % 3);
    for (let s = 0; s < 3; s++) {
      const id = `ten_${ti}_${s}`;
      const par = s === 0 ? 'dome' : `ten_${ti}_${s - 1}`;
      const w = 13 - 2 * s;
      parts.push({
        id, parent: par, shape: 'rod', w, h: 3.2 - 0.5 * s,
        ax: s === 0 ? -11 : (13 - 2 * (s - 1)) * 0.46,
        ay: s === 0 ? (ti - 2.5) * 4.2 : 0,
        bx: -w * 0.46, by: 0,
        angle: s === 0 ? ang : 0,
        minA: -58, maxA: 58, torque: 1.1, speed: 3.2,
        joint: 'servo', flank, chainPos: (s + 1) / 3, rowPos: rowOff, depth: 1,
        upNeighbor: s > 0 ? `ten_${ti}_${s - 1}` : (flank < 0 ? 'bell_L0' : 'bell_R0'),
        dnNeighbor: s < 2 ? `ten_${ti}_${s + 1}` : null,
      });
    }
  });
  return {
    name: 'Jellyfish',
    style: '29-part pulsing bell & tentacles',
    idea: 'Bioluminescent dome with two 5-segment flexible bell margins and six 3-segment trailing tentacles—must discover wide-open recovery and explosive bell-snap pulsing.',
    color: '#fb7185',
    parts,
  };
}

export const ORGANISMS = [
  makeParamecium(),
  makeSerpent(),
  makeFlatworm(),
  makeJellyfish(),
];
