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

function makeMantis() {
  // 31 parts: 3-cell body + 24 propulsion side-fins (role 0) + 4 heavy grippy front pincer arms (role 1)!
  const parts = [
    { id: 'head', parent: null, shape: 'cell', r: 12, x: 0, y: 0, joint: 'none', density: 1.35, bounce: 0.40, grip: 0.45, flank: 0, chainPos: 0, rowPos: 1.0, depth: 0 },
    { id: 'mid',  parent: 'head', shape: 'cell', r: 12, ax: -18, ay: 0, bx: 0, by: 0, joint: 'fixed', density: 1.15, flank: 0, chainPos: 0.5, rowPos: 0.0, depth: 0 },
    { id: 'tail', parent: 'mid',  shape: 'cell', r: 9,  ax: -17, ay: 0, bx: 0, by: 0, joint: 'fixed', density: 1.0, flank: 0, chainPos: 1.0, rowPos: -1.0, depth: 0 },
  ];
  const rays = [
    { par: 'head', ax:  2, ry: 11, row:  1.00, w1: 19, w2: 18 },
    { par: 'head', ax: -6, ry: 12, row:  0.60, w1: 23, w2: 21 },
    { par: 'mid',  ax:  4, ry: 12, row:  0.20, w1: 25, w2: 23 },
    { par: 'mid',  ax: -6, ry: 12, row: -0.20, w1: 23, w2: 21 },
    { par: 'tail', ax:  3, ry:  9, row: -0.60, w1: 20, w2: 18 },
    { par: 'tail', ax: -6, ry:  8, row: -1.00, w1: 16, w2: 15 },
  ];
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    rays.forEach((ry, idx) => {
      const aId = `cil_${tag}${idx}_a`, bId = `cil_${tag}${idx}_b`;
      const prevA = idx > 0 ? `cil_${tag}${idx - 1}_a` : null;
      const nextA = idx < rays.length - 1 ? `cil_${tag}${idx + 1}_a` : null;
      parts.push({
        id: aId, parent: ry.par, shape: 'rod', w: ry.w1, h: 4.0,
        ax: ry.ax, ay: flank * ry.ry, bx: -ry.w1 * 0.45, by: 0,
        angle: flank * 92, minA: -76, maxA: 76, torque: 3.1, speed: 5.5,
        joint: 'servo', role: 0, density: 1.0, bounce: 0.50, grip: 0.25,
        flank, chainPos: 0.28, rowPos: ry.row, depth: 0,
        upNeighbor: prevA, dnNeighbor: bId,
      });
      parts.push({
        id: bId, parent: aId, shape: 'rod', w: ry.w2, h: 3.2,
        ax: ry.w1 * 0.48, ay: 0, bx: -ry.w2 * 0.45, by: 0,
        angle: 0, minA: -92, maxA: 92, torque: 2.5, speed: 5.8,
        joint: 'servo', role: 0, density: 0.9, bounce: 0.50, grip: 0.25,
        flank, chainPos: 0.90, rowPos: ry.row, depth: 1,
        upNeighbor: aId, dnNeighbor: nextA,
      });
    });
    // Heavy grippy front cupping pincers (role: 1 -> driven directly by HeadCortex!)
    const p1 = `pin_${tag}0`, p2 = `pin_${tag}1`;
    parts.push({
      id: p1, parent: 'head', shape: 'rod', w: 23, h: 6.0,
      ax: 9, ay: flank * 9, bx: -10, by: 0,
      angle: flank * 42, minA: -48, maxA: 55, torque: 3.6, speed: 5.6,
      joint: 'servo', role: 1, density: 2.0, bounce: 0.14, grip: 0.85,
      flank, chainPos: 0.35, rowPos: 1.0, depth: 0,
      upNeighbor: null, dnNeighbor: p2,
    });
    parts.push({
      id: p2, parent: p1, shape: 'rod', w: 21, h: 5.2,
      ax: 10.5, ay: 0, bx: -9, by: 0,
      angle: -flank * 34, minA: -55, maxA: 50, torque: 3.0, speed: 5.8,
      joint: 'servo', role: 1, density: 1.85, bounce: 0.12, grip: 0.88,
      flank, chainPos: 0.90, rowPos: 1.0, depth: 1,
      upNeighbor: p1, dnNeighbor: null,
    });
  }
  return {
    name: 'Mantis',
    style: '31-part pincer dribbler & grappler',
    idea: 'Propelled by 24 rippling side-fins with heavy, high-grip front pincer arms that open to trap the orb, clamp shut to dribble, or shove rivals off the ball.',
    color: '#fbbf24',
    parts,
  };
}

function makeThresher() {
  // 30 parts: 2-cell sleek core + 24 propulsion side-fins (role 0) + 4-segment heavy springy whip-tail (role 1)!
  const parts = [
    { id: 'head', parent: null, shape: 'cell', r: 12, x: 0, y: 0, joint: 'none', density: 1.25, flank: 0, chainPos: 0, rowPos: 1.0, depth: 0 },
    { id: 'mid',  parent: 'head', shape: 'cell', r: 11, ax: -18, ay: 0, bx: 0, by: 0, joint: 'fixed', density: 1.15, flank: 0, chainPos: 0.5, rowPos: 0.0, depth: 0 },
  ];
  const rays = [
    { par: 'head', ax:  5, ry: 11, row:  1.00, w1: 19, w2: 18 },
    { par: 'head', ax: -2, ry: 12, row:  0.60, w1: 24, w2: 22 },
    { par: 'head', ax: -9, ry: 12, row:  0.20, w1: 25, w2: 23 },
    { par: 'mid',  ax:  4, ry: 11, row: -0.20, w1: 24, w2: 22 },
    { par: 'mid',  ax: -2, ry: 10, row: -0.60, w1: 20, w2: 18 },
    { par: 'mid',  ax: -8, ry:  9, row: -1.00, w1: 16, w2: 15 },
  ];
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    rays.forEach((ry, idx) => {
      const aId = `fin_${tag}${idx}_a`, bId = `fin_${tag}${idx}_b`;
      const prevA = idx > 0 ? `fin_${tag}${idx - 1}_a` : null;
      const nextA = idx < rays.length - 1 ? `fin_${tag}${idx + 1}_a` : null;
      parts.push({
        id: aId, parent: ry.par, shape: 'rod', w: ry.w1, h: 4.0,
        ax: ry.ax, ay: flank * ry.ry, bx: -ry.w1 * 0.45, by: 0,
        angle: flank * 92, minA: -76, maxA: 76, torque: 3.3, speed: 5.6,
        joint: 'servo', role: 0, density: 1.0, bounce: 0.55, grip: 0.25,
        flank, chainPos: 0.28, rowPos: ry.row, depth: 0,
        upNeighbor: prevA, dnNeighbor: bId,
      });
      parts.push({
        id: bId, parent: aId, shape: 'rod', w: ry.w2, h: 3.2,
        ax: ry.w1 * 0.48, ay: 0, bx: -ry.w2 * 0.45, by: 0,
        angle: 0, minA: -92, maxA: 92, torque: 2.6, speed: 5.9,
        joint: 'servo', role: 0, density: 0.9, bounce: 0.55, grip: 0.25,
        flank, chainPos: 0.90, rowPos: ry.row, depth: 1,
        upNeighbor: aId, dnNeighbor: nextA,
      });
    });
  }
  // 4-segment heavy springy striker whip-tail (role: 1 -> driven directly by HeadCortex!)
  for (let i = 0; i < 4; i++) {
    const id = `whip_${i}`, par = i === 0 ? 'mid' : `whip_${i - 1}`;
    const w = 21 - i * 1.4, h = 6.0 - i * 0.4;
    const prevW = i === 0 ? 18 : (21 - (i - 1) * 1.4);
    parts.push({
      id, parent: par, shape: 'rod', w, h,
      ax: i === 0 ? -9 : -prevW * 0.46, ay: 0, bx: w * 0.46, by: 0,
      angle: 0, minA: -68, maxA: 68, torque: 4.2 - 0.35 * i, speed: 6.4,
      joint: 'servo', role: 1, density: 2.3 - 0.12 * i, bounce: 1.18, grip: 0.20,
      flank: 0, chainPos: (i + 1) / 4, rowPos: -1.0, depth: i % 2,
      upNeighbor: i > 0 ? `whip_${i - 1}` : null,
      dnNeighbor: i < 3 ? `whip_${i + 1}` : null,
    });
  }
  return {
    name: 'Thresher',
    style: '30-part whip-tail power striker',
    idea: 'Agile 24-fin swimmer armed with a dense, springy 4-segment striker tail that coils and cracks sideways to launch booming shots and passes.',
    color: '#2dd4bf',
    parts,
  };
}

function makeBulwark() {
  // 31 parts: heavy armored 3-cell core + 24 propulsion side-fins (role 0) + 4 wide heavy armored bumper-wings (role 1)!
  const parts = [
    { id: 'head', parent: null, shape: 'cell', r: 13, x: 0, y: 0, joint: 'none', density: 1.9, bounce: 0.78, flank: 0, chainPos: 0, rowPos: 1.0, depth: 0 },
    { id: 'mid',  parent: 'head', shape: 'cell', r: 13, ax: -20, ay: 0, bx: 0, by: 0, joint: 'fixed', density: 1.6, bounce: 0.72, flank: 0, chainPos: 0.5, rowPos: 0.0, depth: 0 },
    { id: 'tail', parent: 'mid',  shape: 'cell', r: 10, ax: -18, ay: 0, bx: 0, by: 0, joint: 'fixed', density: 1.3, bounce: 0.60, flank: 0, chainPos: 1.0, rowPos: -1.0, depth: 0 },
  ];
  const rays = [
    { par: 'head', ax:  1, ry: 12, row:  1.00, w1: 20, w2: 19 },
    { par: 'head', ax: -7, ry: 13, row:  0.60, w1: 25, w2: 23 },
    { par: 'mid',  ax:  4, ry: 13, row:  0.20, w1: 27, w2: 24 },
    { par: 'mid',  ax: -6, ry: 13, row: -0.20, w1: 25, w2: 23 },
    { par: 'tail', ax:  3, ry: 10, row: -0.60, w1: 21, w2: 19 },
    { par: 'tail', ax: -6, ry:  9, row: -1.00, w1: 17, w2: 16 },
  ];
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    rays.forEach((ry, idx) => {
      const aId = `cil_${tag}${idx}_a`, bId = `cil_${tag}${idx}_b`;
      const prevA = idx > 0 ? `cil_${tag}${idx - 1}_a` : null;
      const nextA = idx < rays.length - 1 ? `cil_${tag}${idx + 1}_a` : null;
      parts.push({
        id: aId, parent: ry.par, shape: 'rod', w: ry.w1, h: 4.2,
        ax: ry.ax, ay: flank * ry.ry, bx: -ry.w1 * 0.45, by: 0,
        angle: flank * 92, minA: -76, maxA: 76, torque: 3.6, speed: 5.4,
        joint: 'servo', role: 0, density: 1.05, bounce: 0.55, grip: 0.25,
        flank, chainPos: 0.28, rowPos: ry.row, depth: 0,
        upNeighbor: prevA, dnNeighbor: bId,
      });
      parts.push({
        id: bId, parent: aId, shape: 'rod', w: ry.w2, h: 3.4,
        ax: ry.w1 * 0.48, ay: 0, bx: -ry.w2 * 0.45, by: 0,
        angle: 0, minA: -92, maxA: 92, torque: 2.9, speed: 5.7,
        joint: 'servo', role: 0, density: 0.95, bounce: 0.55, grip: 0.25,
        flank, chainPos: 0.90, rowPos: ry.row, depth: 1,
        upNeighbor: aId, dnNeighbor: nextA,
      });
    });
    // Wide armored front bumper-shields (role: 1 -> sweep wide to block shots or shove rivals!)
    const s1 = `shd_${tag}0`, s2 = `shd_${tag}1`;
    parts.push({
      id: s1, parent: 'head', shape: 'rod', w: 25, h: 7.2,
      ax: 10, ay: flank * 10, bx: -11, by: 0,
      angle: flank * 72, minA: -52, maxA: 48, torque: 4.2, speed: 4.8,
      joint: 'servo', role: 1, density: 2.4, bounce: 0.92, grip: 0.45,
      flank, chainPos: 0.35, rowPos: 1.0, depth: 0,
      upNeighbor: null, dnNeighbor: s2,
    });
    parts.push({
      id: s2, parent: s1, shape: 'rod', w: 23, h: 6.6,
      ax: 11.5, ay: 0, bx: -10, by: 0,
      angle: flank * 14, minA: -58, maxA: 58, torque: 3.5, speed: 5.0,
      joint: 'servo', role: 1, density: 2.15, bounce: 0.92, grip: 0.45,
      flank, chainPos: 0.90, rowPos: 1.0, depth: 1,
      upNeighbor: s1, dnNeighbor: null,
    });
  }
  return {
    name: 'Bulwark',
    style: '31-part armored sweeper & blocker',
    idea: 'Dense armored core with twin wide bumper-shields that flare out to block shots or body-check rivals off the orb and boost pads.',
    color: '#818cf8',
    parts,
  };
}

function makeViper() {
  // 23 parts: sleek head + 18-segment streamlined undulating eel-spine (role 0) + 4 heavy high-grip front fang-pincers (role 1)!
  // Combines Serpent-class open-water speed with Mantis-class trapping & dribbling pincers.
  const N = 18;
  const parts = [
    { id: 'head', parent: null, shape: 'cell', r: 10.5, x: 0, y: 0, joint: 'none', density: 1.25, bounce: 0.45, grip: 0.40, flank: 0, chainPos: 0, rowPos: 1.0, depth: 0 },
  ];
  for (let i = 0; i < N; i++) {
    const id = `seg_${i}`, par = i === 0 ? 'head' : `seg_${i - 1}`;
    const frac = i / (N - 1);
    const w = 15.0 - 4.0 * frac;
    const h = 5.0 - 2.0 * frac;
    const prevW = i === 0 ? 18 : (15.0 - 4.0 * ((i - 1) / (N - 1)));
    parts.push({
      id, parent: par, shape: 'rod', w, h,
      ax: i === 0 ? -9.5 : -prevW * 0.48, ay: 0, bx: w * 0.48, by: 0,
      angle: 0, minA: -54, maxA: 54, torque: 1.85 - 0.65 * frac, speed: 3.1,
      joint: 'servo', role: 0, density: 1.0, bounce: 0.55, grip: 0.25,
      flank: 0, chainPos: frac, rowPos: 1.0 - 2.0 * frac, depth: i % 2,
      upNeighbor: i > 0 ? `seg_${i - 1}` : null,
      dnNeighbor: i < N - 1 ? `seg_${i + 1}` : null,
    });
  }
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    const p1 = `fang_${tag}0`, p2 = `fang_${tag}1`;
    parts.push({
      id: p1, parent: 'head', shape: 'rod', w: 22, h: 5.5,
      ax: 8.5, ay: flank * 7.5, bx: -9.5, by: 0,
      angle: flank * 36, minA: -45, maxA: 52, torque: 3.6, speed: 5.8,
      joint: 'servo', role: 1, density: 1.85, bounce: 0.16, grip: 0.86,
      flank, chainPos: 0.35, rowPos: 1.0, depth: 0,
      upNeighbor: null, dnNeighbor: p2,
    });
    parts.push({
      id: p2, parent: p1, shape: 'rod', w: 20, h: 4.8,
      ax: 10, ay: 0, bx: -8.5, by: 0,
      angle: -flank * 30, minA: -55, maxA: 50, torque: 3.0, speed: 6.0,
      joint: 'servo', role: 1, density: 1.70, bounce: 0.14, grip: 0.88,
      flank, chainPos: 0.90, rowPos: 1.0, depth: 1,
      upNeighbor: p1, dnNeighbor: null,
    });
  }
  return {
    name: 'Viper',
    style: '23-part eel-spine fang predator',
    idea: 'Blazing 18-segment undulating eel-spine fused with twin high-grip front fang-pincers to outrun blockers and trap the orb at full sprint.',
    color: '#34d399',
    parts,
  };
}

function makeHammerhead() {
  // 24 parts (Mk2): dense streamlined core + twin 6-segment pulsing hydrofoil wings + 4 rear rudder flukes (16 role 0)
  // + 4 wide heavy springy swept-angled prow blades (role 1) that slice cleanly at 35+ px/s AND flare out 95px wide to block or hammer shots!
  const parts = [
    { id: 'head', parent: null, shape: 'cell', r: 12, x: 0, y: 0, joint: 'none', density: 1.50, bounce: 0.96, grip: 0.35, flank: 0, chainPos: 0, rowPos: 1.0, depth: 0 },
    { id: 'mid',  parent: 'head', shape: 'cell', r: 10.5, ax: -18, ay: 0, bx: 0, by: 0, joint: 'fixed', density: 1.15, bounce: 0.70, flank: 0, chainPos: 0.5, rowPos: 0.0, depth: 0 },
  ];
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    for (let i = 0; i < 6; i++) {
      const id = `wng_${tag}${i}`, par = i === 0 ? 'head' : `wng_${tag}${i - 1}`;
      const frac = i / 5;
      const w = 22 - 2.6 * frac, h = 4.6 - 0.8 * frac;
      const prevW = i === 0 ? 20 : (22 - 2.6 * ((i - 1) / 5));
      parts.push({
        id, parent: par, shape: 'rod', w, h,
        ax: i === 0 ? -3 : prevW * 0.47, ay: i === 0 ? flank * 11 : 0,
        bx: -w * 0.47, by: 0,
        angle: i === 0 ? flank * 108 : flank * 10, minA: -66, maxA: 66,
        torque: 3.3 - 0.7 * frac, speed: 5.0,
        joint: 'servo', role: 0, density: 0.95, bounce: 0.65, grip: 0.25,
        flank, chainPos: frac, rowPos: 0.5 - 1.0 * frac, depth: i % 2,
        upNeighbor: i > 0 ? `wng_${tag}${i - 1}` : null,
        dnNeighbor: i < 5 ? `wng_${tag}${i + 1}` : null,
      });
    }
    for (let k = 0; k < 2; k++) {
      const id = `flk_${tag}${k}`, par = k === 0 ? 'mid' : `flk_${tag}0`;
      const w = 18 - 2 * k, h = 3.8 - 0.5 * k;
      parts.push({
        id, parent: par, shape: 'rod', w, h,
        ax: k === 0 ? -7 : 8.5, ay: k === 0 ? flank * 8.5 : 0,
        bx: -w * 0.46, by: 0,
        angle: k === 0 ? flank * 116 : 0, minA: -68, maxA: 68,
        torque: 2.5 - 0.4 * k, speed: 5.0,
        joint: 'servo', role: 0, density: 0.9, bounce: 0.55, grip: 0.25,
        flank, chainPos: (k + 1) / 2, rowPos: -0.7, depth: k,
        upNeighbor: k > 0 ? `flk_${tag}0` : `wng_${tag}0`,
        dnNeighbor: k === 0 ? `flk_${tag}1` : null,
      });
    }
    // Wide heavy springy swept-angled hammer blades (slice in sprint, flare 95px wide to strike/save!)
    const b1 = `ham_${tag}0`, b2 = `ham_${tag}1`;
    parts.push({
      id: b1, parent: 'head', shape: 'rod', w: 26, h: 6.4,
      ax: 9.5, ay: flank * 9, bx: -11.5, by: 0,
      angle: flank * 46, minA: -54, maxA: 62, torque: 4.1, speed: 6.2,
      joint: 'servo', role: 1, density: 2.25, bounce: 1.18, grip: 0.38,
      flank, chainPos: 0.35, rowPos: 1.0, depth: 0,
      upNeighbor: null, dnNeighbor: b2,
    });
    parts.push({
      id: b2, parent: b1, shape: 'rod', w: 24, h: 5.8,
      ax: 12, ay: 0, bx: -10.5, by: 0,
      angle: flank * 12, minA: -64, maxA: 64, torque: 3.6, speed: 6.4,
      joint: 'servo', role: 1, density: 2.05, bounce: 1.18, grip: 0.38,
      flank, chainPos: 0.90, rowPos: 1.0, depth: 1,
      upNeighbor: b1, dnNeighbor: null,
    });
  }
  return {
    name: 'Hammerhead',
    style: '24-part hydrofoil wide-blade striker',
    idea: 'Swept pulsing hydrofoil wings propel heavy, springy hammer-blades that slice cleanly through water at full sprint and flare 95px wide for booming shots and goal-line saves.',
    color: '#60a5fa',
    parts,
  };
}

function makeScorpion() {
  // 24 parts: sleek 2-cell core + twin counter-beating 8-segment rear flagella (16 role 0) + 4-segment forward striker-lance & twin front claws (6 role 1)!
  // Zero-wobble symmetric twin-tail propulsion + forward-reaching whip-lance that strikes the orb ahead of the body!
  const parts = [
    { id: 'head', parent: null, shape: 'cell', r: 10.5, x: 0, y: 0, joint: 'none', density: 1.3, bounce: 0.55, flank: 0, chainPos: 0, rowPos: 1.0, depth: 0 },
    { id: 'tail', parent: 'head', shape: 'cell', r: 9.5, ax: -16, ay: 0, bx: 0, by: 0, joint: 'fixed', density: 1.1, flank: 0, chainPos: 0.5, rowPos: -0.4, depth: 0 },
  ];
  const NF = 8;
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    for (let i = 0; i < NF; i++) {
      const id = `flg_${tag}${i}`, par = i === 0 ? 'tail' : `flg_${tag}${i - 1}`;
      const frac = i / (NF - 1);
      const w = 17.5 - 4.5 * frac;
      const h = 4.6 - 1.6 * frac;
      const prevW = i === 0 ? 16 : (17.5 - 4.5 * ((i - 1) / (NF - 1)));
      parts.push({
        id, parent: par, shape: 'rod', w, h,
        ax: i === 0 ? -7.5 : -prevW * 0.48, ay: i === 0 ? flank * 7.5 : 0,
        bx: w * 0.48, by: 0,
        angle: i === 0 ? flank * 10 : 0, minA: -58, maxA: 58,
        torque: 2.4 - 0.8 * frac, speed: 4.0,
        joint: 'servo', role: 0, density: 0.95, bounce: 0.55, grip: 0.25,
        flank, chainPos: frac, rowPos: -0.4 - 0.6 * frac, depth: i % 2,
        upNeighbor: i > 0 ? `flg_${tag}${i - 1}` : null,
        dnNeighbor: i < NF - 1 ? `flg_${tag}${i + 1}` : null,
      });
    }
    // Compact front grip claws (role 1)
    parts.push({
      id: `claw_${tag}0`, parent: 'head', shape: 'rod', w: 20, h: 5.2,
      ax: 7, ay: flank * 8.5, bx: -8.5, by: 0,
      angle: flank * 42, minA: -45, maxA: 48, torque: 3.3, speed: 5.6,
      joint: 'servo', role: 1, density: 1.8, bounce: 0.16, grip: 0.85,
      flank, chainPos: 0.4, rowPos: 1.0, depth: 0,
      upNeighbor: null, dnNeighbor: null,
    });
  }
  // 4-segment forward-reaching springy striker-lance (role 1, flank 0)!
  for (let i = 0; i < 4; i++) {
    const id = `lance_${i}`, par = i === 0 ? 'head' : `lance_${i - 1}`;
    const w = 17.5 - 1.4 * i, h = 5.4 - 0.4 * i;
    const prevW = i === 0 ? 18 : (17.5 - 1.4 * (i - 1));
    parts.push({
      id, parent: par, shape: 'rod', w, h,
      ax: i === 0 ? 9.5 : prevW * 0.46, ay: 0, bx: -w * 0.46, by: 0,
      angle: 0, minA: -66, maxA: 66, torque: 4.0 - 0.35 * i, speed: 6.4,
      joint: 'servo', role: 1, density: 2.15 - 0.12 * i, bounce: 1.18, grip: 0.22,
      flank: 0, chainPos: (i + 1) / 4, rowPos: 1.0, depth: i % 2,
      upNeighbor: i > 0 ? `lance_${i - 1}` : null,
      dnNeighbor: i < 3 ? `lance_${i + 1}` : null,
    });
  }
  return {
    name: 'Scorpion',
    style: '24-part twin-flagella lance striker',
    idea: 'Twin counter-beating rear flagella for straight-line speed, paired with twin grip claws and a forward-reaching whip-lance that snaps shots ahead of its nose.',
    color: '#f97316',
    parts,
  };
}

function makeSquid() {
  // 26 parts: torpedo mantle + twin 6-segment pulsing hydro-wings + twin 3-segment tail jets (18 role 0) + twin 3-segment long grappling tentacles (6 role 1)!
  const parts = [
    { id: 'dome', parent: null, shape: 'cell', r: 11, x: 0, y: 0, joint: 'none', density: 1.2, bounce: 0.50, flank: 0, chainPos: 0, rowPos: 1.0, depth: 0 },
    { id: 'body', parent: 'dome', shape: 'cell', r: 9.5, ax: -16, ay: 0, bx: 0, by: 0, joint: 'fixed', density: 1.05, flank: 0, chainPos: 0.5, rowPos: 0.0, depth: 0 },
  ];
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    // 6-segment pulsing mantle hydro-wings (inspired by Jellyfish's explosive burst thrust!)
    for (let i = 0; i < 6; i++) {
      const id = `wng_${tag}${i}`, par = i === 0 ? 'dome' : `wng_${tag}${i - 1}`;
      const frac = i / 5;
      const w = 18.5 - 2.2 * frac, h = 4.6 - 0.9 * frac;
      const prevW = i === 0 ? 18 : (18.5 - 2.2 * ((i - 1) / 5));
      parts.push({
        id, parent: par, shape: 'rod', w, h,
        ax: i === 0 ? 1 : prevW * 0.47, ay: i === 0 ? flank * 10 : 0,
        bx: -w * 0.47, by: 0,
        angle: i === 0 ? flank * 116 : flank * 14, minA: -62, maxA: 62,
        torque: 2.9 - 0.65 * frac, speed: 4.5,
        joint: 'servo', role: 0, density: 0.95, bounce: 0.55, grip: 0.25,
        flank, chainPos: frac, rowPos: 0.7 - 1.3 * frac, depth: i % 2,
        upNeighbor: i > 0 ? `wng_${tag}${i - 1}` : null,
        dnNeighbor: i < 5 ? `wng_${tag}${i + 1}` : null,
      });
    }
    // 3-segment trailing thruster fins
    for (let s = 0; s < 3; s++) {
      const id = `jet_${tag}${s}`, par = s === 0 ? 'body' : `jet_${tag}${s - 1}`;
      const w = 16 - 2 * s, h = 3.6 - 0.5 * s;
      const prevW = s === 0 ? 15 : (16 - 2 * (s - 1));
      parts.push({
        id, parent: par, shape: 'rod', w, h,
        ax: s === 0 ? -8 : -prevW * 0.46, ay: s === 0 ? flank * 6 : 0,
        bx: w * 0.46, by: 0,
        angle: 0, minA: -58, maxA: 58, torque: 1.9 - 0.35 * s, speed: 4.2,
        joint: 'servo', role: 0, density: 0.9, bounce: 0.50, grip: 0.25,
        flank, chainPos: (s + 1) / 3, rowPos: -0.6 - 0.4 * (s / 2), depth: s % 2,
        upNeighbor: s > 0 ? `jet_${tag}${s - 1}` : `wng_${tag}0`,
        dnNeighbor: s < 2 ? `jet_${tag}${s + 1}` : null,
      });
    }
    // Twin long 3-segment articulated front grappling tentacles (role 1, high grip!)
    for (let t = 0; t < 3; t++) {
      const id = `ten_${tag}${t}`, par = t === 0 ? 'dome' : `ten_${tag}${t - 1}`;
      const w = 21 - 2 * t, h = 5.0 - 0.5 * t;
      const prevW = t === 0 ? 18 : (21 - 2 * (t - 1));
      parts.push({
        id, parent: par, shape: 'rod', w, h,
        ax: t === 0 ? 9 : prevW * 0.47, ay: t === 0 ? flank * 7.5 : 0,
        bx: -w * 0.47, by: 0,
        angle: t === 0 ? flank * 34 : -flank * 18, minA: -58, maxA: 58,
        torque: 3.3 - 0.4 * t, speed: 5.8,
        joint: 'servo', role: 1, density: 1.65 - 0.1 * t, bounce: 0.16, grip: 0.88,
        flank, chainPos: (t + 1) / 3, rowPos: 1.0, depth: t === 0 ? 0 : 1,
        upNeighbor: t > 0 ? `ten_${tag}${t - 1}` : null,
        dnNeighbor: t < 2 ? `ten_${tag}${t + 1}` : null,
      });
    }
  }
  return {
    name: 'Squid',
    style: '26-part jet-mantle tentacle snarer',
    idea: 'Pulsing hydro-mantle wings and trailing thrusters deliver explosive bursts while twin long high-grip tentacles snare and whip the orb around defenders.',
    color: '#e879f9',
    parts,
  };
}

function makeManta() {
  // 25 parts: 2-cell hydrofoil core + twin 6-segment sweeping manta wings + 4 rear rudder flukes (16 role 0) + twin bouncy ram-horns & 3-segment whip-stinger (7 role 1)!
  const parts = [
    { id: 'head', parent: null, shape: 'cell', r: 12, x: 0, y: 0, joint: 'none', density: 1.4, bounce: 0.85, flank: 0, chainPos: 0, rowPos: 1.0, depth: 0 },
    { id: 'mid',  parent: 'head', shape: 'cell', r: 10.5, ax: -18, ay: 0, bx: 0, by: 0, joint: 'fixed', density: 1.15, flank: 0, chainPos: 0.5, rowPos: 0.0, depth: 0 },
  ];
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    for (let i = 0; i < 6; i++) {
      const id = `ray_${tag}${i}`, par = i === 0 ? 'head' : `ray_${tag}${i - 1}`;
      const frac = i / 5;
      const w = 21 - 2.6 * frac, h = 4.4 - 0.8 * frac;
      const prevW = i === 0 ? 20 : (21 - 2.6 * ((i - 1) / 5));
      parts.push({
        id, parent: par, shape: 'rod', w, h,
        ax: i === 0 ? -3 : prevW * 0.47, ay: i === 0 ? flank * 11 : 0,
        bx: -w * 0.47, by: 0,
        angle: i === 0 ? flank * 102 : flank * 8, minA: -66, maxA: 66,
        torque: 3.1 - 0.7 * frac, speed: 4.8,
        joint: 'servo', role: 0, density: 0.95, bounce: 0.60, grip: 0.25,
        flank, chainPos: frac, rowPos: 0.5 - 1.0 * frac, depth: i % 2,
        upNeighbor: i > 0 ? `ray_${tag}${i - 1}` : null,
        dnNeighbor: i < 5 ? `ray_${tag}${i + 1}` : null,
      });
    }
    for (let k = 0; k < 2; k++) {
      const id = `flk_${tag}${k}`, par = k === 0 ? 'mid' : `flk_${tag}0`;
      const w = 18 - 2 * k, h = 3.8 - 0.5 * k;
      parts.push({
        id, parent: par, shape: 'rod', w, h,
        ax: k === 0 ? -6 : 8.5, ay: k === 0 ? flank * 9 : 0,
        bx: -w * 0.46, by: 0,
        angle: k === 0 ? flank * 112 : 0, minA: -70, maxA: 70,
        torque: 2.3 - 0.4 * k, speed: 4.8,
        joint: 'servo', role: 0, density: 0.9, bounce: 0.55, grip: 0.25,
        flank, chainPos: (k + 1) / 2, rowPos: -0.7, depth: k,
        upNeighbor: k > 0 ? `flk_${tag}0` : `ray_${tag}0`,
        dnNeighbor: k === 0 ? `flk_${tag}1` : null,
      });
    }
    // Twin dense springy forward ram-horns (role 1)
    const h1 = `hrn_${tag}0`, h2 = `hrn_${tag}1`;
    parts.push({
      id: h1, parent: 'head', shape: 'rod', w: 22, h: 6.2,
      ax: 9.5, ay: flank * 8.5, bx: -9.5, by: 0,
      angle: flank * 34, minA: -48, maxA: 48, torque: 3.8, speed: 5.6,
      joint: 'servo', role: 1, density: 2.2, bounce: 1.10, grip: 0.45,
      flank, chainPos: 0.35, rowPos: 1.0, depth: 0,
      upNeighbor: null, dnNeighbor: h2,
    });
    parts.push({
      id: h2, parent: h1, shape: 'rod', w: 19, h: 5.4,
      ax: 10, ay: 0, bx: -8.5, by: 0,
      angle: -flank * 20, minA: -52, maxA: 52, torque: 3.2, speed: 5.8,
      joint: 'servo', role: 1, density: 2.0, bounce: 1.12, grip: 0.45,
      flank, chainPos: 0.90, rowPos: 1.0, depth: 1,
      upNeighbor: h1, dnNeighbor: null,
    });
  }
  // 3-segment heavy springy rear whip-stinger (role 1, flank 0)
  for (let i = 0; i < 3; i++) {
    const id = `stg_${i}`, par = i === 0 ? 'mid' : `stg_${i - 1}`;
    const w = 21 - 1.8 * i, h = 5.6 - 0.5 * i;
    const prevW = i === 0 ? 18 : (21 - 1.8 * (i - 1));
    parts.push({
      id, parent: par, shape: 'rod', w, h,
      ax: i === 0 ? -9 : -prevW * 0.46, ay: 0, bx: w * 0.46, by: 0,
      angle: 0, minA: -68, maxA: 68, torque: 4.0 - 0.4 * i, speed: 6.3,
      joint: 'servo', role: 1, density: 2.2 - 0.15 * i, bounce: 1.18, grip: 0.22,
      flank: 0, chainPos: (i + 1) / 3, rowPos: -1.0, depth: i % 2,
      upNeighbor: i > 0 ? `stg_${i - 1}` : null,
      dnNeighbor: i < 2 ? `stg_${i + 1}` : null,
    });
  }
  return {
    name: 'Manta',
    style: '25-part hydrofoil wing-ram & stinger',
    idea: 'Sweeping hydrofoil pectoral wings for explosive banking turns, armed with twin springy ram-horns in front and a whip-stinger tail behind.',
    color: '#a78bfa',
    parts,
  };
}

function makeTrident() {
  // 24 parts: sleek 2-cell core + 4 pairs of long high-leverage oar-sculls (16 role 0) + 3-prong trident cage (twin grippy prongs + central springy striker ram, 6 role 1)!
  const parts = [
    { id: 'head', parent: null, shape: 'cell', r: 11, x: 0, y: 0, joint: 'none', density: 1.3, bounce: 0.55, flank: 0, chainPos: 0, rowPos: 1.0, depth: 0 },
    { id: 'tail', parent: 'head', shape: 'cell', r: 9.5, ax: -17, ay: 0, bx: 0, by: 0, joint: 'fixed', density: 1.05, flank: 0, chainPos: 0.8, rowPos: -0.6, depth: 0 },
  ];
  const oars = [
    { par: 'head', ax:  1, ry: 10.5, row:  0.80, w1: 24, w2: 22 },
    { par: 'head', ax: -7, ry: 10.5, row:  0.20, w1: 26, w2: 24 },
    { par: 'tail', ax:  3, ry:  9.5, row: -0.35, w1: 25, w2: 23 },
    { par: 'tail', ax: -5, ry:  8.5, row: -0.90, w1: 21, w2: 19 },
  ];
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    oars.forEach((oa, idx) => {
      const aId = `oar_${tag}${idx}_a`, bId = `oar_${tag}${idx}_b`;
      const prevA = idx > 0 ? `oar_${tag}${idx - 1}_a` : null;
      const nextA = idx < oars.length - 1 ? `oar_${tag}${idx + 1}_a` : null;
      parts.push({
        id: aId, parent: oa.par, shape: 'rod', w: oa.w1, h: 4.2,
        ax: oa.ax, ay: flank * oa.ry, bx: -oa.w1 * 0.45, by: 0,
        angle: flank * 94, minA: -78, maxA: 78, torque: 3.3, speed: 5.6,
        joint: 'servo', role: 0, density: 0.95, bounce: 0.55, grip: 0.25,
        flank, chainPos: 0.28, rowPos: oa.row, depth: 0,
        upNeighbor: prevA, dnNeighbor: bId,
      });
      parts.push({
        id: bId, parent: aId, shape: 'rod', w: oa.w2, h: 3.4,
        ax: oa.w1 * 0.48, ay: 0, bx: -oa.w2 * 0.45, by: 0,
        angle: 0, minA: -92, maxA: 92, torque: 2.6, speed: 5.9,
        joint: 'servo', role: 0, density: 0.88, bounce: 0.55, grip: 0.25,
        flank, chainPos: 0.90, rowPos: oa.row, depth: 1,
        upNeighbor: aId, dnNeighbor: nextA,
      });
    });
    // Outer cupping trident prongs (role 1, high grip)
    const p1 = `prg_${tag}0`, p2 = `prg_${tag}1`;
    parts.push({
      id: p1, parent: 'head', shape: 'rod', w: 22, h: 5.5,
      ax: 8, ay: flank * 9.5, bx: -9.5, by: 0,
      angle: flank * 44, minA: -46, maxA: 52, torque: 3.5, speed: 5.6,
      joint: 'servo', role: 1, density: 1.85, bounce: 0.14, grip: 0.86,
      flank, chainPos: 0.35, rowPos: 1.0, depth: 0,
      upNeighbor: null, dnNeighbor: p2,
    });
    parts.push({
      id: p2, parent: p1, shape: 'rod', w: 20, h: 4.8,
      ax: 10, ay: 0, bx: -8.5, by: 0,
      angle: -flank * 32, minA: -52, maxA: 50, torque: 2.9, speed: 5.8,
      joint: 'servo', role: 1, density: 1.7, bounce: 0.14, grip: 0.88,
      flank, chainPos: 0.90, rowPos: 1.0, depth: 1,
      upNeighbor: p1, dnNeighbor: null,
    });
  }
  // Central 2-segment heavy springy striker-ram (role 1, flank 0)
  for (let i = 0; i < 2; i++) {
    const id = `ram_${i}`, par = i === 0 ? 'head' : 'ram_0';
    const w = 18 - 2 * i, h = 6.2 - 0.6 * i;
    parts.push({
      id, parent: par, shape: 'rod', w, h,
      ax: i === 0 ? 10 : 8.5, ay: 0, bx: -w * 0.46, by: 0,
      angle: 0, minA: -62, maxA: 62, torque: 4.1 - 0.4 * i, speed: 6.4,
      joint: 'servo', role: 1, density: 2.4 - 0.2 * i, bounce: 1.18, grip: 0.25,
      flank: 0, chainPos: (i + 1) / 2, rowPos: 1.0, depth: i,
      upNeighbor: i > 0 ? 'ram_0' : null,
      dnNeighbor: i === 0 ? 'ram_1' : null,
    });
  }
  return {
    name: 'Trident',
    style: '24-part oar-scull trident sniper',
    idea: 'Four pairs of long high-leverage oar-sculls for agile 360° hovering, armed with twin grippy trapping prongs and a central heavy springy striker-ram.',
    color: '#f472b6',
    parts,
  };
}

function _makeApexBellPropulsors(domeOpts, wingScale = 1.0, torqueBoost = 1.0) {
  // Single light hydrodynamic dome + twin 5-segment high-leverage pulsing hydro-bell wings + 4 trailing steering tendrils (22 role-0 motors!)
  // Engineered directly from our Stage 1 hydrodynamic combine findings: zero heavy trailing dead-cells, maximal swept-wing lever arm, crisp 1.5+ rad/s turning!
  const parts = [
    { id: 'dome', parent: null, shape: 'cell', r: domeOpts.r || 11, x: 0, y: 0, joint: 'none', density: domeOpts.density || 1.2, bounce: domeOpts.bounce || 0.80, grip: domeOpts.grip || 0.35, flank: 0, chainPos: 0, rowPos: 1.0, depth: 0 },
  ];
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    for (let i = 0; i < 5; i++) {
      const id = `bell_${tag}${i}`, par = i === 0 ? 'dome' : `bell_${tag}${i - 1}`;
      const frac = i / 4;
      const w = (22.5 - 2.5 * frac) * wingScale;
      const prevW = i === 0 ? 20 : ((22.5 - 2.5 * ((i - 1) / 4)) * wingScale);
      parts.push({
        id, parent: par, shape: 'rod', w, h: 4.3 - 0.8 * frac,
        ax: i === 0 ? 1 : prevW * 0.46, ay: i === 0 ? flank * 10 : 0,
        bx: -w * 0.46, by: 0,
        angle: i === 0 ? flank * 94 : flank * 14, minA: -74, maxA: 74,
        torque: (3.6 - 0.55 * frac) * torqueBoost, speed: 5.8,
        joint: 'servo', role: 0, density: 0.92, bounce: 0.65, grip: 0.25,
        flank, chainPos: frac, rowPos: 0.9 - 0.8 * frac, depth: 0,
        upNeighbor: i > 0 ? `bell_${tag}${i - 1}` : null,
        dnNeighbor: i < 4 ? `bell_${tag}${i + 1}` : null,
      });
    }
  }
  const tAngles = [-154, -172, 172, 154];
  tAngles.forEach((ang, ti) => {
    const flank = ti < 2 ? -1 : 1;
    const rowOff = -0.35 - 0.25 * (ti % 2);
    for (let s = 0; s < 3; s++) {
      const id = `ten_${ti}_${s}`, par = s === 0 ? 'dome' : `ten_${ti}_${s - 1}`;
      const w = 15 - 2 * s;
      const prevW = s === 0 ? 15 : (15 - 2 * (s - 1));
      parts.push({
        id, parent: par, shape: 'rod', w, h: 3.4 - 0.5 * s,
        ax: s === 0 ? -10.5 : prevW * 0.46, ay: s === 0 ? (ti - 1.5) * 4.8 : 0,
        bx: -w * 0.46, by: 0,
        angle: s === 0 ? ang : 0, minA: -60, maxA: 60,
        torque: 1.75 * torqueBoost, speed: 4.4,
        joint: 'servo', role: 0, density: 0.88, bounce: 0.50, grip: 0.25,
        flank, chainPos: (s + 1) / 3, rowPos: rowOff, depth: 1,
        upNeighbor: s > 0 ? `ten_${ti}_${s - 1}` : (flank < 0 ? 'bell_L0' : 'bell_R0'),
        dnNeighbor: s < 2 ? `ten_${ti}_${s + 1}` : null,
      });
    }
  });
  return parts;
}

function makeBarracuda() {
  // 27 parts: Apex turbo-bell striker with needle-swept heavy springy javelin-jaws (zero sprint drag, massive launch!)
  const parts = _makeApexBellPropulsors({ r: 11, density: 1.30, bounce: 1.05 }, 1.05, 1.05);
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    const j1 = `jav_${tag}0`, j2 = `jav_${tag}1`;
    parts.push({
      id: j1, parent: 'dome', shape: 'rod', w: 23, h: 5.6,
      ax: 9.5, ay: flank * 6.5, bx: -10, by: 0,
      angle: flank * 24, minA: -52, maxA: 58, torque: 4.1, speed: 6.4,
      joint: 'servo', role: 1, density: 2.05, bounce: 1.18, grip: 0.32,
      flank, chainPos: 0.35, rowPos: 1.0, depth: 0,
      upNeighbor: null, dnNeighbor: j2,
    });
    parts.push({
      id: j2, parent: j1, shape: 'rod', w: 21, h: 4.8,
      ax: 10.5, ay: 0, bx: -9, by: 0,
      angle: -flank * 14, minA: -62, maxA: 62, torque: 3.6, speed: 6.4,
      joint: 'servo', role: 1, density: 1.90, bounce: 1.18, grip: 0.32,
      flank, chainPos: 0.90, rowPos: 1.0, depth: 1,
      upNeighbor: j1, dnNeighbor: null,
    });
  }
  return {
    name: 'Barracuda',
    style: '27-part apex hydro-bell javelin striker',
    idea: 'Single-dome turbo hydro-bell wings + trailing steering tendrils drive needle-swept springy javelin jaws that slice at blistering speed and crack booming shots.',
    color: '#22d3ee',
    parts,
  };
}

function makeKraken() {
  // 27 parts: Apex turbo-bell grappler with twin long high-grip curved trapping arms!
  const parts = _makeApexBellPropulsors({ r: 11, density: 1.25, bounce: 0.45, grip: 0.55 }, 1.02, 1.05);
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    const k1 = `krk_${tag}0`, k2 = `krk_${tag}1`;
    parts.push({
      id: k1, parent: 'dome', shape: 'rod', w: 24, h: 5.4,
      ax: 9, ay: flank * 8, bx: -10.5, by: 0,
      angle: flank * 34, minA: -52, maxA: 56, torque: 3.8, speed: 6.2,
      joint: 'servo', role: 1, density: 1.75, bounce: 0.14, grip: 0.88,
      flank, chainPos: 0.35, rowPos: 1.0, depth: 0,
      upNeighbor: null, dnNeighbor: k2,
    });
    parts.push({
      id: k2, parent: k1, shape: 'rod', w: 22, h: 4.8,
      ax: 11, ay: 0, bx: -9.5, by: 0,
      angle: -flank * 28, minA: -60, maxA: 55, torque: 3.2, speed: 6.3,
      joint: 'servo', role: 1, density: 1.60, bounce: 0.14, grip: 0.88,
      flank, chainPos: 0.90, rowPos: 1.0, depth: 1,
      upNeighbor: k1, dnNeighbor: null,
    });
  }
  return {
    name: 'Kraken',
    style: '27-part apex hydro-bell grappler',
    idea: 'Blazing hydro-bell propulsion fused with curved high-grip trapping tentacles that snare the ball at full sprint and whip it past slow defenders.',
    color: '#f43f5e',
    parts,
  };
}

function makeAegis() {
  // 27 parts: Apex turbo-bell sweeper with heavy springy swept-angled shield blades (slice cleanly in sprint, flare 100px wide to clear/block!)
  const parts = _makeApexBellPropulsors({ r: 12, density: 1.50, bounce: 1.00 }, 1.08, 1.12);
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    const a1 = `aeg_${tag}0`, a2 = `aeg_${tag}1`;
    parts.push({
      id: a1, parent: 'dome', shape: 'rod', w: 27, h: 6.4,
      ax: 9.5, ay: flank * 8.5, bx: -12, by: 0,
      angle: flank * 36, minA: -54, maxA: 64, torque: 4.2, speed: 6.2,
      joint: 'servo', role: 1, density: 2.25, bounce: 1.18, grip: 0.42,
      flank, chainPos: 0.35, rowPos: 1.0, depth: 0,
      upNeighbor: null, dnNeighbor: a2,
    });
    parts.push({
      id: a2, parent: a1, shape: 'rod', w: 24, h: 5.8,
      ax: 12.5, ay: 0, bx: -10.5, by: 0,
      angle: flank * 12, minA: -64, maxA: 64, torque: 3.7, speed: 6.3,
      joint: 'servo', role: 1, density: 2.05, bounce: 1.18, grip: 0.42,
      flank, chainPos: 0.90, rowPos: 1.0, depth: 1,
      upNeighbor: a1, dnNeighbor: null,
    });
  }
  return {
    name: 'Aegis',
    style: '27-part apex hydro-bell sweeper',
    idea: 'High-speed hydro-bell sweeper whose heavy springy prow blades slice through water cleanly during recovery and flare 100px wide to smash clearances and block goals.',
    color: '#fbbf24',
    parts,
  };
}

function _makeTurboSpine(headOpts, torqueTop = 2.4, torqueBot = 1.0, spd = 3.6) {
  // Pure 24-segment streamlined undulating S-wave spine (zero sideways parachute drag -> 150-220+ px/s sustained!)
  // 100% within Baseline v2 budgets (torque<=4.2, speed<=6.4, h>=2.8).
  const N = 24;
  const parts = [
    { id: 'head', parent: null, shape: 'cell', r: headOpts.r || 9.5, x: 0, y: 0, joint: 'none', density: headOpts.density || 1.25, bounce: headOpts.bounce || 1.05, grip: headOpts.grip || 0.35, flank: 0, chainPos: 0, rowPos: 1.0, depth: 0 },
  ];
  for (let i = 0; i < N; i++) {
    const id = `seg_${i}`, par = i === 0 ? 'head' : `seg_${i - 1}`;
    const frac = i / (N - 1);
    const w = 14.5 - 3.5 * frac;
    const h = 4.4 - 1.6 * frac;
    const prevW = i === 0 ? 18 : (14.5 - 3.5 * ((i - 1) / (N - 1)));
    parts.push({
      id, parent: par, shape: 'rod', w, h,
      ax: i === 0 ? -9.0 : -prevW * 0.48, ay: 0,
      bx: w * 0.48, by: 0,
      angle: 0, minA: -54, maxA: 54,
      torque: torqueTop - (torqueTop - torqueBot) * frac, speed: spd,
      joint: 'servo', role: 0, density: 0.92, bounce: 0.60, grip: 0.25,
      flank: 0, chainPos: frac, rowPos: 1.0 - 2.0 * frac, depth: i % 2,
      upNeighbor: i > 0 ? `seg_${i - 1}` : null,
      dnNeighbor: i < N - 1 ? `seg_${i + 1}` : null,
    });
  }
  return parts;
}

function makeMoray() {
  // 25 parts: Gen-3 Supersonic Zero-Nose-Drag Whip-Eel!
  // Biomechanics breakthrough: keeps head 100% free of front rods so S-wave head recoil hits 160-210+ px/s,
  // with an armored springy bullet-head (bounce 1.18) + 21-seg high-torque S-wave spine (role 0) + 3-seg springy whip-stinger tail (role 1)!
  const parts = [
    { id: 'head', parent: null, shape: 'cell', r: 10.0, x: 0, y: 0, joint: 'none', density: 1.45, bounce: 1.18, grip: 0.30, flank: 0, chainPos: 0, rowPos: 1.0, depth: 0 },
  ];
  const N_PROP = 21;
  const N_TOT = 24;
  for (let i = 0; i < N_TOT; i++) {
    const id = `seg_${i}`, par = i === 0 ? 'head' : `seg_${i - 1}`;
    const frac = i / (N_TOT - 1);
    const isWhip = i >= N_PROP;
    const w = isWhip ? (16.5 - 1.0 * (i - N_PROP)) : (13.8 - 3.2 * frac);
    const h = isWhip ? 5.2 : (4.6 - 1.8 * frac);
    const prevW = i === 0 ? 18 : ((i - 1) >= N_PROP ? (16.5 - 1.0 * (i - 1 - N_PROP)) : (13.8 - 3.2 * ((i - 1) / (N_TOT - 1))));
    parts.push({
      id, parent: par, shape: 'rod', w, h,
      ax: i === 0 ? -9.0 : -prevW * 0.48, ay: 0,
      bx: w * 0.48, by: 0,
      angle: 0, minA: isWhip ? -68 : -54, maxA: isWhip ? 68 : 54,
      torque: isWhip ? 4.0 : (1.55 - 0.55 * frac),
      speed: isWhip ? 6.4 : 2.85,
      joint: 'servo', role: isWhip ? 1 : 0,
      density: isWhip ? 2.15 : 0.96,
      bounce: isWhip ? 1.18 : 0.65,
      grip: 0.25,
      flank: 0, chainPos: frac, rowPos: 1.0 - 2.0 * frac, depth: i % 2,
      upNeighbor: i > 0 ? `seg_${i - 1}` : null,
      dnNeighbor: (!isWhip && i < N_PROP - 1) ? `seg_${i + 1}` : (isWhip && i < N_TOT - 1 ? `seg_${i + 1}` : null),
    });
  }
  return {
    name: 'Moray',
    style: '25-part supersonic whip-stinger eel',
    idea: 'Zero front-rod drag preserves explosive 160-200+ px/s S-wave swimming, pairing a springy armored bullet head with a heavy 3-segment whip-tail cannon.',
    color: '#38bdf8',
    parts,
  };
}

function makeMako() {
  // 29 parts: Gen-3 Supersonic Trapping Predator — 24-seg turbo S-wave spine + twin curved high-grip snapping jaws (role 1)!
  const parts = _makeTurboSpine({ r: 9.5, density: 1.25, bounce: 0.45, grip: 0.55 }, 2.5, 1.0, 3.7);
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    const k0 = `jaw_${tag}0`, k1 = `jaw_${tag}1`;
    parts.push({
      id: k0, parent: 'head', shape: 'rod', w: 23, h: 4.8,
      ax: 8.5, ay: flank * 5.2, bx: -10.5, by: 0,
      angle: flank * 22, minA: -52, maxA: 56, torque: 4.0, speed: 6.4,
      joint: 'servo', role: 1, density: 1.85, bounce: 0.20, grip: 0.88,
      flank, chainPos: 0.35, rowPos: 1.0, depth: 0,
      upNeighbor: null, dnNeighbor: k1,
    });
    parts.push({
      id: k1, parent: k0, shape: 'rod', w: 20, h: 4.2,
      ax: 10.5, ay: 0, bx: -9.0, by: 0,
      angle: -flank * 20, minA: -60, maxA: 56, torque: 3.6, speed: 6.4,
      joint: 'servo', role: 1, density: 1.70, bounce: 0.20, grip: 0.88,
      flank, chainPos: 0.90, rowPos: 1.0, depth: 1,
      upNeighbor: k0, dnNeighbor: null,
    });
  }
  return {
    name: 'Mako',
    style: '29-part supersonic trap-jaw shark-eel',
    idea: 'Blazing 24-segment S-wave propulsion paired with streamlined high-grip curved jaws that snatch the ball at full sprint and whip it past slow defenders.',
    color: '#f43f5e',
    parts,
  };
}

function makeCorsair() {
  // 24 parts: Gen-3 Turbo Oar-Scull Power-Striker!
  // Evolves Trident's #1 armed chassis (112.34 Stage 1) with high-torque slim oars (3.9/3.1, speed 6.2/6.4 — within Thresher/Bulwark budgets!)
  // + needle-swept springy javelin strikers (angle ±26°, bounce 1.18) + central heavy striker ram!
  const parts = [
    { id: 'head', parent: null, shape: 'cell', r: 10.5, x: 0, y: 0, joint: 'none', density: 1.35, bounce: 1.10, grip: 0.32, flank: 0, chainPos: 0, rowPos: 1.0, depth: 0 },
    { id: 'tail', parent: 'head', shape: 'cell', r: 9.0, ax: -16.5, ay: 0, bx: 0, by: 0, joint: 'fixed', density: 1.00, bounce: 0.65, flank: 0, chainPos: 0.8, rowPos: -0.6, depth: 0 },
  ];
  const oars = [
    { par: 'head', ax:  1, ry: 10.0, row:  0.80, w1: 25, w2: 23 },
    { par: 'head', ax: -7, ry: 10.0, row:  0.20, w1: 27, w2: 25 },
    { par: 'tail', ax:  3, ry:  9.0, row: -0.35, w1: 26, w2: 24 },
    { par: 'tail', ax: -5, ry:  8.0, row: -0.90, w1: 22, w2: 20 },
  ];
  for (const flank of [-1, 1]) {
    const tag = flank < 0 ? 'L' : 'R';
    oars.forEach((oa, idx) => {
      const aId = `oar_${tag}${idx}_a`, bId = `oar_${tag}${idx}_b`;
      const prevA = idx > 0 ? `oar_${tag}${idx - 1}_a` : null;
      const nextA = idx < oars.length - 1 ? `oar_${tag}${idx + 1}_a` : null;
      parts.push({
        id: aId, parent: oa.par, shape: 'rod', w: oa.w1, h: 3.6,
        ax: oa.ax, ay: flank * oa.ry, bx: -oa.w1 * 0.45, by: 0,
        angle: flank * 94, minA: -78, maxA: 78, torque: 3.9, speed: 6.2,
        joint: 'servo', role: 0, density: 0.90, bounce: 0.55, grip: 0.25,
        flank, chainPos: 0.28, rowPos: oa.row, depth: 0,
        upNeighbor: prevA, dnNeighbor: bId,
      });
      parts.push({
        id: bId, parent: aId, shape: 'rod', w: oa.w2, h: 3.0,
        ax: oa.w1 * 0.48, ay: 0, bx: -oa.w2 * 0.45, by: 0,
        angle: 0, minA: -92, maxA: 92, torque: 3.1, speed: 6.4,
        joint: 'servo', role: 0, density: 0.84, bounce: 0.55, grip: 0.25,
        flank, chainPos: 0.90, rowPos: oa.row, depth: 1,
        upNeighbor: aId, dnNeighbor: nextA,
      });
    });
    // Needle-swept springy javelin strikers (zero sprint drag, huge launch impulse!)
    const j0 = `jav_${tag}0`, j1 = `jav_${tag}1`;
    parts.push({
      id: j0, parent: 'head', shape: 'rod', w: 22, h: 5.2,
      ax: 8.5, ay: flank * 7.5, bx: -9.5, by: 0,
      angle: flank * 26, minA: -50, maxA: 56, torque: 4.1, speed: 6.4,
      joint: 'servo', role: 1, density: 2.15, bounce: 1.18, grip: 0.35,
      flank, chainPos: 0.35, rowPos: 1.0, depth: 0,
      upNeighbor: null, dnNeighbor: j1,
    });
    parts.push({
      id: j1, parent: j0, shape: 'rod', w: 20, h: 4.6,
      ax: 10.0, ay: 0, bx: -8.5, by: 0,
      angle: -flank * 16, minA: -60, maxA: 58, torque: 3.7, speed: 6.4,
      joint: 'servo', role: 1, density: 1.95, bounce: 1.18, grip: 0.35,
      flank, chainPos: 0.90, rowPos: 1.0, depth: 1,
      upNeighbor: j0, dnNeighbor: null,
    });
  }
  // Central 2-segment heavy springy striker-ram (role 1, flank 0)
  for (let i = 0; i < 2; i++) {
    const id = `ram_${i}`, par = i === 0 ? 'head' : 'ram_0';
    const w = 19 - 2 * i, h = 6.0 - 0.6 * i;
    parts.push({
      id, parent: par, shape: 'rod', w, h,
      ax: i === 0 ? 9.5 : 9.0, ay: 0, bx: -w * 0.46, by: 0,
      angle: 0, minA: -62, maxA: 62, torque: 4.2 - 0.4 * i, speed: 6.4,
      joint: 'servo', role: 1, density: 2.35 - 0.2 * i, bounce: 1.18, grip: 0.28,
      flank: 0, chainPos: (i + 1) / 2, rowPos: 1.0, depth: i,
      upNeighbor: i > 0 ? 'ram_0' : null,
      dnNeighbor: i === 0 ? 'ram_1' : null,
    });
  }
  return {
    name: 'Corsair',
    style: '24-part turbo oar-scull power striker',
    idea: 'High-torque slim rowing oars drive a nimble 2-cell hull armed with needle-swept springy javelins and a central heavy striker-ram.',
    color: '#fbbf24',
    parts,
  };
}

export const ORGANISMS = [
  makeParamecium(),
  makeSerpent(),
  makeFlatworm(),
  makeJellyfish(),
  makeMantis(),
  makeThresher(),
  makeBulwark(),
  makeViper(),
  makeHammerhead(),
  makeScorpion(),
  makeSquid(),
  makeManta(),
  makeTrident(),
  makeBarracuda(),
  makeKraken(),
  makeAegis(),
  makeMoray(),
  makeMako(),
  makeCorsair(),
];
