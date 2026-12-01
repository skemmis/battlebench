# BattleBench 2D

A fast 2D battler: bots built from parts on a 7 by 5 grid fight on a destructible island over rising goo. Win by destroying the enemy core or knocking it into the goo.

- `src/sim.js`: the whole game. Pure, seeded, no dependencies.
- `src/bots.js`: eight starter bots (a build plus a program each) and helpers.
- `src/viewer.js`: browser viewer with placeholder shapes.

Commands, run from this folder: `npm test` (builds valid, same seed repeats), `npm run league -- 10` (round robin over 10 maps), `npm run bench` (speed), `npm run build` (writes `dist/battlebench-2d.html`).
