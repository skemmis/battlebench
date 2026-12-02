// Exports the 7 wheel-free starter contraptions (parts only, JSON-serializable) to rl/roster.json
import { writeFileSync, mkdirSync } from 'node:fs';
import { ROSTER } from '../src/bots.js';

const clean = ROSTER.map(({ name, style, idea, parts }) => ({ name, style, idea, parts }));
mkdirSync(new URL('../rl/', import.meta.url), { recursive: true });
writeFileSync(new URL('../rl/roster.json', import.meta.url), JSON.stringify(clean, null, 2));
console.log(`Exported ${clean.length} wheel-free contraptions to rl/roster.json`);
