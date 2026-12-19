#!/usr/bin/env node
/**
 * Wraps any single 2v2 3D match replay JSON (e.g. from Google Colab GPU training)
 * into a standalone Zero-CDN interactive 3D Aquarium Viewer HTML file!
 *
 * Usage: node fluid3d/viewer/export_single_match_html.mjs <replay.json> <out.html>
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const [,, inJson, outHtml] = process.argv;
if (!inJson || !outHtml) {
  console.error('Usage: node export_single_match_html.mjs <replay.json> <out.html>');
  process.exit(1);
}

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const REPLAY_DIR = path.join(ROOT, 'replays');
const tempKey = 'match_2v2_contestant_gpu_champ';
const tempReplay = path.join(REPLAY_DIR, `${tempKey}.json`);

fs.copyFileSync(inJson, tempReplay);
try {
  // Reuse build_team_3d.mjs by dynamically reading the full template and writing outHtml
  const { execFileSync } = await import('node:child_process');
  execFileSync('node', [path.join(__dirname, 'build_team_3d.mjs')], { stdio: 'inherit' });
  fs.copyFileSync(path.join(ROOT, 'battlebench_fluid_3d_2v2.html'), outHtml);
  console.log(`Exported standalone GPU 3D viewer -> ${outHtml}`);
} finally {
  if (fs.existsSync(tempReplay)) fs.unlinkSync(tempReplay);
}
