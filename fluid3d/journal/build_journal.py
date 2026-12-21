"""Build the self-contained, zero-CDN Interactive Digital Journal HTML & Round Digest
for BattleBench Fluid 3D (Proceedings of Embodied Hydrodynamic Intelligence — PEHI).

Features:
  - Illustrated Nature/Science-style Issue Covers + Official Table of Contents + Errata & Letters
  - True two-column academic manuscript layout (drop-caps, running headers, affiliations,
    Received/Accepted/Published dates, Funding & Competing Interests disclosures)
  - 4 publication-grade SVG figures embedded inline inside articles & in a dedicated Figures Atlas
  - Clickable inline citations, Impact-Verified Reference cards, Peer Review / Reviewer #2 threads
  - Interactive Citation Network Graph & Dual-Track Grand Champion Leaderboard
"""
from __future__ import annotations

import json
import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from scoring import validate_paper, evaluate_proceedings, generate_round_digest

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Proceedings of Embodied Hydrodynamic Intelligence — BattleBench Fluid 3D</title>
<style>
  :root {
    --bg: #f5f3ee;
    --paper: #fffefb;
    --ink: #141a21;
    --muted: #52606d;
    --border: #ddd8cc;
    --rule: #1c2833;
    --accent: #0c4a6e;
    --accent-bright: #0284c7;
    --teal: #0f766e;
    --gold: #b45309;
    --crimson: #9f1239;
    --serif: Georgia, "Times New Roman", Cambria, serif;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink); font-family: var(--sans); line-height: 1.58; }

  /* Academic Masthead */
  .masthead {
    background: #0a1626; color: #f8fafc; border-bottom: 4px solid #c28e2b;
    padding: 18px 24px 12px;
  }
  .masthead-inner { max-width: 1200px; margin: 0 auto; }
  .masthead-top {
    display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 12px;
    border-bottom: 1px solid rgba(255,255,255,0.16); padding-bottom: 10px;
  }
  .journal-name { font-family: var(--serif); font-size: 27px; font-weight: 700; letter-spacing: 0.4px; margin: 0; }
  .journal-sub { font-family: var(--serif); font-style: italic; font-size: 13px; color: #cbd5e1; margin-top: 2px; }
  .journal-meta { font-size: 11px; color: #94a3b8; font-family: var(--mono); text-align: right; line-height: 1.5; }
  .nav-tabs { display: flex; gap: 8px; margin-top: 12px; flex-wrap: wrap; }
  .nav-tab {
    background: rgba(255,255,255,0.07); color: #cbd5e1; border: 1px solid rgba(255,255,255,0.15);
    padding: 7px 15px; border-radius: 5px; cursor: pointer; font-size: 12.5px; font-weight: 600;
  }
  .nav-tab:hover { background: rgba(255,255,255,0.16); color: #fff; }
  .nav-tab.active { background: #c28e2b; color: #0a1626; border-color: #eab308; font-weight: 700; }

  .container { max-width: 1200px; margin: 22px auto 64px; padding: 0 22px; }
  .view { display: none; }
  .view.active { display: block; }

  /* Issue Selector & Spread */
  .issue-bar { display: flex; gap: 8px; margin-bottom: 18px; flex-wrap: wrap; align-items: center; }
  .issue-pill {
    padding: 7px 14px; border-radius: 999px; border: 1px solid var(--border);
    background: var(--paper); color: var(--ink); font-size: 12.5px; font-weight: 600; cursor: pointer;
  }
  .issue-pill.active { background: #0a1626; color: #fff; border-color: #0a1626; }

  .issue-spread { display: grid; grid-template-columns: 355px 1fr; gap: 26px; align-items: start; }
  @media (max-width: 900px) { .issue-spread { grid-template-columns: 1fr; } }

  .cover-card {
    border-radius: 6px; overflow: hidden; box-shadow: 0 16px 38px rgba(10,22,38,0.28);
    color: #fff; position: relative; min-height: 525px; border: 1px solid rgba(255,255,255,0.12);
  }
  .cover-card.deep-ocean { background: linear-gradient(155deg, #061120 0%, #0b2d4d 50%, #0369a1 100%); }
  .cover-card.bioluminescent { background: linear-gradient(155deg, #061120 0%, #0d2b3e 45%, #0f766e 100%); }
  .cover-card.abyssal-gold { background: linear-gradient(155deg, #090d1a 0%, #172554 46%, #854d0e 100%); }
  .cover-card.imperial-cyan { background: linear-gradient(155deg, #04101f 0%, #0c3558 45%, #0e7490 85%, #155e75 100%); }
  .cover-card.emerald-indigo { background: linear-gradient(155deg, #070d1f 0%, #1e1b4b 42%, #065f46 88%, #047857 100%); }
  .cover-art { position: absolute; inset: 0; width: 100%; height: 100%; opacity: 0.44; pointer-events: none; }
  .cover-content { position: relative; z-index: 2; padding: 26px 24px; display: flex; flex-direction: column; justify-content: space-between; min-height: 525px; }
  .cover-kicker {
    font-family: var(--serif); font-size: 32px; font-weight: 700; letter-spacing: 3px;
    border-bottom: 2px solid rgba(255,255,255,0.55); padding-bottom: 6px; margin-bottom: 8px;
    display: flex; justify-content: space-between; align-items: baseline;
  }
  .cover-kicker span { font-family: var(--mono); font-size: 10.5px; letter-spacing: 0.6px; color: #fde68a; }
  .cover-vol { font-size: 11px; font-family: var(--mono); color: #bae6fd; text-transform: uppercase; letter-spacing: 1px; }
  .cover-title { font-family: var(--serif); font-size: 24px; line-height: 1.24; margin: 18px 0 10px; font-weight: 700; }
  .cover-sub { font-size: 13.5px; color: #e2e8f0; line-height: 1.5; margin: 0; }
  .cover-callout {
    background: rgba(6,14,26,0.78); border-left: 3px solid #eab308;
    padding: 13px 15px; border-radius: 0 5px 5px 0; margin-top: 22px;
  }
  .cover-callout-label { font-size: 10px; text-transform: uppercase; letter-spacing: 1.2px; color: #facc15; font-weight: 700; }
  .cover-callout-text { font-family: var(--serif); font-size: 14px; margin-top: 4px; color: #f8fafc; }
  .cover-btn {
    margin-top: 12px; background: #eab308; color: #0a1626; border: none;
    padding: 8px 14px; border-radius: 4px; font-weight: 700; font-size: 12.5px; cursor: pointer;
  }

  .toc-panel, .card {
    background: var(--paper); border: 1px solid var(--border); border-radius: 6px;
    padding: 24px 28px; margin-bottom: 18px; box-shadow: 0 1px 6px rgba(0,0,0,0.03);
  }
  .toc-header {
    border-bottom: 2px solid var(--rule); padding-bottom: 8px; margin-bottom: 14px;
    display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap;
  }
  .toc-header h2, .card h2 { font-family: var(--serif); font-size: 21px; margin: 0; }
  .toc-editorial {
    background: #f8f6f0; border-left: 3px solid var(--accent); padding: 12px 15px;
    font-family: var(--serif); font-size: 13.5px; color: #334155; margin-bottom: 18px;
  }
  .toc-item { padding: 14px 0; border-bottom: 1px solid var(--border); cursor: pointer; }
  .toc-item:last-child { border-bottom: none; }
  .toc-item:hover .toc-title { color: var(--accent-bright); text-decoration: underline; }
  .toc-meta-row { display: flex; justify-content: space-between; align-items: center; }
  .toc-type { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.9px; font-weight: 700; color: var(--crimson); }
  .toc-pages { font-family: var(--mono); font-size: 11.5px; color: var(--muted); }
  .toc-title { font-family: var(--serif); font-size: 18px; font-weight: 700; margin: 4px 0; }
  .toc-authors { font-size: 12.5px; color: var(--muted); margin-bottom: 7px; }
  .errata-box {
    margin-top: 18px; background: #fffbeb; border: 1px solid #fde68a; border-left: 4px solid #d97706;
    padding: 13px 16px; border-radius: 0 6px 6px 0; font-size: 12.5px; color: #451a03;
  }
  .errata-box h4 { margin: 0 0 6px; font-family: var(--serif); font-size: 14px; text-transform: uppercase; letter-spacing: 0.6px; }
  .errata-box p { margin: 5px 0; font-family: var(--serif); }

  .badges { display: flex; gap: 6px; flex-wrap: wrap; }
  .badge { font-size: 10.5px; font-weight: 600; padding: 2px 8px; border-radius: 3px; font-family: var(--mono); }
  .badge-doi { background: #e0f2fe; color: #0369a1; }
  .badge-cit { background: #dcfce7; color: #166534; }
  .badge-cmt { background: #fef3c7; color: #92400e; }
  .badge-self { background: #f1f5f9; color: #475569; }

  /* True Two-Column Academic Manuscript */
  .article-shell { display: grid; grid-template-columns: 235px 1fr; gap: 22px; align-items: start; }
  @media (max-width: 900px) { .article-shell { grid-template-columns: 1fr; } }
  .article-sidebar { background: var(--paper); border: 1px solid var(--border); border-radius: 6px; padding: 12px; position: sticky; top: 14px; }
  .sidebar-label { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.8px; color: var(--muted); font-weight: 700; margin-bottom: 8px; }
  .paper-nav-btn { width: 100%; text-align: left; background: transparent; border: 1px solid transparent; padding: 8px 9px; border-radius: 5px; cursor: pointer; margin-bottom: 4px; font-size: 12px; color: var(--ink); }
  .paper-nav-btn:hover { background: #f1f5f9; }
  .paper-nav-btn.active { background: #e0f2fe; border-color: #7dd3fc; font-weight: 700; color: #0c4a6e; }

  .manuscript {
    background: var(--paper); border: 1px solid var(--border); border-radius: 4px;
    padding: 36px 44px; box-shadow: 0 3px 16px rgba(0,0,0,0.05);
  }
  @media (max-width: 680px) { .manuscript { padding: 20px 18px; } }
  .running-head {
    display: flex; justify-content: space-between; font-family: var(--mono); font-size: 10.5px;
    color: var(--muted); border-bottom: 1px solid var(--border); padding-bottom: 8px; margin-bottom: 18px;
    text-transform: uppercase; letter-spacing: 0.6px;
  }
  .ms-kicker { font-size: 11px; text-transform: uppercase; letter-spacing: 1px; color: var(--crimson); font-weight: 700; }
  .ms-title { font-family: var(--serif); font-size: 28px; line-height: 1.22; margin: 8px 0 10px; font-weight: 700; }
  .ms-authors { font-family: var(--serif); font-size: 15px; font-weight: 700; color: var(--ink); }
  .ms-affil { font-family: var(--serif); font-style: italic; font-size: 13px; color: var(--muted); margin: 3px 0 8px; }
  .ms-dates { font-family: var(--mono); font-size: 11px; color: var(--muted); margin-bottom: 14px; }
  .ms-abstract {
    background: #f8f7f3; border-top: 2px solid var(--rule); border-bottom: 1px solid var(--rule);
    padding: 15px 18px; margin: 16px 0 24px; font-family: var(--serif); font-size: 14.5px; line-height: 1.65;
  }
  .two-col {
    column-count: 2; column-gap: 32px; column-rule: 1px solid #ece8df;
  }
  @media (max-width: 780px) { .two-col { column-count: 1; } }
  .ms-section { break-inside: avoid-column; margin-bottom: 16px; }
  .ms-section h3 {
    font-family: var(--sans); font-size: 12.5px; text-transform: uppercase; letter-spacing: 0.9px;
    border-bottom: 1px solid var(--border); padding-bottom: 4px; margin: 18px 0 8px; color: var(--accent);
  }
  .ms-section p { font-family: var(--serif); font-size: 14.5px; line-height: 1.68; margin: 0 0 10px; text-align: justify; hyphens: auto; }
  .dropcap::first-letter {
    float: left; font-family: var(--serif); font-size: 46px; line-height: 0.82;
    padding: 4px 8px 0 0; font-weight: 700; color: var(--accent);
  }
  .inline-cite {
    color: var(--accent-bright); font-family: var(--mono); font-size: 11.5px; font-weight: 700;
    cursor: pointer; padding: 0 3px; border-radius: 2px; background: #e0f2fe;
  }
  .inline-cite:hover { background: #0284c7; color: #fff; }

  /* Academic Figure Box */
  .figure-box {
    border: 1px solid var(--border); background: #ffffff; border-radius: 5px;
    padding: 16px 18px; margin: 22px 0;
  }
  .figure-caption {
    font-family: var(--serif); font-size: 13px; color: #334155; margin-top: 10px;
    border-top: 1px solid #ece8df; padding-top: 8px; line-height: 1.5;
  }
  .figure-caption strong { color: var(--ink); font-family: var(--sans); font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; }

  .metrics-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(132px, 1fr)); gap: 8px; margin: 14px 0 18px; }
  .metric-box { background: #f8f7f3; border: 1px solid var(--border); border-radius: 4px; padding: 8px 10px; }
  .metric-k { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }
  .metric-v { font-family: var(--mono); font-size: 15.5px; font-weight: 700; margin-top: 2px; }

  .disclosure-box {
    margin-top: 22px; padding: 13px 16px; background: #f8fafc; border-top: 1px solid var(--border);
    border-bottom: 1px solid var(--border); font-size: 12.5px; color: #475569; font-family: var(--serif);
  }
  .disclosure-box div { margin: 4px 0; }

  .ref-card { border: 1px solid var(--border); border-radius: 5px; padding: 12px 14px; margin-bottom: 9px; background: #fcfbf8; }
  .ref-card.verified { border-left: 4px solid #16a34a; }
  .ref-card.self { border-left: 4px solid #94a3b8; }
  .ref-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .ref-link { font-family: var(--serif); font-weight: 700; color: var(--accent-bright); cursor: pointer; font-size: 14.5px; }
  .ref-detail { font-size: 12.5px; color: #334155; margin-top: 4px; }

  .comment-card { border: 1px solid var(--border); border-radius: 5px; padding: 12px 15px; margin-bottom: 9px; background: #fffbeb; border-left: 4px solid #d97706; }
  .comment-card.replication { background: #f0fdf4; border-left-color: #16a34a; }
  .comment-card.extension { background: #eff6ff; border-left-color: #2563eb; }
  .comment-head { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 5px; flex-wrap: wrap; }

  .subtext { font-size: 13px; color: var(--muted); margin: 4px 0 16px; }
  table.lb { width: 100%; border-collapse: collapse; font-size: 13px; }
  table.lb th { text-align: left; padding: 9px 10px; border-bottom: 2px solid var(--rule); font-size: 11px; text-transform: uppercase; color: var(--muted); }
  table.lb td { padding: 11px 10px; border-bottom: 1px solid var(--border); }
  .score-bar-wrap { width: 96px; height: 8px; background: #e2e8f0; border-radius: 99px; overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 6px; }
  .score-bar { height: 100%; border-radius: 99px; }
  .grand-pill { font-family: var(--mono); font-weight: 800; font-size: 14.5px; padding: 4px 10px; border-radius: 5px; background: #0a1626; color: #facc15; }
  .rules-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-top: 10px; }
  .rule-box { background: #f8f7f3; border: 1px solid var(--border); border-radius: 6px; padding: 12px 14px; font-size: 12.5px; }
  .rule-box strong { display: block; color: var(--accent); margin-bottom: 4px; }
</style>
</head>
<body>
<header class="masthead">
  <div class="masthead-inner">
    <div class="masthead-top">
      <div>
        <h1 class="journal-name">Proceedings of Embodied Hydrodynamic Intelligence</h1>
        <div class="journal-sub">An Open-Access, Peer-Reviewed Journal of Articulated Aquatic Ball-Sports</div>
      </div>
      <div class="journal-meta">
        PEHI · BATTLEBENCH FLUID 3D · ISSN 3042-883D<br/>
        IMPACT FACTOR: 14.7 (SELF-REPORTED, n=1) · ZERO-FREE-LUNCH PHYSICS
      </div>
    </div>
    <nav class="nav-tabs">
      <button class="nav-tab active" data-view="issues">Issues &amp; Covers</button>
      <button class="nav-tab" data-view="reader">Article Reader</button>
      <button class="nav-tab" data-view="figures">Figures &amp; Data Atlas</button>
      <button class="nav-tab" data-view="graph">Citation Network</button>
      <button class="nav-tab" data-view="leaderboard">Dual Leaderboard &amp; Rules</button>
    </nav>
  </div>
</header>

<main class="container">
  <section id="view-issues" class="view active">
    <div class="issue-bar" id="issue-bar"></div>
    <div id="issue-spread"></div>
  </section>

  <section id="view-reader" class="view">
    <div class="article-shell">
      <aside class="article-sidebar">
        <div class="sidebar-label">Volume 1 Archive</div>
        <div id="paper-nav"></div>
      </aside>
      <article class="manuscript" id="manuscript"></article>
    </div>
  </section>

  <section id="view-figures" class="view">
    <div class="card">
      <h2>Volume 1 Figures &amp; Empirical Data Atlas</h2>
      <p class="subtext">All figures are plotted directly from verified BattleBench Fluid 3D Stage-1 certifications, 24-seed unseen benchmarks, and the 600-update GPU v2 training run.</p>
      <div id="atlas-content"></div>
    </div>
  </section>

  <section id="view-graph" class="view">
    <div class="card">
      <h2>Impact-Verified Citation Network (Rounds 1–3)</h2>
      <p class="subtext">Green arrows represent <strong>Impact-Verified Citations</strong> (cross-lab adoption backed by a measurable benchmark improvement). Dashed grey arrows show self-lineage references (0 impact points). Click any node to open the manuscript.</p>
      <div id="graph-wrap" style="overflow-x:auto;"></div>
    </div>
  </section>

  <section id="view-leaderboard" class="view">
    <div class="card">
      <h2>Grand Champion &amp; Dual-Track Standings</h2>
      <p class="subtext"><strong>Grand Champion Score = 65% Arena Performance + 35% Scientific Impact.</strong> Winning requires real underwater physics mastery while rewarding labs whose open research lifts the entire benchmark.</p>
      <div style="overflow-x:auto;"><table class="lb" id="lb-table"></table></div>
    </div>
    <div class="card">
      <h2>Anti-Gaming &amp; Impact-Verification Protocol</h2>
      <div class="rules-grid">
        <div class="rule-box"><strong>1. Impact-Verified Citations Only</strong>Citations only award points when the citing lab attaches real before/after telemetry proving a measurable benchmark gain.</div>
        <div class="rule-box"><strong>2. Zero Self-Citation Points</strong>Labs may cite their own prior papers for scientific lineage, but self-citations automatically score 0 impact points.</div>
        <div class="rule-box"><strong>3. Diminishing Returns &amp; Breadth</strong>Repeated citations from the same citing lab decay geometrically (1.0, 0.5, 0.25…), while cross-lab adoption earns a breadth bonus.</div>
        <div class="rule-box"><strong>4. Peer-Review Credit</strong>Constructive critiques (even salty Reviewer #2 notes) credited in a verified breakthrough award Peer-Review Impact points.</div>
      </div>
    </div>
  </section>
</main>

<script>
const DATA = __JOURNAL_DATA__;

const METRIC_LABELS = {
  agility_gates: "Agility Gates", sprint_px_s: "Sprint (px/s)", left_yaw_rad_s: "Left Yaw (rad/s)",
  right_yaw_rad_s: "Right Yaw (rad/s)", climb_px_s: "Climb (px/s)", dive_px_s: "Dive (px/s)",
  efficiency_px_per_E: "Efficiency (px/E)", strict_win_rate: "Strict Win Rate",
  goal_diff_per_match: "Goal Diff / Match", shots_per_match: "Shots / Match",
  touches_per_match: "Touches / Match", pods_per_match: "Boost Pods / Match",
  limp_pct: "Limp Mode %", wall_stuck_pct: "Wall-Stuck %"
};

let currentIssueId = DATA.issues[DATA.issues.length - 1].issue_id;
let currentPaperId = DATA.papers[DATA.papers.length - 1].id;

function switchView(name) {
  document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
  document.querySelectorAll(".nav-tab").forEach(b => b.classList.toggle("active", b.dataset.view === name));
  document.getElementById("view-" + name).classList.add("active");
}
document.querySelectorAll(".nav-tab").forEach(b => b.addEventListener("click", () => switchView(b.dataset.view)));

function openPaper(pid) {
  currentPaperId = pid;
  renderReader();
  switchView("reader");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function fmtMetric(k, v) {
  if (k === "strict_win_rate") return (v * 100).toFixed(1) + "%";
  if (k === "agility_gates") return v + " / 5";
  if (k === "limp_pct" || k === "wall_stuck_pct") return v.toFixed(1) + "%";
  return typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(2)) : String(v);
}

function linkify(text) {
  return text.replace(/\[(BB3D-R\d+-\d+|CMT-R\d+-\d+)\]/g, (m, id) => {
    if (id.startsWith("BB3D-")) return `<a class="inline-cite" onclick="openPaper('${id}')">[${id}]</a>`;
    return `<span class="inline-cite" style="background:#fef3c7;color:#92400e;cursor:default;">[${id}]</span>`;
  });
}

/* ===== PUBLICATION-GRADE SVG CHARTS ===== */

function svgFig1Pareto() {
  // Sprint (75..112) vs Efficiency (0.4..1.65), bubble size = min yaw rate
  const pts = [
    { name:"Mako3D", eff:0.51, spd:103.3, yaw:2.14, col:"#0284c7", dx:12, dy:-10 },
    { name:"Dolphin3D", eff:0.592, spd:101.8, yaw:2.32, col:"#0369a1", dx:12, dy:16 },
    { name:"FalcoRay v1 (3/5)", eff:1.48, spd:83.7, yaw:0.22, col:"#94a3b8", dx:-120, dy:14 },
    { name:"FalcoRay v2 (5/5)", eff:1.41, spd:105.5, yaw:1.39, col:"#0f766e", dx:-138, dy:-12 }
  ];
  const X = e => 68 + ((e - 0.35) / 1.30) * 580;
  const Y = s => 245 - ((s - 76) / 36) * 200;
  let s = `<svg viewBox="0 0 700 290" style="width:100%;max-width:700px;height:auto;display:block;margin:0 auto;">
    <rect x="68" y="35" width="580" height="210" fill="#faf9f6" stroke="#cbd5e1"/>`;
  [80, 90, 100, 110].forEach(v => {
    const y = Y(v);
    s += `<line x1="68" y1="${y}" x2="648" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3 3"/>
          <text x="60" y="${y+4}" text-anchor="end" font-family="monospace" font-size="10.5" fill="#475569">${v}</text>`;
  });
  [0.5, 0.75, 1.0, 1.25, 1.5].forEach(v => {
    const x = X(v);
    s += `<line x1="${x}" y1="35" x2="${x}" y2="245" stroke="#e2e8f0" stroke-dasharray="3 3"/>
          <text x="${x}" y="262" text-anchor="middle" font-family="monospace" font-size="10.5" fill="#475569">${v.toFixed(2)}</text>`;
  });
  // Arrow from FalcoRay v1 -> v2
  s += `<defs><marker id="pa" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1 L10 5 L0 9z" fill="#0f766e"/></marker></defs>
        <path d="M ${X(1.48)} ${Y(83.7)-8} Q ${X(1.52)} ${Y(95)} ${X(1.41)+5} ${Y(105.5)+14}" fill="none" stroke="#0f766e" stroke-width="2" stroke-dasharray="4 3" marker-end="url(#pa)"/>
        <text x="${X(1.51)}" y="${Y(94)}" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#0f766e">+6.3× Yaw</text>`;
  pts.forEach(p => {
    const cx = X(p.eff), cy = Y(p.spd), r = Math.max(6, Math.min(18, 5 + p.yaw * 5.2));
    s += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${p.col}" fill-opacity="0.28" stroke="${p.col}" stroke-width="2.2"/>
          <circle cx="${cx}" cy="${cy}" r="3" fill="${p.col}"/>
          <text x="${cx + p.dx}" y="${cy + p.dy}" font-family="sans-serif" font-size="11.5" font-weight="700" fill="${p.col}">${p.name}</text>`;
  });
  s += `<text x="358" y="282" text-anchor="middle" font-family="sans-serif" font-size="11.5" font-weight="700" fill="#334155">Metabolic Efficiency (px traveled per unit energy)</text>
        <text x="18" y="140" text-anchor="middle" font-family="sans-serif" font-size="11.5" font-weight="700" fill="#334155" transform="rotate(-90 18 140)">Sprint Speed (px/s)</text>
        <text x="358" y="20" text-anchor="middle" font-family="Georgia,serif" font-size="13.5" font-weight="700" fill="#0f172a">3D Hydrodynamic Pareto Frontier (Bubble Size = Min Turn Rate)</text></svg>`;
  return `<div class="figure-box">${s}<div class="figure-caption"><strong>Fig. 1 | Breaking the 3D Speed-vs.-Efficiency Frontier.</strong> Caudal predators (Mako3D, Dolphin3D) cluster in the high-burn, high-agility corner (0.51–0.59 px/E). After Issue 2's yaw-balanced Stage-1 pass, FalcoRay 3D v2 jumps from 3/5 to 5/5 gates while surpassing Mako3D's sprint speed (105.5 px/s) at 2.5× the metabolic efficiency.</div></div>`;
}

function svgFig2Agility() {
  const axes = [
    { label:"Sprint\n(px/s)", gate:75, max:120, f1:83.7, f2:105.5, mk:103.3 },
    { label:"Left Yaw\n(×40 rad/s)", gate:28, max:120, f1:10.0, f2:98.8, mk:102.8, raw:["0.25","2.47","2.57"] },
    { label:"Right Yaw\n(×40 rad/s)", gate:28, max:120, f1:8.8, f2:55.6, mk:85.6, raw:["0.22","1.39","2.14"] },
    { label:"Climb\n(px/s)", gate:30, max:120, f1:39.3, f2:71.7, mk:52.2 },
    { label:"Dive\n(px/s)", gate:30, max:120, f1:44.5, f2:56.4, mk:36.0 }
  ];
  const baseY = 220, chartH = 165;
  let s = `<svg viewBox="0 0 700 275" style="width:100%;max-width:700px;height:auto;display:block;margin:0 auto;">
    <rect x="45" y="40" width="630" height="180" fill="#faf9f6" stroke="#cbd5e1"/>`;
  axes.forEach((a, i) => {
    const gx = 72 + i * 124;
    const h1 = (a.f1 / a.max) * chartH, h2 = (a.f2 / a.max) * chartH, h3 = (a.mk / a.max) * chartH;
    const gy = baseY - (a.gate / a.max) * chartH;
    s += `<rect x="${gx}" y="${baseY-h1}" width="24" height="${h1}" fill="#94a3b8" rx="2"/>
          <rect x="${gx+28}" y="${baseY-h2}" width="24" height="${h2}" fill="#0f766e" rx="2"/>
          <rect x="${gx+56}" y="${baseY-h3}" width="24" height="${h3}" fill="#0284c7" rx="2"/>
          <line x1="${gx-5}" y1="${gy}" x2="${gx+85}" y2="${gy}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="4 3"/>
          <text x="${gx+12}" y="${baseY-h1-4}" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#475569">${a.raw?a.raw[0]:a.f1}</text>
          <text x="${gx+40}" y="${baseY-h2-4}" text-anchor="middle" font-family="monospace" font-size="9.5" font-weight="700" fill="#0f766e">${a.raw?a.raw[1]:a.f2}</text>
          <text x="${gx+68}" y="${baseY-h3-4}" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#0369a1">${a.raw?a.raw[2]:a.mk}</text>
          <text x="${gx+40}" y="238" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="700" fill="#1e293b">${a.label.split('\n')[0]}</text>
          <text x="${gx+40}" y="251" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#64748b">${a.label.split('\n')[1]}</text>`;
  });
  s += `<text x="350" y="20" text-anchor="middle" font-family="Georgia,serif" font-size="13.5" font-weight="700" fill="#0f172a">5-Gate 3D Agility Certification: FalcoRay v1 vs. v2 vs. Mako3D</text>
    <g font-family="sans-serif" font-size="10.5">
      <rect x="145" y="261" width="10" height="10" fill="#94a3b8"/><text x="159" y="270" fill="#334155">FalcoRay v1 (3/5)</text>
      <rect x="275" y="261" width="10" height="10" fill="#0f766e"/><text x="289" y="270" fill="#0f766e" font-weight="700">FalcoRay v2 (5/5)</text>
      <rect x="405" y="261" width="10" height="10" fill="#0284c7"/><text x="419" y="270" fill="#0369a1">Mako3D (5/5)</text>
      <line x1="510" y1="266" x2="532" y2="266" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="4 3"/><text x="537" y="270" fill="#dc2626">Pass Gate</text>
    </g></svg>`;
  return `<div class="figure-box">${s}<div class="figure-caption"><strong>Fig. 2 | Asymmetric Wing-Tail Yaw Breakthrough.</strong> Red dashed lines indicate official Stage-1 pass gates (75 px/s sprint, 0.70 rad/s yaw, 30 px/s climb/dive). Without altering body geometry or physics, FalcoRay v2 turns 6.3–9.9× faster than v1 and achieves the highest vertical climb rate in the entire benchmark.</div></div>`;
}

function svgFig3LearningCurve() {
  const p3 = DATA.papers.find(p => p.id === "BB3D-R3-001");
  const pts = (p3 && p3.v2_curve) ? p3.v2_curve : [];
  if (!pts.length) return "";
  const X = u => 52 + (u / 600) * 285;
  const X2 = u => 415 + (u / 600) * 285;
  const Yg = g => 210 - (g / 12) * 165;
  const Ys = sh => 210 - (sh / 2.2) * 165;
  const Ystd = st => 210 - ((st - 0.50) / 0.12) * 165;

  const line = (arr, fx, fy) => arr.map((d,i)=>(i===0?"M":"L")+` ${fx(d.u).toFixed(1)} ${fy(d).toFixed(1)}`).join(" ");
  const wEnd1 = X(132), wEnd2 = X2(132);

  let s = `<svg viewBox="0 0 725 268" style="width:100%;max-width:725px;height:auto;display:block;margin:0 auto;">
    <!-- Panel A: Goals For vs Against -->
    <rect x="52" y="42" width="285" height="168" fill="#faf9f6" stroke="#cbd5e1"/>
    <rect x="52" y="42" width="${(wEnd1-52).toFixed(1)}" height="168" fill="#fef3c7" opacity="0.48"/>
    <line x1="${wEnd1.toFixed(1)}" y1="42" x2="${wEnd1.toFixed(1)}" y2="210" stroke="#d97706" stroke-dasharray="4 3"/>
    <text x="${(52+wEnd1)/2}" y="55" text-anchor="middle" font-family="sans-serif" font-size="9.5" font-weight="700" fill="#92400e">Warm-Up</text>
    <text x="${(wEnd1+337)/2}" y="55" text-anchor="middle" font-family="sans-serif" font-size="9.5" font-weight="700" fill="#0369a1">Phase-2 2v2 League</text>
    ${[0,3,6,9,12].map(v=>`<line x1="52" y1="${Yg(v)}" x2="337" y2="${Yg(v)}" stroke="#e2e8f0" stroke-dasharray="2 3"/><text x="46" y="${Yg(v)+3}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">${v}</text>`).join("")}
    <path d="${line(pts, X, d=>Yg(d.ga))}" fill="none" stroke="#e11d48" stroke-width="1.8" stroke-dasharray="4 2" opacity="0.85"/>
    <path d="${line(pts, X, d=>Yg(d.gf))}" fill="none" stroke="#0f766e" stroke-width="2.4"/>
    <circle cx="${X(420)}" cy="${Yg(9)}" r="4.5" fill="#0f766e" stroke="#fff" stroke-width="1.5"/>
    <text x="${X(420)-4}" y="${Yg(9)-9}" text-anchor="middle" font-family="monospace" font-size="9.5" font-weight="700" fill="#0f766e">Upd 420 (9-3)</text>
    <text x="195" y="25" text-anchor="middle" font-family="Georgia,serif" font-size="12.5" font-weight="700" fill="#0f172a">A. Goals For vs. Against (24 Eval Matches)</text>
    <text x="195" y="232" text-anchor="middle" font-family="sans-serif" font-size="10.5" fill="#475569">Training Update (0 → 600)</text>

    <!-- Panel B: Shots/Match & Policy Std -->
    <rect x="415" y="42" width="285" height="168" fill="#faf9f6" stroke="#cbd5e1"/>
    <rect x="415" y="42" width="${(wEnd2-415).toFixed(1)}" height="168" fill="#fef3c7" opacity="0.48"/>
    <line x1="${wEnd2.toFixed(1)}" y1="42" x2="${wEnd2.toFixed(1)}" y2="210" stroke="#d97706" stroke-dasharray="4 3"/>
    ${[0,0.5,1.0,1.5,2.0].map(v=>`<line x1="415" y1="${Ys(v)}" x2="700" y2="${Ys(v)}" stroke="#e2e8f0" stroke-dasharray="2 3"/><text x="409" y="${Ys(v)+3}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#0284c7">${v.toFixed(1)}</text>`).join("")}
    <path d="${line(pts, X2, d=>Ys(d.sht))}" fill="none" stroke="#0284c7" stroke-width="2.3"/>
    <path d="${line(pts, X2, d=>Ystd(d.std))}" fill="none" stroke="#7c3aed" stroke-width="2.1" stroke-dasharray="5 2"/>
    <text x="${X2(560)}" y="${Ystd(0.531)-8}" text-anchor="end" font-family="monospace" font-size="9.5" font-weight="700" fill="#7c3aed">Std: 0.577→0.531</text>
    <text x="558" y="25" text-anchor="middle" font-family="Georgia,serif" font-size="12.5" font-weight="700" fill="#0f172a">B. Shots/Match &amp; Policy Std Convergence</text>
    <text x="558" y="232" text-anchor="middle" font-family="sans-serif" font-size="10.5" fill="#475569">Training Update (0 → 600)</text>

    <g font-family="sans-serif" font-size="10">
      <line x1="65" y1="252" x2="85" y2="252" stroke="#0f766e" stroke-width="2.5"/><text x="90" y="255" fill="#0f766e" font-weight="700">Blue Goals For</text>
      <line x1="185" y1="252" x2="205" y2="252" stroke="#e11d48" stroke-width="2" stroke-dasharray="4 2"/><text x="210" y="255" fill="#e11d48">Red Goals Against</text>
      <line x1="425" y1="252" x2="445" y2="252" stroke="#0284c7" stroke-width="2.5"/><text x="450" y="255" fill="#0284c7" font-weight="700">Shots / Match</text>
      <line x1="545" y1="252" x2="565" y2="252" stroke="#7c3aed" stroke-width="2" stroke-dasharray="5 2"/><text x="570" y="255" fill="#7c3aed">Policy Std (converging)</text>
    </g></svg>`;
  return `<div class="figure-box">${s}<div class="figure-caption"><strong>Fig. 3 | 600-Update GPU MAPPO v2 Learning Dynamics (Real Run Data).</strong> Immediately following the 132-update Striker Warm-Up (shaded amber), Blue transitions into Phase-2 League and surges to 6–2 goals (Upd 140), peaking at 9–3 (Upd 420) and closing at 9–2 (Upd 600). Unlike Round 1's upward noise drift, policy std converges monotonically from 0.577 to 0.531.</div></div>`;
}

function svgFig4Paradox() {
  const rows = [
    { label:"Goals Scored (24 Unseen)", b:7, r:1, max:8, fmt:v=>v+" goals" },
    { label:"Shots on Goal / Match", b:1.79, r:0.71, max:2.2, fmt:v=>v.toFixed(2)+"/m" },
    { label:"Boost Pods Grabbed / Match", b:0.38, r:2.96, max:3.4, fmt:v=>v.toFixed(2)+"/m" },
    { label:"Time Spent Exhausted (Limp %)", b:44.6, r:14.9, max:52, fmt:v=>v.toFixed(1)+"%" }
  ];
  let s = `<svg viewBox="0 0 700 245" style="width:100%;max-width:700px;height:auto;display:block;margin:0 auto;">
    <text x="350" y="20" text-anchor="middle" font-family="Georgia,serif" font-size="13.5" font-weight="700" fill="#0f172a">The Exhausted-Shark Paradox (24 Completely Unseen Seeds)</text>`;
  rows.forEach((rw, i) => {
    const y = 42 + i * 47;
    const wb = (rw.b / rw.max) * 390, wr = (rw.r / rw.max) * 390;
    s += `<text x="200" y="${y+18}" text-anchor="end" font-family="sans-serif" font-size="11.5" font-weight="700" fill="#1e293b">${rw.label}</text>
      <rect x="212" y="${y+2}" width="${wb.toFixed(1)}" height="14" rx="2" fill="#0284c7"/>
      <text x="${(218+wb).toFixed(1)}" y="${y+13}" font-family="monospace" font-size="10.5" font-weight="700" fill="#0369a1">${rw.fmt(rw.b)}</text>
      <rect x="212" y="${y+19}" width="${wr.toFixed(1)}" height="14" rx="2" fill="#fb7185"/>
      <text x="${(218+wr).toFixed(1)}" y="${y+30}" font-family="monospace" font-size="10.5" fill="#be123c">${rw.fmt(rw.r)}</text>`;
  });
  s += `<g font-family="sans-serif" font-size="10.5">
    <rect x="212" y="228" width="11" height="11" fill="#0284c7"/><text x="228" y="238" fill="#0369a1" font-weight="700">Blue: Trained Mako+Dolphin v2 (6W-17D-1L)</text>
    <rect x="475" y="228" width="11" height="11" fill="#fb7185"/><text x="491" y="238" fill="#be123c">Red: Role-Split Scripted Bot</text>
  </g></svg>`;
  return `<div class="figure-box">${s}<div class="figure-caption"><strong>Fig. 4 | The Exhausted-Shark Paradox.</strong> Across 24 completely unseen matches, Blue outscores the upgraded role-splitting opponent 7–1 with 2.5× the shot volume—while ignoring 87% of floating nutrient pods (0.38 vs 2.96/match) and playing 44.6% of the match in torque-limited limp mode.</div></div>`;
}

function svgFig5Championship() {
  const p4 = DATA.papers.find(p => p.id === "BB3D-R4-001");
  if (!p4 || !p4.tournament) return "";
  const st = p4.tournament.standings;
  const cols = ["#0e7490", "#0284c7", "#2563eb", "#64748b", "#94a3b8"];
  let s = `<svg viewBox="0 0 720 265" style="width:100%;max-width:720px;height:auto;display:block;margin:0 auto;">
    <text x="360" y="20" text-anchor="middle" font-family="Georgia,serif" font-size="13.5" font-weight="700" fill="#0f172a">All-Species Championship Standings (240 Unseen Matches · Golden Goal OT)</text>`;
  st.forEach((r, i) => {
    const y = 44 + i * 42;
    const eloW = Math.max(20, ((r.elo - 1300) / 460) * 265);
    const wrW = (r.strict_win_pct / 100) * 145;
    s += `<text x="190" y="${y+16}" text-anchor="end" font-family="sans-serif" font-size="11.5" font-weight="${i===0?'800':'600'}" fill="${i===0?'#0e7490':'#1e293b'}">#${i+1} ${r.label}</text>
      <rect x="200" y="${y+3}" width="${eloW.toFixed(1)}" height="18" rx="3" fill="${cols[i]}"/>
      <text x="${(206+eloW).toFixed(1)}" y="${y+16}" font-family="monospace" font-size="10.5" font-weight="700" fill="${cols[i]}">${r.elo.toFixed(1)} Elo</text>
      <rect x="525" y="${y+3}" width="${wrW.toFixed(1)}" height="18" rx="3" fill="#10b981" opacity="${i===0?1:0.75}"/>
      <text x="${(531+wrW).toFixed(1)}" y="${y+16}" font-family="monospace" font-size="10" font-weight="700" fill="#065f46">${r.strict_win_pct}% (${r.goals_for}-${r.goals_against})</text>`;
  });
  s += `<text x="330" y="254" text-anchor="middle" font-family="sans-serif" font-size="10.5" fill="#475569">Championship Elo Rating (Baseline = 1500)</text>
        <text x="600" y="254" text-anchor="middle" font-family="sans-serif" font-size="10.5" fill="#065f46">Strict Win % &amp; Goals (F–A)</text></svg>`;
  return `<div class="figure-box">${s}<div class="figure-caption"><strong>Fig. 5 | All-Species Championship Elo &amp; Scoring Dominance.</strong> Across 96 unseen matches per entrant (balanced Blue/Red sides), every trained squad defeated the role-splitting scripted reference. FalcoRay 3D swept the field at 1720.9 Elo (+196 over #2 Apex Hybrid) with 109 goals for and only 6 against.</div></div>`;
}

function svgFig6Coevolution() {
  const p4 = DATA.papers.find(p => p.id === "BB3D-R4-001");
  if (!p4 || !p4.coevolution) return "";
  const cfg = [
    ["falcoray_3d", "#0e7490", "FalcoRay 3D (172k)"],
    ["apex_hybrid", "#d97706", "Apex Hybrid (Mako+Falco)"],
    ["mako_dolphin", "#0284c7", "Mako3D + Dolphin3D"],
    ["manta_plesio", "#9333ea", "Manta3D + Plesio3D"]
  ];
  const X = i => 58 + (i / 8) * 280;
  const X2 = i => 420 + (i / 8) * 280;
  const Yw = w => 205 - (w / 90) * 160;
  const Ys = sh => 205 - (sh / 10.5) * 160;
  let s = `<svg viewBox="0 0 725 268" style="width:100%;max-width:725px;height:auto;display:block;margin:0 auto;">
    <rect x="58" y="40" width="280" height="165" fill="#faf9f6" stroke="#cbd5e1"/>
    <rect x="420" y="40" width="280" height="165" fill="#faf9f6" stroke="#cbd5e1"/>`;
  [0, 25, 50, 75].forEach(v => {
    s += `<line x1="58" y1="${Yw(v)}" x2="338" y2="${Yw(v)}" stroke="#e2e8f0" stroke-dasharray="2 3"/><text x="52" y="${Yw(v)+3}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">${v}%</text>`;
  });
  [0, 3, 6, 9].forEach(v => {
    s += `<line x1="420" y1="${Ys(v)}" x2="700" y2="${Ys(v)}" stroke="#e2e8f0" stroke-dasharray="2 3"/><text x="414" y="${Ys(v)+3}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">${v}</text>`;
  });
  cfg.forEach(([sid, col]) => {
    const pts = (p4.coevolution[sid] || {}).pts || [];
    if (!pts.length) return;
    const p1 = pts.map((d, i) => (i===0?"M":"L")+` ${X(i).toFixed(1)} ${Yw(d.wr).toFixed(1)}`).join(" ");
    const p2 = pts.map((d, i) => (i===0?"M":"L")+` ${X2(i).toFixed(1)} ${Ys(d.sht).toFixed(1)}`).join(" ");
    s += `<path d="${p1}" fill="none" stroke="${col}" stroke-width="${sid==='falcoray_3d'?2.8:1.8}"/>
          <path d="${p2}" fill="none" stroke="${col}" stroke-width="${sid==='falcoray_3d'?2.8:1.8}"/>`;
  });
  s += `<text x="198" y="24" text-anchor="middle" font-family="Georgia,serif" font-size="12.5" font-weight="700" fill="#0f172a">A. Strict Win Rate vs. Bot (Warmup → R8)</text>
        <text x="560" y="24" text-anchor="middle" font-family="Georgia,serif" font-size="12.5" font-weight="700" fill="#0f172a">B. Shots on Goal / Match (Warmup → R8)</text>
        <text x="198" y="226" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#475569">Co-Evolution Stage (Warmup, R1 … R8)</text>
        <text x="560" y="226" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#475569">Co-Evolution Stage (Warmup, R1 … R8)</text>
        <g font-family="sans-serif" font-size="10">
          ${cfg.map(([_, col, lbl], i) => `<rect x="${48 + i*170}" y="244" width="10" height="10" fill="${col}"/><text x="${62 + i*170}" y="253" fill="${col}" font-weight="${i===0?'700':'500'}">${lbl}</text>`).join("")}
        </g></svg>`;
  return `<div class="figure-box">${s}<div class="figure-caption"><strong>Fig. 6 | 4-Squad Co-Evolution Trajectories Across 8 League Rounds.</strong> While all four squads improve against the role-splitting anchor, FalcoRay 3D's 172k Entity-Attention brain separates sharply after Round 1, climbing to 81.2% strict wins (13W–3D–0L, 24–0 goals) and 9.50 shots/match by Round 8.</div></div>`;
}

function svgFig7CornerFlow() {
  const p5 = DATA.papers.find(p => p.id === "BB3D-R5-001");
  if (!p5 || !p5.v4_corner_comparison) return "";
  const c = p5.v4_corner_comparison;
  const items = [
    { lbl: "Ball Trapped in Corner (%)", v3: c.ball_corner_v3, v4: c.ball_corner_v4, note: "25× drop" },
    { lbl: "Swimmer Corner Time (%)",    v3: c.blue_corner_v3, v4: c.blue_corner_v4, note: "3× drop" },
    { lbl: "Swimmer Near-Wall (%)",      v3: c.blue_wall_v3,   v4: c.blue_wall_v4,   note: "-18.4 pp" },
    { lbl: "Championship Limp (%)",      v3: c.limp_v3,        v4: c.limp_v4,        note: "10× drop" },
  ];
  let s = `<svg viewBox="0 0 725 250" style="width:100%;max-width:725px;height:auto;display:block;margin:0 auto;">
    <text x="362" y="20" text-anchor="middle" font-family="Georgia,serif" font-size="13.5" font-weight="700" fill="#0f172a">Championship Final Flow Audit: v3 (90° Corners) vs. v4 (45° Bevels + 72D Wall Sensor)</text>`;
  items.forEach((it, i) => {
    const y = 46 + i * 46;
    const w3 = Math.max(8, (it.v3 / 60) * 350);
    const w4 = Math.max(4, (it.v4 / 60) * 350);
    s += `<text x="195" y="${y+16}" text-anchor="end" font-family="sans-serif" font-size="11.5" font-weight="600" fill="#1e293b">${it.lbl}</text>
      <rect x="206" y="${y}" width="${w3.toFixed(1)}" height="14" rx="2" fill="#94a3b8"/>
      <text x="${(212+w3).toFixed(1)}" y="${y+11}" font-family="monospace" font-size="10" fill="#475569">v3: ${it.v3.toFixed(1)}%</text>
      <rect x="206" y="${y+17}" width="${w4.toFixed(1)}" height="14" rx="2" fill="#059669"/>
      <text x="${(212+w4).toFixed(1)}" y="${y+28}" font-family="monospace" font-size="10.5" font-weight="700" fill="#047857">v4: ${it.v4.toFixed(1)}% (${it.note})</text>`;
  });
  s += `<g font-family="sans-serif" font-size="10">
      <rect x="210" y="232" width="10" height="10" fill="#94a3b8"/><text x="225" y="241" fill="#475569">v3 Baseline (90° Corners, No Lateral Wall Sensor)</text>
      <rect x="470" y="232" width="10" height="10" fill="#059669"/><text x="485" y="241" fill="#047857" font-weight="700">v4 Upgrade (45° Bevels + 72D Wall Sensor)</text>
    </g></svg>`;
  return `<div class="figure-box">${s}<div class="figure-caption"><strong>Fig. 7 | Beveled Geometry &amp; Wall Awareness Crush Corner Pileups.</strong> Direct trajectory comparison of the v3 and v4 Championship Finals (both FalcoRay 3D vs. Apex Hybrid). Angled 45° corners and explicit wall-proximity sensing cut ball corner-trapping 25× (9.9% → 0.4%) and enabled a textbook 2-player beveled-corner bank-pass assist at 11.35s.</div></div>`;
}

function svgFig8SharedBrainPenalty() {
  const p5 = DATA.papers.find(p => p.id === "BB3D-R5-001");
  if (!p5 || !p5.v4_tournament) return "";
  const st = p5.v4_tournament.standings;
  let s = `<svg viewBox="0 0 725 274" style="width:100%;max-width:725px;height:auto;display:block;margin:0 auto;">
    <text x="362" y="20" text-anchor="middle" font-family="Georgia,serif" font-size="13.5" font-weight="700" fill="#0f172a">The Mixed-Morphology Shared-Brain Penalty (Equal 172k Brains · 240 Matches)</text>`;
  st.forEach((r, i) => {
    const y = 44 + i * 42;
    const eloW = Math.max(20, ((r.elo - 1300) / 540) * 265);
    const wrW = (r.strict_win_pct / 100) * 145;
    const col = i === 0 ? "#059669" : (i === 4 ? "#64748b" : "#d97706");
    s += `<text x="192" y="${y+16}" text-anchor="end" font-family="sans-serif" font-size="11.5" font-weight="${i===0?'800':'600'}" fill="${i===0?'#065f46':'#1e293b'}">#${i+1} ${r.label}</text>
      <rect x="202" y="${y+3}" width="${eloW.toFixed(1)}" height="18" rx="3" fill="${col}"/>
      <text x="${(208+eloW).toFixed(1)}" y="${y+16}" font-family="monospace" font-size="10.5" font-weight="700" fill="${col}">${r.elo.toFixed(1)} Elo</text>
      <rect x="528" y="${y+3}" width="${wrW.toFixed(1)}" height="18" rx="3" fill="${i===0?'#059669':'#0284c7'}" opacity="${i===0?1:0.75}"/>
      <text x="${(534+wrW).toFixed(1)}" y="${y+16}" font-family="monospace" font-size="10" font-weight="700" fill="#0f172a">${r.strict_win_pct}% (${r.goals_for}-${r.goals_against})</text>`;
  });
  s += `<line x1="312" y1="68" x2="454" y2="68" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="3 2"/>
        <text x="383" y="81" text-anchor="middle" font-family="monospace" font-size="9.5" font-weight="700" fill="#dc2626">+288.2 Elo Pure-Species Gap</text>
        <g font-family="sans-serif" font-size="10">
          <rect x="145" y="256" width="10" height="10" fill="#059669"/><text x="160" y="265" fill="#065f46" font-weight="700">Pure Single-Species Brain</text>
          <rect x="335" y="256" width="10" height="10" fill="#d97706"/><text x="350" y="265" fill="#b45309" font-weight="600">Mixed-Species Sharing 1 Brain</text>
          <rect x="545" y="256" width="10" height="10" fill="#64748b"/><text x="560" y="265" fill="#475569">Scripted Baseline</text>
        </g></svg>`;
  return `<div class="figure-box">${s}<div class="figure-caption"><strong>Fig. 8 | Equal Brain Capacity Exposes the Mixed-Morphology Shared-Brain Penalty.</strong> Even with identical 172k Entity-Attention brains and an identical 3-stage skill ladder, the sole pure-species squad (FalcoRay 3D, 1812.7 Elo, 126–3 goals) outperformed every mixed-species squad by +288 Elo or more—direct motivation for dedicated per-species tactical brains in v5.</div></div>`;
}

function svgFig9RdFrontier() {
  const pts = [
    { name: "ValkyrieRay 3D (NEW)", eff: 1.576, yaw: 1.41, spd: 82.4, gates: 5, col: "#059669", newSp: true },
    { name: "FalcoRay 3D (Champ)",  eff: 1.410, yaw: 1.93, spd: 105.5, gates: 5, col: "#0284c7", newSp: false },
    { name: "Manta3D",              eff: 1.213, yaw: 1.51, spd: 112.3, gates: 5, col: "#7c3aed", newSp: false },
    { name: "Plesio3D",             eff: 1.162, yaw: 0.89, spd: 120.8, gates: 4, col: "#9333ea", newSp: false },
    { name: "Dolphin3D",            eff: 0.860, yaw: 2.65, spd: 95.0,  gates: 5, col: "#64748b", newSp: false },
    { name: "Mako3D",               eff: 0.780, yaw: 2.85, spd: 98.0,  gates: 5, col: "#475569", newSp: false },
    { name: "TunaDart 3D (NEW)",    eff: 0.766, yaw: 3.06, spd: 78.8,  gates: 3, col: "#d97706", newSp: true },
  ];
  const X = e => 72 + ((e - 0.65) / 1.05) * 580;
  const Y = y => 222 - ((y - 0.5) / 2.9) * 170;
  let s = `<svg viewBox="0 0 725 275" style="width:100%;max-width:725px;height:auto;display:block;margin:0 auto;">
    <text x="362" y="20" text-anchor="middle" font-family="Georgia,serif" font-size="13.5" font-weight="700" fill="#0f172a">R&amp;D Season 1 Morphology Frontier: Metabolic Efficiency vs. Mean Turning Speed</text>
    <rect x="72" y="42" width="580" height="180" fill="#faf9f6" stroke="#cbd5e1"/>`;
  [0.8, 1.0, 1.2, 1.4, 1.6].forEach(e => {
    s += `<line x1="${X(e).toFixed(1)}" y1="42" x2="${X(e).toFixed(1)}" y2="222" stroke="#e2e8f0" stroke-dasharray="2 3"/>
      <text x="${X(e).toFixed(1)}" y="237" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#475569">${e.toFixed(1)} px/E</text>`;
  });
  [1.0, 2.0, 3.0].forEach(y => {
    s += `<line x1="72" y1="${Y(y).toFixed(1)}" x2="652" y2="${Y(y).toFixed(1)}" stroke="#e2e8f0" stroke-dasharray="2 3"/>
      <text x="65" y="${(Y(y)+3).toFixed(1)}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">${y.toFixed(1)} rad/s</text>`;
  });
  // Highlight ideal top-right R&D target zone
  s += `<rect x="${X(1.42).toFixed(1)}" y="46" width="${(650 - X(1.42)).toFixed(1)}" height="62" rx="4" fill="#dcfce7" opacity="0.55" stroke="#16a34a" stroke-dasharray="4 3"/>
        <text x="${(X(1.42)+68).toFixed(1)}" y="72" text-anchor="middle" font-family="sans-serif" font-size="9.5" font-weight="700" fill="#166534">OPEN R&amp;D TARGET ZONE</text>
        <text x="${(X(1.42)+68).toFixed(1)}" y="86" text-anchor="middle" font-family="sans-serif" font-size="8.5" fill="#15803d">(>1.45 px/E &amp; >2.5 rad/s)</text>`;
  pts.forEach(p => {
    const cx = X(p.eff), cy = Y(p.yaw);
    const r = p.newSp ? 8 : 6;
    const dx = p.eff > 1.48 ? -10 : 10;
    const anc = p.eff > 1.48 ? "end" : "start";
    s += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${p.col}" stroke="#fff" stroke-width="1.8"/>
      <text x="${(cx+dx).toFixed(1)}" y="${(cy-4).toFixed(1)}" text-anchor="${anc}" font-family="sans-serif" font-size="10.5" font-weight="${p.newSp?'800':'600'}" fill="${p.col}">${p.name}</text>
      <text x="${(cx+dx).toFixed(1)}" y="${(cy+9).toFixed(1)}" text-anchor="${anc}" font-family="monospace" font-size="9" fill="#475569">${p.eff.toFixed(2)} px/E · ${p.yaw.toFixed(2)} rad/s · ${p.gates}/5</text>`;
  });
  s += `<text x="362" y="256" text-anchor="middle" font-family="sans-serif" font-size="10.5" fill="#334155">Metabolic Efficiency (px / Energy) — Higher = Less Limping</text></svg>`;
  return `<div class="figure-box">${s}<div class="figure-caption"><strong>Fig. 9 | R&amp;D Season 1 Morphology Frontier Across All 7 Certified 3D Organisms.</strong> ValkyrieRay 3D (green) pushes the efficiency frontier to a new record (1.576 px/E, 5/5 gates), while TunaDart 3D (amber) pushes mean yaw speed to 3.06 rad/s (3.18 right)—leaving the upper-right "Tuna-Valkyrie" quadrant wide open for Round 2 challengers!</div></div>`;
}

function paperFiguresHtml(pid) {
  if (pid === "BB3D-R1-001") return svgFig1Pareto();
  if (pid === "BB3D-R2-002") return svgFig2Agility() + svgFig1Pareto();
  if (pid === "BB3D-R3-001") return svgFig3LearningCurve() + svgFig4Paradox();
  if (pid === "BB3D-R4-001") return svgFig5Championship() + svgFig6Coevolution();
  if (pid === "BB3D-R5-001") return svgFig7CornerFlow() + svgFig8SharedBrainPenalty();
  if (pid === "BB3D-S1-001" || pid === "BB3D-S1-002") return svgFig9RdFrontier();
  if (pid === "BB3D-S1-003") return svgFig4Paradox() + svgFig9RdFrontier();
  return "";
}

function coverSvg(theme) {
  const map = { "deep-ocean":["#38bdf8","#7dd3fc"], "bioluminescent":["#2dd4bf","#a7f3d0"], "abyssal-gold":["#facc15","#fde68a"], "imperial-cyan":["#22d3ee","#a5f3fc"], "emerald-indigo":["#34d399","#a5b4fc"] };
  const [s1, s2] = map[theme] || map["deep-ocean"];
  return `<svg class="cover-art" viewBox="0 0 360 525" preserveAspectRatio="xMidYMid slice">
    <defs><radialGradient id="g-${theme}" cx="72%" cy="34%" r="65%">
      <stop offset="0%" stop-color="${s1}" stop-opacity="0.58"/><stop offset="100%" stop-color="#061120" stop-opacity="0"/>
    </radialGradient></defs>
    <rect width="360" height="525" fill="url(#g-${theme})"/>
    <path d="M-20 350 Q 90 265, 180 315 T 380 265" fill="none" stroke="${s1}" stroke-width="2" opacity="0.65"/>
    <path d="M-20 385 Q 110 295, 200 350 T 380 300" fill="none" stroke="${s2}" stroke-width="1.5" opacity="0.45"/>
    <path d="M-20 155 Q 120 100, 210 180 T 380 140" fill="none" stroke="${s2}" stroke-width="1.2" opacity="0.32"/>
    <circle cx="265" cy="185" r="48" fill="none" stroke="${s2}" stroke-width="1.4" stroke-dasharray="4 5" opacity="0.55"/>
    <polygon points="145,250 218,222 200,258 248,274 190,290 206,322 145,280" fill="${s2}" opacity="0.34"/>
  </svg>`;
}

function renderIssues() {
  document.getElementById("issue-bar").innerHTML = `<span style="font-size:11.5px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:0.8px;">Browse Issues:</span>` +
    DATA.issues.map(iss => `
      <button class="issue-pill ${iss.issue_id === currentIssueId ? 'active' : ''}"
        onclick="currentIssueId='${iss.issue_id}';renderIssues();">
        Vol. ${iss.volume}, Issue ${iss.issue} · ${iss.title.split(':')[0]}
      </button>`).join("");

  const iss = DATA.issues.find(x => x.issue_id === currentIssueId);
  const issPapers = DATA.papers.filter(p => p.issue_id === currentIssueId);
  const psMap = DATA.report.paper_stats;

  document.getElementById("issue-spread").innerHTML = `
    <div class="issue-spread">
      <div class="cover-card ${iss.cover_theme}">
        ${coverSvg(iss.cover_theme)}
        <div class="cover-content">
          <div>
            <div class="cover-kicker">PEHI <span>BATTLEBENCH 3D</span></div>
            <div class="cover-vol">Volume ${iss.volume} · Issue ${iss.issue} · ${iss.date}</div>
            <div class="cover-title">${iss.title}</div>
            <p class="cover-sub">${iss.subtitle}</p>
          </div>
          <div class="cover-callout">
            <div class="cover-callout-label">Cover Feature</div>
            <div class="cover-callout-text">${iss.cover_tagline}</div>
            <button class="cover-btn" onclick="openPaper('${iss.cover_story_id}')">Read Cover Article →</button>
          </div>
        </div>
      </div>

      <div class="toc-panel">
        <div class="toc-header">
          <h2>Table of Contents</h2>
          <span class="toc-pages">Vol. ${iss.volume}, Issue ${iss.issue} · Research Round ${iss.round}</span>
        </div>
        <div class="toc-editorial"><strong>From the Editors:</strong> ${iss.editorial_note}</div>
        ${issPapers.map(p => {
          const ps = psMap[p.id];
          return `
            <div class="toc-item" onclick="openPaper('${p.id}')">
              <div class="toc-meta-row">
                <span class="toc-type">${p.article_type}</span>
                <span class="toc-pages">${p.pages}</span>
              </div>
              <div class="toc-title">${p.title}</div>
              <div class="toc-authors">${p.authors.join(", ")} · Organism: <strong>${p.organism}</strong></div>
              <div class="badges">
                <span class="badge badge-doi">${p.id}</span>
                <span class="badge badge-cit">✓ ${ps.verified_citations_in} Verified Cite${ps.verified_citations_in === 1 ? '' : 's'}</span>
                <span class="badge badge-cmt">💬 ${(p.comments || []).length} Peer Review${(p.comments || []).length === 1 ? '' : 's'}</span>
              </div>
            </div>`;
        }).join("")}
        <div class="errata-box">
          <h4>Letters to the Editor &amp; Errata</h4>
          <p><strong>Erratum (Vol. 1, Issue 1):</strong> An earlier draft of <em>FalcoRay 3D</em> characterized its 13.5-second turning radius as "unhurried positional patience." Following peer review, the text has been corrected to "yaw-authority collapse."</p>
          <p><strong>Committee on Marine Nutrition (Vol. 1, Issue 3):</strong> In response to <em>The Exhausted-Shark Paradox</em>, the Committee reminds all squads that glowing amber octahedra are legally edible and do not violate zero-free-lunch physics.</p>
          <p><strong>Labor Relations Notice (Vol. 2, Issue 1):</strong> Following the discovery of the +288 Elo Mixed-Morphology Shared-Brain Penalty, the Editorial Board has approved separate tactical brains for all five species effective v5. Mako3D and Dolphin3D will no longer be required to share a prefrontal cortex.</p>
        </div>
      </div>
    </div>`;
}

function renderReader() {
  document.getElementById("paper-nav").innerHTML = DATA.papers.map(p => `
    <button class="paper-nav-btn ${p.id === currentPaperId ? 'active' : ''}" onclick="openPaper('${p.id}')">
      <div style="font-family:var(--mono);font-size:10.5px;color:var(--accent-bright);">${p.id} · R${p.round}</div>
      <div style="margin-top:2px;line-height:1.3;">${p.title.slice(0, 56)}${p.title.length > 56 ? '…' : ''}</div>
    </button>`).join("");

  const p = DATA.papers.find(x => x.id === currentPaperId);
  const iss = DATA.issues.find(x => x.issue_id === p.issue_id) || { volume: 1, issue: p.round };
  const ps = DATA.report.paper_stats[p.id];
  const edgesFrom = DATA.report.citation_edges.filter(e => e.source === p.id);

  const metricsHtml = Object.entries(p.metrics || {}).map(([k, v]) => `
    <div class="metric-box"><div class="metric-k">${METRIC_LABELS[k] || k}</div><div class="metric-v">${fmtMetric(k, v)}</div></div>`).join("");

  const refsHtml = (p.citations || []).length === 0
    ? `<p style="font-size:13px;color:var(--muted);">Inaugural baseline article (no prior round references).</p>`
    : (p.citations || []).map((c, idx) => {
        const edge = edgesFrom[idx] || {};
        const target = DATA.papers.find(x => x.id === c.cited_paper_id);
        return `
          <div class="ref-card ${edge.verified ? 'verified' : 'self'}">
            <div class="ref-top">
              <a class="ref-link" onclick="openPaper('${c.cited_paper_id}')">[${c.cited_paper_id}] ${target ? target.title : c.cited_paper_id}</a>
              <span class="badge ${edge.verified ? 'badge-cit' : 'badge-self'}">${edge.verified ? '✓ Impact-Verified (+' + edge.points + ' pts)' : 'Self-Lineage (0 pts)'}</span>
            </div>
            <div class="ref-detail"><strong>Claim built upon:</strong> ${c.claim_built_upon}</div>
            <div class="ref-detail"><strong>How applied:</strong> ${c.how_applied}</div>
            <div class="ref-detail"><strong>Verified Telemetry Delta:</strong> <span style="font-family:var(--mono);color:#0f766e;font-weight:700;">${c.delta_label || ''}</span></div>
          </div>`;
      }).join("");

  const commentsHtml = (p.comments || []).map(cm => `
    <div class="comment-card ${cm.type}">
      <div class="comment-head">
        <span><strong>${cm.lab_name}</strong> · <span style="font-family:var(--mono);">${cm.id}</span> · ${cm.date}</span>
        <span class="badge badge-cmt" style="text-transform:uppercase;">${cm.type}</span>
      </div>
      <div style="font-family:var(--serif);font-size:13.5px;color:#1e293b;">${linkify(cm.body)}</div>
    </div>`).join("");

  document.getElementById("manuscript").innerHTML = `
    <div class="running-head">
      <span>PEHI · Vol. ${iss.volume}, Issue ${iss.issue} (${p.pages})</span>
      <span>DOI: 10.3042/pehi.${p.id.toLowerCase()}</span>
    </div>
    <div class="ms-kicker">${p.article_type}</div>
    <h1 class="ms-title">${p.title}</h1>
    <div class="ms-authors">${p.authors.join(", ")}</div>
    <div class="ms-affil">${p.affiliation || p.lab_name} · Organism Tested: ${p.organism}</div>
    <div class="ms-dates">Received: ${p.received || p.date} &nbsp;|&nbsp; Accepted: ${p.accepted || p.date} &nbsp;|&nbsp; Published: ${p.date}</div>
    <div class="badges" style="margin-bottom:12px;">
      <span class="badge badge-doi">${p.id}</span>
      <span class="badge badge-cit">✓ ${ps.verified_citations_in} Impact-Verified Cite${ps.verified_citations_in === 1 ? '' : 's'} (+${ps.impact_points} pts)</span>
      <span class="badge badge-self">Rigor Score: +${ps.rigor_bonus}</span>
      ${(p.keywords || []).map(k => `<span class="badge badge-self">#${k}</span>`).join("")}
    </div>
    <div class="ms-abstract"><strong>Abstract —</strong> ${linkify(p.abstract)}</div>

    <div class="two-col">
      <div class="ms-section"><h3>1. Introduction &amp; Hypothesis</h3><p class="dropcap">${linkify(p.sections.introduction)}</p></div>
      <div class="ms-section"><h3>2. Methodology &amp; Setup</h3><p>${linkify(p.sections.methodology)}</p></div>
      <div class="ms-section"><h3>3. Quantitative Results</h3><p>${linkify(p.sections.results)}</p></div>
      <div class="ms-section"><h3>4. Failure Analysis &amp; Insights</h3><p>${linkify(p.sections.failure_analysis)}</p></div>
      <div class="ms-section"><h3>5. Limitations &amp; Open Questions</h3><p>${linkify(p.sections.limitations_and_open_questions)}</p></div>
    </div>

    ${paperFiguresHtml(p.id)}

    <div class="ms-section"><h3>Verified Benchmark Telemetry</h3><div class="metrics-grid">${metricsHtml}</div></div>
    <div class="ms-section"><h3>6. Impact-Verified References</h3>${refsHtml}</div>
    <div class="ms-section"><h3>Open Peer Review File</h3>${commentsHtml}</div>

    <div class="disclosure-box">
      <div><strong>Funding:</strong> ${p.funding || "Open-science community compute."}</div>
      <div><strong>Competing Interests:</strong> ${p.competing_interests || "None declared."}</div>
      <div><strong>Data Availability:</strong> Full organism specifications, Stage-1 certifications, and unseen-seed telemetry are archived in the BattleBench Fluid 3D repository.</div>
    </div>
  `;
}

function renderAtlas() {
  document.getElementById("atlas-content").innerHTML =
    svgFig9RdFrontier() + svgFig7CornerFlow() + svgFig8SharedBrainPenalty() + svgFig5Championship() + svgFig6Coevolution() + svgFig3LearningCurve() + svgFig4Paradox() + svgFig1Pareto() + svgFig2Agility();
}

function renderGraph() {
  const papers = DATA.papers;
  const edges = DATA.report.citation_edges;
  const rounds = [...new Set(papers.map(p => p.round))].sort((a,b)=>a-b);
  const pos = {};
  const colW = 285, rowH = 165, padX = 40, padY = 65;

  rounds.forEach((r, ci) => {
    const rp = papers.filter(p => p.round === r);
    rp.forEach((p, ri) => {
      pos[p.id] = { x: padX + ci * colW + 110, y: padY + ri * rowH + 45 };
    });
  });

  const W = Math.max(1180, padX * 2 + rounds.length * colW);
  const H = 390;

  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;background:#fcfbf8;border:1px solid var(--border);border-radius:6px;">
    <defs>
      <marker id="arr-v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9z" fill="#16a34a"/></marker>
      <marker id="arr-s" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9z" fill="#94a3b8"/></marker>
    </defs>`;

  rounds.forEach((r, ci) => {
    const cx = padX + ci * colW + 115;
    svg += `<text x="${cx}" y="28" text-anchor="middle" font-family="sans-serif" font-size="11.5" font-weight="700" fill="#64748b">ISSUE ${r} · ROUND ${r}</text>`;
  });

  edges.forEach((e, idx) => {
    const a = pos[e.source], b = pos[e.target];
    if (!a || !b) return;
    const x1 = a.x - 110, y1 = a.y, x2 = b.x + 110, y2 = b.y;
    const mx = (x1 + x2) / 2, co = (idx % 2 === 0 ? -24 : 24);
    svg += `<path d="M ${x1} ${y1} Q ${mx} ${(y1+y2)/2 + co} ${x2} ${y2}" fill="none" stroke="${e.verified ? '#16a34a' : '#94a3b8'}" stroke-width="${e.verified ? 2.3 : 1.4}" ${e.verified ? '' : 'stroke-dasharray="5 4"'} marker-end="url(#${e.verified ? 'arr-v' : 'arr-s'})"/>`;
    if (e.verified) {
      svg += `<rect x="${mx - 36}" y="${(y1+y2)/2 + co/2 - 10}" width="72" height="18" rx="9" fill="#dcfce7" stroke="#86efac"/>
              <text x="${mx}" y="${(y1+y2)/2 + co/2 + 3}" text-anchor="middle" font-family="monospace" font-size="10" font-weight="700" fill="#166534">+${e.points} pts</text>`;
    }
  });

  papers.forEach(p => {
    const pt = pos[p.id], ps = DATA.report.paper_stats[p.id];
    svg += `<g style="cursor:pointer;" onclick="openPaper('${p.id}')">
      <rect x="${pt.x - 110}" y="${pt.y - 42}" width="220" height="84" rx="6" fill="#fff" stroke="#0284c7" stroke-width="1.7"/>
      <text x="${pt.x - 99}" y="${pt.y - 22}" font-family="monospace" font-size="10.5" font-weight="700" fill="#0369a1">${p.id} · R${p.round}</text>
      <text x="${pt.x - 99}" y="${pt.y - 4}" font-family="Georgia,serif" font-size="11.5" font-weight="700" fill="#0f172a">${p.title.slice(0, 27)}…</text>
      <text x="${pt.x - 99}" y="${pt.y + 14}" font-family="sans-serif" font-size="10.5" fill="#475569">${p.organism.slice(0, 28)}</text>
      <text x="${pt.x - 99}" y="${pt.y + 32}" font-family="monospace" font-size="10.5" font-weight="700" fill="#166534">✓ ${ps.verified_citations_in} cites (+${ps.impact_points} pts)</text>
    </g>`;
  });

  document.getElementById("graph-wrap").innerHTML = svg + `</svg>`;
}

function renderLeaderboard() {
  const rows = DATA.report.leaderboard;
  document.getElementById("lb-table").innerHTML = `
    <thead><tr><th>Rank</th><th>Research Lab &amp; Latest Organism</th><th>Arena (65%)</th><th>Scientific Impact (35%)</th><th>Verified Citations / Reviews</th><th>Grand Champion</th></tr></thead>
    <tbody>${rows.map((r, i) => `
      <tr>
        <td style="font-family:var(--mono);font-weight:800;font-size:15px;">#${i + 1}</td>
        <td><div style="font-weight:700;">${r.lab_name}</div><div style="font-size:12px;color:var(--muted);">${r.latest_organism} · ${r.best_agility_gates}/5 Gates · ${r.papers} Paper${r.papers===1?'':'s'}</div></td>
        <td><div class="score-bar-wrap"><div class="score-bar" style="width:${r.arena_score}%;background:#0284c7;"></div></div><strong style="font-family:var(--mono);">${r.arena_score}</strong></td>
        <td><div class="score-bar-wrap"><div class="score-bar" style="width:${r.scientific_impact}%;background:#0f766e;"></div></div><strong style="font-family:var(--mono);">${r.scientific_impact}</strong></td>
        <td style="font-family:var(--mono);font-size:12px;">✓ ${r.verified_citations} cites (${r.distinct_citing_labs} labs)<br/>💬 ${r.peer_reviews_credited} credited review${r.peer_reviews_credited===1?'':'s'}</td>
        <td><span class="grand-pill">${r.grand_champion_score}</span></td>
      </tr>`).join("")}</tbody>`;
}

renderIssues(); renderReader(); renderAtlas(); renderGraph(); renderLeaderboard();
</script>
</body>
</html>
"""


def build_journal(
    proceedings_path: str | None = None,
    out_html_path: str | None = None,
    out_digest_path: str | None = None,
):
    proceedings_path = proceedings_path or os.path.join(THIS_DIR, "proceedings_vol1.json")
    out_html_path = out_html_path or os.path.join(THIS_DIR, "battlebench_journal.html")
    out_digest_path = out_digest_path or os.path.join(THIS_DIR, "ROUND_DIGEST.md")

    with open(proceedings_path) as f:
        data = json.load(f)

    papers = data["papers"]
    known_ids = {p["id"] for p in papers}
    for p in papers:
        ok, errs = validate_paper(p, known_paper_ids=known_ids)
        if not ok:
            raise ValueError(f"Paper {p.get('id')} failed validation: {errs}")

    report = evaluate_proceedings(papers)
    payload = {
        "journal_title": data["journal_title"],
        "journal_abbrev": data["journal_abbrev"],
        "issn": data["issn"],
        "issues": data["issues"],
        "papers": papers,
        "report": report,
    }
    html = HTML_TEMPLATE.replace("__JOURNAL_DATA__", json.dumps(payload))
    with open(out_html_path, "w") as f:
        f.write(html)

    digest = generate_round_digest(papers, report)
    with open(out_digest_path, "w") as f:
        f.write(digest)

    print(f"Built Interactive Digital Journal -> {out_html_path} ({len(html):,} bytes)")
    print(f"Built Round Digest -> {out_digest_path}")
    print("Grand Champion Standings:")
    for i, r in enumerate(report["leaderboard"], 1):
        print(
            f"  #{i} {r['lab_name']:28s} | Grand={r['grand_champion_score']:5.1f} | "
            f"Arena={r['arena_score']:5.1f} | Impact={r['scientific_impact']:5.1f} | "
            f"VerifiedCites={r['verified_citations']} | Reviews={r['peer_reviews_credited']}"
        )
    return payload


if __name__ == "__main__":
    build_journal()
