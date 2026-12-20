"""Build the self-contained, zero-CDN Interactive Digital Journal HTML & Round Digest
for BattleBench Fluid 3D (Proceedings of Embodied Hydrodynamic Intelligence).

Usage:
    python3 fluid3d/journal/build_journal.py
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
    --bg: #f8f7f4;
    --paper: #ffffff;
    --ink: #17202a;
    --muted: #566573;
    --border: #e2dfd7;
    --accent: #0c4a6e;
    --accent-bright: #0284c7;
    --teal: #0f766e;
    --amber: #b45309;
    --rose: #be123c;
    --serif: Georgia, "Times New Roman", Cambria, serif;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 0;
    background: var(--bg); color: var(--ink);
    font-family: var(--sans); line-height: 1.6;
  }
  /* Masthead */
  .masthead {
    background: #0b192c; color: #f8fafc;
    border-bottom: 4px solid #0284c7;
    padding: 20px 28px 14px;
  }
  .masthead-inner { max-width: 1180px; margin: 0 auto; }
  .masthead-top {
    display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 12px;
    border-bottom: 1px solid rgba(255,255,255,0.14); padding-bottom: 10px;
  }
  .journal-name {
    font-family: var(--serif); font-size: 26px; font-weight: 700; letter-spacing: 0.3px; margin: 0;
  }
  .journal-meta { font-size: 12px; color: #94a3b8; font-family: var(--mono); }
  .nav-tabs {
    display: flex; gap: 8px; margin-top: 14px; flex-wrap: wrap;
  }
  .nav-tab {
    background: rgba(255,255,255,0.08); color: #cbd5e1; border: 1px solid rgba(255,255,255,0.14);
    padding: 7px 16px; border-radius: 6px; cursor: pointer; font-size: 13px; font-weight: 600;
    transition: all 0.15s ease;
  }
  .nav-tab:hover { background: rgba(255,255,255,0.16); color: #fff; }
  .nav-tab.active { background: #0284c7; color: #fff; border-color: #38bdf8; }

  .container { max-width: 1180px; margin: 24px auto 64px; padding: 0 24px; }
  .view { display: none; }
  .view.active { display: block; }

  /* Issue Selector Pills */
  .issue-bar { display: flex; gap: 10px; margin-bottom: 20px; flex-wrap: wrap; align-items: center; }
  .issue-pill {
    padding: 8px 16px; border-radius: 999px; border: 1px solid var(--border);
    background: var(--paper); color: var(--ink); font-size: 13px; font-weight: 600; cursor: pointer;
  }
  .issue-pill.active { background: var(--accent); color: #fff; border-color: var(--accent); }

  /* Issue Spread: Cover + Table of Contents */
  .issue-spread {
    display: grid; grid-template-columns: 360px 1fr; gap: 28px; align-items: start;
  }
  @media (max-width: 900px) { .issue-spread { grid-template-columns: 1fr; } }

  .cover-card {
    border-radius: 10px; overflow: hidden;
    box-shadow: 0 14px 36px rgba(11, 25, 44, 0.22);
    color: #fff; position: relative; min-height: 510px;
    display: flex; flex-direction: column; justify-content: space-between;
  }
  .cover-card.deep-ocean {
    background: linear-gradient(155deg, #071324 0%, #0c2d48 48%, #075985 100%);
  }
  .cover-card.bioluminescent {
    background: linear-gradient(155deg, #071324 0%, #0f2942 42%, #0d6e6e 100%);
  }
  .cover-art { position: absolute; inset: 0; width: 100%; height: 100%; opacity: 0.42; pointer-events: none; }
  .cover-content { position: relative; z-index: 2; padding: 26px 24px; display: flex; flex-direction: column; height: 100%; justify-content: space-between; min-height: 510px; }
  .cover-kicker {
    font-family: var(--serif); font-size: 28px; font-weight: 700; letter-spacing: 2px;
    border-bottom: 2px solid rgba(255,255,255,0.45); padding-bottom: 6px; margin-bottom: 8px;
    display: flex; justify-content: space-between; align-items: baseline;
  }
  .cover-kicker span { font-family: var(--mono); font-size: 11px; letter-spacing: 0.5px; color: #bae6fd; }
  .cover-vol { font-size: 12px; font-family: var(--mono); color: #7dd3fc; text-transform: uppercase; letter-spacing: 1px; }
  .cover-title { font-family: var(--serif); font-size: 24px; line-height: 1.25; margin: 18px 0 10px; font-weight: 700; }
  .cover-sub { font-size: 13.5px; color: #e0f2fe; line-height: 1.5; margin: 0; }
  .cover-callout {
    background: rgba(7, 19, 36, 0.72); border-left: 3px solid #38bdf8;
    padding: 12px 14px; border-radius: 0 6px 6px 0; margin-top: 24px;
    backdrop-filter: blur(4px);
  }
  .cover-callout-label { font-size: 10px; text-transform: uppercase; letter-spacing: 1.2px; color: #38bdf8; font-weight: 700; }
  .cover-callout-text { font-family: var(--serif); font-size: 14px; margin-top: 4px; color: #f8fafc; }
  .cover-btn {
    margin-top: 14px; display: inline-block; background: #38bdf8; color: #082f49;
    border: none; padding: 8px 14px; border-radius: 5px; font-weight: 700; font-size: 12.5px; cursor: pointer;
  }
  .cover-btn:hover { background: #7dd3fc; }

  /* Table of Contents */
  .toc-panel {
    background: var(--paper); border: 1px solid var(--border); border-radius: 10px;
    padding: 26px 28px; box-shadow: 0 2px 10px rgba(0,0,0,0.03);
  }
  .toc-header {
    border-bottom: 2px solid var(--ink); padding-bottom: 10px; margin-bottom: 16px;
    display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px;
  }
  .toc-header h2 { font-family: var(--serif); font-size: 22px; margin: 0; }
  .toc-editorial {
    background: #f1f5f9; border-left: 3px solid var(--accent); padding: 12px 16px;
    font-size: 13.5px; color: #334155; margin-bottom: 20px; border-radius: 0 6px 6px 0;
  }
  .toc-item {
    padding: 16px 0; border-bottom: 1px solid var(--border); cursor: pointer;
    transition: background 0.12s;
  }
  .toc-item:last-child { border-bottom: none; }
  .toc-item:hover .toc-title { color: var(--accent-bright); text-decoration: underline; }
  .toc-meta-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .toc-type { font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px; font-weight: 700; color: var(--teal); }
  .toc-pages { font-family: var(--mono); font-size: 12px; color: var(--muted); }
  .toc-title { font-family: var(--serif); font-size: 18px; font-weight: 700; margin: 5px 0 4px; color: var(--ink); }
  .toc-authors { font-size: 13px; color: var(--muted); margin-bottom: 8px; }
  .badges { display: flex; gap: 6px; flex-wrap: wrap; }
  .badge {
    font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px;
    font-family: var(--mono); display: inline-flex; align-items: center; gap: 4px;
  }
  .badge-doi { background: #e0f2fe; color: #0369a1; }
  .badge-cit { background: #dcfce7; color: #166534; }
  .badge-cmt { background: #fef3c7; color: #92400e; }
  .badge-self { background: #f1f5f9; color: #64748b; }

  /* Article Reader */
  .article-shell {
    display: grid; grid-template-columns: 260px 1fr; gap: 24px; align-items: start;
  }
  @media (max-width: 900px) { .article-shell { grid-template-columns: 1fr; } }
  .article-sidebar {
    background: var(--paper); border: 1px solid var(--border); border-radius: 8px; padding: 14px;
    position: sticky; top: 16px;
  }
  .sidebar-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px; color: var(--muted); font-weight: 700; margin-bottom: 8px; }
  .paper-nav-btn {
    width: 100%; text-align: left; background: transparent; border: 1px solid transparent;
    padding: 9px 10px; border-radius: 6px; cursor: pointer; margin-bottom: 4px;
    font-size: 12.5px; color: var(--ink);
  }
  .paper-nav-btn:hover { background: #f1f5f9; }
  .paper-nav-btn.active { background: #e0f2fe; border-color: #7dd3fc; font-weight: 700; color: #0c4a6e; }

  .manuscript {
    background: var(--paper); border: 1px solid var(--border); border-radius: 10px;
    padding: 36px 42px; box-shadow: 0 2px 12px rgba(0,0,0,0.03);
  }
  @media (max-width: 650px) { .manuscript { padding: 20px 18px; } }
  .ms-kicker { font-size: 11.5px; text-transform: uppercase; letter-spacing: 1px; color: var(--teal); font-weight: 700; }
  .ms-title { font-family: var(--serif); font-size: 28px; line-height: 1.25; margin: 8px 0 12px; }
  .ms-authors { font-size: 14px; color: var(--muted); margin-bottom: 14px; }
  .ms-abstract {
    background: #f8fafc; border: 1px solid #e2e8f0; border-left: 4px solid var(--accent);
    padding: 16px 20px; border-radius: 0 6px 6px 0; margin: 18px 0 24px;
    font-family: var(--serif); font-size: 15px; line-height: 1.65;
  }
  .ms-section h3 {
    font-family: var(--serif); font-size: 18px; border-bottom: 1px solid var(--border);
    padding-bottom: 4px; margin: 26px 0 10px; color: var(--accent);
  }
  .ms-section p { font-family: var(--serif); font-size: 15.5px; line-height: 1.72; margin: 0 0 12px; color: #1e293b; }
  .inline-cite {
    color: var(--accent-bright); font-family: var(--mono); font-size: 12.5px; font-weight: 700;
    cursor: pointer; text-decoration: none; padding: 0 3px; border-radius: 3px; background: #e0f2fe;
  }
  .inline-cite:hover { background: #0284c7; color: #fff; }

  .metrics-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 10px; margin: 14px 0 20px;
  }
  .metric-box {
    background: #f8fafc; border: 1px solid var(--border); border-radius: 6px; padding: 10px 12px;
  }
  .metric-k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }
  .metric-v { font-family: var(--mono); font-size: 17px; font-weight: 700; color: var(--ink); margin-top: 2px; }

  .ref-card {
    border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; margin-bottom: 10px;
    background: #fcfcfb;
  }
  .ref-card.verified { border-left: 4px solid #16a34a; }
  .ref-card.self { border-left: 4px solid #94a3b8; }
  .ref-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .ref-link { font-family: var(--serif); font-weight: 700; color: var(--accent-bright); cursor: pointer; font-size: 15px; }
  .ref-link:hover { text-decoration: underline; }
  .ref-detail { font-size: 13px; color: #334155; margin-top: 6px; }

  .comment-card {
    border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; margin-bottom: 10px;
    background: #fffbeb; border-left: 4px solid #d97706;
  }
  .comment-card.replication { background: #f0fdf4; border-left-color: #16a34a; }
  .comment-card.extension { background: #eff6ff; border-left-color: #2563eb; }
  .comment-head { display: flex; justify-content: space-between; align-items: center; font-size: 12.5px; margin-bottom: 6px; flex-wrap: wrap; gap: 6px; }

  /* Graph & Leaderboard Cards */
  .card {
    background: var(--paper); border: 1px solid var(--border); border-radius: 10px;
    padding: 24px 28px; margin-bottom: 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.03);
  }
  .card h2 { font-family: var(--serif); margin: 0 0 8px; font-size: 22px; }
  .subtext { font-size: 13.5px; color: var(--muted); margin: 0 0 18px; }

  table.lb { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  table.lb th {
    text-align: left; padding: 10px 12px; border-bottom: 2px solid var(--ink);
    font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted);
  }
  table.lb td { padding: 12px; border-bottom: 1px solid var(--border); vertical-align: middle; }
  .score-bar-wrap { width: 110px; height: 8px; background: #e2e8f0; border-radius: 99px; overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 6px; }
  .score-bar { height: 100%; border-radius: 99px; }
  .grand-pill {
    font-family: var(--mono); font-weight: 800; font-size: 15px; padding: 4px 10px;
    border-radius: 6px; background: #0c4a6e; color: #fff; display: inline-block;
  }
  .rules-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin-top: 12px; }
  .rule-box { background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; font-size: 13px; }
  .rule-box strong { display: block; color: var(--accent); margin-bottom: 4px; font-size: 13.5px; }
</style>
</head>
<body>
<header class="masthead">
  <div class="masthead-inner">
    <div class="masthead-top">
      <h1 class="journal-name" id="j-title">Proceedings of Embodied Hydrodynamic Intelligence</h1>
      <div class="journal-meta" id="j-meta">PEHI · BattleBench Fluid 3D · Open Science</div>
    </div>
    <nav class="nav-tabs">
      <button class="nav-tab active" data-view="issues">Issues &amp; Covers</button>
      <button class="nav-tab" data-view="reader">Article Reader</button>
      <button class="nav-tab" data-view="graph">Citation Graph</button>
      <button class="nav-tab" data-view="leaderboard">Dual Leaderboard &amp; Rules</button>
    </nav>
  </div>
</header>

<main class="container">
  <!-- VIEW 1: ISSUES & COVERS -->
  <section id="view-issues" class="view active">
    <div class="issue-bar" id="issue-bar"></div>
    <div id="issue-spread"></div>
  </section>

  <!-- VIEW 2: ARTICLE READER -->
  <section id="view-reader" class="view">
    <div class="article-shell">
      <aside class="article-sidebar">
        <div class="sidebar-label">Published Articles</div>
        <div id="paper-nav"></div>
      </aside>
      <article class="manuscript" id="manuscript"></article>
    </div>
  </section>

  <!-- VIEW 3: CITATION GRAPH -->
  <section id="view-graph" class="view">
    <div class="card">
      <h2>Impact-Verified Citation Network</h2>
      <p class="subtext">Green arrows show <strong>Impact-Verified Citations</strong> (cross-lab adoption backed by a measurable benchmark improvement). Dashed grey arrows show self-lineage references (0 impact points). Click any node to open the paper.</p>
      <div id="graph-wrap" style="overflow-x:auto;"></div>
    </div>
  </section>

  <!-- VIEW 4: DUAL LEADERBOARD & PROTOCOL -->
  <section id="view-leaderboard" class="view">
    <div class="card">
      <h2>Grand Champion &amp; Dual-Track Standings</h2>
      <p class="subtext"><strong>Grand Champion Score = 65% Arena Performance + 35% Scientific Impact.</strong> Winning requires real underwater physics mastery while rewarding labs whose open research lifts the entire benchmark.</p>
      <div style="overflow-x:auto;"><table class="lb" id="lb-table"></table></div>
    </div>
    <div class="card">
      <h2>Anti-Gaming &amp; Impact-Verification Protocol</h2>
      <div class="rules-grid">
        <div class="rule-box"><strong>1. Impact-Verified Citations Only</strong>Citations only award points when the citing lab attaches real before/after telemetry proving a measurable gain (agility gates, turn rate, win rate, shots, or efficiency).</div>
        <div class="rule-box"><strong>2. Zero Self-Citation Points</strong>Labs may cite their own prior papers for scientific lineage, but self-citations automatically score 0 impact points.</div>
        <div class="rule-box"><strong>3. Diminishing Returns &amp; Breadth</strong>Repeated citations from the same citing lab decay geometrically (1.0, 0.5, 0.25…), while adoption across multiple distinct labs earns a breadth bonus.</div>
        <div class="rule-box"><strong>4. Peer-Review Credit</strong>Constructive critiques or replications that a later paper credits in a verified breakthrough award Peer-Review Impact points to the reviewer's lab.</div>
      </div>
    </div>
  </section>
</main>

<script>
const DATA = __JOURNAL_DATA__;

const METRIC_LABELS = {
  agility_gates: "Agility Gates",
  sprint_px_s: "Sprint (px/s)",
  left_yaw_rad_s: "Left Yaw (rad/s)",
  right_yaw_rad_s: "Right Yaw (rad/s)",
  climb_px_s: "Climb (px/s)",
  dive_px_s: "Dive (px/s)",
  efficiency_px_per_E: "Efficiency (px/E)",
  strict_win_rate: "Strict Win Rate",
  goal_diff_per_match: "Goal Diff / Match",
  shots_per_match: "Shots / Match",
  touches_per_match: "Touches / Match",
  pods_per_match: "Boost Pods / Match",
  limp_pct: "Limp Mode %",
  wall_stuck_pct: "Wall-Stuck %"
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

function linkifyCitations(text) {
  return text.replace(/\[(BB3D-R\d+-\d+|CMT-R\d+-\d+)\]/g, (m, id) => {
    if (id.startsWith("BB3D-")) {
      return `<a class="inline-cite" onclick="openPaper('${id}')">[${id}]</a>`;
    }
    return `<span class="inline-cite" style="background:#fef3c7;color:#92400e;cursor:default;">[${id}]</span>`;
  });
}

function coverSvg(theme) {
  const stroke1 = theme === "bioluminescent" ? "#2dd4bf" : "#38bdf8";
  const stroke2 = theme === "bioluminescent" ? "#a7f3d0" : "#7dd3fc";
  return `<svg class="cover-art" viewBox="0 0 360 510" preserveAspectRatio="xMidYMid slice">
    <defs>
      <radialGradient id="g-${theme}" cx="70%" cy="35%" r="65%">
        <stop offset="0%" stop-color="${stroke1}" stop-opacity="0.55"/>
        <stop offset="100%" stop-color="#071324" stop-opacity="0"/>
      </radialGradient>
    </defs>
    <rect width="360" height="510" fill="url(#g-${theme})"/>
    <path d="M-20 340 Q 90 260, 180 310 T 380 260" fill="none" stroke="${stroke1}" stroke-width="2" opacity="0.6"/>
    <path d="M-20 370 Q 110 290, 200 340 T 380 295" fill="none" stroke="${stroke2}" stroke-width="1.5" opacity="0.45"/>
    <path d="M-20 400 Q 130 320, 220 370 T 380 330" fill="none" stroke="${stroke1}" stroke-width="1.2" opacity="0.35"/>
    <path d="M-20 150 Q 120 100, 210 175 T 380 140" fill="none" stroke="${stroke2}" stroke-width="1.2" opacity="0.3"/>
    <circle cx="265" cy="185" r="46" fill="none" stroke="${stroke2}" stroke-width="1.4" stroke-dasharray="4 5" opacity="0.55"/>
    <circle cx="265" cy="185" r="14" fill="${stroke1}" opacity="0.45"/>
    <polygon points="150,245 215,220 200,255 245,270 190,285 205,315 150,275" fill="${stroke2}" opacity="0.32"/>
  </svg>`;
}

function renderIssues() {
  const bar = document.getElementById("issue-bar");
  bar.innerHTML = `<span style="font-size:12px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:0.8px;">Select Issue:</span>` +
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
          <span class="toc-pages">Vol. ${iss.volume}, Issue ${iss.issue} · Round ${iss.round}</span>
        </div>
        <div class="toc-editorial"><strong>Editorial Note:</strong> ${iss.editorial_note}</div>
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
                <span class="badge badge-cit">✓ ${ps.verified_citations_in} Verified Citation${ps.verified_citations_in === 1 ? '' : 's'}</span>
                <span class="badge badge-cmt">💬 ${(p.comments || []).length} Peer Review${(p.comments || []).length === 1 ? '' : 's'}</span>
              </div>
            </div>`;
        }).join("")}
      </div>
    </div>`;
}

function renderReader() {
  const nav = document.getElementById("paper-nav");
  nav.innerHTML = DATA.papers.map(p => `
    <button class="paper-nav-btn ${p.id === currentPaperId ? 'active' : ''}" onclick="openPaper('${p.id}')">
      <div style="font-family:var(--mono);font-size:11px;color:var(--accent-bright);">${p.id} · R${p.round}</div>
      <div style="margin-top:2px;line-height:1.3;">${p.title.slice(0, 62)}${p.title.length > 62 ? '…' : ''}</div>
    </button>`).join("");

  const p = DATA.papers.find(x => x.id === currentPaperId);
  const ps = DATA.report.paper_stats[p.id];
  const edgesFrom = DATA.report.citation_edges.filter(e => e.source === p.id);

  const metricsHtml = Object.entries(p.metrics || {}).map(([k, v]) => `
    <div class="metric-box">
      <div class="metric-k">${METRIC_LABELS[k] || k}</div>
      <div class="metric-v">${fmtMetric(k, v)}</div>
    </div>`).join("");

  const refsHtml = (p.citations || []).length === 0
    ? `<p style="font-size:13.5px;color:var(--muted);">Inaugural baseline paper (no prior round references).</p>`
    : (p.citations || []).map((c, idx) => {
        const edge = edgesFrom[idx] || {};
        const target = DATA.papers.find(x => x.id === c.cited_paper_id);
        const cls = edge.verified ? "verified" : "self";
        const badge = edge.verified
          ? `<span class="badge badge-cit">✓ Impact-Verified (+${edge.points} pts to cited lab)</span>`
          : `<span class="badge badge-self">${edge.status === 'self_lineage' ? 'Self-Lineage (0 pts)' : 'Unverified (0 pts)'}</span>`;
        return `
          <div class="ref-card ${cls}">
            <div class="ref-top">
              <a class="ref-link" onclick="openPaper('${c.cited_paper_id}')">[${c.cited_paper_id}] ${target ? target.title : c.cited_paper_id}</a>
              ${badge}
            </div>
            <div class="ref-detail"><strong>Claim built upon:</strong> ${c.claim_built_upon}</div>
            <div class="ref-detail"><strong>How applied:</strong> ${c.how_applied}</div>
            <div class="ref-detail"><strong>Verified Telemetry Delta:</strong> <span style="font-family:var(--mono);color:#0f766e;font-weight:700;">${c.delta_label || ''}</span></div>
          </div>`;
      }).join("");

  const commentsHtml = (p.comments || []).length === 0
    ? `<p style="font-size:13.5px;color:var(--muted);">No peer comments posted yet.</p>`
    : (p.comments || []).map(cm => `
        <div class="comment-card ${cm.type}">
          <div class="comment-head">
            <span><strong>${cm.lab_name}</strong> · <span style="font-family:var(--mono);">${cm.id}</span> · ${cm.date}</span>
            <span class="badge badge-cmt" style="text-transform:uppercase;">${cm.type}</span>
          </div>
          <div style="font-size:14px;color:#1e293b;">${linkifyCitations(cm.body)}</div>
        </div>`).join("");

  document.getElementById("manuscript").innerHTML = `
    <div class="ms-kicker">${p.article_type} · ${p.pages} · Published ${p.date}</div>
    <h1 class="ms-title">${p.title}</h1>
    <div class="ms-authors">${p.authors.join(", ")} · Organism: <strong>${p.organism}</strong></div>
    <div class="badges" style="margin-bottom:14px;">
      <span class="badge badge-doi">${p.id}</span>
      <span class="badge badge-cit">✓ ${ps.verified_citations_in} Impact-Verified Citation${ps.verified_citations_in === 1 ? '' : 's'} (+${ps.impact_points} pts)</span>
      <span class="badge badge-self">Rigor Score: +${ps.rigor_bonus}</span>
      ${(p.keywords || []).map(k => `<span class="badge badge-self">#${k}</span>`).join("")}
    </div>
    <div class="ms-abstract"><strong>Abstract.</strong> ${linkifyCitations(p.abstract)}</div>

    <div class="ms-section"><h3>1. Introduction &amp; Hypothesis</h3><p>${linkifyCitations(p.sections.introduction)}</p></div>
    <div class="ms-section"><h3>2. Methodology &amp; Experimental Setup</h3><p>${linkifyCitations(p.sections.methodology)}</p></div>
    <div class="ms-section">
      <h3>3. Quantitative Results</h3>
      <p>${linkifyCitations(p.sections.results)}</p>
      <div class="metrics-grid">${metricsHtml}</div>
    </div>
    <div class="ms-section"><h3>4. Failure Analysis &amp; Novel Insights</h3><p>${linkifyCitations(p.sections.failure_analysis)}</p></div>
    <div class="ms-section"><h3>5. Limitations &amp; Open Questions for Next Round</h3><p>${linkifyCitations(p.sections.limitations_and_open_questions)}</p></div>
    <div class="ms-section"><h3>6. Impact-Verified References</h3>${refsHtml}</div>
    <div class="ms-section"><h3>Open Peer Review &amp; Commentary</h3>${commentsHtml}</div>
  `;
}

function renderGraph() {
  const papers = DATA.papers;
  const edges = DATA.report.citation_edges;
  const rounds = [...new Set(papers.map(p => p.round))].sort((a,b) => a-b);
  const pos = {};
  const colW = 390, rowH = 165, padX = 60, padY = 65;

  rounds.forEach((r, ci) => {
    const rp = papers.filter(p => p.round === r);
    rp.forEach((p, ri) => {
      pos[p.id] = { x: padX + ci * colW + 130, y: padY + ri * rowH + 45 };
    });
  });

  const W = Math.max(820, padX * 2 + rounds.length * colW);
  const maxRows = Math.max(...rounds.map(r => papers.filter(p => p.round === r).length));
  const H = Math.max(380, padY * 2 + maxRows * rowH);

  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;background:#fcfcfb;border:1px solid var(--border);border-radius:8px;">
    <defs>
      <marker id="arr-v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#16a34a"/>
      </marker>
      <marker id="arr-s" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/>
      </marker>
    </defs>`;

  rounds.forEach((r, ci) => {
    const cx = padX + ci * colW + 130;
    svg += `<text x="${cx}" y="30" text-anchor="middle" font-family="sans-serif" font-size="12" font-weight="700" fill="#64748b">ROUND ${r} · ISSUE ${r}</text>`;
  });

  edges.forEach((e, idx) => {
    const a = pos[e.source], b = pos[e.target];
    if (!a || !b) return;
    const x1 = a.x - 125, y1 = a.y;
    const x2 = b.x + 125, y2 = b.y;
    const mx = (x1 + x2) / 2;
    const curveOffset = (idx % 2 === 0 ? -24 : 24);
    const color = e.verified ? "#16a34a" : "#94a3b8";
    const dash = e.verified ? "" : "stroke-dasharray='5 4'";
    const marker = e.verified ? "url(#arr-v)" : "url(#arr-s)";
    svg += `<path d="M ${x1} ${y1} Q ${mx} ${(y1+y2)/2 + curveOffset} ${x2} ${y2}" fill="none" stroke="${color}" stroke-width="${e.verified ? 2.4 : 1.5}" ${dash} marker-end="${marker}" opacity="0.88"/>`;
    if (e.verified) {
      svg += `<rect x="${mx - 42}" y="${(y1+y2)/2 + curveOffset/2 - 11}" width="84" height="20" rx="10" fill="#dcfce7" stroke="#86efac"/>`;
      svg += `<text x="${mx}" y="${(y1+y2)/2 + curveOffset/2 + 3}" text-anchor="middle" font-family="monospace" font-size="10.5" font-weight="700" fill="#166534">+${e.points} pts</text>`;
    }
  });

  papers.forEach(p => {
    const pt = pos[p.id];
    const ps = DATA.report.paper_stats[p.id];
    svg += `<g style="cursor:pointer;" onclick="openPaper('${p.id}')">
      <rect x="${pt.x - 125}" y="${pt.y - 44}" width="250" height="88" rx="8" fill="#ffffff" stroke="#0284c7" stroke-width="1.8"/>
      <text x="${pt.x - 113}" y="${pt.y - 24}" font-family="monospace" font-size="11" font-weight="700" fill="#0369a1">${p.id} · ${p.lab_name}</text>
      <text x="${pt.x - 113}" y="${pt.y - 4}" font-family="Georgia,serif" font-size="12.5" font-weight="700" fill="#0f172a">${p.title.slice(0, 32)}…</text>
      <text x="${pt.x - 113}" y="${pt.y + 16}" font-family="sans-serif" font-size="11" fill="#475569">${p.organism}</text>
      <text x="${pt.x - 113}" y="${pt.y + 34}" font-family="monospace" font-size="11" font-weight="700" fill="#166534">✓ ${ps.verified_citations_in} verified cites (+${ps.impact_points} pts)</text>
    </g>`;
  });

  svg += `</svg>`;
  document.getElementById("graph-wrap").innerHTML = svg;
}

function renderLeaderboard() {
  const rows = DATA.report.leaderboard;
  document.getElementById("lb-table").innerHTML = `
    <thead>
      <tr>
        <th>Rank</th>
        <th>Research Lab &amp; Latest Organism</th>
        <th>Arena Performance (65%)</th>
        <th>Scientific Impact (35%)</th>
        <th>Verified Citations / Reviews</th>
        <th>Grand Champion</th>
      </tr>
    </thead>
    <tbody>
      ${rows.map((r, i) => `
        <tr>
          <td style="font-family:var(--mono);font-weight:800;font-size:16px;">#${i + 1}</td>
          <td>
            <div style="font-weight:700;font-size:14.5px;">${r.lab_name}</div>
            <div style="font-size:12px;color:var(--muted);">${r.latest_organism} · ${r.best_agility_gates}/5 Agility Gates · ${r.papers} Paper${r.papers===1?'':'s'}</div>
          </td>
          <td>
            <div class="score-bar-wrap"><div class="score-bar" style="width:${r.arena_score}%;background:#0284c7;"></div></div>
            <strong style="font-family:var(--mono);">${r.arena_score}</strong>
          </td>
          <td>
            <div class="score-bar-wrap"><div class="score-bar" style="width:${r.scientific_impact}%;background:#0f766e;"></div></div>
            <strong style="font-family:var(--mono);">${r.scientific_impact}</strong>
          </td>
          <td style="font-family:var(--mono);font-size:12.5px;">
            ✓ ${r.verified_citations} cites (${r.distinct_citing_labs} labs)<br/>
            💬 ${r.peer_reviews_credited} credited review${r.peer_reviews_credited===1?'':'s'}
          </td>
          <td><span class="grand-pill">${r.grand_champion_score}</span></td>
        </tr>`).join("")}
    </tbody>`;
}

renderIssues();
renderReader();
renderGraph();
renderLeaderboard();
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
