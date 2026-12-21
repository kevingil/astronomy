#!/usr/bin/env python3
"""Render the standalone 4-Tier TESS Scanning & Discovery Dashboard HTML from `runs/discovery_hub.db`.

Adheres strictly to semantic CSS theme variables (--background, --card, --card-border,
--foreground, --muted-foreground, --primary, --success, --warning, --error, --chart-1..6)
with >=12px text and responsive desktop/mobile layout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.hub import DiscoveryHub

DEFAULT_OUT = Path("/Users/kgil/.gemini/antigravity/brain/b97b63cd-d6ed-4d5d-92d5-e5289cb1787b/scanning_dashboard.html")

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TESS AstroLoop-SNKN v0.6 — Multi-Tier Live Discovery &amp; Context Hub</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-4 sm:p-6">
  <div class="max-w-7xl mx-auto space-y-5 min-w-0">

    <!-- Header -->
    <header class="flex flex-wrap items-start justify-between gap-4 pb-4 border-b border-[var(--card-border)]">
      <div class="space-y-1 min-w-0">
        <div class="flex flex-wrap items-center gap-2">
          <h1 class="text-xl sm:text-2xl font-semibold tracking-tight">TESS AstroLoop-SNKN v0.6 — Live Discovery Hub</h1>
          <span class="px-2.5 py-0.5 rounded-full text-xs font-medium border border-[var(--card-border)] bg-[var(--card)] text-[var(--primary)]">
            106k Base + Dual-Stream SNKN (MPS bf16)
          </span>
        </div>
        <p class="text-xs sm:text-sm text-[var(--muted-foreground)]">
          Full 3D off-nuclear AstroLoopCube (dual-track KN + slow-SN) + AstroLoop1D max across all 4 parallel discovery tiers &middot; SQLite WAL Context DB
        </p>
      </div>
      <div class="text-xs text-[var(--muted-foreground)] font-mono tabular-nums text-left sm:text-right">
        <div id="updated-ts">Updated: —</div>
        <div id="hw-line" class="mt-0.5 text-[var(--foreground)]">RAM: — &middot; MPS: — &middot; Rate: —</div>
      </div>
    </header>

    <!-- Top KPI Strip -->
    <section class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3" id="kpi-grid"></section>

    <!-- Phase 6 Full-FFI Sky-Volume & Live Known-SN Completeness Banner -->
    <section id="ffi-banner" class="hidden rounded-xl border border-[var(--card-border)] bg-[var(--card)] p-4 space-y-2"></section>

    <!-- 4-Tier Progress Cards -->
    <section class="space-y-2.5">
      <div class="flex items-center justify-between">
        <h2 class="text-sm font-semibold uppercase tracking-wider text-[var(--muted-foreground)]">4-Tier Parallel Search Progress</h2>
        <span class="text-xs text-[var(--muted-foreground)]">Weighted priority scheduler: T1 40% &middot; T2 30% &middot; T3 20% &middot; T4 10%</span>
      </div>
      <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3" id="tier-cards"></div>
    </section>

    <!-- All-Sky RA/Dec Map + Live Memory & Throughput Telemetry -->
    <section class="grid grid-cols-1 lg:grid-cols-3 gap-4">
      <div class="lg:col-span-2 rounded-xl border border-[var(--card-border)] bg-[var(--card)] p-4 space-y-3 min-w-0">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-semibold">All-Sky Target &amp; Detection Footprint (RA / Dec)</h2>
            <p class="text-xs text-[var(--muted-foreground)]">Equirectangular sky map &middot; Galactic plane &amp; ZTF-blind Dec &lt; -30&deg; boundary marked</p>
          </div>
          <div class="flex flex-wrap items-center gap-3 text-xs text-[var(--muted-foreground)]">
            <span class="flex items-center gap-1"><span class="inline-block w-2.5 h-2.5 rounded-full" style="background:var(--chart-1)"></span>T1 O4 GW</span>
            <span class="flex items-center gap-1"><span class="inline-block w-2.5 h-2.5 rounded-full" style="background:var(--chart-2)"></span>T2 South</span>
            <span class="flex items-center gap-1"><span class="inline-block w-2.5 h-2.5 rounded-full" style="background:var(--chart-3)"></span>T3 Deep</span>
            <span class="flex items-center gap-1"><span class="inline-block w-2.5 h-2.5 rounded-full" style="background:var(--chart-4)"></span>T4 Dusty</span>
            <span class="flex items-center gap-1"><span class="inline-block w-2.5 h-2.5 rounded-full" style="background:var(--chart-5)"></span>T5 Super-Stamp</span>
            <span class="flex items-center gap-1"><span class="inline-block w-2.5 h-2.5 rounded-full" style="background:var(--error)"></span>Novel</span>
          </div>
        </div>
        <div class="w-full overflow-x-auto">
          <svg id="sky-svg" viewBox="0 0 760 320" class="w-full h-auto min-w-[520px] block"></svg>
        </div>
      </div>

      <div class="rounded-xl border border-[var(--card-border)] bg-[var(--card)] p-4 space-y-3 min-w-0 flex flex-col justify-between">
        <div class="space-y-2">
          <h2 class="text-sm font-semibold">M5 Max Memory &amp; Throughput Guard</h2>
          <p class="text-xs text-[var(--muted-foreground)]">Single-MPS 40% cap &middot; Hard OOM abort &lt; 5.5 GB</p>
          <div id="mem-gauges" class="space-y-3 pt-1"></div>
        </div>
        <div class="pt-2 border-t border-[var(--card-border)]">
          <div class="text-xs font-medium text-[var(--muted-foreground)] mb-1.5">Available RAM (GB) &amp; Scan Rate</div>
          <svg id="tele-svg" viewBox="0 0 320 120" class="w-full h-auto block"></svg>
        </div>
      </div>
    </section>

    <!-- Candidate Triage Table -->
    <section class="rounded-xl border border-[var(--card-border)] bg-[var(--card)] p-4 space-y-3 min-w-0">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 class="text-sm font-semibold">Live Candidate Triage Queue</h2>
          <p class="text-xs text-[var(--muted-foreground)]">Auto-vetted with VeronAGN, Milliquas, exact-epoch SN, VSX, ALeRCE ZTF, BDA dipole &amp; focus checks</p>
        </div>
        <div class="flex flex-wrap items-center gap-2 text-xs">
          <select id="filter-tier" class="rounded-lg border border-[var(--card-border)] bg-[var(--background)] text-[var(--foreground)] px-2.5 py-1.5 text-xs">
            <option value="all">All Tiers</option>
            <option value="tier1_gw_o4">Tier 1: O4 GW</option>
            <option value="tier2_south_ztfblind">Tier 2: South ZTF-Blind</option>
            <option value="tier3_deep_100_200mpc">Tier 3: Deep 100-200 Mpc</option>
            <option value="tier4_dusty_lowb">Tier 4: Dusty Low-|b|</option>
            <option value="tier5_untargeted_superstamp">Tier 5: Phase 3 Super-Stamp</option>
          </select>
          <select id="filter-disp" class="rounded-lg border border-[var(--card-border)] bg-[var(--background)] text-[var(--foreground)] px-2.5 py-1.5 text-xs">
            <option value="non_rejected" selected>Real &amp; Novel (Hide Rejected)</option>
            <option value="novel">Novel Candidates Only</option>
            <option value="known">Known Astrop (SN / AGN / Var)</option>
            <option value="rejected">Rejected / Instrumental</option>
            <option value="all">All Dispositions</option>
          </select>
          <input id="filter-q" type="text" placeholder="Search cube / GW / catalog..." class="rounded-lg border border-[var(--card-border)] bg-[var(--background)] text-[var(--foreground)] placeholder:text-[var(--placeholder)] px-2.5 py-1.5 text-xs w-48" />
        </div>
      </div>
      <div class="overflow-x-auto">
        <table class="w-full text-left border-collapse text-xs">
          <thead>
            <tr class="border-b border-[var(--card-border)] text-[var(--muted-foreground)]">
              <th class="py-2 pr-3 font-medium">Target / Tier</th>
              <th class="py-2 pr-3 font-medium">Sec &middot; dL</th>
              <th class="py-2 pr-3 font-medium">1D / 3D / Unif</th>
              <th class="py-2 pr-3 font-medium">Offset &middot; Track</th>
              <th class="py-2 pr-3 font-medium">Mag &middot; Dur</th>
              <th class="py-2 pr-3 font-medium">BDA SNR &middot; Dip</th>
              <th class="py-2 pr-3 font-medium">Disposition &amp; Cross-Match</th>
            </tr>
          </thead>
          <tbody id="cand-tbody" class="divide-y divide-[var(--card-border)] font-mono tabular-nums"></tbody>
        </table>
      </div>
    </section>

    <!-- Continuous Next-Gen Model Reflection Log -->
    <section class="rounded-xl border border-[var(--card-border)] bg-[var(--card)] p-4 space-y-3 min-w-0">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 class="text-sm font-semibold">Continuous Next-Gen Model &amp; Pipeline Reflections</h2>
          <p class="text-xs text-[var(--muted-foreground)]">Active open failure modes &amp; research items (resolved fixes preserved under Archived)</p>
        </div>
        <div class="flex flex-wrap items-center gap-2">
          <select id="filter-ref-status" aria-label="Filter reflections by status" class="text-xs rounded-lg border border-[var(--card-border)] bg-[var(--background)] px-2.5 py-1.5 text-[var(--foreground)]">
            <option value="open" selected>Active (Open)</option>
            <option value="archived">Archived (Resolved)</option>
            <option value="all">All Reflections</option>
          </select>
          <span id="ref-count" class="text-xs font-mono text-[var(--muted-foreground)]">0 entries</span>
        </div>
      </div>
      <div id="ref-list" class="grid grid-cols-1 md:grid-cols-2 gap-3"></div>
    </section>

  </div>

  <script>
    const DATA = __DATA_JSON__;

    const TIER_META = {
      tier1_gw_o4: { label: "Tier 1: O4 GW Kilonovae", short: "T1 GW", color: "var(--chart-1)", desc: "LVK O4 BNS/NSBH/MassGap 90% skymap hosts" },
      tier2_south_ztfblind: { label: "Tier 2: South ZTF-Blind", short: "T2 South", color: "var(--chart-2)", desc: "Dec < -30 deg, 10-120 Mpc, full 3D off-nuclear" },
      tier3_deep_100_200mpc: { label: "Tier 3: Deep 100-200 Mpc", short: "T3 Deep", color: "var(--chart-3)", desc: "8x cosmic volume shell, Cycles 5-8" },
      tier4_dusty_lowb: { label: "Tier 4: Dusty Low-|b|", short: "T4 Dusty", color: "var(--chart-4)", desc: "5 <= |b| < 15 deg, TESS red-optical cuts dust" },
      tier5_untargeted_superstamp: { label: "Tier 5: Phase 3 Super-Stamp", short: "T5 P3", color: "var(--chart-5)", desc: "Untargeted multi-tile FFIs (all hosts + orphans, ZTF-blind)" }
    };

    function esc(s) {
      return String(s == null ? "" : s)
        .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
    }

    function renderKPIs() {
      const tiers = DATA.tiers || [];
      const tot = tiers.reduce((a, t) => a + (t.total || 0), 0);
      const done = tiers.reduce((a, t) => a + (t.done || 0), 0);
      const errs = tiers.reduce((a, t) => a + (t.errors || 0), 0);
      const proc = done + errs;
      const trig = tiers.reduce((a, t) => a + (t.triggers || 0), 0);
      const novel = tiers.reduce((a, t) => a + (t.novel || 0), 0);
      const agn = tiers.reduce((a, t) => a + (t.known_agn || 0), 0);
      const sn = tiers.reduce((a, t) => a + (t.known_sn || 0), 0);
      const pct = tot > 0 ? Math.min(100, (100 * proc) / tot).toFixed(1) : "0.0";

      document.getElementById("updated-ts").textContent = "Snapshot UTC: " + (DATA.generated_utc || "—");
      const lastT = (DATA.telemetry && DATA.telemetry.length) ? DATA.telemetry[DATA.telemetry.length - 1] : null;
      if (lastT) {
        document.getElementById("hw-line").textContent =
          `RAM free: ${lastT.ram_avail_gb.toFixed(1)} GB · MPS: ${lastT.mps_drv_gb.toFixed(2)} GB · ${lastT.gal_per_sec.toFixed(2)} gal/s`;
      }

      const allRefs = DATA.reflections || [];
      const openRefs = allRefs.filter(r => (r.status || "open") === "open").length;
      const archRefs = allRefs.length - openRefs;
      const kpis = [
        { label: "Targets Processed", val: `${pct}%`, sub: `${done.toLocaleString()} scored · ${errs.toLocaleString()} off-chip`, accent: "var(--primary)" },
        { label: "Novel Candidates", val: novel.toLocaleString(), sub: "Awaiting deep vet", accent: novel > 0 ? "var(--error)" : "var(--success)" },
        { label: "Total Triggers", val: trig.toLocaleString(), sub: done > 0 ? `${(100 * trig / done).toFixed(2)}% raw rate` : "Unified 1D+3D", accent: "var(--chart-1)" },
        { label: "Known AGN / Sy", val: agn.toLocaleString(), sub: "VeronAGN + Milliquas", accent: "var(--warning)" },
        { label: "Known SNe (Epoch)", val: sn.toLocaleString(), sub: "Blind rediscoveries", accent: "var(--chart-2)" },
        { label: "Open Reflections", val: String(openRefs), sub: `${archRefs} resolved archived`, accent: "var(--chart-5)" }
      ];

      document.getElementById("kpi-grid").innerHTML = kpis.map(k => `
        <div class="rounded-xl border border-[var(--card-border)] bg-[var(--card)] p-3.5 min-w-0">
          <div class="text-xs text-[var(--muted-foreground)] truncate">${esc(k.label)}</div>
          <div class="text-lg sm:text-xl font-semibold font-mono tabular-nums mt-1" style="color:${k.accent}">${esc(k.val)}</div>
          <div class="text-xs text-[var(--muted-foreground)] mt-0.5 truncate">${esc(k.sub)}</div>
        </div>
      `).join("");
    }

    function renderTiers() {
      const tiers = DATA.tiers || [];
      const el = document.getElementById("tier-cards");
      if (!tiers.length) {
        el.innerHTML = `<div class="col-span-full text-xs text-[var(--muted-foreground)] p-4 rounded-xl border border-[var(--card-border)] bg-[var(--card)]">No tiers initialized yet.</div>`;
        return;
      }
      el.innerHTML = tiers.map(t => {
        const m = TIER_META[t.tier] || { label: t.tier, short: t.tier, color: "var(--primary)", desc: "" };
        const proc = (t.done || 0) + (t.errors || 0);
        const pct = t.total > 0 ? Math.min(100, (100 * proc) / t.total) : 0;
        return `
          <div class="rounded-xl border border-[var(--card-border)] bg-[var(--card)] p-4 space-y-2.5 min-w-0">
            <div class="flex items-start justify-between gap-2">
              <div class="min-w-0">
                <div class="text-sm font-semibold truncate">${esc(m.label)}</div>
                <div class="text-xs text-[var(--muted-foreground)] truncate">${esc(m.desc)}</div>
              </div>
              <span class="text-xs font-mono tabular-nums font-semibold shrink-0" style="color:${m.color}">${pct.toFixed(1)}%</span>
            </div>
            <div class="w-full h-2 rounded-full bg-[var(--background)] overflow-hidden border border-[var(--card-border)]">
              <div class="h-full rounded-full transition-all" style="width:${pct.toFixed(1)}%; background:${m.color}"></div>
            </div>
            <div class="flex items-center justify-between text-xs font-mono tabular-nums text-[var(--muted-foreground)]">
              <span>${(t.done || 0).toLocaleString()} scored · ${(t.errors || 0).toLocaleString()} off</span>
              <span>S${t.min_sec || "—"}–S${t.max_sec || "—"}</span>
            </div>
            <div class="grid grid-cols-3 gap-1.5 pt-1.5 border-t border-[var(--card-border)] text-xs font-mono tabular-nums">
              <div><span class="text-[var(--muted-foreground)]">Nov:</span> <strong style="color:${(t.novel || 0) > 0 ? 'var(--error)' : 'var(--foreground)'}">${t.novel || 0}</strong></div>
              <div><span class="text-[var(--muted-foreground)]">AGN:</span> ${t.known_agn || 0}</div>
              <div><span class="text-[var(--muted-foreground)]">Rej:</span> ${t.rejected || 0}</div>
            </div>
          </div>
        `;
      }).join("");
    }

    function renderSkyMap() {
      const svg = document.getElementById("sky-svg");
      const W = 760, H = 320, padL = 44, padR = 16, padT = 16, padB = 30;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      const xOf = ra => padL + ((360 - ((ra % 360 + 360) % 360)) / 360) * plotW;
      const yOf = dec => padT + ((90 - dec) / 180) * plotH;

      let out = [];
      // Grid lines
      for (const dec of [-60, -30, 0, 30, 60]) {
        const y = yOf(dec);
        const isZtf = dec === -30;
        out.push(`<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${isZtf ? 'var(--chart-2)' : 'var(--card-border)'}" stroke-dasharray="${isZtf ? '5,4' : '2,3'}" stroke-width="${isZtf ? 1.3 : 1}" opacity="${isZtf ? 0.85 : 0.7}"/>`);
        out.push(`<text x="${padL - 6}" y="${y + 4}" text-anchor="end" font-size="12" fill="var(--muted-foreground)">${dec}&deg;</text>`);
      }
      out.push(`<text x="${W - padR - 4}" y="${yOf(-30) - 5}" text-anchor="end" font-size="12" fill="var(--chart-2)">ZTF Blind Boundary (-30&deg;)</text>`);
      for (const ra of [0, 60, 120, 180, 240, 300, 360]) {
        const x = padL + ((360 - ra) / 360) * plotW;
        out.push(`<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="var(--card-border)" stroke-dasharray="2,3" opacity="0.6"/>`);
        out.push(`<text x="${x}" y="${H - 8}" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">${ra}&deg;</text>`);
      }
      out.push(`<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="none" stroke="var(--card-border)"/>`);

      // Pending + Done sky points
      const pts = DATA.sky_points || [];
      for (const p of pts) {
        const m = TIER_META[p.tier] || { color: "var(--muted-foreground)" };
        const x = xOf(p.ra).toFixed(1), y = yOf(p.dec).toFixed(1);
        const isDone = p.status === "done";
        out.push(`<circle cx="${x}" cy="${y}" r="${isDone ? 2.4 : 1.5}" fill="${m.color}" opacity="${isDone ? 0.82 : 0.25}"><title>${esc(p.cube_id)} (${esc(p.status)}) RA=${p.ra.toFixed(2)} Dec=${p.dec.toFixed(2)}</title></circle>`);
      }

      // Overlay detections prominently
      for (const d of (DATA.detections || [])) {
        const x = xOf(d.ra).toFixed(1), y = yOf(d.dec).toFixed(1);
        const col = d.is_novel ? "var(--error)" : (String(d.disposition || "").startsWith("KNOWN") ? "var(--warning)" : "var(--muted-foreground)");
        const r = d.is_novel ? 5.5 : 3.5;
        out.push(`<circle cx="${x}" cy="${y}" r="${r}" fill="${col}" stroke="var(--background)" stroke-width="1.2"><title>${esc(d.cube_id)} | Unif=${d.unified_score} | ${esc(d.disposition)}</title></circle>`);
      }

      svg.innerHTML = out.join("");
    }

    function renderTelemetry() {
      const tele = DATA.telemetry || [];
      const last = tele.length ? tele[tele.length - 1] : { ram_avail_gb: 48.0, mps_drv_gb: 0.0, gal_per_sec: 0.0 };
      const ramPct = Math.min(100, Math.max(0, (last.ram_avail_gb / 64.0) * 100));
      const mpsPct = Math.min(100, Math.max(0, (last.mps_drv_gb / 25.6) * 100));
      const ramCol = last.ram_avail_gb < 12 ? "var(--error)" : (last.ram_avail_gb < 20 ? "var(--warning)" : "var(--success)");

      document.getElementById("mem-gauges").innerHTML = `
        <div class="space-y-1">
          <div class="flex justify-between text-xs font-mono">
            <span class="text-[var(--muted-foreground)]">Available Unified RAM</span>
            <span style="color:${ramCol}">${last.ram_avail_gb.toFixed(1)} / 64 GB</span>
          </div>
          <div class="w-full h-2.5 rounded-full bg-[var(--background)] border border-[var(--card-border)] overflow-hidden">
            <div class="h-full rounded-full" style="width:${ramPct.toFixed(1)}%; background:${ramCol}"></div>
          </div>
        </div>
        <div class="space-y-1">
          <div class="flex justify-between text-xs font-mono">
            <span class="text-[var(--muted-foreground)]">Single-MPS Driver Allocation</span>
            <span>${last.mps_drv_gb.toFixed(2)} / 25.6 GB cap</span>
          </div>
          <div class="w-full h-2.5 rounded-full bg-[var(--background)] border border-[var(--card-border)] overflow-hidden">
            <div class="h-full rounded-full" style="width:${mpsPct.toFixed(1)}%; background:var(--chart-1)"></div>
          </div>
        </div>
        <div class="flex justify-between text-xs font-mono pt-1">
          <span class="text-[var(--muted-foreground)]">Throughput (Full 1D+3D)</span>
          <span class="font-semibold text-[var(--primary)]">${last.gal_per_sec.toFixed(2)} gal/s</span>
        </div>
      `;

      const svg = document.getElementById("tele-svg");
      const W = 320, H = 120, pL = 32, pR = 10, pT = 10, pB = 22;
      if (tele.length < 2) {
        svg.innerHTML = `<text x="${W/2}" y="${H/2}" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">Collecting telemetry samples...</text>`;
        return;
      }
      const xS = i => pL + (i / (tele.length - 1)) * (W - pL - pR);
      const yRam = v => pT + ((64 - Math.min(64, Math.max(0, v))) / 64) * (H - pT - pB);
      const pts = tele.map((t, i) => `${xS(i).toFixed(1)},${yRam(t.ram_avail_gb).toFixed(1)}`).join(" ");
      const ySafe = yRam(10.0).toFixed(1);
      svg.innerHTML = `
        <line x1="${pL}" y1="${ySafe}" x2="${W - pR}" y2="${ySafe}" stroke="var(--error)" stroke-dasharray="4,3" opacity="0.6"/>
        <text x="${pL - 4}" y="${yRam(64) + 10}" text-anchor="end" font-size="12" fill="var(--muted-foreground)">64</text>
        <text x="${pL - 4}" y="${yRam(32) + 4}" text-anchor="end" font-size="12" fill="var(--muted-foreground)">32</text>
        <text x="${pL - 4}" y="${yRam(10) + 4}" text-anchor="end" font-size="12" fill="var(--error)">10</text>
        <polyline fill="none" stroke="var(--success)" stroke-width="2" points="${pts}"/>
        <text x="${W/2}" y="${H - 4}" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">Recent ${tele.length} checkpoints</text>
      `;
    }

    function renderCandidates() {
      const tierF = document.getElementById("filter-tier").value;
      const dispF = document.getElementById("filter-disp").value;
      const q = document.getElementById("filter-q").value.trim().toLowerCase();
      const rows = (DATA.detections || []).filter(d => {
        if (tierF !== "all" && d.tier !== tierF) return false;
        const dp = String(d.disposition || "");
        const isRej = dp.startsWith("REJECTED") || dp === "VETTED_INSTRUMENTAL";
        const isKnown = dp.startsWith("KNOWN") || dp.startsWith("VETTED_KNOWN") || dp === "VETTED_VAR_STAR" || dp === "VETTED_FOREGROUND_STAR";
        if (dispF === "non_rejected" && isRej) return false;
        if (dispF === "novel" && !d.is_novel) return false;
        if (dispF === "known" && !isKnown) return false;
        if (dispF === "rejected" && !isRej) return false;
        if (q) {
          const hay = `${d.cube_id} ${d.gw_event} ${d.disposition} ${d.catalog_matches} ${d.ztf_summary} ${d.track}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });

      const tbody = document.getElementById("cand-tbody");
      if (!rows.length) {
        tbody.innerHTML = `<tr><td colspan="7" class="py-6 text-center font-sans text-xs text-[var(--muted-foreground)]">No triggers matching current filters yet — scanning in progress.</td></tr>`;
        return;
      }
      tbody.innerHTML = rows.slice(0, 120).map(d => {
        const m = TIER_META[d.tier] || { short: d.tier, color: "var(--primary)" };
        const dp = String(d.disposition || "");
        let badgeCol = "var(--muted-foreground)";
        if (d.is_novel || dp === "VETTED_REAL_CANDIDATE") badgeCol = "var(--error)";
        else if (dp.startsWith("KNOWN_SN") || dp === "VETTED_KNOWN_SN") badgeCol = "var(--success)";
        else if (dp.startsWith("KNOWN") || dp.startsWith("VETTED_KNOWN") || dp === "VETTED_VAR_STAR") badgeCol = "var(--warning)";

        return `
          <tr class="hover:bg-[var(--background)]/50">
            <td class="py-2.5 pr-3">
              <div class="font-semibold text-[var(--foreground)]">${esc(d.cube_id)}</div>
              <div class="flex items-center gap-1.5 mt-0.5 font-sans">
                <span class="px-1.5 py-0.2 rounded text-xs" style="color:${m.color}">${esc(m.short)}</span>
                ${d.gw_event ? `<span class="text-xs text-[var(--primary)]">${esc(d.gw_event)}</span>` : ""}
              </div>
            </td>
            <td class="py-2.5 pr-3">
              <div>S${d.sector}</div>
              <div class="text-[var(--muted-foreground)]">${d.dL_mpc != null ? d.dL_mpc.toFixed(0) + ' Mpc' : '—'}</div>
            </td>
            <td class="py-2.5 pr-3">
              <div><strong class="text-[var(--foreground)]">${Number(d.unified_score || 0).toFixed(2)}</strong></div>
              <div class="text-[var(--muted-foreground)]">1D:${Number(d.score_1d || 0).toFixed(1)} 3D:${Number(d.score_3d || 0).toFixed(1)}</div>
            </td>
            <td class="py-2.5 pr-3">
              <div>${Number(d.offset_arcsec || 0).toFixed(0)}&Prime;</div>
              <div class="text-[var(--muted-foreground)]">${esc(d.track)}</div>
            </td>
            <td class="py-2.5 pr-3">
              <div>T~${Number(d.peak_mag || 99).toFixed(1)}</div>
              <div class="text-[var(--muted-foreground)]">${Number(d.duration_days || 0).toFixed(1)}d</div>
            </td>
            <td class="py-2.5 pr-3">
              <div>SNR ${Number(d.bda_snr || 0).toFixed(1)}</div>
              <div class="text-[var(--muted-foreground)]">dip ${Number(d.dipole_ratio || 0).toFixed(2)}</div>
            </td>
            <td class="py-2.5 pr-3 font-sans max-w-xs">
              <div class="font-semibold" style="color:${badgeCol}">${esc(dp)}</div>
              ${d.catalog_matches ? `<div class="text-xs text-[var(--muted-foreground)] truncate" title="${esc(d.catalog_matches)}">${esc(d.catalog_matches)}</div>` : ""}
              ${d.ztf_summary ? `<div class="text-xs text-[var(--primary)] truncate" title="${esc(d.ztf_summary)}">ZTF: ${esc(d.ztf_summary)}</div>` : ""}
            </td>
          </tr>
        `;
      }).join("");
    }

    function renderReflections() {
      const allRefs = DATA.reflections || [];
      const fStatus = document.getElementById("filter-ref-status").value;
      const openN = allRefs.filter(r => (r.status || "open") === "open").length;
      const archN = allRefs.length - openN;
      const refs = allRefs.filter(r => {
        const st = r.status || "open";
        if (fStatus === "open") return st === "open";
        if (fStatus === "archived") return st === "archived";
        return true;
      });
      document.getElementById("ref-count").textContent = `${openN} active · ${archN} archived`;
      const el = document.getElementById("ref-list");
      if (!refs.length) {
        el.innerHTML = `<div class="text-xs text-[var(--muted-foreground)]">No ${fStatus === "open" ? "active" : fStatus} reflections.</div>`;
        return;
      }
      el.innerHTML = refs.map(r => {
        const isArch = (r.status || "open") === "archived";
        return `
        <div class="rounded-lg border border-[var(--card-border)] bg-[var(--background)] p-3 space-y-1.5 ${isArch ? 'opacity-80' : ''}">
          <div class="flex items-center justify-between gap-2">
            <div class="flex items-center gap-2 min-w-0">
              <span class="text-xs font-mono font-semibold truncate" style="color:${isArch ? 'var(--muted-foreground)' : 'var(--primary)'}">${esc(r.category)}</span>
              ${isArch ? `<span class="text-xs font-mono px-1.5 py-0.5 rounded bg-[var(--card)] border border-[var(--card-border)] text-[var(--success)] shrink-0">Resolved</span>` : ""}
            </div>
            <span class="text-xs font-mono text-[var(--muted-foreground)] shrink-0">&times;${r.occurrences || 1} &middot; ${esc(r.tier)}</span>
          </div>
          <div class="text-xs text-[var(--foreground)]">${esc(r.observation)}</div>
          <div class="text-xs text-[var(--muted-foreground)]"><strong class="text-[var(--success)]">${isArch ? 'Implemented fix:' : 'Next-gen fix:'}</strong> ${esc(r.proposed_fix)}</div>
        </div>
      `;
      }).join("");
    }

    document.getElementById("filter-tier").addEventListener("change", renderCandidates);
    document.getElementById("filter-disp").addEventListener("change", renderCandidates);
    document.getElementById("filter-q").addEventListener("input", renderCandidates);
    document.getElementById("filter-ref-status").addEventListener("change", renderReflections);

    function renderFFIBanner() {
      const f = DATA.ffi_phase6;
      const el = document.getElementById("ffi-banner");
      if (!f || !f.ccds_done) return;
      el.classList.remove("hidden");
      const tot = f.known_sn_total || 0;
      const pct = (n) => tot > 0 ? `${Math.round(100*n/tot)}%` : "—";
      el.innerHTML = `
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div class="flex items-center gap-2">
            <span class="px-2 py-0.5 rounded-full text-xs font-mono font-semibold bg-[var(--background)] border border-[var(--card-border)] text-[var(--success)]">PHASE 6 FULL-FFI ACTIVE</span>
            <h2 class="text-sm font-semibold">AWS S3 Bulk Full-CCD Two-Stage Engine (144 deg&sup2;/CCD &middot; 16-Core CPU DIA + MPS v0.7.2)</h2>
          </div>
          <span class="text-xs font-mono text-[var(--muted-foreground)]">Latest CCD: ${esc(f.last_ccd || "—")} &middot; Harvested missed SNe: ${f.harvested_missed || 0}</span>
        </div>
        <div class="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs font-mono">
          <div class="rounded-lg bg-[var(--background)] border border-[var(--card-border)] p-2.5"><div class="text-[var(--muted-foreground)]">Full-FFI Sky Area</div><div class="text-base font-semibold text-[var(--primary)]">${Number(f.area_deg2 || 0).toLocaleString()} deg&sup2;-sec</div><div class="text-[var(--muted-foreground)]">${f.ccds_done} CCDs done</div></div>
          <div class="rounded-lg bg-[var(--background)] border border-[var(--card-border)] p-2.5"><div class="text-[var(--muted-foreground)]">Live Throughput</div><div class="text-base font-semibold text-[var(--success)]">${Number(f.deg2_per_hour || 0).toLocaleString()} deg&sup2;/hr</div><div class="text-[var(--muted-foreground)]">~${f.deg2_per_hour > 0 ? Math.round(2304/f.deg2_per_hour*60) : '—'}m / full sector</div></div>
          <div class="rounded-lg bg-[var(--background)] border border-[var(--card-border)] p-2.5"><div class="text-[var(--muted-foreground)]">Known SN Stage-1 DIA</div><div class="text-base font-semibold">${f.known_sn_s1 || 0}/${tot} (${pct(f.known_sn_s1||0)})</div><div class="text-[var(--muted-foreground)]">16-core physics filter</div></div>
          <div class="rounded-lg bg-[var(--background)] border border-[var(--card-border)] p-2.5"><div class="text-[var(--muted-foreground)]">Known SN v0.7.2 + E2E</div><div class="text-base font-semibold text-[var(--warning)]">S2 ${f.known_sn_s2 || 0}/${tot} &middot; E2E ${f.known_sn_e2e || 0}/${tot}</div><div class="text-[var(--muted-foreground)]">Target: ~95–100%</div></div>
          <div class="rounded-lg bg-[var(--background)] border border-[var(--card-border)] p-2.5"><div class="text-[var(--muted-foreground)]">Full-FFI Novel Triggers</div><div class="text-base font-semibold text-[var(--error)]">${f.novels || 0}</div><div class="text-[var(--muted-foreground)]">Hardened vetter live</div></div>
        </div>
      `;
    }

    renderKPIs();
    renderFFIBanner();
    renderTiers();
    renderSkyMap();
    renderTelemetry();
    renderCandidates();
    renderReflections();
  </script>
</body>
</html>
"""


def render_dashboard(db_path: Path, out_html: Path) -> Path:
    hub = DiscoveryHub(db_path)
    summary = hub.get_summary()
    hub.close()
    # Attach Phase 6 Full-FFI live state & cumulative Known-SN Completeness metrics if present
    ffi_info: dict = {}
    ffi_db = ROOT / "runs" / "ffi_coordinator.db"
    if ffi_db.exists():
        try:
            import sqlite3
            c = sqlite3.connect(str(ffi_db), timeout=5.0)
            row = c.execute(
                "SELECT COUNT(*), COALESCE(SUM(novels),0), COALESCE(SUM(known_sn_total),0), "
                "COALESCE(SUM(known_sn_s1),0), COALESCE(SUM(known_sn_s2),0), COALESCE(SUM(known_sn_e2e),0) "
                "FROM ccd_jobs WHERE status='done'"
            ).fetchone()
            last_r = c.execute("SELECT job_id FROM ccd_jobs WHERE status='done' ORDER BY updated_utc DESC LIMIT 1").fetchone()
            c.close()
            if row and row[0] > 0:
                ffi_info = {
                    "ccds_done": int(row[0]),
                    "area_deg2": round(float(row[0]) * 144.0, 1),
                    "novels": int(row[1]),
                    "known_sn_total": int(row[2]),
                    "known_sn_s1": int(row[3]),
                    "known_sn_s2": int(row[4]),
                    "known_sn_e2e": int(row[5]),
                    "last_ccd": str(last_r[0]) if last_r else "",
                }
        except Exception:
            pass
    st_p = ROOT / "runs" / "ffi_worker_state.json"
    if st_p.exists():
        try:
            st_j = json.loads(st_p.read_text())
            ffi_info["deg2_per_hour"] = float(st_j.get("deg2_per_hour", 0.0))
        except Exception:
            pass
    harv_dir = ROOT / "data" / "auto_harvest_missed_sne"
    if harv_dir.exists():
        ffi_info["harvested_missed"] = len(list(harv_dir.glob("*.npz")))
    if ffi_info:
        summary["ffi_phase6"] = ffi_info
    payload = json.dumps(summary, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__DATA_JSON__", payload)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_html.with_suffix(".html.tmp")
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(out_html)
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 4-Tier TESS Scanning & Discovery Dashboard HTML.")
    ap.add_argument("--db", type=Path, default=ROOT / "runs" / "discovery_hub.db")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    out = render_dashboard(args.db, args.out)
    print(f"Rendered scanning dashboard -> {out}", flush=True)


if __name__ == "__main__":
    main()
