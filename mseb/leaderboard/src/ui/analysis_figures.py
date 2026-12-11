# Copyright 2026 The MSEB Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Interactive language-group charts for the leaderboard Analysis view.

* Radar and grouped-bar charts are Plotly figures rendered by ``gr.Plot`` (the
  Gradio frontend bundles Plotly.js, so no Python plotly package is needed):
  hover for per-group values, click legend entries to hide or isolate models.
* The per-group bar chart for one model is a self-contained HTML/SVG app in a
  sandboxed iframe: pick a model, switch between a linear and a magnified
  scale, and click a group to list its locales across all selected models.

All values come from the result JSONL records via ``src.data.analysis``. Text
describes what is plotted and draws no conclusions.
"""

from __future__ import annotations

import html
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

from gradio.components.plot import PlotData
from src.data import analysis

MODEL_PALETTE = (
    "#2563eb",
    "#0d9488",
    "#ea580c",
    "#8b5cf6",
    "#db2777",
    "#0284c7",
    "#d97706",
    "#16a34a",
    "#e11d48",
    "#6366f1",
)
GROUP_PALETTE = {
    "Germanic": "#2563eb",
    "Indo-Aryan": "#0d9488",
    "Afro-Asiatic (Arabic)": "#ea580c",
    "Dravidian": "#8b5cf6",
    "Romance": "#db2777",
    "Slavic": "#0284c7",
    "Uralic": "#d97706",
    "Japonic": "#16a34a",
    "Koreanic": "#e11d48",
    "Austronesian": "#6366f1",
    "Austroasiatic": "#0891b2",
    "Niger-Congo": "#65a30d",
    "Turkic": "#9333ea",
}
_SHORT_GROUP = {"Afro-Asiatic (Arabic)": "Arabic"}
# Error rates above this are capped in the per-group bar chart.
# Cap for plotted values so one runaway error rate cannot flatten the chart.
_MAX_BAR_VALUE = 1000.0


def color_map(entry_ids: Sequence[str]) -> Dict[str, str]:
  return {
      e: MODEL_PALETTE[i % len(MODEL_PALETTE)] for i, e in enumerate(entry_ids)
  }


def short_group(group: str) -> str:
  return _SHORT_GROUP.get(group, group)


def _rgba(hex_color: str, alpha: float) -> str:
  h = hex_color.lstrip("#")
  r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
  return f"rgba({r},{g},{b},{alpha})"


def _clean_json(value: Any) -> Any:
  if isinstance(value, float):
    return value if math.isfinite(value) else None
  if isinstance(value, Mapping):
    return {str(k): _clean_json(v) for k, v in value.items()}
  if isinstance(value, (list, tuple)):
    return [_clean_json(v) for v in value]
  return value


def to_plot_data(figure: Mapping[str, Any]) -> PlotData:
  """Wraps a Plotly figure dict for ``gr.Plot`` without the plotly package."""
  return PlotData(
      type="plotly",
      plot=json.dumps(
          _clean_json(figure), allow_nan=False, separators=(",", ":")
      ),
  )


def _base_layout(height: int, margin: Dict[str, int]) -> Dict[str, Any]:
  return {
      "height": height,
      "autosize": True,
      "margin": margin,
      "paper_bgcolor": "rgba(0,0,0,0)",
      "plot_bgcolor": "rgba(0,0,0,0)",
      "font": {
          "family": "Inter, ui-sans-serif, system-ui, sans-serif",
          "size": 12,
          "color": "#64748b",
      },
      "showlegend": True,
      "legend": {
          "orientation": "h",
          "yanchor": "bottom",
          "y": 1.04,
          "xanchor": "left",
          "x": 0.0,
          "bgcolor": "rgba(0,0,0,0)",
      },
      "hoverlabel": {"namelength": -1},
  }


def empty_figure(message: str, height: int = 360) -> PlotData:
  """Returns an empty Plotly figure with a centered message."""
  layout = _base_layout(height, {"l": 24, "r": 24, "t": 24, "b": 24})
  layout.update({
      "showlegend": False,
      "xaxis": {"visible": False},
      "yaxis": {"visible": False},
      "annotations": [{
          "text": message,
          "x": 0.5,
          "y": 0.5,
          "xref": "paper",
          "yref": "paper",
          "showarrow": False,
          "font": {"size": 13},
      }],
  })
  return to_plot_data({"data": [], "layout": layout})


def _fmt(val: float, profile: analysis.LanguageProfile) -> str:
  return f"{val:.1f}{'%' if profile.percent else ''}"


def _cell_hover(
    name: str,
    group: str,
    score: analysis.GroupScore,
    profile: analysis.LanguageProfile,
) -> str:
  """Returns Plotly hover text for one model/group cell."""
  best = min(score.locales, key=lambda s: s.value)
  worst = max(score.locales, key=lambda s: s.value)
  if not profile.lower_is_better:
    best, worst = worst, best
  total = profile.group_locale_counts.get(group, len(score.locales))
  norm = analysis.normalized_score(score.mean, profile.lower_is_better)
  return (
      f"<b>{html.escape(name)}</b><br>{html.escape(group)}<br>"
      f"Mean {html.escape(profile.metric)}: {_fmt(score.mean, profile)}<br>"
      f"Normalized: {norm:.1f} / 100<br>"
      f"Locales: {len(score.locales)}/{total}<br>"
      f"Best: {html.escape(best.lang_name)} ({_fmt(best.value, profile)})<br>"
      f"Worst: {html.escape(worst.lang_name)} ({_fmt(worst.value, profile)})"
  )


def radar_figure(
    profile: analysis.LanguageProfile,
    entry_ids: Sequence[str],
    names: Mapping[str, str],
) -> PlotData:
  """Closed polar traces of normalized per-group scores, one per model."""
  models = [e for e in entry_ids if e in profile.scores]
  if not models or len(profile.groups) < 3:
    return empty_figure(
        "Select models and subsets that cover at least three language groups."
    )
  # Keyed on the full selection so a model keeps its color in every chart.
  colors = color_map(entry_ids)
  theta = [short_group(g) for g in profile.groups] + [
      short_group(profile.groups[0])
  ]
  traces = []
  for eid in models:
    r_vals: List[Optional[float]] = []
    hover: List[str] = []
    for g in profile.groups:
      score = profile.scores[eid].get(g)
      if score is None:
        r_vals.append(None)
        hover.append(
            f"<b>{html.escape(names.get(eid, eid))}</b><br>"
            f"{html.escape(g)}<br>No results"
        )
      else:
        r_vals.append(
            round(
                analysis.normalized_score(score.mean, profile.lower_is_better),
                2,
            )
        )
        hover.append(_cell_hover(names.get(eid, eid), g, score, profile))
    r_vals.append(r_vals[0])
    hover.append(hover[0])
    traces.append({
        "type": "scatterpolar",
        "name": names.get(eid, eid),
        "r": r_vals,
        "theta": theta,
        "text": hover,
        "hoverinfo": "text",
        "mode": "lines+markers",
        "connectgaps": False,
        "fill": "toself",
        "fillcolor": _rgba(colors[eid], 0.08),
        "line": {"color": colors[eid], "width": 2.2},
        "marker": {"color": colors[eid], "size": 6},
    })
  layout = _base_layout(500, {"l": 70, "r": 70, "t": 60, "b": 40})
  grid = "rgba(148,163,184,0.3)"
  layout["polar"] = {
      "bgcolor": "rgba(0,0,0,0)",
      "radialaxis": {
          "visible": True,
          "range": [0, 105],
          "tickvals": [0, 25, 50, 75, 100],
          "gridcolor": grid,
          "linecolor": grid,
          "tickfont": {"size": 10},
      },
      "angularaxis": {
          "direction": "clockwise",
          "rotation": 90,
          "gridcolor": grid,
          "linecolor": grid,
          "tickfont": {"size": 11},
      },
  }
  return to_plot_data({"data": traces, "layout": layout})


def grouped_bar_figure(
    profile: analysis.LanguageProfile,
    entry_ids: Sequence[str],
    names: Mapping[str, str],
) -> PlotData:
  """Raw per-group means as grouped bars, with one dot per locale."""
  models = [e for e in entry_ids if e in profile.scores]
  if not models or not profile.groups:
    return empty_figure("No language-group results for this selection.")
  # Keyed on the full selection so a model keeps its color in every chart.
  colors = color_map(entry_ids)
  groups = profile.groups
  x_idx = list(range(len(groups)))
  slot = 0.8 / max(1, len(models))
  traces = []
  for m_idx, eid in enumerate(models):
    name = names.get(eid, eid)
    offset = (m_idx - (len(models) - 1) / 2.0) * slot
    y_vals: List[Optional[float]] = []
    hover: List[str] = []
    dot_x, dot_y, dot_hover = [], [], []
    for g_idx, g in enumerate(groups):
      score = profile.scores[eid].get(g)
      if score is None:
        y_vals.append(None)
        hover.append("")
        continue
      y_vals.append(round(score.mean, 2))
      hover.append(_cell_hover(name, g, score, profile))
      for l_idx, loc in enumerate(score.locales):
        frac = ((l_idx * 0.61803398875) % 1.0) - 0.5
        dot_x.append(g_idx + offset + frac * slot * 0.36)
        dot_y.append(round(loc.value, 2))
        dot_hover.append(
            f"<b>{html.escape(name)}</b><br>{html.escape(loc.lang_name)}"
            f" ({html.escape(loc.lang_code)})<br>{html.escape(profile.metric)}:"
            f" {_fmt(loc.value, profile)}"
        )
    traces.append({
        "type": "bar",
        "name": name,
        "legendgroup": eid,
        "x": x_idx,
        "y": y_vals,
        "text": hover,
        "hoverinfo": "text",
        "textposition": "none",
        "marker": {
            "color": _rgba(colors[eid], 0.78),
            "line": {"color": colors[eid], "width": 1},
        },
    })
    if dot_x:
      traces.append({
          "type": "scatter",
          "mode": "markers",
          "name": f"{name} locales",
          "legendgroup": eid,
          "showlegend": False,
          "x": dot_x,
          "y": dot_y,
          "text": dot_hover,
          "hoverinfo": "text",
          "marker": {
              "color": colors[eid],
              "size": 5,
              "line": {"color": "#ffffff", "width": 0.8},
          },
      })
  layout = _base_layout(500, {"l": 64, "r": 24, "t": 60, "b": 84})
  direction = (
      "lower is better" if profile.lower_is_better else "higher is better"
  )
  layout.update({
      "barmode": "group",
      "bargap": 0.2,
      "xaxis": {
          "tickmode": "array",
          "tickvals": x_idx,
          "ticktext": [short_group(g) for g in groups],
          "tickangle": -25 if len(groups) > 6 else 0,
          "gridcolor": "rgba(148,163,184,0.12)",
      },
      "yaxis": {
          "title": {
              "text": (
                  f"{profile.metric}"
                  f"{' (%)' if profile.percent else ''} ({direction})"
              )
          },
          "gridcolor": "rgba(148,163,184,0.22)",
          "zeroline": True,
      },
  })
  return to_plot_data({"data": traces, "layout": layout})


# ---------------------------------------------------------------------------
# Per-group bar chart (one model) in a sandboxed iframe.
# ---------------------------------------------------------------------------


def _bar_value(value: float) -> float:
  """Plotted height: the raw metric value, floored at 0 and capped."""
  return min(_MAX_BAR_VALUE, max(0.0, value))


def _worst_first(value: float, profile: analysis.LanguageProfile) -> float:
  """Sort key that puts the worst score first for either metric direction."""
  return -value if profile.lower_is_better else value


def tower_payload(
    profile: analysis.LanguageProfile,
    entry_ids: Sequence[str],
    names: Mapping[str, str],
) -> Dict[str, Any]:
  """JSON payload for the per-group bar chart."""
  models = [e for e in entry_ids if e in profile.scores]
  # Keyed on the full selection so a model keeps its color in every chart.
  colors = color_map(entry_ids)
  groups = [
      {
          "name": g,
          "shortName": short_group(g),
          "localeCount": profile.group_locale_counts.get(g, 1),
          "color": GROUP_PALETTE.get(g, "#64748b"),
      }
      for g in profile.groups
  ]
  models_payload = []
  for eid in models:
    cells = {}
    for g, score in profile.scores[eid].items():
      locs = sorted(
          score.locales,
          key=lambda s: (_worst_first(s.value, profile), s.lang_name),
      )
      cells[g] = {
          "rawMean": round(score.mean, 2),
          "value": round(_bar_value(score.mean), 2),
          "evaluated": len(score.locales),
          "total": profile.group_locale_counts.get(g, len(score.locales)),
          "locales": [
              {
                  "code": loc.lang_code,
                  "label": loc.lang_name,
                  "raw": round(loc.value, 2),
                  "value": round(_bar_value(loc.value), 2),
              }
              for loc in locs
          ],
      }
    overall = profile.overall.get(eid, 0.0)
    models_payload.append({
        "entryId": eid,
        "displayName": names.get(eid, eid),
        "color": colors[eid],
        "overallRaw": round(overall, 2),
        "overallValue": round(_bar_value(overall), 2),
        "cells": cells,
    })
  return {
      "metric": profile.metric,
      "lowerIsBetter": profile.lower_is_better,
      "unit": "%" if profile.percent else "",
      "arrow": "\u2193" if profile.lower_is_better else "\u2191",
      "groups": groups,
      "models": models_payload,
  }


def _script_json(obj: Any) -> str:
  raw = json.dumps(_clean_json(obj), allow_nan=False, separators=(",", ":"))
  return (
      raw.replace("</", "<\\/")
      .replace("<!--", "\\u003c!--")
      .replace("\u2028", "\\u2028")
      .replace("\u2029", "\\u2029")
  )


_IFRAME_CSS = """
:root {
  color-scheme: light;
  --stage: #ffffff; --surface: #f8fafc; --surface-2: #f1f5f9;
  --ink: #0f172a; --muted: #475569; --faint: #64748b; --rule: #e2e8f0;
  --crimson: #dc2626; --blue: #2563eb; --coral: #ea580c;
  --font-sans: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
body.dark {
  color-scheme: dark;
  --stage: #111827; --surface: #172033; --surface-2: #1f2937;
  --ink: #f1f5f9; --muted: #a3b1c6; --faint: #94a3b8; --rule: #334155;
  --crimson: #f87171; --blue: #60a5fa; --coral: #fb923c;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: var(--stage); color: var(--ink);
  font-family: var(--font-sans); overflow-x: hidden; }
.wrap { padding: 4px 2px 8px; display: flex; flex-direction: column; gap: 12px; }
.bar { display: flex; flex-wrap: wrap; align-items: center;
  justify-content: space-between; gap: 10px; }
.pills { display: flex; flex-wrap: wrap; gap: 6px; }
.btn { appearance: none; border: 1px solid var(--rule); background: var(--surface);
  color: var(--muted); border-radius: 999px; padding: 5px 12px; font: 600 12px var(--font-sans);
  cursor: pointer; }
.btn:hover { border-color: var(--blue); color: var(--ink); }
.btn.active { background: var(--ink); border-color: var(--ink); color: var(--stage); }
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 999px;
  margin-right: 6px; vertical-align: middle; }
.seg { display: inline-flex; background: var(--surface-2); border: 1px solid var(--rule);
  border-radius: 999px; padding: 2px; gap: 2px; }
.seg .btn { border: none; background: transparent; padding: 4px 11px; }
.seg .btn.active { background: var(--stage); color: var(--ink);
  box-shadow: 0 1px 2px rgba(0,0,0,0.08); }
.stage { background: var(--surface); border: 1px solid var(--rule); border-radius: 12px;
  padding: 12px; overflow: hidden; }
svg { width: 100%; height: auto; display: block; overflow: visible; }
.hit { cursor: pointer; } .hit:hover { opacity: 0.88; }
.hit:focus { outline: none; } .hit:focus-visible rect { stroke: var(--blue); stroke-width: 2; }
.drawer { background: var(--surface); border: 1px solid var(--rule); border-radius: 12px;
  padding: 12px 14px; display: flex; flex-direction: column; gap: 10px; }
.dhead { display: flex; flex-wrap: wrap; align-items: baseline;
  justify-content: space-between; gap: 8px; }
.dtitle { font-size: 1rem; font-weight: 700; }
.dmeta { font: 12px var(--font-mono); color: var(--muted); }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 8px; }
.card { background: var(--stage); border: 1px solid var(--rule); border-radius: 9px;
  padding: 9px 11px; display: flex; flex-direction: column; gap: 5px; }
.ctop { display: flex; justify-content: space-between; align-items: baseline; gap: 6px; }
.cname { font-size: 12px; font-weight: 700; }
.cval { font: 700 12px var(--font-mono); }
.cval.over { color: var(--crimson); }
.row { display: grid; grid-template-columns: 110px 1fr 52px; align-items: center; gap: 6px;
  font-size: 11px; color: var(--muted); }
.rname { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.track { height: 6px; background: var(--surface-2); border-radius: 999px; overflow: hidden; }
.fill { height: 100%; border-radius: 999px; }
.mono { font-family: var(--font-mono); text-align: right; }
.note { font-size: 12px; color: var(--faint); }
"""

_TOWER_JS = r"""
(function() {
  const SVG_NS = "http://www.w3.org/2000/svg";
  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = String(text);
    return n;
  }
  function svgEl(tag, attrs, text) {
    const n = document.createElementNS(SVG_NS, tag);
    Object.keys(attrs || {}).forEach(function(k) { n.setAttribute(k, String(attrs[k])); });
    if (text !== undefined && text !== null) n.textContent = String(text);
    return n;
  }
  function fmt(v) {
    return (v === null || v === undefined || !isFinite(v)) ? "\u2014" : v.toFixed(1) + D.unit;
  }
  const root = document.getElementById("root");
  let active = 0, shockBlend = 0, raf = 0;
  let selected = D.groups.length ? D.groups[0].name : null;

  const bar = el("div", "bar");
  const pills = el("div", "pills");
  const pillBtns = D.models.map(function(m, i) {
    const b = el("button", "btn" + (i === 0 ? " active" : ""));
    b.type = "button";
    const d = el("span", "dot"); d.style.background = m.color;
    b.appendChild(d); b.appendChild(document.createTextNode(m.displayName));
    b.addEventListener("click", function() {
      active = i;
      pillBtns.forEach(function(x, j) { x.classList.toggle("active", j === i); });
      render(); renderDrawer();
    });
    pills.appendChild(b);
    return b;
  });
  bar.appendChild(pills);
  const seg = el("div", "seg");
  const bLin = el("button", "btn active", "Linear scale");
  const bMag = el("button", "btn", "Magnified scale");
  bLin.type = bMag.type = "button";
  function animate(target) {
    bLin.classList.toggle("active", target < 0.5);
    bMag.classList.toggle("active", target >= 0.5);
    if (raf) cancelAnimationFrame(raf);
    const start = shockBlend, t0 = performance.now();
    function step(now) {
      const p = Math.min(1, (now - t0) / 420);
      shockBlend = start + (target - start) * (1 - Math.pow(1 - p, 3));
      render();
      if (p < 1) raf = requestAnimationFrame(step);
    }
    raf = requestAnimationFrame(step);
  }
  bLin.addEventListener("click", function() { animate(0); });
  bMag.addEventListener("click", function() { animate(1); });
  seg.appendChild(bLin); seg.appendChild(bMag);
  // Magnifying values above the mean only helps for error rates, where a few
  // locales run far above the rest.
  if (D.lowerIsBetter) bar.appendChild(seg);
  root.appendChild(bar);

  const stage = el("div", "stage");
  root.appendChild(stage);
  const BETTER = D.lowerIsBetter ? "lower is better" : "higher is better";
  root.appendChild(el("div", "note",
    "Bar height is the mean " + D.metric + " over each group's locales (" + BETTER +
    "); bar width follows the number of locales. A dotted whisker marks the " +
    (D.lowerIsBetter ? "highest" : "lowest") + "-" + D.metric +
    " locale and the dashed line is the model's mean over all locales." +
    (D.lowerIsBetter ? " Values above 100" + D.unit + " are hatched, and the magnified scale" +
      " stretches values above the mean." : "") +
    " Click a group to list its locales."));
  const drawer = el("div", "drawer");
  root.appendChild(drawer);

  function mapY(val, yMax, pivotBase, top, h) {
    const lin = Math.min(1.05, Math.max(0, val / yMax));
    const pivot = Math.max(12, Math.min(yMax * 0.45, pivotBase * 1.15));
    let mag;
    if (val <= pivot) {
      mag = 0.22 * (val / pivot);
    } else {
      const r = (val - pivot) / Math.max(1, yMax - pivot);
      mag = 0.22 + 0.78 * Math.pow(Math.min(1.05, r), 0.78);
    }
    return top + h * (1 - (lin * (1 - shockBlend) + mag * shockBlend));
  }

  function render() {
    while (stage.firstChild) stage.removeChild(stage.firstChild);
    const m = D.models[active];
    const W = 920, H = 356, L = 54, R = 20, T = 46, B = 56;
    const pw = W - L - R, ph = H - T - B;
    let peak = 0;
    D.groups.forEach(function(g) {
      const c = m.cells[g.name];
      if (!c) return;
      peak = Math.max(peak, c.value);
      c.locales.forEach(function(l) { peak = Math.max(peak, l.value); });
    });
    const pct = D.unit === "%";
    // Error rates can pass 100%; scores on a 0-100 scale get the full range.
    const yMax = pct ? (D.lowerIsBetter ? Math.max(105, peak * 1.08) : 104)
      : Math.max(peak * 1.08, 1e-9);
    const ticks = pct
      ? [0, 25, 50, 75, 100, 150, 200, 300, 500, 1000].filter(function(t) { return t <= yMax * 1.02; })
      : [0, 1, 2, 3, 4].map(function(i) { return Number((yMax / 1.08 * i / 4).toPrecision(2)); });
    const svg = svgEl("svg", {viewBox: "0 0 " + W + " " + H, role: "img",
      "aria-label": D.metric + " per language group for " + m.displayName});
    const defs = svgEl("defs");
    const pat = svgEl("pattern", {id: "hatch", width: 8, height: 8,
      patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"});
    pat.appendChild(svgEl("rect", {width: 8, height: 8, fill: "var(--crimson)", "fill-opacity": 0.22}));
    pat.appendChild(svgEl("line", {x1: 0, y1: 0, x2: 0, y2: 8, stroke: "var(--crimson)", "stroke-width": 2.5}));
    defs.appendChild(pat); svg.appendChild(defs);
    // Y-axis title: metric, unit, and which direction is better.
    const axis = svgEl("text", {x: 6, y: 16, "font-size": 12});
    axis.appendChild(svgEl("tspan", {"font-weight": 800, fill: "var(--ink)"},
      D.metric + (D.unit ? " (" + D.unit + ") " : " ") + D.arrow));
    axis.appendChild(svgEl("tspan", {dx: 6, "font-size": 10.5, fill: "var(--faint)"}, BETTER));
    svg.appendChild(axis);
    ticks.forEach(function(t) {
        const y = mapY(t, yMax, m.overallValue, T, ph);
        const ceil = D.lowerIsBetter && pct && t === 100;
        svg.appendChild(svgEl("line", {x1: L, y1: y, x2: W - R, y2: y,
          stroke: ceil ? "var(--crimson)" : "var(--rule)", "stroke-width": ceil ? 1.5 : 1,
          "stroke-dasharray": ceil ? "5 4" : "2 3"}));
        svg.appendChild(svgEl("text", {x: L - 8, y: y + 4, "text-anchor": "end", "font-size": 10,
          "font-family": "var(--font-mono)", fill: ceil ? "var(--crimson)" : "var(--faint)"}, t + D.unit));
    });
    const gap = 6;
    const total = D.groups.reduce(function(a, g) { return a + Math.max(1, g.localeCount); }, 0);
    const usable = pw - gap * Math.max(0, D.groups.length - 1);
    const raw = D.groups.map(function(g) { return Math.max(26, usable * Math.max(1, g.localeCount) / total); });
    const sum = raw.reduce(function(a, b) { return a + b; }, 0);
    const k = sum > usable ? usable / sum : 1;
    let x = L;
    const baseY = T + ph;
    const ceilY = mapY(100, yMax, m.overallValue, T, ph);
    D.groups.forEach(function(g, gi) {
      const w = raw[gi] * k;
      const c = m.cells[g.name];
      const sel = selected === g.name;
      const node = svgEl("g", {class: "hit", tabindex: 0, role: "button",
        "aria-label": g.name + " (" + g.localeCount + " locales)"});
      node.addEventListener("click", function() { selected = g.name; render(); renderDrawer(); });
      node.addEventListener("keydown", function(e) {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selected = g.name; render(); renderDrawer(); }
      });
      const title = svgEl("title", {}, c
        ? g.name + ": " + D.metric + " " + fmt(c.rawMean) + " (" + c.evaluated + "/" + c.total + " locales)"
        : g.name + ": no results for " + m.displayName);
      node.appendChild(title);
      if (c) {
        const val = c.value;
        const y = mapY(val, yMax, m.overallValue, T, ph);
        const h = Math.max(3, baseY - y);
        const cap = (D.lowerIsBetter && pct && val > 100) ? Math.max(0, ceilY - y) : 0;
        node.appendChild(svgEl("rect", {x: x, y: y + cap, width: w, height: Math.max(2, h - cap),
          rx: cap > 0 ? 0 : 4, fill: g.color, "fill-opacity": sel ? 0.92 : 0.68,
          stroke: sel ? "var(--ink)" : "none", "stroke-width": sel ? 2 : 0}));
        if (cap > 0) {
          node.appendChild(svgEl("rect", {x: x, y: y, width: w, height: cap, rx: 4,
            fill: "url(#hatch)", stroke: "var(--crimson)", "stroke-width": 1.5}));
        }
        // Whisker to the worst locale: above the bar for error rates, down
        // into the bar for scores.
        const spike = c.locales.length ? c.locales[0].value : val;
        const mid = x + w / 2;
        const apart = D.lowerIsBetter ? spike - val : val - spike;
        if (apart > (pct ? 1 : yMax * 0.01)) {
          const sy = mapY(spike, yMax, m.overallValue, T, ph);
          const over = D.lowerIsBetter && pct && spike > 100;
          node.appendChild(svgEl("line", {x1: mid, y1: y, x2: mid, y2: sy,
            stroke: over ? "var(--crimson)" : "var(--ink)", "stroke-width": 1.6, "stroke-dasharray": "2 2"}));
          node.appendChild(svgEl("circle", {cx: mid, cy: sy, r: 3.8, fill: over ? "var(--crimson)" : "var(--ink)"}));
          if ((w >= 34 || over) && Math.abs(y - sy) >= 14) {
            svg.appendChild(svgEl("text", {x: mid, y: D.lowerIsBetter ? Math.max(12, sy - 7) : sy + 14,
              "text-anchor": "middle", "font-size": 10, "font-weight": 700, "font-family": "var(--font-mono)",
              fill: over ? "var(--crimson)" : (D.lowerIsBetter ? "var(--muted)" : "var(--ink)")},
              spike.toFixed(pct ? 0 : 2) + D.unit));
          }
        }
        // Beside an upward whisker rather than under it.
        const beside = D.lowerIsBetter && apart > (pct ? 1 : yMax * 0.01);
        node.appendChild(svgEl("text", {x: beside ? mid - 5 : mid, y: Math.max(T + 10, y - 5),
          "text-anchor": beside ? "end" : "middle",
          "font-size": 10, "font-weight": 700, "font-family": "var(--font-mono)", fill: "var(--ink)",
          // A halo keeps the value readable where the mean line crosses it.
          stroke: "var(--surface)", "stroke-width": 3, "paint-order": "stroke"},
          fmt(c.rawMean)));
      } else {
        node.appendChild(svgEl("rect", {x: x, y: baseY - 12, width: w, height: 12, rx: 3,
          fill: "var(--surface-2)", stroke: "var(--rule)", "stroke-dasharray": "2 2"}));
      }
      node.appendChild(svgEl("text", {x: x + w / 2, y: baseY + 15, "text-anchor": "middle",
        "font-size": w < 44 ? 9 : 10, "font-weight": sel ? 800 : 600,
        fill: sel ? "var(--ink)" : "var(--muted)"}, w < 48 ? g.shortName.slice(0, 5) : g.shortName));
      node.appendChild(svgEl("text", {x: x + w / 2, y: baseY + 28, "text-anchor": "middle",
        "font-size": 9, "font-family": "var(--font-mono)", fill: "var(--faint)"}, g.localeCount + " loc"));
      svg.appendChild(node);
      x += w + gap;
    });
    const avgY = mapY(m.overallValue, yMax, m.overallValue, T, ph);
    svg.appendChild(svgEl("line", {x1: L, y1: avgY, x2: W - R, y2: avgY,
      stroke: m.color, "stroke-width": 2, "stroke-dasharray": "7 4"}));
    const meanText = "Mean " + D.metric + " " + fmt(m.overallRaw);
    const meanW = 16 + meanText.length * 6.2;
    svg.appendChild(svgEl("rect", {x: W - R - meanW - 2, y: avgY - 19, width: meanW, height: 16, rx: 4,
      fill: "var(--stage)", stroke: m.color, "stroke-width": 1}));
    svg.appendChild(svgEl("text", {x: W - R - 2 - meanW / 2, y: avgY - 7, "text-anchor": "middle", "font-size": 10,
      "font-weight": 700, "font-family": "var(--font-mono)", fill: m.color}, meanText));
    stage.appendChild(svg);
  }

  function renderDrawer() {
    while (drawer.firstChild) drawer.removeChild(drawer.firstChild);
    const g = D.groups.find(function(x) { return x.name === selected; });
    if (!g) return;
    const m = D.models[active];
    const c = m.cells[g.name];
    const head = el("div", "dhead");
    head.appendChild(el("div", "dtitle", g.name + ": per-locale " + D.metric + " " + D.arrow));
    head.appendChild(el("div", "dmeta", c
      ? m.displayName + " mean " + fmt(c.rawMean) + " (" + c.evaluated + "/" + c.total + " locales)"
      : m.displayName + ": no results in this group"));
    drawer.appendChild(head);
    const codes = [];
    const labels = {};
    D.models.forEach(function(pm) {
      const pc = pm.cells[g.name];
      if (!pc) return;
      pc.locales.forEach(function(l) {
        if (!(l.code in labels)) { codes.push(l.code); labels[l.code] = l.label; }
      });
    });
    if (c) {
      codes.sort(function(a, b) {
        const la = c.locales.find(function(l) { return l.code === a; });
        const lb = c.locales.find(function(l) { return l.code === b; });
        // Worst first; locales this model lacks go last.
        if (!la || !lb) return (la ? 0 : 1) - (lb ? 0 : 1);
        return D.lowerIsBetter ? lb.value - la.value : la.value - lb.value;
      });
    }
    const grid = el("div", "grid");
    codes.forEach(function(code) {
      const card = el("div", "card");
      const top = el("div", "ctop");
      top.appendChild(el("div", "cname", labels[code] + " (" + code + ")"));
      const own = c ? c.locales.find(function(l) { return l.code === code; }) : null;
      top.appendChild(el("div", "cval" + (own && D.lowerIsBetter && own.raw > 100 ? " over" : ""),
        own ? fmt(own.raw) : "\u2014"));
      card.appendChild(top);
      const peers = [];
      let maxVal = 0;
      D.models.forEach(function(pm) {
        const pc = pm.cells[g.name];
        const pl = pc ? pc.locales.find(function(l) { return l.code === code; }) : null;
        if (pl) { peers.push({m: pm, l: pl}); maxVal = Math.max(maxVal, pl.value); }
      });
      // Bar length is the raw value: against 100 for percentages (or the
      // largest error rate when one passes 100), else the largest value.
      const full = D.unit === "%" ? (D.lowerIsBetter ? Math.max(100, maxVal) : 100) : (maxVal || 1);
      peers.forEach(function(p) {
        const row = el("div", "row");
        row.appendChild(el("div", "rname", p.m.displayName));
        const tr = el("div", "track");
        const f = el("div", "fill");
        f.style.width = Math.min(100, p.l.value / full * 100).toFixed(1) + "%";
        f.style.background = (D.lowerIsBetter && p.l.raw > 100) ? "var(--crimson)" : p.m.color;
        tr.appendChild(f);
        row.appendChild(tr);
        row.appendChild(el("div", "mono", fmt(p.l.raw)));
        card.appendChild(row);
      });
      grid.appendChild(card);
    });
    drawer.appendChild(grid);
  }
  render();
  renderDrawer();
})();
"""

_BRIDGE_JS = r"""
(function() {
  function postHeight() {
    const root = document.body ? document.body.firstElementChild : null;
    const h = root ? Math.ceil(root.getBoundingClientRect().height) + 8 : 0;
    if (window.parent && window.parent !== window) {
      window.parent.postMessage({type: "mseb-iframe-height", iframeId: FRAME_ID, height: h}, "*");
    }
  }
  window.addEventListener("message", function(e) {
    if (!e || e.source !== window.parent || !e.data || typeof e.data !== "object") return;
    if (e.data.type === "mseb-theme" && document.body) {
      document.body.classList.toggle("dark", Boolean(e.data.dark));
    }
  });
  function init() {
    if (window.parent && window.parent !== window) {
      window.parent.postMessage({type: "mseb-iframe-ready", iframeId: FRAME_ID}, "*");
    }
    postHeight();
    const target = document.body ? (document.body.firstElementChild || document.body) : null;
    if (typeof ResizeObserver !== "undefined" && target) {
      new ResizeObserver(function() { requestAnimationFrame(postHeight); }).observe(target);
    }
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
  window.addEventListener("load", postHeight);
})();
"""


def sandboxed_iframe(
    body_html: str, css: str, script: str, frame_id: str, min_height: int = 420
) -> str:
  """Returns a sandbox="allow-scripts" srcdoc iframe with height/theme sync."""
  doc = (
      '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
      '<meta name="viewport" content="width=device-width, initial-scale=1">'
      f"<style>{css}</style></head><body>{body_html}<script>"
      f"const FRAME_ID = {_script_json(frame_id)};\n{_BRIDGE_JS}\n{script}"
      "</script></body></html>"
  )
  return (
      '<iframe class="mseb-analysis-iframe"'
      f' data-iframe-id="{html.escape(frame_id, quote=True)}"'
      ' title="Language-group bar chart" sandbox="allow-scripts"'
      f' srcdoc="{html.escape(doc, quote=True)}"'
      f' style="width:100%;height:{min_height}px;border:0;"></iframe>'
  )


def tower_html(
    profile: analysis.LanguageProfile,
    entry_ids: Sequence[str],
    names: Mapping[str, str],
) -> str:
  """Interactive per-group bar chart (one model at a time) as an iframe."""
  payload = tower_payload(profile, entry_ids, names)
  if not payload["models"] or not payload["groups"]:
    return (
        '<div class="mseb-an-empty">No language-group results for this'
        " selection.</div>"
    )
  script = f"const D = {_script_json(payload)};\n{_TOWER_JS}"
  return sandboxed_iframe(
      '<div class="wrap" id="root"></div>',
      _IFRAME_CSS,
      script,
      frame_id="mseb-an-tower",
      min_height=640,
  )
