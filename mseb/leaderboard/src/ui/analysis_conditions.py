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

"""Acoustic-condition charts for the leaderboard Analysis view.

Three views of the per-condition metric (clean, media noise, traffic noise,
background speech) taken from each SVQ result record's condition slices:

* Dumbbell: one row per model, language group, or dataset with a marker per
  condition and the largest change from clean.
* Slope / bump: one line per model across conditions, plotting the absolute
  metric, the change from clean, or the rank among the charted models.
* Matrix: dataset x condition heat table for one model or the model mean.

Charts are inline SVG / HTML. Hover tooltips (``data-mseb-tip``), legend
spotlight and pinning (``data-mseb-model``), and SVG export
(``data-mseb-export-svg``) are handled by delegated JavaScript in ``app.py``.
"""

from __future__ import annotations

import collections
import html
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.data import analysis

MEAN_FOCAL = "__mean__"
_CORAL = "#e11d48"
_CRIMSON = "#dc2626"
_COND_STYLE: Tuple[Tuple[str, str], ...] = (
    ("#2563eb", "circle"),
    ("#d97706", "diamond"),
    ("#e11d48", "triangle"),
    ("#7c3aed", "square"),
    ("#0d9488", "circle"),
    ("#0284c7", "diamond"),
)


def _esc(val: Any) -> str:
  return html.escape("" if val is None else str(val), quote=True)


def _tip(
    title: str, rows: Sequence[Tuple[str, str]], color: Optional[str] = None
) -> str:
  payload: Dict[str, Any] = {"title": title, "rows": [[k, v] for k, v in rows]}
  if color:
    payload["color"] = color
  return f'data-mseb-tip="{_esc(json.dumps(payload, separators=(",", ":")))}"'


def _label(cond: str) -> str:
  return analysis.CONDITION_LABELS.get(
      cond, " ".join(p.capitalize() for p in cond.split("_"))
  )


def _fmt(val: Optional[float], data: analysis.ConditionData) -> str:
  if val is None:
    return "\u2014"
  return f"{val:.1f}{'%' if data.percent else ''}"


def _fmt_delta(val: float, data: analysis.ConditionData) -> str:
  return f"{val:+.1f}{' pp' if data.percent else ''}"


def _trunc(text: str, n: int) -> str:
  return text if len(text) <= n else text[: n - 1].rstrip() + "\u2026"


def _nice_step(span: float, target: int) -> float:
  raw = max(span, 1e-9) / max(1, target)
  mag = 10 ** math.floor(math.log10(raw))
  for mult in (1, 2, 2.5, 5, 10):
    if raw <= mult * mag:
      return mult * mag
  return 10 * mag


def _scale(
    values: Sequence[float], include_zero: bool, target: int = 6
) -> Tuple[float, float, List[float]]:
  """Returns a padded (low, high, ticks) linear scale for ``values``."""
  lo, hi = min(values), max(values)
  if include_zero:
    lo, hi = min(0.0, lo), max(0.0, hi)
  if hi - lo < 1e-9:
    hi = lo + 1.0
  step = _nice_step(hi - lo, target)
  lo = math.floor(lo / step) * step
  hi = math.ceil(hi / step) * step
  ticks = []
  t = lo
  while t <= hi + step * 1e-6:
    ticks.append(round(t, 6))
    t += step
  return lo, hi, ticks


def _lin(v: float, lo: float, hi: float, p0: float, p1: float) -> float:
  return p0 + (p1 - p0) * (v - lo) / (hi - lo)


def marker(
    shape: str, cx: float, cy: float, r: float, fill: str, extra: str = ""
) -> str:
  """Returns an SVG marker of ``shape`` centered at (cx, cy)."""
  stroke = 'stroke="var(--bg-card)" stroke-width="1.4"'
  ex = f" {extra}" if extra else ""
  if shape == "diamond":
    d = r * 1.18
    pts = (
        f"{cx:.1f},{cy - d:.1f} {cx + d:.1f},{cy:.1f} {cx:.1f},{cy + d:.1f}"
        f" {cx - d:.1f},{cy:.1f}"
    )
    return f'<polygon points="{pts}" fill="{fill}" {stroke}{ex}/>'
  if shape == "square":
    s = r * 1.75
    return (
        f'<rect x="{cx - s / 2:.1f}" y="{cy - s / 2:.1f}" width="{s:.1f}"'
        f' height="{s:.1f}" rx="1.5" fill="{fill}" {stroke}{ex}/>'
    )
  if shape == "triangle":
    h, w = r * 1.25, r * 1.15
    pts = (
        f"{cx:.1f},{cy - h:.1f} {cx + w:.1f},{cy + h * 0.82:.1f}"
        f" {cx - w:.1f},{cy + h * 0.82:.1f}"
    )
    return f'<polygon points="{pts}" fill="{fill}" {stroke}{ex}/>'
  return (
      f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}"'
      f" {stroke}{ex}/>"
  )


def _styles(conditions: Sequence[str]) -> Dict[str, Tuple[str, str]]:
  return {
      c: _COND_STYLE[i % len(_COND_STYLE)] for i, c in enumerate(conditions)
  }


def _legend(conditions: Sequence[str]) -> str:
  styles = _styles(conditions)
  items = "".join(
      '<span class="mseb-an-cond-pill"><svg width="16" height="16"'
      f' viewBox="0 0 16 16" aria-hidden="true">'
      f"{marker(styles[c][1], 8, 8, 4.4, styles[c][0])}</svg>"
      f"<span>{_esc(_label(c))}{' (reference)' if c == 'clean' else ''}"
      "</span></span>"
      for c in conditions
  )
  return f'<div class="mseb-an-cond-legend">{items}</div>'


def _model_legend(
    entry_ids: Sequence[str],
    names: Mapping[str, str],
    colors: Mapping[str, str],
) -> str:
  """Returns clickable legend pills that spotlight or pin a model."""
  pills = "".join(
      '<button type="button" class="mseb-an-legend-pill"'
      f' data-mseb-legend-model="{_esc(e)}"><span class="mseb-an-legend-swatch"'
      f' style="background:{colors[e]}"></span><span'
      f' class="mseb-an-legend-name">{_esc(names.get(e, e))}</span></button>'
      for e in entry_ids
  )
  return f'<div class="mseb-an-legend" role="list">{pills}</div>'


def _card(title: str, subtitle: str, body: str, export: Optional[str]) -> str:
  """Wraps a chart in a card with a title, subtitle, and SVG export button."""
  btn = ""
  if export:
    btn = (
        '<button type="button" class="mseb-an-export-btn"'
        f' data-mseb-export-svg="{_esc(export)}">Download SVG</button>'
    )
  return (
      '<div class="mseb-an-card" data-mseb-chart="1">'
      '<div class="mseb-an-card-header"><div>'
      f'<div class="mseb-an-card-title">{_esc(title)}</div>'
      f'<div class="mseb-an-card-sub">{_esc(subtitle)}</div></div>{btn}</div>'
      f"{body}</div>"
  )


def _empty(message: str) -> str:
  return f'<div class="mseb-an-empty">{_esc(message)}</div>'


def _excluded_note(
    data: analysis.ConditionData, names: Mapping[str, str]
) -> str:
  """Names models left out of the shared means, for a chart subtitle."""
  if not data.shared.excluded:
    return ""
  listed = ", ".join(names.get(e, e) for e in data.shared.excluded)
  return f" (not shown, no dataset with every condition: {listed})"


def _datasets(data: analysis.ConditionData, models: Sequence[str]) -> List[str]:
  """Datasets with condition results for any of ``models``."""
  out: set[str] = set()
  for e in models:
    out.update(data.cells[e])
  return sorted(out)


def _dataset_conds(
    data: analysis.ConditionData,
    models: Sequence[str],
    dataset: str,
    focal: Optional[str],
) -> Dict[str, float]:
  """Condition values for one dataset: the focal model's, or the model mean."""
  if focal in models:
    return dict(data.cells[focal].get(dataset, {}))
  return _mean_conds(
      [data.cells[e][dataset] for e in models if dataset in data.cells[e]]
  )


def _all_values(rows: Sequence[Mapping[str, float]]) -> List[float]:
  out: List[float] = []
  for row in rows:
    out.extend(row.values())
  return out


def _mean_conds(rows: Sequence[Mapping[str, float]]) -> Dict[str, float]:
  acc: Dict[str, List[float]] = collections.defaultdict(list)
  for row in rows:
    for c, v in row.items():
      acc[c].append(v)
  return {c: sum(v) / len(v) for c, v in acc.items()}


def _x_grid(
    ticks: Sequence[float],
    lo: float,
    hi: float,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    unit: str,
) -> List[str]:
  """Returns SVG gridlines and tick labels for a horizontal value axis."""
  out = []
  for t in ticks:
    x = _lin(t, lo, hi, x0, x1)
    out.append(
        f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y1}"'
        ' stroke="var(--border-color)" stroke-width="1"/>'
        f'<text x="{x:.1f}" y="{y1 + 16}" text-anchor="middle" font-size="10.5"'
        ' font-family="var(--font-mono)" fill="var(--text-subtle)">'
        f"{t:g}{unit}</text>"
    )
  return out


def dumbbell_html(
    data: analysis.ConditionData,
    entry_ids: Sequence[str],
    names: Mapping[str, str],
    colors: Mapping[str, str],
    row_mode: str = "model",
    focal: Optional[str] = None,
) -> str:
  """Renders the dumbbell view with rows by model, group, or dataset."""
  conds = data.conditions
  styles = _styles(conds)
  models = [e for e in entry_ids if e in data.cells]
  rows: List[Dict[str, Any]] = []
  if row_mode == "group":
    by_group: Dict[str, List[Dict[str, float]]] = collections.defaultdict(list)
    for e in models:
      for ds, cm in data.cells[e].items():
        by_group[data.dataset_labels[ds][1]].append(cm)
    for g in sorted(by_group):
      n_ds = sum(
          1 for ds in _datasets(data, models) if data.dataset_labels[ds][1] == g
      )
      cm = _mean_conds(by_group[g])
      if len(cm) >= 2:
        rows.append({
            "label": f"{g} ({n_ds})",
            "full": g,
            "eid": None,
            "conds": cm,
        })
  elif row_mode == "dataset":
    use_focal = focal in models
    for ds in _datasets(data, models):
      cm = _dataset_conds(data, models, ds, focal)
      if len(cm) >= 2:
        rows.append({
            "label": data.dataset_labels[ds][0],
            "full": ds,
            "eid": focal if use_focal else None,
            "conds": cm,
        })
  else:
    for e in models:
      cm = data.shared.scores.get(e)
      if cm and len(cm) >= 2:
        rows.append({
            "label": names.get(e, e),
            "full": names.get(e, e),
            "eid": e,
            "conds": cm,
        })
  if not rows:
    return _empty("No rows with at least two conditions for this selection.")

  unit = "%" if data.percent else ""
  vals = _all_values([r["conds"] for r in rows])
  lo, hi, ticks = _scale(vals, include_zero=True)
  row_h, pad_t, pad_b, pad_l, pad_r, w = 34, 24, 40, 190, 190, 920
  h = pad_t + pad_b + row_h * len(rows)
  x0, x1 = float(pad_l), float(w - pad_r)
  svg = [
      f'<svg class="mseb-an-svg" viewBox="0 0 {w} {h}" role="img"'
      ' aria-label="Acoustic-condition dumbbell chart">'
  ]
  svg.extend(_x_grid(ticks, lo, hi, x0, x1, pad_t, h - pad_b, unit))
  svg.append(
      f'<text x="{x1 + 12}" y="{pad_t - 8}" font-size="10"'
      ' fill="var(--text-subtle)">Largest change vs. clean</text>'
  )
  for i, row in enumerate(rows):
    cy = pad_t + row_h * i + row_h / 2
    cm: Dict[str, float] = row["conds"]
    eid = row["eid"]
    grp_attr = (
        f' class="mseb-an-series" data-mseb-model="{_esc(eid)}"'
        if eid and row_mode == "model"
        else ""
    )
    if i % 2:
      svg.append(
          f'<rect x="4" y="{cy - row_h / 2:.1f}" width="{w - 8}"'
          f' height="{row_h}" rx="4" fill="var(--bg-subtle)"/>'
      )
    ref = cm.get("clean")
    # Largest move away from clean in the worse direction; none without clean.
    delta: Optional[float] = None
    worst = ""
    if ref is not None:
      others = [(v - ref, c) for c, v in cm.items() if c != "clean"]
      if others:
        delta, worst = max(others) if data.lower_is_better else min(others)
    lbl_tip = _tip(
        row["full"], [(_label(c), _fmt(cm[c], data)) for c in conds if c in cm]
    )
    xs = [_lin(v, lo, hi, x0, x1) for v in cm.values()]
    svg.append(
        f"<g{grp_attr}>"
        f'<text x="{pad_l - 12}" y="{cy + 4:.1f}" text-anchor="end"'
        ' font-size="11.5"'
        f' font-weight="600" fill="var(--text-main)" {lbl_tip}>'
        f"{_esc(_trunc(row['label'], 26))}</text>"
        f'<line x1="{min(xs):.1f}" y1="{cy:.1f}" x2="{max(xs):.1f}"'
        f' y2="{cy:.1f}"'
        ' stroke="var(--border-strong)" stroke-width="3"'
        ' stroke-linecap="round"/>'
    )
    for c in conds:
      if c not in cm:
        continue
      col, shape = styles[c]
      tip = _tip(
          f"{row['full']} \u00b7 {_label(c)}",
          [(data.metric, _fmt(cm[c], data))]
          + (
              [("Change vs. clean", _fmt_delta(cm[c] - ref, data))]
              if ref is not None and c != "clean"
              else []
          ),
          color=col,
      )
      svg.append(marker(shape, _lin(cm[c], lo, hi, x0, x1), cy, 4.8, col, tip))
    if delta is None:
      delta_text, worst_text, pen_col = "\u2014", "", "var(--text-subtle)"
    else:
      delta_text, worst_text = _fmt_delta(delta, data), _label(worst)
      pen_col = _CORAL if abs(delta) > 1.0 else "var(--text-body)"
    svg.append(
        f'<text x="{x1 + 12}" y="{cy + 4:.1f}" font-size="10.5"'
        ' font-weight="700" font-family="var(--font-mono)"'
        f' fill="{pen_col}">{_esc(delta_text)}</text><text'
        f' x="{x1 + 76}" y="{cy + 4:.1f}" font-size="10"'
        f' fill="var(--text-subtle)">{_esc(worst_text)}</text></g>'
    )
  svg.append("</svg>")
  n_shared = len(data.shared.datasets)
  scope = {
      "model": (
          f"model means over the {n_shared} datasets every model has all"
          " conditions for"
          + _excluded_note(data, names)
      ),
      "group": "mean over the selected models' datasets in each language group",
      "dataset": (
          f"{names.get(focal, focal)} per dataset"
          if focal in models
          else "mean over the selected models per dataset"
      ),
  }.get(row_mode, "")
  legend = _model_legend(models, names, colors) if row_mode == "model" else ""
  return _card(
      "Condition dumbbell",
      f"{data.metric} per condition: {scope}.",
      legend
      + _legend(conds)
      + "".join(svg)
      + '<div class="mseb-an-footnote">The right column is the largest change'
      " from clean in the worse direction (\u2014 when a row has no clean"
      " result). Hover markers for values.</div>",
      export=f"mseb_conditions_dumbbell_{row_mode}.svg",
  )


def _avoid_collisions(
    items: List[Tuple[float, str]], lo: float, hi: float, gap: float
) -> List[Tuple[float, str]]:
  """Spreads label y-positions at least `gap` apart within [lo, hi]."""
  items = sorted(items)
  out: List[Tuple[float, str]] = []
  for y, key in items:
    y = max(y, lo)
    if out and y - out[-1][0] < gap:
      y = out[-1][0] + gap
    out.append((y, key))
  overflow = out[-1][0] - hi if out else 0
  if overflow > 0:
    out = [(y - overflow, k) for y, k in out]
  return out


def slope_html(
    data: analysis.ConditionData,
    entry_ids: Sequence[str],
    names: Mapping[str, str],
    colors: Mapping[str, str],
    value_mode: str = "absolute",
) -> str:
  """Renders one line per model across conditions."""
  # The shared profile's conditions, not data.conditions: a condition only
  # some datasets have is in data.conditions but has no shared mean.
  conds = data.shared.conditions
  models = [e for e in entry_ids if e in data.shared.scores]
  means = {e: data.shared.scores[e] for e in models}
  if not models or len(conds) < 2:
    return _empty("No models with results under every condition.")
  if value_mode == "delta" and "clean" not in conds:
    return _empty("Change from clean needs results on clean audio.")
  series: Dict[str, Dict[str, float]] = {}
  if value_mode == "rank":
    sign = 1.0 if data.lower_is_better else -1.0
    for c in conds:
      order = sorted(models, key=lambda e, c=c: sign * means[e][c])
      for r, e in enumerate(order):
        series.setdefault(e, {})[c] = float(r + 1)
  elif value_mode == "delta":
    for e in models:
      ref = means[e]["clean"]
      series[e] = {
          c: means[e][c] - ref if data.lower_is_better else ref - means[e][c]
          for c in conds
      }
  else:
    series = {e: dict(means[e]) for e in models}

  w, h, pad_t, pad_b, pad_l, pad_r = 920, 440, 30, 52, 190, 190
  x0, x1, y0, y1 = (
      float(pad_l),
      float(w - pad_r),
      float(pad_t),
      float(h - pad_b),
  )
  vals = _all_values(list(series.values()))
  if value_mode == "rank":
    lo, hi = 1.0, float(max(2, len(models)))
    ticks = [float(r) for r in range(1, len(models) + 1)]

    def y_map(v: float) -> float:
      return _lin(v, lo, hi, y0 + 8, y1 - 8)

  else:
    lo, hi, ticks = _scale(vals, include_zero=value_mode == "delta", target=5)

    def y_map(v: float) -> float:
      return _lin(v, lo, hi, y1, y0)

  unit = "%" if data.percent else ""
  tick_unit = " pp" if value_mode == "delta" and data.percent else unit
  xs = [
      x0 + (i / max(1, len(conds) - 1)) * (x1 - x0) for i in range(len(conds))
  ]
  svg = [
      f'<svg class="mseb-an-svg" viewBox="0 0 {w} {h}" role="img"'
      ' aria-label="Acoustic-condition slope chart">'
  ]
  for t in ticks:
    y = y_map(t)
    zero = value_mode == "delta" and abs(t) < 1e-9
    lbl = f"#{int(t)}" if value_mode == "rank" else f"{t:g}{tick_unit}"
    stroke = "var(--text-subtle)" if zero else "var(--border-color)"
    dash = ' stroke-dasharray="4 4"' if zero else ""
    svg.append(
        f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}"'
        f' stroke="{stroke}"{dash}/><text x="{x0 - 10}" y="{y + 3.5:.1f}"'
        ' text-anchor="end" font-size="10" font-family="var(--font-mono)"'
        f' fill="var(--text-subtle)">{_esc(lbl)}</text>'
    )
  for x, c in zip(xs, conds):
    svg.append(
        f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y1}"'
        ' stroke="var(--border-color)"/>'
        f'<text x="{x:.1f}" y="{y1 + 22}" text-anchor="middle" font-size="11"'
        f' font-weight="700" fill="var(--text-strong)">{_esc(_label(c))}</text>'
    )
  left: List[Tuple[float, str]] = []
  right: List[Tuple[float, str]] = []
  for e in reversed(models):
    pts = [(x, y_map(series[e][c]), c) for x, c in zip(xs, conds)]
    left.append((pts[0][1], e))
    right.append((pts[-1][1], e))
    d = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"]
    for (ax, ay, _), (bx, by, _) in zip(pts, pts[1:]):
      mx = (ax + bx) / 2
      d.append(f"C {mx:.1f} {ay:.1f}, {mx:.1f} {by:.1f}, {bx:.1f} {by:.1f}")
    col = colors[e]
    svg.append(
        f'<g class="mseb-an-series" data-mseb-model="{_esc(e)}">'
        f'<path d="{" ".join(d)}" fill="none" stroke="{col}" stroke-width="2.5"'
        ' stroke-linecap="round"/>'
    )
    for x, y, c in pts:
      rows = [(data.metric, _fmt(means[e][c], data))]
      if c != "clean":
        rows.append((
            "Change vs. clean",
            _fmt_delta(means[e][c] - means[e]["clean"], data),
        ))
      if value_mode == "rank":
        rows.append(("Rank", f"#{int(series[e][c])} of {len(models)}"))
      tip = _tip(f"{names.get(e, e)} \u00b7 {_label(c)}", rows, color=col)
      if value_mode == "rank":
        svg.append(
            f'<g {tip}><circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="{col}"'
            f' stroke="var(--bg-card)" stroke-width="1.6"/><text x="{x:.1f}"'
            f' y="{y + 3.5:.1f}" text-anchor="middle" font-size="9.5"'
            ' font-weight="700" font-family="var(--font-mono)"'
            f' fill="#ffffff">{int(series[e][c])}</text></g>'
        )
      else:
        svg.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}"'
            f' stroke="var(--bg-card)" stroke-width="1.5" {tip}/>'
        )
    svg.append("</g>")
  for side, items in (("left", left), ("right", right)):
    for y, e in _avoid_collisions(items, y0 + 6, y1 - 6, 15.0):
      x, anchor = (x0 - 44, "end") if side == "left" else (x1 + 14, "start")
      svg.append(
          f'<text class="mseb-an-series" data-mseb-model="{_esc(e)}"'
          f' x="{x:.1f}" y="{y + 3.5:.1f}" text-anchor="{anchor}"'
          ' font-size="10.5" font-weight="600"'
          f' fill="{colors[e]}">{_esc(_trunc(names.get(e, e), 22))}</text>'
      )
  svg.append("</svg>")
  sub = {
      "absolute": (
          f"{data.metric} under each condition"
          f" ({'lower' if data.lower_is_better else 'higher'} is better)"
      ),
      "delta": "Change from clean under each condition (0 = clean, up = worse)",
      "rank": "Rank among the charted models under each condition (1 at top)",
  }[value_mode]
  return _card(
      "Condition slopes",
      f"{sub}; means over the {len(data.shared.datasets)} shared datasets"
      f"{_excluded_note(data, names)}.",
      _model_legend(models, names, colors)
      + "".join(svg)
      + '<div class="mseb-an-footnote">Hover a line or legend entry to'
      " highlight"
      " a model; click a legend entry to pin it.</div>",
      export=f"mseb_conditions_slope_{value_mode}.svg",
  )


def _heat_style(t: float) -> str:
  t = max(0.0, min(1.0, t))
  stops = ((153, 246, 228), (248, 250, 252), (253, 230, 138), (244, 63, 94))
  if t <= 0.35:
    a, b, f = stops[0], stops[1], t / 0.35
  elif t <= 0.72:
    a, b, f = stops[1], stops[2], (t - 0.35) / 0.37
  else:
    a, b, f = stops[2], stops[3], (t - 0.72) / 0.28
  r, g, bl = (int(round(a[i] + (b[i] - a[i]) * f)) for i in range(3))
  lum = (0.299 * r + 0.587 * g + 0.114 * bl) / 255
  return (
      f"background:rgb({r},{g},{bl});color:{'#0f172a' if lum > 0.58 else '#ffffff'};"
  )


def matrix_html(
    data: analysis.ConditionData,
    entry_ids: Sequence[str],
    names: Mapping[str, str],
    focal: Optional[str] = None,
) -> str:
  """Renders a dataset x condition heat table for one model or the mean."""
  models = [e for e in entry_ids if e in data.cells]
  use_focal = focal in models
  focal_label = (
      names.get(focal, focal) if use_focal else "Mean of selected models"
  )
  datasets = sorted(
      _datasets(data, models),
      key=lambda ds: (data.dataset_labels[ds][1], data.dataset_labels[ds][0]),
  )
  table = []
  for ds in datasets:
    cm = _dataset_conds(data, models, ds, focal)
    if cm:
      table.append((ds, cm))
  if not table:
    return _empty(f"No per-dataset condition results for {focal_label}.")
  vals = _all_values([cm for _, cm in table])
  vmin, vmax = min(vals), max(vals)
  span = max(1e-6, vmax - vmin)
  head = "".join(f"<th>{_esc(_label(c))}</th>" for c in data.conditions)
  body = []
  for ds, cm in table:
    label, group = data.dataset_labels[ds]
    cells = []
    for c in data.conditions:
      v = cm.get(c)
      if v is None:
        cells.append('<td class="mseb-an-cell-missing">\u2014</td>')
        continue
      bad = (v - vmin) / span if data.lower_is_better else (vmax - v) / span
      tip = _tip(
          f"{label} \u00b7 {_label(c)}",
          [
              ("Model", focal_label),
              (data.metric, _fmt(v, data)),
              ("Group", group),
          ],
      )
      over = (
          " mseb-an-cell-outlier"
          if data.lower_is_better and data.percent and v > 100
          else ""
      )
      cells.append(
          f'<td class="mseb-an-heat-cell{over}" style="{_heat_style(bad)}"'
          f" {tip}>{_esc(_fmt(v, data))}</td>"
      )
    ref = cm.get("clean")
    others = (
        [v - ref for c, v in cm.items() if c != "clean"]
        if ref is not None
        else []
    )
    delta = (
        (max(others) if data.lower_is_better else min(others))
        if others
        else None
    )
    delta_txt = _fmt_delta(delta, data) if delta is not None else "\u2014"
    body.append(
        '<tr><td class="mseb-an-sticky-col"><span'
        f' class="mseb-an-tbl-main">{_esc(label)}</span> <span'
        f' class="mseb-an-badge">{_esc(group)}</span></td>{"".join(cells)}<td'
        f' class="mseb-an-num">{_esc(delta_txt)}</td></tr>'
    )
  tbl = (
      '<div class="mseb-an-heatmap-wrap"><table'
      ' class="mseb-an-heatmap"><thead><tr><th'
      f' class="mseb-an-sticky-col">Dataset</th>{head}<th>Largest change vs.'
      f' clean</th></tr></thead><tbody>{"".join(body)}</tbody></table></div>'
  )
  return _card(
      f"Dataset \u00d7 condition matrix: {focal_label}",
      f"{len(table)} datasets \u00d7 {len(data.conditions)} conditions; colour"
      f" scales from the lowest to the highest {data.metric} in the table.",
      tbl,
      export=None,
  )


def conditions_html(
    data: analysis.ConditionData,
    entry_ids: Sequence[str],
    names: Mapping[str, str],
    colors: Mapping[str, str],
    *,
    mode: str = "dumbbell",
    value_mode: str = "absolute",
    row_mode: str = "model",
    focal: Optional[str] = None,
) -> str:
  """Dispatches to the dumbbell, slope, or matrix view."""
  if len(data.conditions) < 2 or "clean" not in data.conditions:
    return _empty(
        "No acoustic-condition results for this selection. Condition results"
        " are reported for SVQ datasets (for example Transcription with the"
        " SVQSpeech subset)."
    )
  if mode == "slope":
    return slope_html(data, entry_ids, names, colors, value_mode)
  if mode == "matrix":
    return matrix_html(data, entry_ids, names, focal)
  return dumbbell_html(data, entry_ids, names, colors, row_mode, focal)
