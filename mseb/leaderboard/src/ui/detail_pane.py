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

"""Atlas-style detail pane rendering for MSEB Leaderboard cell clicks.

All functions here are pure (no Gradio dependency): they take parsed records and
table metadata and return HTML strings. Every user- or JSON-derived string is
HTML-escaped and only http(s) URLs are ever emitted as links.
"""

from __future__ import annotations

import dataclasses
import functools
import html
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from src.config import ACTIVE_TASK_KEYS
from src.config import classify_task_facets
from src.config import get_model_facet_info
from src.config import get_source_file_url
from src.config import LANGUAGE_NAMES
from src.config import MetricDirection
from src.config import MSEB_TASKS
from src.config import normalize_lang_code
from src.config import ORDERED_TASK_KEYS
from src.config import TASK_PRIMARY_METRICS
from src.data.aggregator import format_dataset_display_name
from src.data.aggregator import format_score_for_task_table
from src.data.aggregator import mean_main_score
from src.data.models import EvaluationRecord
from src.data.models import ModelEntry
from src.utils.formatting import format_score

MSEB_DOCS_URL = "https://github.com/google-research/mseb"
_URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+")
# HuggingFace-style "org/dataset" ids (no scheme, exactly one slash).
_HUB_ID_RE = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
_MAX_FORMULA_CHIPS = 6
_PERCENT_RATE_PREFIXES = ("WER", "SER", "NoResultRate")
_TRANSCRIPTION = "transcription"


# ---------------------------------------------------------------------------
# Small formatting / HTML helpers
# ---------------------------------------------------------------------------


def _finite_float(val: Any) -> Optional[float]:
  """Returns val as a finite float, or None for missing/NaN/inf/non-numeric."""
  try:
    fval = float(val)
  except (TypeError, ValueError):
    return None
  return fval if math.isfinite(fval) else None


def _is_percent_rate_metric(metric_name: str) -> bool:
  """Returns True when a [0, 1] rate metric should display as a percentage."""
  clean = (metric_name or "").strip()
  return any(
      clean == p or clean.startswith(f"{p}:") for p in _PERCENT_RATE_PREFIXES
  )


def _format_metric_value(val: Any, as_percent: bool) -> str:
  """Formats a raw metric value (rates as 'x.xx%', others compactly)."""
  fval = _finite_float(val)
  if fval is None:
    return "—" if val is None or isinstance(val, (int, float)) else str(val)
  if as_percent:
    return f"{fval * 100.0:.2f}%"
  if fval == int(fval):
    # Counts are integers; `:g` would print 1234567 as 1.23457e+06.
    return str(int(fval))
  if abs(fval) >= 100:
    return f"{fval:g}"
  return f"{fval:.5f}".rstrip("0").rstrip(".")


def _metric_display(name: str, val: Any) -> Tuple[str, str]:
  """Returns (display name, display value) for a metric row."""
  as_percent = _is_percent_rate_metric(name)
  val_str = _format_metric_value(val, as_percent)
  return (f"{name} (%)" if as_percent else name), val_str


def _safe_href(url: Optional[str]) -> Optional[str]:
  """Returns an escaped http(s) URL, or None if invalid/unsafe."""
  if not url or not isinstance(url, str):
    return None
  clean = url.strip()
  if not clean.startswith(("http://", "https://")):
    return None
  return html.escape(clean, quote=True)


def _link_pill(label: str, url: Optional[str]) -> str:
  """Renders a compact Atlas-style external link pill if URL is valid."""
  href = _safe_href(url)
  if not href:
    return ""
  return (
      f'<a class="mseb-dp-link-pill" href="{href}" target="_blank"'
      f' rel="noopener noreferrer">{html.escape(label)} ↗</a>'
  )


def _link_pills(*label_urls: Tuple[str, Optional[str]]) -> str:
  """Renders a row of link pills, skipping invalid URLs."""
  pills = "".join(_link_pill(label, url) for label, url in label_urls)
  return f'<div class="mseb-dp-links">{pills}</div>'


def _auto_link_text(text: str) -> str:
  """HTML-escapes text and turns bare http(s) URLs into clickable links."""
  if not text:
    return ""
  parts: List[str] = []
  last = 0
  for match in _URL_RE.finditer(text):
    start, end = match.span()
    if start > last:
      parts.append(html.escape(text[last:start]))
    raw_url = match.group(0).rstrip(".,;:")
    trailing = match.group(0)[len(raw_url) :]
    href = _safe_href(raw_url)
    if href:
      parts.append(
          f'<a class="mseb-dp-inline-link" href="{href}" target="_blank"'
          f' rel="noopener noreferrer">{html.escape(raw_url)}</a>'
      )
    else:
      parts.append(html.escape(raw_url))
    if trailing:
      parts.append(html.escape(trailing))
    last = end
  if last < len(text):
    parts.append(html.escape(text[last:]))
  return "".join(parts)


def _doc_file_to_url(doc_path: Optional[str]) -> Optional[str]:
  """Resolves a documentation_file value into an http(s) URL when possible."""
  if not doc_path or not isinstance(doc_path, str):
    return None
  clean = doc_path.strip()
  if clean.startswith(("http://", "https://")):
    return clean
  if clean and "/" in clean and not clean.startswith("/") and ":" not in clean:
    return f"{MSEB_DOCS_URL}/blob/main/{clean}"
  return None


def _dataset_hub_url(ds_path: Optional[str]) -> Optional[str]:
  """Builds a HuggingFace dataset link for 'org/dataset' ids only."""
  if not ds_path or not isinstance(ds_path, str):
    return None
  clean = ds_path.strip()
  if clean.startswith(("http://", "https://")):
    return clean
  if _HUB_ID_RE.match(clean):
    return f"https://huggingface.co/datasets/{clean}"
  return None


def _render_formula_box(transform: str, chips: Sequence[str]) -> str:
  """Renders an Atlas-style formula block with pill chips."""
  shown = list(chips[:_MAX_FORMULA_CHIPS])
  extra = len(chips) - len(shown)
  chip_html = "".join(
      f'<span class="mseb-dp-formula-chip">{html.escape(c)}</span>'
      for c in shown
  )
  if extra > 0:
    chip_html += (
        '<span class="mseb-dp-formula-chip mseb-dp-formula-more">'
        f"+ ({extra} more)</span>"
    )
  return (
      '<div class="mseb-dp-formula-box">'
      f'<div class="mseb-dp-formula-op">{html.escape(transform)}(</div>'
      f'<div class="mseb-dp-formula-chips">{chip_html}</div>'
      '<div class="mseb-dp-formula-op">)</div>'
      "</div>"
  )


def _render_header(kind_badge: str, title: str, subtitle: str) -> str:
  return (
      '<div class="mseb-dp-head">'
      f'<div class="mseb-dp-kind">{html.escape(kind_badge)}</div>'
      f'<div class="mseb-dp-title">{html.escape(title)}</div>'
      f'<div class="mseb-dp-sub">{html.escape(subtitle)}</div>'
      "</div>"
  )


def _render_kv_rows(rows: Sequence[Tuple[str, str]]) -> str:
  """Renders a two-column key-value grid; values must be pre-escaped HTML."""
  parts = ['<div class="mseb-dp-kv-grid">']
  for key, val_html in rows:
    if not val_html:
      continue
    parts.append(
        '<div class="mseb-dp-kv-row">'
        f'<div class="mseb-dp-k">{html.escape(key)}</div>'
        f'<div class="mseb-dp-v">{val_html}</div>'
        "</div>"
    )
  parts.append("</div>")
  return "".join(parts)


def _section(title_html: str, body_html: str) -> str:
  return (
      '<div class="mseb-dp-section">'
      f'<div class="mseb-dp-section-title">{title_html}</div>'
      f"{body_html}</div>"
  )


def _root(header_html: str, *sections: str) -> str:
  return f'<div class="mseb-dp-root">{header_html}{"".join(sections)}</div>'


def _badge(text: str, cls: str = "mseb-dp-badge-avail") -> str:
  return f'<span class="{cls}">{html.escape(text)}</span>'


def _score_pill(text: str, missing: bool = False, small: bool = False) -> str:
  cls = "mseb-dp-score-pill-sm" if small else "mseb-dp-score-pill"
  if missing:
    cls += " mseb-dp-score-missing"
  return f'<span class="{cls}">{html.escape(text)}</span>'


def _task_score_text(score: Optional[float], is_transcription: bool) -> str:
  """Formats a table-scale task/dataset score (WER as %)."""
  text = format_score(score)
  return f"{text}%" if is_transcription and text != "—" else text


def _missing_text(is_transcription: bool) -> str:
  """Describes the imputed value for a missing dataset or task."""
  return "100.00% (missing)" if is_transcription else "0.00 (missing)"


def _missing_policy(is_transcription: bool) -> str:
  if is_transcription:
    return "Imputed as 100.0% WER (0.0 normalized score)"
  return "Imputed as 0.0"


def _input_card(name: str, kind: str, right_html: str) -> str:
  return (
      '<div class="mseb-dp-input-card">'
      '<div class="mseb-dp-input-left">'
      f'<div class="mseb-dp-input-name">{html.escape(name)}</div>'
      f'<div class="mseb-dp-input-kind">{html.escape(kind)}</div>'
      "</div>"
      f'<div class="mseb-dp-input-right">{right_html}</div>'
      "</div>"
  )


def _metric_line(label: str, pill_html: str) -> str:
  return (
      f'<div class="mseb-dp-input-metric">{html.escape(label)} {pill_html}'
      "</div>"
  )


def _render_empty_detail(title: str, subtitle: str, message: str) -> str:
  return _root(
      _render_header("Result Details", title, subtitle),
      f'<div class="mseb-dp-empty">{html.escape(message)}</div>',
  )


def _task_metric(t_key: str) -> str:
  spec = MSEB_TASKS.get(t_key)
  if spec:
    return spec.primary_metric
  return TASK_PRIMARY_METRICS.get(t_key, "Score")


def _first_source_url(recs: Sequence[EvaluationRecord]) -> Optional[str]:
  for rec in recs:
    if rec.source_file:
      return get_source_file_url(rec.source_file)
  return None


def _first_reference(recs: Sequence[EvaluationRecord]) -> Optional[str]:
  for rec in recs:
    if rec.task_metadata and rec.task_metadata.reference:
      return rec.task_metadata.reference
  return None


def _group_by_dataset(
    records: Sequence[EvaluationRecord], entry_id: str, t_key: str
) -> Dict[str, List[EvaluationRecord]]:
  """Groups a model's records for one task by dataset name."""
  groups: Dict[str, List[EvaluationRecord]] = {}
  for rec in records:
    if (
        rec.model_entry.entry_id == entry_id
        and rec.task_name.lower().strip() == t_key
    ):
      groups.setdefault(rec.dataset_name, []).append(rec)
  return groups


def _active_task_datasets(
    task_only_records: Sequence[EvaluationRecord],
    t_key: str,
    extra: Sequence[str] = (),
) -> List[str]:
  """Returns the sorted imputation denominator for one task."""
  names = {
      r.dataset_name
      for r in task_only_records
      if r.task_name.lower().strip() == t_key
  }
  return sorted(names | set(extra))


def _dataset_table_score(recs: Sequence[EvaluationRecord]) -> Optional[float]:
  """Returns the table-scale mean main score of a dataset's records."""
  raw = mean_main_score(recs)
  return None if raw is None else format_score_for_task_table(raw)


def resolve_selected_row_idx(
    row_value: Any, fallback_idx: int, num_rows: int
) -> int:
  """Maps a clicked (possibly client-side sorted) row to its original index.

  Gradio's client-side sort reorders rows without telling the server, so
  ``SelectData.index[0]`` refers to the sorted view. The first column is
  always the 1-based Rank assigned at render time, so it identifies the
  original row.

  Args:
    row_value: ``SelectData.row_value`` (the clicked row's cell values).
    fallback_idx: ``SelectData.index[0]``; only correct when unsorted.
    num_rows: Number of rows in the rendered (unsorted) table.

  Returns:
    The index of the clicked row in render order.
  """
  if not isinstance(row_value, (list, tuple)) or not row_value:
    return fallback_idx
  # Rank arrives as an int, a float (e.g. 3.0), or a string depending on the
  # Gradio datatype and serialization path.
  try:
    rank = float(str(row_value[0]).strip())
  except ValueError:
    return fallback_idx
  if not rank.is_integer() or not 1 <= rank <= num_rows:
    return fallback_idx
  return int(rank) - 1


# ---------------------------------------------------------------------------
# Raw JSONL loading
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=256)
def _load_matching_jsonl_line(
    path: str, mtime: float, dataset_name: str, sub_task_name: str
) -> Optional[str]:
  """Returns the raw JSONL line matching dataset/sub-task (cached by mtime).

  For a "default"/empty sub-task, a line without a sub_task_name (or with
  "default") is preferred over the dataset's first line. Malformed lines are
  skipped rather than aborting the scan.
  """
  del mtime  # Only part of the cache key so edited files are re-read.
  wants_default = sub_task_name in ("", "default")
  first_dataset_line: Optional[str] = None
  try:
    with open(path, "r", encoding="utf-8") as f:
      for line in f:
        line = line.strip()
        if not line:
          continue
        try:
          obj = json.loads(line)
        except json.JSONDecodeError:
          continue
        if not isinstance(obj, dict):
          continue
        tm = obj.get("task_metadata")
        if not isinstance(tm, dict) or tm.get("name") != dataset_name:
          continue
        line_sub = obj.get("sub_task_name") or ""
        if not wants_default and line_sub == sub_task_name:
          return line
        if wants_default:
          if line_sub in ("", "default"):
            return line
          if first_dataset_line is None:
            first_dataset_line = line
  except OSError:
    return None
  return first_dataset_line


def _load_raw_json_for_record(
    record: EvaluationRecord,
) -> Tuple[Dict[str, Any], bool]:
  """Returns (raw JSONL dict, is_synthesized) for a record.

  Records aggregated by the parser from several raw lines (e.g. speaker
  clustering) have no single matching line, so a summary is synthesized from
  the parsed record instead and flagged as such.

  Args:
    record: The parsed evaluation record to look up.

  Returns:
    Tuple of the JSON object and whether it was synthesized.
  """
  src = record.source_file
  if src and os.path.isfile(src):
    line = _load_matching_jsonl_line(
        src,
        os.path.getmtime(src),
        record.dataset_name,
        record.sub_task_name or "",
    )
    if line is not None:
      return json.loads(line), False

  fallback: Dict[str, Any] = {
      "name": record.raw_record_name or record.model_entry.top_model,
      "sub_task_name": record.sub_task_name,
      "dataset_name": record.dataset_name,
      "task_name": record.task_name,
      "main_score": {
          "metric": record.main_score_name,
          "value": record.main_score_value,
      },
      "scores": [
          {"metric": k, "value": v} for k, v in record.all_scores.items()
      ],
  }
  if record.task_metadata is not None:
    fallback["task_metadata"] = dataclasses.asdict(record.task_metadata)
  return fallback, True


# ---------------------------------------------------------------------------
# Derived-dimension renderers
# ---------------------------------------------------------------------------


def _dataset_input_cards(
    datasets: Sequence[str],
    ds_groups: Dict[str, List[EvaluationRecord]],
    metric_label: str,
    is_transcription: bool,
) -> Tuple[List[str], int]:
  """Renders one input card per dataset (imputed when missing)."""
  cards: List[str] = []
  available = 0
  for ds_name in datasets:
    recs = ds_groups.get(ds_name, [])
    score = _dataset_table_score(recs)
    if score is None:
      pill = _score_pill(_missing_text(is_transcription), missing=True)
      kind, links = "Missing (imputed)", ""
    else:
      available += 1
      pill = _score_pill(_task_score_text(score, is_transcription))
      kind = f"Mean of {len(recs)} slices" if len(recs) > 1 else "Eval result"
      links = _link_pills(
          ("Raw JSONL", _first_source_url(recs)),
          ("Dataset Ref", _first_reference(recs)),
      )
    cards.append(
        _input_card(ds_name, kind, _metric_line(metric_label, pill) + links)
    )
  return cards, available


def _nested_dataset_list(
    datasets: Sequence[str],
    ds_groups: Dict[str, List[EvaluationRecord]],
    is_transcription: bool,
) -> str:
  """Renders a collapsible per-dataset list (including imputed datasets)."""
  if not datasets:
    return ""
  rows: List[str] = []
  evaluated = 0
  for ds_name in datasets:
    recs = ds_groups.get(ds_name, [])
    score = _dataset_table_score(recs)
    if score is None:
      pill = _score_pill(_missing_text(is_transcription), True, small=True)
    else:
      evaluated += 1
      pill = _score_pill(_task_score_text(score, is_transcription), small=True)
    raw_link = _link_pill("JSONL", _first_source_url(recs))
    rows.append(
        '<div class="mseb-dp-sub-item">'
        f'<span class="mseb-dp-sub-name">{html.escape(ds_name)}</span>'
        f'<span class="mseb-dp-sub-right">{pill}{raw_link}</span>'
        "</div>"
    )
  return (
      '<details class="mseb-dp-nested">'
      f'<summary>{_badge("MEAN", "mseb-dp-badge-op")} '
      f"{_badge(f'{evaluated} / {len(datasets)} datasets')}</summary>"
      f'<div class="mseb-dp-sub-list">{"".join(rows)}</div>'
      "</details>"
  )


def render_overall_average_detail(
    *,
    model: ModelEntry,
    overall_row: pd.Series,
    avg_cols: Sequence[str],
    scoped_records: Sequence[EvaluationRecord],
    task_only_records: Sequence[EvaluationRecord] = (),
    dynamic_avg: Any = None,
) -> str:
  """Renders Atlas-style Derived Dimension detail for Overall Average ⬆️."""
  avg_val = (
      dynamic_avg if dynamic_avg is not None else overall_row.get("Average ⬆️")
  )
  avg_str = format_score(avg_val, precision=2, default="—")

  available_cnt = 0
  input_cards: List[str] = []
  for col in avg_cols:
    t_key = col.lower().strip()
    is_transcription = t_key == _TRANSCRIPTION
    metric = _task_metric(t_key)
    metric_label = "WER (%)" if is_transcription else metric
    task_score = _finite_float(overall_row.get(col))
    if task_score is None:
      score_html = _metric_line(
          metric_label,
          _score_pill(_missing_text(is_transcription), missing=True),
      )
      wer_for_calc = 100.0 if is_transcription else None
    else:
      available_cnt += 1
      score_html = _metric_line(
          metric_label,
          _score_pill(_task_score_text(task_score, is_transcription)),
      )
      wer_for_calc = task_score if is_transcription else None
    if wer_for_calc is not None:
      score_html += (
          '<div class="mseb-dp-calc-line">100 − '
          f"{_score_pill(f'{wer_for_calc:.2f}', small=True)} = "
          f"<strong>{max(0.0, 100.0 - wer_for_calc):.2f}</strong></div>"
      )

    ds_groups = _group_by_dataset(scoped_records, model.entry_id, t_key)
    datasets = _active_task_datasets(task_only_records, t_key, list(ds_groups))
    nested_html = (
        _nested_dataset_list(datasets, ds_groups, is_transcription)
        if task_score is not None
        else ""
    )
    input_cards.append(
        _input_card(col, "Derived dimension", score_html + nested_html)
    )

  summary_rows = [
      ("Transform", _badge("MEAN", "mseb-dp-badge-op")),
      (
          "Formula",
          _render_formula_box("MEAN", avg_cols)
          if avg_cols
          else "<span>No task columns selected</span>",
      ),
      (
          "Links",
          _link_pills(
              ("MSEB Benchmark Docs", MSEB_DOCS_URL), ("Model Card", model.url)
          ),
      ),
      (
          "Description",
          (
              "Macro-average of normalized task category scores (scaled 0–100,"
              " higher is better). Transcription WER is inverted via"
              " <code>100 − WER</code>."
          ),
      ),
      (
          "Missing sub-dimensions",
          "Imputed as 0.0 normalized score (100.0% WER for Transcription)",
      ),
  ]
  avail_badge = _badge(f"{available_cnt} / {len(avg_cols)} available")
  return _root(
      _render_header(
          "Derived Dimension",
          model.display_name or model.top_model,
          "Overall — Average ↑",
      ),
      _section(
          "Computed value",
          _render_kv_rows([(
              "Average ↑",
              (
                  f'<strong class="mseb-dp-big-val">{html.escape(avg_str)}'
                  "</strong>"
              ),
          )]),
      ),
      _section("Summary", _render_kv_rows(summary_rows)),
      _section(
          f"Inputs {avail_badge}",
          f'<div class="mseb-dp-inputs">{"".join(input_cards)}</div>',
      ),
  )


def render_overall_task_detail(
    *,
    model: ModelEntry,
    task_col: str,
    score_val: Any,
    scoped_records: Sequence[EvaluationRecord],
    task_only_records: Sequence[EvaluationRecord],
) -> str:
  """Renders Derived Dimension detail for a task category cell on Overall."""
  t_key = task_col.lower().strip()
  spec = MSEB_TASKS.get(t_key)
  is_transcription = t_key == _TRANSCRIPTION
  metric_label = "WER (%)" if is_transcription else _task_metric(t_key)
  direction = (
      "Lower is better"
      if spec and spec.metric_direction == MetricDirection.LOWER_IS_BETTER
      else "Higher is better"
  )

  ds_groups = _group_by_dataset(scoped_records, model.entry_id, t_key)
  datasets = _active_task_datasets(task_only_records, t_key, list(ds_groups))
  input_cards, evaluated = _dataset_input_cards(
      datasets, ds_groups, metric_label, is_transcription
  )

  desc_text = (f"{spec.description} " if spec and spec.description else "") + (
      f"Unweighted mean of {metric_label} ({direction}) across all active"
      " datasets in this task under active filters."
  )
  summary_rows = [
      ("Transform", _badge("MEAN", "mseb-dp-badge-op")),
      (
          "Formula",
          _render_formula_box("MEAN", datasets)
          if datasets
          else "<span>No active datasets</span>",
      ),
      (
          "Links",
          _link_pills(
              ("MSEB Benchmark Docs", MSEB_DOCS_URL), ("Model Card", model.url)
          ),
      ),
      ("Description", html.escape(desc_text)),
      ("Missing sub-dimensions", _missing_policy(is_transcription)),
  ]
  value_text = _task_score_text(_finite_float(score_val), is_transcription)
  avail_badge = _badge(f"{evaluated} / {len(datasets)} available")
  return _root(
      _render_header(
          "Derived Dimension",
          model.display_name or model.top_model,
          f"{task_col} ({metric_label})",
      ),
      _section(
          "Computed value",
          _render_kv_rows([(
              metric_label,
              (
                  f'<strong class="mseb-dp-big-val">{html.escape(value_text)}'
                  "</strong>"
              ),
          )]),
      ),
      _section("Summary", _render_kv_rows(summary_rows)),
      _section(
          f"Inputs {avail_badge}",
          f'<div class="mseb-dp-inputs">{"".join(input_cards)}</div>'
          if input_cards
          else '<div class="mseb-dp-empty">No datasets evaluated.</div>',
      ),
  )


def render_task_average_detail(
    *,
    model: ModelEntry,
    task_key: str,
    task_row: pd.Series,
    selected_dataset_cols: Sequence[str],
    scoped_records: Sequence[EvaluationRecord],
    dynamic_avg: Any = None,
) -> str:
  """Renders Derived Dimension detail for Task Average in a task tab."""
  t_clean = task_key.lower().strip()
  spec = MSEB_TASKS.get(t_clean)
  task_title = spec.display_name if spec else t_clean.capitalize()
  primary_metric = _task_metric(t_clean)
  is_transcription = t_clean == _TRANSCRIPTION
  metric_label = "WER (%)" if is_transcription else primary_metric
  avg_val = (
      dynamic_avg if dynamic_avg is not None else task_row.get("Task Average")
  )
  avg_str = format_score(avg_val, precision=2, default="—")

  recs_by_disp: Dict[str, List[EvaluationRecord]] = {}
  for ds_name, recs in _group_by_dataset(
      scoped_records, model.entry_id, t_clean
  ).items():
    disp = format_dataset_display_name(ds_name, t_clean)
    recs_by_disp.setdefault(disp, []).extend(recs)

  available_cnt = 0
  input_cards: List[str] = []
  for ds_col in selected_dataset_cols:
    ds_recs = recs_by_disp.get(ds_col, [])
    cell_val = _finite_float(task_row.get(ds_col))
    if cell_val is None:
      pill = _score_pill(_missing_text(is_transcription), missing=True)
    else:
      available_cnt += 1
      pill = _score_pill(_task_score_text(cell_val, is_transcription))
    full_names = sorted({r.dataset_name for r in ds_recs}) or [ds_col]
    links = _link_pills(
        ("Raw JSONL", _first_source_url(ds_recs)),
        ("Dataset Ref", _first_reference(ds_recs)),
    )
    input_cards.append(
        _input_card(
            ds_col,
            ", ".join(full_names),
            _metric_line(metric_label, pill) + links,
        )
    )

  transform_label = "100 − MEAN" if is_transcription else "MEAN"
  if is_transcription:
    desc_text = (
        "Inverted macro-average across selected dataset columns"
        " (100 − mean WER %, scaled 0–100 where higher is better)."
    )
  else:
    desc_text = (
        f"Macro-average of {primary_metric} across the currently selected"
        f" {task_title} dataset columns."
    )
  summary_rows = [
      ("Transform", _badge(transform_label, "mseb-dp-badge-op")),
      (
          "Formula",
          _render_formula_box(transform_label, selected_dataset_cols)
          if selected_dataset_cols
          else "<span>No dataset subsets selected</span>",
      ),
      (
          "Links",
          _link_pills(
              ("MSEB Benchmark Docs", MSEB_DOCS_URL), ("Model Card", model.url)
          ),
      ),
      ("Description", html.escape(desc_text)),
      ("Missing sub-dimensions", _missing_policy(is_transcription)),
  ]
  avail_badge = _badge(
      f"{available_cnt} / {len(selected_dataset_cols)} available"
  )
  return _root(
      _render_header(
          "Derived Dimension",
          model.display_name or model.top_model,
          f"{task_title} — Task Average",
      ),
      _section(
          "Computed value",
          _render_kv_rows([(
              "Task Average",
              (
                  f'<strong class="mseb-dp-big-val">{html.escape(avg_str)}'
                  "</strong>"
              ),
          )]),
      ),
      _section("Summary", _render_kv_rows(summary_rows)),
      _section(
          f"Inputs {avail_badge}",
          f'<div class="mseb-dp-inputs">{"".join(input_cards)}</div>',
      ),
  )


# ---------------------------------------------------------------------------
# Leaf (single dataset) and model renderers
# ---------------------------------------------------------------------------


def _slice_label(rec: EvaluationRecord) -> str:
  parts = [rec.dataset_name]
  if rec.sub_task_name and rec.sub_task_name != "default":
    parts.append(rec.sub_task_name)
  if rec.noise_condition:
    parts.append(rec.noise_condition)
  return " / ".join(parts)


def _render_slices_section(
    matching: Sequence[EvaluationRecord], is_transcription: bool
) -> str:
  """Explains that the clicked cell averages several records (slices)."""
  rows: List[str] = []
  for rec in matching:
    name, val = _metric_display(rec.main_score_name, rec.main_score_value)
    rows.append(
        "<tr>"
        f"<td>{html.escape(_slice_label(rec))}</td>"
        f'<td class="mseb-dp-metric-val">{html.escape(name)}: '
        f"{html.escape(val)}</td>"
        "</tr>"
    )
  cell_text = _task_score_text(_dataset_table_score(matching), is_transcription)
  return _section(
      f"Slices {_badge(f'{len(matching)} records')}",
      _render_kv_rows([(
          "Cell value",
          (
              f"Mean of {len(matching)} slices = "
              f"<strong>{html.escape(cell_text)}</strong>. "
              "Details below show slice 1."
          ),
      )])
      + '<table class="mseb-dp-metrics-table"><tbody>'
      + "".join(rows)
      + "</tbody></table>",
  )


def _render_metrics_table(
    rec: EvaluationRecord, raw_obj: Dict[str, Any]
) -> str:
  """Renders the metrics table with the primary metric highlighted first."""
  metric_rows: List[Tuple[str, str, str, bool]] = []
  raw_scores = raw_obj.get("scores")
  if isinstance(raw_scores, list) and raw_scores:
    for item in raw_scores:
      if not isinstance(item, dict):
        continue
      m_name = str(item.get("metric") or "").strip()
      if not m_name:
        continue
      disp, val = _metric_display(m_name, item.get("value"))
      desc = str(item.get("description") or "").strip()
      metric_rows.append((disp, val, desc, m_name == rec.main_score_name))
  else:
    for m_name, m_val in rec.all_scores.items():
      disp, val = _metric_display(m_name, m_val)
      metric_rows.append((disp, val, "", m_name == rec.main_score_name))
  # Noise-condition splits (e.g. SVQ clean/media_noise) hold the primary
  # metric per split; label them "<split>/<metric>", e.g. "clean/WER (%)".
  for cond_name, cond_val in rec.condition_scores.items():
    disp, val = _metric_display(rec.main_score_name, cond_val)
    metric_rows.append((f"{cond_name}/{disp}", val, "", False))

  if not metric_rows:
    return '<div class="mseb-dp-empty">No metrics recorded.</div>'
  # Stable sort: primary metric first, original order for the rest.
  metric_rows.sort(key=lambda row: 0 if row[3] else 1)
  html_rows: List[str] = []
  for name, val, desc, is_primary in metric_rows:
    row_cls = "mseb-dp-metric-row"
    if is_primary:
      row_cls += " mseb-dp-metric-primary"
    desc_html = (
        f'<div class="mseb-dp-metric-desc">{_auto_link_text(desc)}</div>'
        if desc
        else ""
    )
    html_rows.append(
        f'<tr class="{row_cls}">'
        f"<td><strong>{html.escape(name)}</strong>{desc_html}</td>"
        f'<td class="mseb-dp-metric-val">{html.escape(val)}</td>'
        "</tr>"
    )
  return (
      '<table class="mseb-dp-metrics-table"><tbody>'
      + "".join(html_rows)
      + "</tbody></table>"
  )


def render_dataset_result_detail(
    *,
    model: ModelEntry,
    task_key: str,
    dataset_col: str,
    records: Sequence[EvaluationRecord],
    dataset_visibility: Optional[Dict[str, str]] = None,
) -> str:
  """Renders Atlas-style Result Details for a leaf dataset JSONL cell."""
  t_clean = task_key.lower().strip()
  matching = [
      r
      for r in records
      if r.model_entry.entry_id == model.entry_id
      and r.task_name.lower().strip() == t_clean
      and format_dataset_display_name(r.dataset_name, t_clean) == dataset_col
  ]
  if not matching:
    return _render_empty_detail(
        model.display_name or model.top_model,
        dataset_col,
        "No evaluation record exists for this model and dataset under the"
        " active filters.",
    )

  rec = matching[0]
  raw_obj, is_synthesized = _load_raw_json_for_record(rec)
  tm = rec.task_metadata

  ref_url = tm.reference if tm else None
  ds_hub = _dataset_hub_url(tm.dataset.path) if tm and tm.dataset else None
  if ds_hub and ds_hub == ref_url:
    ds_hub = None
  ds_doc_url = _doc_file_to_url(tm.dataset_documentation_file) if tm else None
  if not ds_doc_url and tm and tm.dataset:
    ds_doc_url = _doc_file_to_url(tm.dataset.documentation_file)
  links_html = _link_pills(
      ("Raw JSONL", _first_source_url([rec])),
      ("Dataset / Paper Ref", ref_url),
      ("Dataset Hub", ds_hub),
      ("Task Docs", _doc_file_to_url(tm.documentation_file) if tm else None),
      ("Dataset Docs", ds_doc_url),
      ("Model Card", model.url),
      ("MSEB Docs", MSEB_DOCS_URL),
  )

  task_label = t_clean.capitalize() + (
      f" ({tm.type})" if tm and tm.type else ""
  )
  meta_rows: List[Tuple[str, str]] = [
      ("Links", links_html),
      ("Dataset", f"<code>{html.escape(rec.dataset_name)}</code>"),
      ("Task", html.escape(task_label)),
      ("Variant", html.escape(model.sub_config or "Native")),
  ]
  if dataset_visibility is not None:
    vis_label = dataset_visibility.get(rec.dataset_name, "Public")
    vis_cls = (
        "mseb-dp-badge-internal"
        if vis_label == "Internal"
        else "mseb-dp-badge-public"
    )
    meta_rows.append(("Visibility", _badge(vis_label, vis_cls)))
  langs_formatted = [
      f"{LANGUAGE_NAMES.get(normalize_lang_code(l), l)}"
      f" ({normalize_lang_code(l)})"
      for l in rec.eval_langs or []
      if l
  ]
  if langs_formatted:
    meta_rows.append(("Languages", html.escape(", ".join(langs_formatted))))
  facets = classify_task_facets(
      rec.dataset_name,
      raw_domains=tm.domains if tm else [],
      fine_type=tm.type if tm else "",
  )
  if facets["domains"]:
    meta_rows.append(("Domains", html.escape(", ".join(facets["domains"]))))
  if rec.eval_splits:
    meta_rows.append(("Splits", html.escape(", ".join(rec.eval_splits))))
  if tm and tm.dataset and tm.dataset.path:
    ds_path_txt = tm.dataset.path
    if tm.dataset.revision:
      ds_path_txt += f" @ {tm.dataset.revision}"
    meta_rows.append(("Dataset Source", html.escape(ds_path_txt)))
  if tm and tm.description:
    meta_rows.append(("Description", _auto_link_text(tm.description)))

  sections = []
  if len(matching) > 1:
    sections.append(_render_slices_section(matching, t_clean == _TRANSCRIPTION))
  pretty_json = json.dumps(raw_obj, indent=2, ensure_ascii=False)
  json_title = "Formatted JSON Output"
  if is_synthesized:
    json_title += (
        " (synthesized summary: this result aggregates several raw JSONL"
        " lines; open Raw JSONL for the originals)"
    )
  sections += [
      _section("Execution &amp; Metadata", _render_kv_rows(meta_rows)),
      _section("Metrics", _render_metrics_table(rec, raw_obj)),
      (
          '<div class="mseb-dp-section">'
          '<details class="mseb-dp-json-details" open>'
          f"<summary>{html.escape(json_title)}</summary>"
          f'<pre class="mseb-dp-json-pre">{_auto_link_text(pretty_json)}</pre>'
          "</details></div>"
      ),
  ]
  return _root(
      _render_header(
          "Result Details",
          model.display_name or model.top_model,
          rec.dataset_name,
      ),
      *sections,
  )


def render_model_detail(
    *,
    model: ModelEntry,
    scoped_records: Sequence[EvaluationRecord],
) -> str:
  """Renders a Model Summary detail card when clicking Model/Rank/Tags."""
  info = get_model_facet_info(model.top_model, model.sub_config, model.metadata)
  model_recs = [
      r for r in scoped_records if r.model_entry.entry_id == model.entry_id
  ]
  active_cats = sorted({
      r.task_name.capitalize()
      for r in model_recs
      if r.task_name.lower().strip() in ACTIVE_TASK_KEYS
  })
  rows = [
      (
          "Links",
          _link_pills(
              ("Model Card", model.url), ("MSEB Benchmark Docs", MSEB_DOCS_URL)
          ),
      ),
      ("Organization", html.escape(str(info["org"]))),
      ("Type", html.escape(str(info["model_type"]))),
      ("Weights", html.escape(str(info["weight_label"]))),
      ("Variant", html.escape(model.sub_config or "Native")),
      ("Architecture", html.escape(str(info["architecture"]))),
      ("Parameters", html.escape(str(info["params"]))),
      (
          "Evaluated Datasets",
          html.escape(str(len({r.dataset_name for r in model_recs}))),
      ),
      (
          "Evaluated Categories",
          html.escape(", ".join(active_cats) if active_cats else "—"),
      ),
  ]
  return _root(
      _render_header(
          "Model Details",
          model.display_name or model.top_model,
          f"{info['org']} · {info['model_type']}",
      ),
      _section("Summary", _render_kv_rows(rows)),
  )


# ---------------------------------------------------------------------------
# Cell-click dispatch
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _ResolvedCell:
  entry_id: str
  column: str
  model: ModelEntry
  row: Optional[pd.Series]


def _resolve_cell(
    row_idx: int,
    col_idx: int,
    display_meta: Dict[str, Any],
    base_df: Optional[pd.DataFrame],
    models_by_id: Dict[str, ModelEntry],
) -> Optional[_ResolvedCell]:
  """Maps a (row, column) click to its model, column name, and source row."""
  entry_ids: List[str] = display_meta.get("entry_ids") or []
  columns: List[str] = display_meta.get("columns") or []
  if not 0 <= row_idx < len(entry_ids) or not 0 <= col_idx < len(columns):
    return None
  entry_id = entry_ids[row_idx]
  model = models_by_id.get(entry_id)
  if model is None:
    return None
  row: Optional[pd.Series] = None
  if base_df is not None and not base_df.empty and "entry_id" in base_df:
    matches = base_df[base_df["entry_id"] == entry_id]
    if not matches.empty:
      row = matches.iloc[0]
  return _ResolvedCell(entry_id, columns[col_idx], model, row)


def build_overall_cell_detail(
    *,
    row_idx: int,
    col_idx: int,
    display_meta: Dict[str, Any],
    base_df: Optional[pd.DataFrame],
    models_by_id: Dict[str, ModelEntry],
    scoped_records: Sequence[EvaluationRecord],
    task_only_records: Sequence[EvaluationRecord],
) -> Optional[str]:
  """Resolves an Overall table cell click into detail pane HTML."""
  cell = _resolve_cell(row_idx, col_idx, display_meta, base_df, models_by_id)
  if cell is None:
    return None
  if cell.column == "Average ⬆️":
    if cell.row is None:
      return None
    return render_overall_average_detail(
        model=cell.model,
        overall_row=cell.row,
        avg_cols=display_meta.get("avg_cols") or [],
        scoped_records=scoped_records,
        task_only_records=task_only_records,
        dynamic_avg=(display_meta.get("avg_by_entry_id") or {}).get(
            cell.entry_id
        ),
    )
  if cell.column in {t.capitalize() for t in ORDERED_TASK_KEYS}:
    return render_overall_task_detail(
        model=cell.model,
        task_col=cell.column,
        score_val=cell.row.get(cell.column) if cell.row is not None else None,
        scoped_records=scoped_records,
        task_only_records=task_only_records,
    )
  return render_model_detail(model=cell.model, scoped_records=scoped_records)


def build_task_cell_detail(
    *,
    task_key: str,
    row_idx: int,
    col_idx: int,
    display_meta: Dict[str, Any],
    base_df: Optional[pd.DataFrame],
    models_by_id: Dict[str, ModelEntry],
    scoped_records: Sequence[EvaluationRecord],
    dataset_visibility: Optional[Dict[str, str]] = None,
) -> Optional[str]:
  """Resolves a Task tab table cell click into detail pane HTML."""
  cell = _resolve_cell(row_idx, col_idx, display_meta, base_df, models_by_id)
  if cell is None:
    return None
  if cell.column == "Task Average":
    if cell.row is None:
      return None
    return render_task_average_detail(
        model=cell.model,
        task_key=task_key,
        task_row=cell.row,
        selected_dataset_cols=display_meta.get("selected_ds_cols") or [],
        scoped_records=scoped_records,
        dynamic_avg=(display_meta.get("avg_by_entry_id") or {}).get(
            cell.entry_id
        ),
    )
  if cell.column in ("Rank", "Model", "Tags"):
    return render_model_detail(model=cell.model, scoped_records=scoped_records)
  return render_dataset_result_detail(
      model=cell.model,
      task_key=task_key,
      dataset_col=cell.column,
      records=scoped_records,
      dataset_visibility=dataset_visibility,
  )
