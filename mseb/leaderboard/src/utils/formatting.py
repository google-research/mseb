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

"""Presentation and formatting utilities for the MSEB Gradio Leaderboard."""

from __future__ import annotations

import collections
import math
import os
import re
import tempfile
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import pandas as pd
from src.config import MetricDirection
from src.config import ModelType
from src.config import MSEB_TASKS
from src.config import ORDERED_TASK_KEYS


def format_score(
    score: Optional[Union[float, int, str]],
    precision: int = 2,
    default: str = "—",
) -> str:
  """Formats a floating-point score to a fixed-decimal string, returning default for NaN/None."""
  if score is None:
    return default
  try:
    val = float(score)
  except (ValueError, TypeError):
    return default
  if math.isnan(val) or math.isinf(val):
    return default
  return f"{val:.{precision}f}"


def format_percentage(
    score: Optional[Union[float, int, str]],
    precision: int = 1,
    default: str = "—",
) -> str:
  """Formats a score as a percentage string (e.g. 85.2%)."""
  if score is None:
    return default
  try:
    val = float(score)
  except (ValueError, TypeError):
    return default
  if math.isnan(val) or math.isinf(val):
    return default
  scaled = val * 100.0 if 0.0 <= val <= 1.0 else val
  return f"{scaled:.{precision}f}%"


def format_params(
    params_b: Optional[Union[float, int, str]],
    default: str = "—",
) -> str:
  """Formats parameter count in Billions (e.g., 2.5B, 70B, 500M, —)."""
  if params_b is None:
    return default
  try:
    val = float(params_b)
  except (ValueError, TypeError):
    return str(params_b) if params_b else default
  if math.isnan(val) or val <= 0:
    return default
  if val >= 1.0:
    formatted = f"{val:.1f}B"
    if formatted.endswith(".0B"):
      formatted = f"{int(val)}B"
    return formatted
  return f"{val * 1000:.0f}M"


def format_markdown_link(text: str, url: Optional[str] = None) -> str:
  """Wraps text in a clickable Markdown link if URL is a valid http(s) string."""
  if (
      url
      and isinstance(url, str)
      and (url.startswith("http://") or url.startswith("https://"))
  ):
    return f"[{text}]({url})"
  return str(text) if text is not None else ""


def format_rank_badge(rank: int, add_medal: bool = False) -> str:
  """Returns rank string with medal emoji for top 3 positions."""
  if not add_medal:
    return str(rank)
  if rank == 1:
    return "🥇 1"
  elif rank == 2:
    return "🥈 2"
  elif rank == 3:
    return "🥉 3"
  return str(rank)


def format_model_type_badge(model_type_str: str) -> str:
  """Returns styled symbol + label for model type (e.g., 🟢 pretrained)."""
  mt = ModelType.from_str(model_type_str)
  if mt == ModelType.UNKNOWN:
    return "?"
  return mt.to_str()


def format_dataframe_for_display(
    df: pd.DataFrame,
    is_overall: bool = True,
    task_key: Optional[str] = None,
    add_rank: bool = True,
    link_scores: bool = True,
    numeric_scores: bool = False,
) -> pd.DataFrame:
  """Converts a raw numeric DataFrame into a UI-ready presentation DataFrame.

  Transformations:
  - Adds 'Rank' column with medal badges (🥇, 🥈, 🥉).
  - Formats Model column into clickable Markdown links using 'url' column.
  - Formats numeric score columns to 2 decimal places.
  - Replaces NaNs with '—' placeholders.
  - Preserves sort order.

  Args:
    df: Raw numeric DataFrame.
    is_overall: Whether this is the overall summary leaderboard.
    task_key: Optional task key for task-specific tables.
    add_rank: Whether to prepend a Rank column.
    link_scores: Whether to wrap numeric scores with Markdown links when a
      corresponding ``__url`` column is present.
    numeric_scores: Keep score columns as floats (NaN when missing) so the table
      sorts numerically; see ``build_table_value`` for display text.

  Returns:
    Formatted DataFrame ready for display.
  """
  del task_key
  if df.empty:
    return df.copy()

  display_df = df.copy()

  # 1. Add Rank column at position 0 if requested
  if add_rank and "Rank" not in display_df.columns:
    if numeric_scores:
      ranks = list(range(1, len(display_df) + 1))
    else:
      ranks = [format_rank_badge(i + 1) for i in range(len(display_df))]
    display_df.insert(0, "Rank", ranks)

  # 2. Convert Model name to Markdown link if url present
  if "Model" in display_df.columns and "url" in display_df.columns:
    display_df["Model"] = display_df.apply(
        lambda row: format_markdown_link(row["Model"], row["url"]),
        axis=1,
    )

  # 3. Format numeric score columns (linking to source jsonl if __url metadata
  # exists)
  non_numeric_cols = {
      "Rank",
      "Model",
      "Tags",
      "entry_id",
      "top_model",
      "sub_config",
      "url",
      "model_type",
      "license",
      "architecture",
      "precision",
      "tags",
      "model_type_symbol",
      "still_on_hub",
      "T",
      "Type",
      "Hub License",
      "Architecture",
      "Precision",
      "Available on Hub",
      "#Params (B)",
  }
  # With numeric_scores, scores stay floats and build_table_value formats them.
  cols_to_format = [] if numeric_scores else list(display_df.columns)
  for col in cols_to_format:
    if col not in non_numeric_cols and not col.endswith("__url"):
      url_col = f"{col}__url"
      has_url = url_col in display_df.columns

      def _fmt_cell(row_val, url_val):
        formatted = format_score(row_val, precision=2, default="—")
        if formatted != "—" and url_val and pd.notna(url_val):
          return f"[{formatted}]({url_val})"
        return formatted

      if pd.api.types.is_numeric_dtype(display_df[col]) or has_url:
        if has_url and link_scores:
          display_df[col] = [
              _fmt_cell(v, u)
              for v, u in zip(display_df[col], display_df[url_col])
          ]
        else:
          display_df[col] = display_df[col].apply(
              lambda v: format_score(v, precision=2, default="—")
          )

  # 4. Drop internal metadata columns and all __url columns so they don't
  # clutter the UI
  internal_meta_cols = ["entry_id", "top_model", "sub_config", "url"]
  cols_to_drop = [
      c
      for c in display_df.columns
      if c in internal_meta_cols or c.endswith("__url")
  ]
  if cols_to_drop:
    display_df = display_df.drop(columns=cols_to_drop)

  # 5. Enforce standard leading column order: Rank, Model, Tags, Average / Task
  # Average, followed by sorted task/dataset columns
  cols = list(display_df.columns)
  if is_overall and "Average ⬆️" in cols:
    lead = [c for c in ["Rank", "Model", "Tags", "Average ⬆️"] if c in cols]
    task_canonical = [t.capitalize() for t in ORDERED_TASK_KEYS]
    task_cols = [c for c in task_canonical if c in cols and c not in lead]
    other_cols = [c for c in cols if c not in lead and c not in task_cols]
    display_df = display_df[lead + task_cols + other_cols]
  elif not is_overall and "Task Average" in cols:
    lead = [c for c in ["Rank", "Model", "Tags", "Task Average"] if c in cols]
    ds_cols = sorted([c for c in cols if c not in lead])
    display_df = display_df[lead + ds_cols]

  return display_df


# Columns that never carry a score (so get no direction arrow).
_LABEL_FREE_COLS = frozenset({"Rank", "Model", "Tags"})
_ARROW_UP = "↑"
_ARROW_DOWN = "↓"
_ARROW_SUFFIX_RE = re.compile(r"\s*[↑↓⬆⬇]\ufe0f?$")
_ARROW_DOWN_SUFFIX_RE = re.compile(r"[↓⬇]\ufe0f?$")


def score_header_labels(
    columns: Sequence[str], task_key: Optional[str] = None
) -> Dict[str, str]:
  """Maps score columns to headers ending in a better-direction arrow.

  The Overall Average and every Task Average are higher-is-better (↑). Raw
  metric columns of a lower-is-better task (Transcription WER, both the
  Overall task column and its dataset columns) get ↓, and that task's Task
  Average is labeled as 100 - WER.

  Args:
    columns: Internal column names in display order.
    task_key: Task tab key, or None for the Overall table.

  Returns:
    Dict of internal column name -> header label (score columns only).
  """
  spec = MSEB_TASKS.get(task_key) if task_key else None
  lower_better = (
      spec is not None
      and spec.metric_direction == MetricDirection.LOWER_IS_BETTER
  )
  labels: Dict[str, str] = {}
  for col in columns:
    if col in _LABEL_FREE_COLS:
      continue
    base = _ARROW_SUFFIX_RE.sub("", str(col))
    if task_key is None:
      # Overall task columns show the raw task metric (Transcription: mean
      # WER, lower is better); only the Average is normalized.
      col_spec = MSEB_TASKS.get(base.lower())
      col_lower = (
          col_spec is not None
          and col_spec.metric_direction == MetricDirection.LOWER_IS_BETTER
      )
      labels[col] = f"{base} {_ARROW_DOWN if col_lower else _ARROW_UP}"
    elif col == "Task Average" and lower_better:
      labels[col] = f"Task Average (100 - {spec.primary_metric}) {_ARROW_UP}"
    elif col == "Task Average":
      labels[col] = f"{base} {_ARROW_UP}"
    else:
      labels[col] = f"{base} {_ARROW_DOWN if lower_better else _ARROW_UP}"
  return labels


# Integer-valued count columns, displayed without decimals.
_COUNT_COLUMNS = frozenset({"Rank", "Datasets", "Models Evaluated"})


def _numeric_cols(df: pd.DataFrame) -> List[str]:
  return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def table_datatypes(df: pd.DataFrame) -> List[str]:
  """Returns Gradio column datatypes: numeric columns sort as numbers."""
  numeric = set(_numeric_cols(df))
  return ["number" if c in numeric else "markdown" for c in df.columns]


# Sort keys for missing numeric cells (shown as "—"); far outside any score.
_MISSING_SORT_LOW = -1e9
_MISSING_SORT_HIGH = 1e9


def _is_missing_sentinel(value: Any) -> bool:
  return isinstance(value, (int, float)) and abs(value) >= _MISSING_SORT_HIGH


def build_table_value(
    df: pd.DataFrame, header_labels: Optional[Dict[str, str]] = None
) -> Any:
  """Wraps a display frame so Gradio sorts raw numbers but shows text.

  Numeric cells keep their float value while the Styler supplies the
  2-decimal / "—" display text. Missing scores get a sentinel at the "worse"
  end of the column (Gradio 6 sorts null cells unpredictably), so "—" sorts
  last when a column is sorted best-first.

  Args:
    df: Display frame from
      ``format_dataframe_for_display(numeric_scores=True)``.
    header_labels: Optional internal column name -> header label mapping.

  Returns:
    A Styler (or the relabeled empty frame) for ``gr.DataFrame(value=...)``.
  """
  out = df.rename(columns=header_labels or {})
  if out.empty:
    return out
  numeric = _numeric_cols(out)
  # Counts (Rank, Datasets, Models Evaluated) are integers: no decimals. Match
  # by name too, since a count column with missing values becomes float.
  integer = {
      c
      for c in numeric
      if pd.api.types.is_integer_dtype(out[c]) or c in _COUNT_COLUMNS
  }
  for col in numeric:
    if out[col].isna().any():
      lower_better = bool(_ARROW_DOWN_SUFFIX_RE.search(str(col)))
      out[col] = out[col].fillna(
          _MISSING_SORT_HIGH if lower_better else _MISSING_SORT_LOW
      )

  def _fmt(precision: int) -> Callable[[Any], str]:
    return lambda v: (
        format_score(None)
        if _is_missing_sentinel(v)
        else format_score(v, precision=precision)
    )

  formatters = {c: _fmt(0 if c in integer else 2) for c in numeric}
  return out.style.format(formatters)


def build_csv_export_df(
    source_df: pd.DataFrame,
    display_columns: Sequence[str],
    header_labels: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
  """Builds a plain CSV frame: numeric scores, plain model names, URL column.

  Args:
    source_df: Pre-formatting numeric frame in display row order (carries plain
      ``Model`` names and the ``url`` column).
    display_columns: Internal column names in display order (``Rank`` is
      regenerated as 1..N).
    header_labels: Optional header labels; direction arrows are stripped.

  Returns:
    DataFrame ready for ``write_summary_csv`` (missing scores stay NaN, so
    they export as empty cells).
  """
  src = source_df.reset_index(drop=True)
  # Collect columns first; inserting one at a time fragments wide frames.
  cols: Dict[str, Any] = {}
  for col in display_columns:
    if col == "Rank":
      cols["Rank"] = range(1, len(src) + 1)
    elif col in src.columns:
      cols[col] = src[col]
      if col == "Model" and "url" in src.columns:
        urls = src["url"].fillna("").astype(str)
        cols["Model URL"] = urls.where(urls.str.startswith("http"), "")
  out = pd.DataFrame(cols, index=src.index)
  csv_labels = {
      k: _ARROW_SUFFIX_RE.sub("", v) for k, v in (header_labels or {}).items()
  }
  return out.rename(columns=csv_labels)


def clean_nan_values(df: pd.DataFrame, placeholder: str = "—") -> pd.DataFrame:
  """Replaces all NaN/None values in DataFrame with a placeholder string."""
  return df.fillna(placeholder)


def export_dataframe_to_csv(df: pd.DataFrame, file_path: str) -> None:
  """Exports DataFrame to CSV with UTF-8 encoding."""
  df.to_csv(file_path, index=False, encoding="utf-8")


def export_dataframe_to_json(df: pd.DataFrame, file_path: str) -> None:
  """Exports DataFrame to JSON format."""
  df.to_json(file_path, orient="records", indent=2, force_ascii=False)


_CSV_DIR: Optional[str] = None
_RECENT_CSV_PATHS: dict[str, collections.deque[str]] = {}
_CSV_LOCK = threading.Lock()
_MAX_CACHED_CSVS_PER_PREFIX = 128


def _get_csv_export_dir() -> str:
  """Returns a private per-process temporary directory for CSV exports."""
  global _CSV_DIR
  if _CSV_DIR is None or not os.path.isdir(_CSV_DIR):
    _CSV_DIR = tempfile.mkdtemp(prefix="mseb_leaderboard_exports_")
  return _CSV_DIR


def write_summary_csv(
    df: pd.DataFrame,
    prefix: str = "mseb_summary_",
) -> str:
  """Writes formatted summary CSV to a bounded temp directory and returns its path."""
  clean = df if df is not None else pd.DataFrame()
  drop_cols = [
      c
      for c in clean.columns
      if c in ("entry_id", "top_model", "sub_config", "url")
      or str(c).endswith("__url")
  ]
  export_df = clean.drop(columns=drop_cols) if drop_cols else clean
  with _CSV_LOCK:
    export_dir = _get_csv_export_dir()
    fd, tmp_path = tempfile.mkstemp(
        prefix=prefix, suffix=".csv", dir=export_dir
    )
    os.close(fd)
    export_df.to_csv(tmp_path, index=False, encoding="utf-8")
    bucket = _RECENT_CSV_PATHS.setdefault(prefix, collections.deque())
    bucket.append(tmp_path)
    while len(bucket) > _MAX_CACHED_CSVS_PER_PREFIX:
      stale = bucket.popleft()
      try:
        if os.path.exists(stale):
          os.remove(stale)
      except OSError:
        pass
  return tmp_path
