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

"""Reusable UI components for the MSEB Gradio Leaderboard."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import gradio as gr
import pandas as pd
from src.config import MetricDirection
from src.config import TaskSpec
from src.utils.formatting import build_table_value
from src.utils.formatting import table_datatypes

GITHUB_URL = "https://github.com/google-research/mseb"
PAPER_URL = (
    "https://proceedings.neurips.cc/paper_files/paper/2025/file/"
    "2c878aec1c052a835511c262033ad348-Paper-Datasets_and_Benchmarks_Track.pdf"
)
DOCS_URL = "https://github.com/google-research/mseb/tree/main/docs"


def render_brand_html() -> str:
  """Renders the compact brand mark inside the sticky top bar."""
  return """
    <div class="mseb-brand-wrap">
        <span class="mseb-brand-badge">M</span>
        <span class="mseb-brand-name">MSEB
          <span class="mseb-brand-preview">Preview</span></span>
    </div>
    """


def render_topbar_links_html() -> str:
  """Renders GitHub, NeurIPS 2025 Paper, and Documentation links for the top bar."""
  github_svg = (
      '<svg width="15" height="15" viewBox="0 0 16 16" fill="currentColor"'
      ' aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53'
      " 5.47 7.59.4.07.55-.17.55-.38"
      " 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01"
      " 1.08.58 1.23.82.72 1.21 1.87.87"
      " 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95"
      " 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18"
      " 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16"
      " 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65"
      " 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0"
      ' .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>'
  )
  paper_svg = (
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none"'
      ' stroke="currentColor" stroke-width="2" stroke-linecap="round"'
      ' stroke-linejoin="round" aria-hidden="true"><path d="M4 19.5A2.5 2.5 0'
      ' 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4'
      ' 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>'
  )
  doc_svg = (
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none"'
      ' stroke="currentColor" stroke-width="2" stroke-linecap="round"'
      ' stroke-linejoin="round" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2'
      ' 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8'
      ' 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17"'
      ' x2="8" y2="17"/></svg>'
  )
  return f"""
    <div class="mseb-ext-links">
        <a class="mseb-ext-link" href="{GITHUB_URL}" target="_blank" rel="noopener noreferrer">
            {github_svg} GitHub ↗
        </a>
        <a class="mseb-ext-link" href="{PAPER_URL}" target="_blank" rel="noopener noreferrer">
            {paper_svg} NeurIPS 2025 Paper ↗
        </a>
        <a class="mseb-ext-link" href="{DOCS_URL}" target="_blank" rel="noopener noreferrer">
            {doc_svg} Documentation ↗
        </a>
    </div>
    """


def render_hero_card_html(
    kpis: Optional[Dict[str, int]] = None,
    *,
    section_title: str = "MSEB Benchmarks",
    section_desc: str = (
        "Speech, audio, and multimodal evaluation across multilingual datasets."
    ),
) -> str:
  """Renders a compact MAEB-inspired benchmark summary banner with live KPIs."""
  stats = kpis or {}
  a_lang = int(stats.get("active_langs", 0))
  t_lang = int(stats.get("total_langs", a_lang))
  a_task = int(stats.get("active_tasks", 0))
  t_task = int(stats.get("total_tasks", a_task))
  a_type = int(stats.get("active_types", 0))
  t_type = int(stats.get("total_types", a_type))
  a_mod = int(stats.get("active_models", 0))
  t_mod = int(stats.get("total_models", a_mod))

  def _kpi(val: int, tot: int, label: str) -> str:
    sub = f"of {tot}" if val != tot else "total"
    return (
        '<div class="mseb-kpi">'
        f'<div class="mseb-kpi-val">{val}</div>'
        f'<div class="mseb-kpi-sub">{sub}</div>'
        f'<div class="mseb-kpi-label">{label}</div>'
        "</div>"
    )

  return f"""
    <div class="mseb-hero-wrap">
    <section class="mseb-hero-card" aria-label="MSEB Summary">
        <div>
            <div class="mseb-hero-title-row">
                <h1 class="mseb-hero-title">{section_title}</h1>
                <span class="mseb-version-badge">v1</span>
            </div>
            <p class="mseb-hero-sub">{section_desc}</p>
        </div>
        <div class="mseb-hero-kpis">
            {_kpi(a_lang, t_lang, "Languages")}
            {_kpi(a_task, t_task, "Tasks")}
            {_kpi(a_type, t_type, "Task Types")}
            {_kpi(a_mod, t_mod, "Models")}
        </div>
    </section>
    </div>
    """


def create_header() -> gr.HTML:
  """Backward-compatible wrapper returning the brand HTML banner."""
  return gr.HTML(render_brand_html())


def create_search_bar(
    placeholder: str = "🔍 Search models by name or org...",
    label: str = "Search Models",
) -> gr.Textbox:
  """Creates a single-line text input component for dynamic filtering."""
  return gr.Textbox(
      show_label=False,
      placeholder=placeholder,
      label=label,
      lines=1,
      max_lines=1,
      elem_classes=["search-input"],
      interactive=True,
  )


def extract_choice_values(choices: Sequence[Any]) -> List[Any]:
  """Returns underlying option values from plain or (label, value) choices."""
  return [c[1] if isinstance(c, (tuple, list)) else c for c in choices]


def reset_sync_preferences(
    model_search: str,
    overall_user_cols: Optional[List[str]],
    models_search: str,
    tasks_search: str,
    *task_user_subsets: Optional[List[str]],
) -> List[Any]:
  """Returns the filter-sync preference inputs as the Filters Reset sets them.

  Clears the model name filter, the Overall column choice, and every task tab's
  subset choice (None means "all subsets"), all of which live in the Filters
  pane. The Models and Tasks directory searches sit outside it and are kept.

  Args:
    model_search: Model name filter text.
    overall_user_cols: User's Overall column choice, or None for the default.
    models_search: Models directory search text.
    tasks_search: Tasks directory search text.
    *task_user_subsets: Each task tab's subset choice, or None for the default.

  Returns:
    The arguments in the same order, with the Filters-pane preferences cleared.
  """
  del model_search, overall_user_cols  # Reset to defaults below.
  return [
      "",
      None,
      models_search,
      tasks_search,
      *([None] * len(task_user_subsets)),
  ]


def resolve_selection_toggle_label(
    selected: Optional[Sequence[Any]],
    choices: Sequence[Any],
) -> str:
  """Returns 'Clear' when every option is selected, otherwise 'All'."""
  values = extract_choice_values(choices)
  if not values:
    return "All"
  selected_set = set(selected or [])
  return "Clear" if selected_set.issuperset(values) else "All"


def create_column_selector(
    choices: list[str],
    default_selected: list[str],
    label: str = "Select Columns to Display:",
    show_label: bool = True,
    elem_id: Optional[str] = None,
) -> gr.CheckboxGroup:
  """Creates an interactive checkbox group for toggling visible columns."""
  return gr.CheckboxGroup(
      choices=choices,
      value=default_selected,
      label=label,
      show_label=show_label,
      elem_id=elem_id,
      elem_classes=["column-selector-group"],
      interactive=True,
  )


def resolve_table_column_widths(
    df: pd.DataFrame, header_labels: Optional[Dict[str, str]] = None
) -> Optional[list[str]]:
  """Returns readable explicit column widths so headers do not truncate."""
  if df is None or df.empty or not list(df.columns):
    return None
  labels = header_labels or {}
  known_widths = {
      "Rank": "52px",
      "Model": "188px",
      "Tags": "165px",
      "Average ⬆️": "104px",
      "Task Average": "116px",
      "Classification": "140px",
      "Clustering": "106px",
      "Reasoning": "114px",
      "Reranking": "110px",
      "Retrieval": "104px",
      "Segmentation": "132px",
      "Transcription": "132px",
      "Organization": "106px",
      "Weights": "100px",
      "Variant": "116px",
      "Params": "68px",
      "Architecture": "205px",
      "Overall Avg ⬆️": "116px",
      "Datasets": "78px",
      "Evaluated Categories": "200px",
      "Dataset": "225px",
      "Category": "155px",
      "Visibility": "96px",
      "Domain(s)": "175px",
      "Type": "110px",
      "Language(s)": "124px",
      "Language Group(s)": "156px",
      "Primary Metric": "128px",
      "Models Evaluated": "136px",
  }

  def _width(col: Any) -> str:
    known_px = int(known_widths.get(str(col), "130px")[:-2])
    label = labels.get(col)
    if label is None:
      return f"{known_px}px"
    # Fit the arrow-suffixed header: ~8.2px/char in the 0.81rem bold font plus
    # padding and the column's ⋮ menu button.
    fit_px = min(int(len(label) * 8.2) + 44, _MAX_LABEL_WIDTH_PX)
    return f"{max(known_px, fit_px)}px"

  # Size every column: Gradio 6 sizes unlisted columns from their content,
  # which wraps long dataset headers onto several lines in narrow columns.
  return [_width(c) for c in df.columns]


_MAX_LABEL_WIDTH_PX = 280


def table_payload(
    display_df: pd.DataFrame, header_labels: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
  """Returns gr.DataFrame / gr.update kwargs for a numeric display frame.

  Args:
    display_df: Frame from ``format_dataframe_for_display(numeric_scores=True)``
      (or any frame with numeric score columns).
    header_labels: Optional internal column name -> header label mapping.

  Returns:
    Dict with ``value`` (Styler with formatted display text), ``datatype``
    (numeric columns sort numerically), and ``column_widths``.
  """
  return {
      "value": build_table_value(display_df, header_labels),
      "datatype": table_datatypes(display_df),
      "column_widths": resolve_table_column_widths(display_df, header_labels),
  }


def build_display_meta(
    source_df: Optional[pd.DataFrame],
    display_df: pd.DataFrame,
    average_col: str,
) -> Dict[str, Any]:
  """Builds row/column metadata used to resolve table clicks into details.

  Args:
    source_df: Pre-formatting DataFrame (row order matches ``display_df``)
      carrying ``entry_id`` and the numeric ``average_col``.
    display_df: Formatted DataFrame shown in the Gradio table.
    average_col: Name of the dynamically recomputed average column.

  Returns:
    Dict with ``entry_ids`` (row order), ``columns`` (display order), and
    ``avg_by_entry_id`` (the average value currently shown per row).
  """
  if (
      source_df is None
      or source_df.empty
      or "entry_id" not in source_df.columns
  ):
    return {
        "entry_ids": [],
        "columns": list(display_df.columns),
        "avg_by_entry_id": {},
    }
  entry_ids = list(source_df["entry_id"].astype(str))
  avg_by_entry_id = (
      dict(zip(entry_ids, source_df[average_col]))
      if average_col in source_df.columns
      else {}
  )
  return {
      "entry_ids": entry_ids,
      "columns": list(display_df.columns),
      "avg_by_entry_id": avg_by_entry_id,
  }


def create_csv_download_button(csv_path: str) -> gr.DownloadButton:
  """Creates the compact Download CSV button for a leaderboard table.

  CSS floats it at the right end of the benchmark tab strip, next to the
  table it exports, so it takes no vertical space of its own.

  Args:
    csv_path: Path of the initial CSV export.

  Returns:
    The DownloadButton component.
  """
  return gr.DownloadButton(
      label="⤓ CSV",
      value=csv_path,
      size="sm",
      variant="secondary",
      scale=0,
      min_width=0,
      elem_classes=["mseb-csv-float"],
  )


def create_leaderboard_table(
    df: pd.DataFrame,
    header_labels: Optional[Dict[str, str]] = None,
    pinned_columns: int = 2,
    ranked: bool = False,
) -> gr.DataFrame:
  """Creates a Gradio DataFrame configured for tabular leaderboard presentation.

  Args:
    df: Display frame.
    header_labels: Optional internal column name -> header label mapping.
    pinned_columns: Leading columns kept visible while the table scrolls
      sideways (Rank and Model on leaderboards).
    ranked: Whether this is a Rank / Model / Tags / scores leaderboard, whose
      Rank and score headers are centered over their values.

  Returns:
    The configured DataFrame component.
  """
  return gr.DataFrame(
      **table_payload(df, header_labels),
      interactive=False,
      # No fullscreen / copy toolbar (Gradio 6 shows both by default); it adds
      # an empty-looking strip above the table. CSV export covers copying.
      buttons=[],
      pinned_columns=pinned_columns,
      elem_classes=(
          ["leaderboard-table", f"mseb-pin-{pinned_columns}"]
          + (["mseb-ranked-table"] if ranked else [])
      ),
      # High cap so Gradio buffers enough rows; CSS bounds the visible height
      # to the viewport (see .leaderboard-table in styles.py).
      max_height=2400,
      wrap=True,
  )


def create_task_header(
    task_spec: TaskSpec,
    dataset_count: int = 0,
) -> gr.HTML:
  """Renders task description and primary metric info callout banner."""
  return gr.HTML(
      render_task_header_html(task_spec, dataset_count=dataset_count)
  )


def render_task_header_html(
    task_spec: TaskSpec,
    dataset_count: int = 0,
) -> str:
  """Returns HTML string for a category task banner with dynamic count."""
  metric = task_spec.primary_metric
  if task_spec.metric_direction == MetricDirection.LOWER_IS_BETTER:
    direction_desc = (
        f"↓ lower {metric} is better; Task Average = 100 - {metric}, ↑ higher"
        " is better"
    )
  else:
    direction_desc = "↑ Higher is better"
  unit_desc = (
      "Percentage [0–100%]"
      if task_spec.default_unit == "percentage"
      else "Raw distance metric"
  )
  return f"""
    <div class="task-info-banner">
        <div class="task-info-title">{task_spec.display_name} ({direction_desc})</div>
        <div class="task-info-desc">
            {task_spec.description} &bull;
            <strong>Primary Metric:</strong> <code>{task_spec.primary_metric}</code> ({unit_desc}) &bull;
            <strong>Evaluated Datasets:</strong> {dataset_count}
        </div>
    </div>
    """


def create_inactive_task_notice(task_spec: TaskSpec) -> gr.HTML:
  """Renders a notice for tasks with no evaluation records in the active results catalog."""
  html = f"""
    <div class="inactive-task-banner">
        ⚠️ <strong>Note:</strong> No evaluated models match the active filters for
        <strong>{task_spec.display_name}</strong>.
    </div>
    """
  return gr.HTML(html)
