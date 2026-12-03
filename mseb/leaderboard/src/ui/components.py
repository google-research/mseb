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

from typing import Dict, Optional

import gradio as gr
import pandas as pd
from src.config import TaskSpec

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
        <span class="mseb-brand-name">MSEB</span>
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
        "Speech, audio, and multimodal evaluation across 7 task families and"
        " multilingual datasets."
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


def create_column_selector(
    choices: list[str],
    default_selected: list[str],
    label: str = "Select Columns to Display:",
    show_label: bool = True,
) -> gr.CheckboxGroup:
  """Creates an interactive checkbox group for toggling visible columns."""
  return gr.CheckboxGroup(
      choices=choices,
      value=default_selected,
      label=label,
      show_label=show_label,
      elem_classes=["column-selector-group"],
      interactive=True,
  )


def resolve_table_column_widths(df: pd.DataFrame) -> Optional[list[str]]:
  """Returns readable explicit column widths so headers do not truncate."""
  if df is None or df.empty or not list(df.columns):
    return None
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
  return [known_widths.get(str(c), "130px") for c in df.columns]


def create_leaderboard_table(
    df: pd.DataFrame,
) -> gr.DataFrame:
  """Creates a Gradio DataFrame configured for tabular leaderboard presentation."""
  return gr.DataFrame(
      value=df,
      interactive=False,
      datatype="markdown",
      column_widths=resolve_table_column_widths(df),
      elem_classes=["leaderboard-table"],
      max_height=720,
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
  symbol = task_spec.metric_direction.symbol
  direction_desc = (
      "Higher is better"
      if task_spec.metric_direction.name == "HIGHER_IS_BETTER"
      else "Lower is better"
  )
  unit_desc = (
      "Percentage [0–100%]"
      if task_spec.default_unit == "percentage"
      else "Raw distance metric"
  )
  return f"""
    <div class="task-info-banner">
        <div class="task-info-title">{task_spec.display_name} ({symbol} {direction_desc})</div>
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
