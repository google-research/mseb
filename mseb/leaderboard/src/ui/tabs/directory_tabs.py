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

"""Home, Models, and Tasks directory views for the MSEB Leaderboard."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

import gradio as gr
import pandas as pd
from src.ui.components import create_leaderboard_table
from src.ui.components import create_search_bar
from src.ui.components import table_payload
from src.ui.tabs.about_tab import CITATION_BUTTON_TEXT
from src.ui.tabs.about_tab import render_about_markdown

MODELS_HEADER_LABELS = {"Overall Avg ⬆️": "Overall Avg ↑"}
_MD_LINK_TEXT_RE = re.compile(r"^\[(.*)\]\([^)]*\)$")


def create_home_view(kpis: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
  """Builds the Home overview, methodology, submission guide, and citation view."""
  gr.Markdown(render_about_markdown(kpis), elem_classes=["markdown-text"])
  with gr.Accordion("BibTeX Citation", open=True):
    gr.Textbox(
        value=CITATION_BUTTON_TEXT.strip(),
        label="Copy BibTeX Citation",
        lines=8,
        elem_id="citation-textbox",
        show_copy_button=True,
        interactive=False,
    )
  return {}


def _filter_df_by_text(df: pd.DataFrame | None, query: str) -> pd.DataFrame:
  if df is None:
    return pd.DataFrame()
  clean = (query or "").strip().lower()
  if not clean or df.empty:
    return df
  mask = pd.Series(False, index=df.index)
  for col in df.columns:
    mask |= df[col].astype(str).str.lower().str.contains(clean, regex=False)
  return df[mask].reset_index(drop=True)


def filter_models_by_name(df: pd.DataFrame | None, query: str) -> pd.DataFrame:
  """Keeps rows whose Model name (link text, not URL) contains the query."""
  if df is None:
    return pd.DataFrame()
  clean = (query or "").strip().lower()
  if not clean or df.empty or "Model" not in df.columns:
    return df
  names = (
      df["Model"].astype(str).str.replace(_MD_LINK_TEXT_RE, r"\1", regex=True)
  )
  return df[names.str.lower().str.contains(clean, regex=False)].reset_index(
      drop=True
  )


def render_models_view(
    df: pd.DataFrame | None, table_query: str, name_query: str
) -> Tuple[str, Any, Any]:
  """Returns (count markdown, empty-banner update, table update)."""
  filtered = _filter_df_by_text(
      filter_models_by_name(df, name_query), table_query
  )
  return (
      f"## Models ({len(filtered)} matching)",
      gr.update(visible=filtered.empty),
      gr.update(**table_payload(filtered, MODELS_HEADER_LABELS)),
  )


def render_tasks_view(
    df: pd.DataFrame | None, table_query: str
) -> Tuple[str, Any, Any]:
  """Returns (count markdown, empty-banner update, table update)."""
  filtered = _filter_df_by_text(df, table_query)
  return (
      f"## Tasks ({len(filtered)} matching)",
      gr.update(visible=filtered.empty),
      gr.update(**table_payload(filtered)),
  )


def create_models_view(
    initial_models_df: pd.DataFrame,
    name_filter_box: Optional[gr.Textbox] = None,
) -> Dict[str, Any]:
  """Builds the Models catalog section synced with Model filters.

  Args:
    initial_models_df: Models catalog frame.
    name_filter_box: Shared sidebar Model Name filter; when given, its input
      also re-filters this view.

  Returns:
    Component handles for wiring global filter updates.
  """
  models_state = gr.State(value=initial_models_df)
  count_md = gr.Markdown(
      f"## Models ({len(initial_models_df)} matching)",
      elem_classes=["markdown-text"],
  )
  search_box = create_search_bar(
      placeholder=(
          "🔍 Filter models table by name, organization, or architecture..."
      ),
      label="Filter Models Table",
  )
  empty_html = gr.HTML(
      value=(
          '<div class="empty-filter-banner">No models match the active Model'
          " filters or search query. Clear the search box or click"
          " <strong>Reset</strong> in the Filters pane to restore all"
          " models.</div>"
      ),
      visible=initial_models_df.empty,
  )
  table = create_leaderboard_table(
      initial_models_df, MODELS_HEADER_LABELS, pinned_columns=1
  )

  if name_filter_box is None:
    name_filter_box = gr.Textbox(value="", visible=False)
  for trigger in (search_box, name_filter_box):
    trigger.input(
        fn=render_models_view,
        inputs=[models_state, search_box, name_filter_box],
        outputs=[count_md, empty_html, table],
    )

  return {
      "state": models_state,
      "count_md": count_md,
      "search_box": search_box,
      "empty_html": empty_html,
      "table": table,
  }


def create_tasks_view(initial_tasks_df: pd.DataFrame) -> Dict[str, Any]:
  """Builds the Tasks catalog section synced with Task filters."""
  tasks_state = gr.State(value=initial_tasks_df)
  count_md = gr.Markdown(
      f"## Tasks ({len(initial_tasks_df)} matching)",
      elem_classes=["markdown-text"],
  )
  search_box = create_search_bar(
      placeholder=(
          "🔍 Filter tasks table by dataset, domain, language, or type..."
      ),
      label="Filter Tasks Table",
  )
  empty_html = gr.HTML(
      value=(
          '<div class="empty-filter-banner">'
          "No tasks match the active Task filters or search query. Clear the"
          " search box or click <strong>Reset</strong> in the Filters pane to"
          " restore all tasks."
          "</div>"
      ),
      visible=initial_tasks_df.empty,
  )
  table = create_leaderboard_table(initial_tasks_df, pinned_columns=1)

  search_box.input(
      fn=render_tasks_view,
      inputs=[tasks_state, search_box],
      outputs=[count_md, empty_html, table],
  )

  return {
      "state": tasks_state,
      "count_md": count_md,
      "search_box": search_box,
      "empty_html": empty_html,
      "table": table,
  }
