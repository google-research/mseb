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

from typing import Any, Dict

import gradio as gr
import pandas as pd
from src.ui.components import create_leaderboard_table
from src.ui.components import create_search_bar
from src.ui.components import resolve_table_column_widths
from src.ui.tabs.about_tab import ABOUT_MARKDOWN
from src.ui.tabs.about_tab import CITATION_BUTTON_TEXT


def create_home_view() -> Dict[str, Any]:
  """Builds the Home overview, methodology, submission guide, and citation view."""
  gr.Markdown(ABOUT_MARKDOWN, elem_classes=["markdown-text"])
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


def create_models_view(initial_models_df: pd.DataFrame) -> Dict[str, Any]:
  """Builds the Models catalog section synced with Model filters."""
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
          " filters. Click <strong>Reset</strong> in the Filters pane to"
          " clear.</div>"
      ),
      visible=initial_models_df.empty,
  )
  table = create_leaderboard_table(initial_models_df)

  def _on_search(df: pd.DataFrame, query: str):
    filtered = _filter_df_by_text(df, query)
    return (
        f"## Models ({len(filtered)} matching)",
        gr.update(visible=filtered.empty),
        gr.update(
            value=filtered,
            column_widths=resolve_table_column_widths(filtered),
        ),
    )

  search_box.input(
      fn=_on_search,
      inputs=[models_state, search_box],
      outputs=[count_md, empty_html, table],
  )

  return {
      "state": models_state,
      "count_md": count_md,
      "search_box": search_box,
      "empty_html": empty_html,
      "table": table,
      "filter_fn": _filter_df_by_text,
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
          "No tasks match the active Task filters. Click <strong>Reset</strong>"
          " in the Filters pane to clear."
          "</div>"
      ),
      visible=initial_tasks_df.empty,
  )
  table = create_leaderboard_table(initial_tasks_df)

  def _on_search(df: pd.DataFrame, query: str):
    filtered = _filter_df_by_text(df, query)
    return (
        f"## Tasks ({len(filtered)} matching)",
        gr.update(visible=filtered.empty),
        gr.update(
            value=filtered,
            column_widths=resolve_table_column_widths(filtered),
        ),
    )

  search_box.input(
      fn=_on_search,
      inputs=[tasks_state, search_box],
      outputs=[count_md, empty_html, table],
  )

  return {
      "state": tasks_state,
      "count_md": count_md,
      "search_box": search_box,
      "empty_html": empty_html,
      "table": table,
      "filter_fn": _filter_df_by_text,
  }
