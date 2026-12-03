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

"""Overall Leaderboard Tab for the MSEB Gradio Application."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import gradio as gr
import pandas as pd
from src.config import ORDERED_TASK_KEYS
from src.data.aggregator import compute_dynamic_overall_average
from src.data.aggregator import filter_leaderboard_df
from src.data.models import LeaderboardData
from src.ui.components import create_column_selector
from src.ui.components import create_leaderboard_table
from src.ui.components import create_search_bar
from src.ui.components import resolve_table_column_widths
from src.utils.formatting import format_dataframe_for_display
from src.utils.formatting import write_summary_csv


def _empty_notice_html(visible: bool) -> Any:
  return gr.update(
      value=(
          '<div class="empty-filter-banner">'
          "No models match the active Model and Task filters. Click "
          "<strong>Reset</strong> in the Filters pane to restore all models."
          "</div>"
      ),
      visible=visible,
  )


def create_overall_tab(
    data: LeaderboardData,
    *,
    initial_overall_df: Optional[pd.DataFrame] = None,
    return_handles: bool = False,
) -> Any:
  """Constructs the Overall summary leaderboard tab."""
  base_initial = (
      initial_overall_df if initial_overall_df is not None else data.overall_df
  )
  task_column_choices = [t.capitalize() for t in ORDERED_TASK_KEYS]

  with gr.TabItem("Overall", id="tab-overall") as tab:
    gr.Markdown(
        """
            ## Overall MSEB Leaderboard
            Models are ranked by their **Average ⬆️** score — the macro-average
            of normalized task scores (scaled to 0–100 where higher is better).
            Use the search box to filter models, toggle visible task columns, or
            refine scope from the **Filters** pane.
            """,
        elem_classes=["markdown-text"],
    )

    base_df_state = gr.State(value=base_initial)
    has_task_filter_state = gr.State(value=False)
    initial_display_df = format_dataframe_for_display(
        base_initial,
        is_overall=True,
        add_rank=True,
    )

    with gr.Row(elem_classes=["filter-panel"]):
      with gr.Column(scale=2, min_width=240):
        with gr.Row(elem_classes=["mseb-search-download-row"]):
          search_box = create_search_bar(
              placeholder=(
                  "🔍 Model name filter (e.g. 'gemini', 'whisper', 'gemma')..."
              ),
              label="Model name filter",
          )
          csv_download_btn = gr.DownloadButton(
              label="📥 Download CSV",
              value=write_summary_csv(
                  initial_display_df, prefix="mseb_overall_"
              ),
              size="sm",
              variant="secondary",
              scale=0,
              elem_classes=["mseb-compact-btn"],
          )
      with gr.Column(scale=3):
        with gr.Row(elem_classes=["column-selector-header"]):
          gr.Markdown(
              "**Visible Task Columns:**", elem_classes=["selector-label"]
          )
          toggle_btn = gr.Button(
              "Deselect all",
              size="sm",
              variant="secondary",
              scale=0,
              min_width=105,
              elem_classes=["toggle-all-btn"],
          )
        col_selector = create_column_selector(
            choices=task_column_choices,
            default_selected=task_column_choices,
            label="Visible Task Columns:",
            show_label=False,
        )

    if base_initial.empty:
      empty_html = (
          '<div class="empty-filter-banner">'
          "No models match the active filters."
          "</div>"
      )
    else:
      empty_html = ""
    empty_banner = gr.HTML(
        value=empty_html,
        visible=base_initial.empty,
    )

    table = create_leaderboard_table(initial_display_df)

    def render_overall_view(
        base_df: pd.DataFrame,
        search_query: str,
        selected_tasks: Optional[List[str]],
        has_task_filter: bool = False,
    ) -> Tuple[Any, Any, str]:
      if selected_tasks is None:
        selected_tasks = task_column_choices
      if base_df is None or base_df.empty:
        empty_df = pd.DataFrame(columns=["Rank", "Model", "Tags", "Average ⬆️"])
        return (
            gr.update(
                value=empty_df,
                column_widths=resolve_table_column_widths(empty_df),
            ),
            _empty_notice_html(True),
            write_summary_csv(empty_df, prefix="mseb_overall_"),
        )

      filtered = filter_leaderboard_df(
          base_df,
          search_query=search_query,
          selected_columns=None,
      )
      if filtered.empty:
        empty_df = pd.DataFrame(columns=["Rank", "Model", "Tags", "Average ⬆️"])
        return (
            gr.update(
                value=empty_df,
                column_widths=resolve_table_column_widths(empty_df),
            ),
            _empty_notice_html(True),
            write_summary_csv(empty_df, prefix="mseb_overall_"),
        )

      if selected_tasks and has_task_filter:
        non_empty_tasks = [
            c
            for c in selected_tasks
            if c in base_df.columns and base_df[c].notna().any()
        ]
        avg_cols = non_empty_tasks if non_empty_tasks else list(selected_tasks)
      elif selected_tasks:
        avg_cols = list(selected_tasks)
      else:
        avg_cols = []

      filtered = compute_dynamic_overall_average(
          filtered,
          selected_task_columns=avg_cols,
      )

      selected_set = set(selected_tasks)
      ordered_selected_tasks = [
          c
          for c in task_column_choices
          if c in selected_set and c in filtered.columns
      ]
      desired_cols = ["Model", "Tags", "Average ⬆️"] + ordered_selected_tasks
      for meta_col in ("entry_id", "top_model", "sub_config", "url"):
        if meta_col in filtered.columns and meta_col not in desired_cols:
          desired_cols.append(meta_col)
      for task_col in ordered_selected_tasks:
        url_col = f"{task_col}__url"
        if url_col in filtered.columns and url_col not in desired_cols:
          desired_cols.append(url_col)

      filtered = filtered[[c for c in desired_cols if c in filtered.columns]]
      formatted = format_dataframe_for_display(
          filtered,
          is_overall=True,
          add_rank=True,
      )
      return (
          gr.update(
              value=formatted,
              column_widths=resolve_table_column_widths(formatted),
          ),
          _empty_notice_html(formatted.empty),
          write_summary_csv(formatted, prefix="mseb_overall_"),
      )

    def sync_overall_from_global(
        new_df: pd.DataFrame,
        search_query: str,
        selected_tasks: Optional[List[str]],
        has_task_filter: bool = False,
    ) -> Tuple[Any, bool, Any, Any, str]:
      disp, notice, csv_path = render_overall_view(
          new_df,
          search_query,
          selected_tasks,
          has_task_filter=bool(has_task_filter),
      )
      return new_df, bool(has_task_filter), disp, notice, csv_path

    search_box.input(
        fn=render_overall_view,
        inputs=[
            base_df_state,
            search_box,
            col_selector,
            has_task_filter_state,
        ],
        outputs=[table, empty_banner, csv_download_btn],
    )

    def on_col_selector_change(
        base_df: pd.DataFrame,
        search_query: str,
        selected_tasks: Optional[List[str]],
        has_task_filter: bool = False,
    ) -> Tuple[Any, Any, str, str]:
      selected = selected_tasks if selected_tasks is not None else []
      updated_df, notice, csv_path = render_overall_view(
          base_df,
          search_query,
          selected,
          has_task_filter=has_task_filter,
      )
      btn_label = (
          "Select all" if not selected or len(selected) == 0 else "Deselect all"
      )
      return updated_df, notice, btn_label, csv_path

    col_selector.input(
        fn=on_col_selector_change,
        inputs=[
            base_df_state,
            search_box,
            col_selector,
            has_task_filter_state,
        ],
        outputs=[table, empty_banner, toggle_btn, csv_download_btn],
    )

    def on_toggle_btn_click(
        base_df: pd.DataFrame,
        search_query: str,
        current_selected: Optional[List[str]],
        has_task_filter: bool = False,
    ) -> Tuple[List[str], str, Any, Any, str]:
      if current_selected and len(current_selected) > 0:
        new_selected = []
        new_label = "Select all"
      else:
        new_selected = task_column_choices
        new_label = "Deselect all"
      updated_df, notice, csv_path = render_overall_view(
          base_df,
          search_query,
          new_selected,
          has_task_filter=has_task_filter,
      )
      return new_selected, new_label, updated_df, notice, csv_path

    toggle_btn.click(
        fn=on_toggle_btn_click,
        inputs=[
            base_df_state,
            search_box,
            col_selector,
            has_task_filter_state,
        ],
        outputs=[
            col_selector,
            toggle_btn,
            table,
            empty_banner,
            csv_download_btn,
        ],
    )

  if return_handles:
    return {
        "tab": tab,
        "base_df_state": base_df_state,
        "has_task_filter_state": has_task_filter_state,
        "search_box": search_box,
        "col_selector": col_selector,
        "toggle_btn": toggle_btn,
        "empty_banner": empty_banner,
        "table": table,
        "csv_download_btn": csv_download_btn,
        "render_overall_view": render_overall_view,
        "sync_overall_from_global": sync_overall_from_global,
    }
  return tab
