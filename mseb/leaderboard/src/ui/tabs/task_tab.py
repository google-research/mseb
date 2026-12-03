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

"""Task-specific Leaderboard Tab for MSEB Gradio Application."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import gradio as gr
import pandas as pd
from src.config import expand_task_subsets
from src.config import get_available_task_subsets
from src.config import MetricDirection
from src.config import MSEB_TASKS
from src.config import NON_DATASET_COLS
from src.config import TaskSpec
from src.data.aggregator import compute_dynamic_task_average
from src.data.aggregator import filter_leaderboard_df
from src.data.models import LeaderboardData
from src.ui.components import create_column_selector
from src.ui.components import create_leaderboard_table
from src.ui.components import create_search_bar
from src.ui.components import render_task_header_html
from src.ui.components import resolve_table_column_widths
from src.utils.formatting import format_dataframe_for_display
from src.utils.formatting import write_summary_csv


def extract_dataset_cols(df: Optional[pd.DataFrame]) -> List[str]:
  """Extracts ordered evaluated dataset column names from a task DataFrame."""
  if df is None or df.empty:
    return []
  return [
      c
      for c in df.columns
      if c not in NON_DATASET_COLS and not c.endswith("__url")
  ]


def create_task_tab(
    task_key: str,
    data: LeaderboardData,
    *,
    initial_task_df: Optional[pd.DataFrame] = None,
    return_handles: bool = False,
) -> Any:
  """Constructs a dedicated tab for an individual MSEB task."""
  task_key_clean = task_key.lower().strip()
  task_spec = MSEB_TASKS.get(
      task_key_clean,
      TaskSpec(
          key=task_key_clean,
          display_name=task_key_clean.capitalize(),
          col_name=f"{task_key_clean.capitalize()} ⬆️",
          primary_metric="Score",
          metric_direction=MetricDirection.HIGHER_IS_BETTER,
          category="speech",
          description=f"Evaluations for {task_key_clean}.",
          is_active=False,
      ),
  )

  tab_label = task_spec.display_name
  tab_id = f"tab-{task_key_clean}"

  if initial_task_df is not None:
    raw_task_df = initial_task_df
  else:
    raw_task_df = data.task_dfs.get(
        task_key_clean,
        pd.DataFrame(columns=["Model", "Tags", "Task Average"]),
    )
  dataset_cols = extract_dataset_cols(raw_task_df)

  with gr.TabItem(tab_label, id=tab_id) as tab:
    base_df_state = gr.State(value=raw_task_df)
    dataset_cols_state = gr.State(value=dataset_cols)
    user_subsets_state = gr.State(value=None)

    header_html = gr.HTML(
        value=render_task_header_html(
            task_spec, dataset_count=len(dataset_cols)
        )
    )

    empty_notice_html = gr.HTML(
        value=(
            '<div class="inactive-task-banner">'
            "⚠️ <strong>Note:</strong> No evaluated models match the active"
            f" filters for <strong>{task_spec.display_name}</strong>."
            "</div>"
        ),
        visible=(raw_task_df.empty or len(raw_task_df) == 0),
    )

    initial_subsets = get_available_task_subsets(task_key_clean, dataset_cols)
    initial_display_df = format_dataframe_for_display(
        raw_task_df,
        is_overall=False,
        task_key=task_key_clean,
        add_rank=True,
    )

    csv_prefix = f"mseb_{task_key_clean}_"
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
              value=write_summary_csv(initial_display_df, prefix=csv_prefix),
              size="sm",
              variant="secondary",
              scale=0,
              elem_classes=["mseb-compact-btn"],
          )
      with gr.Column(scale=3):
        with gr.Row(elem_classes=["column-selector-header"]):
          gr.Markdown(
              "**Select Task subsets:**",
              elem_classes=["selector-label"],
          )
          toggle_btn = gr.Button(
              "Deselect all" if initial_subsets else "Select all",
              size="sm",
              variant="secondary",
              scale=0,
              min_width=105,
              elem_classes=["toggle-all-btn"],
          )
        col_selector = create_column_selector(
            choices=initial_subsets,
            default_selected=initial_subsets,
            label="Select Task subsets:",
            show_label=False,
        )

    table = create_leaderboard_table(initial_display_df)

    def render_task_view(
        current_df: pd.DataFrame,
        available_datasets: List[str],
        search_query: str,
        selected_subsets: Optional[List[str]],
    ) -> Tuple[Any, Any, str]:
      if current_df is None or current_df.empty:
        empty_df = pd.DataFrame(
            columns=["Rank", "Model", "Tags", "Task Average"]
        )
        return (
            gr.update(
                value=empty_df,
                column_widths=resolve_table_column_widths(empty_df),
            ),
            gr.update(visible=True),
            write_summary_csv(empty_df, prefix=csv_prefix),
        )

      filtered = filter_leaderboard_df(
          current_df,
          search_query=search_query,
          selected_columns=None,
      )
      if filtered.empty:
        empty_df = pd.DataFrame(
            columns=["Rank", "Model", "Tags", "Task Average"]
        )
        return (
            gr.update(
                value=empty_df,
                column_widths=resolve_table_column_widths(empty_df),
            ),
            gr.update(visible=True),
            write_summary_csv(empty_df, prefix=csv_prefix),
        )

      expanded_datasets = expand_task_subsets(
          task_key_clean, selected_subsets, available_datasets
      )
      filtered = compute_dynamic_task_average(
          filtered,
          selected_dataset_columns=expanded_datasets,
          task_key=task_key_clean,
      )

      selected_set = set(expanded_datasets)
      ordered_selected_datasets = [
          c
          for c in available_datasets
          if c in selected_set and c in current_df.columns
      ]
      desired_cols = [
          "Model",
          "Tags",
          "Task Average",
      ] + ordered_selected_datasets
      for meta_col in ("entry_id", "top_model", "sub_config", "url"):
        if meta_col in current_df.columns and meta_col not in desired_cols:
          desired_cols.append(meta_col)
      for ds_col in ordered_selected_datasets:
        url_col = f"{ds_col}__url"
        if url_col in current_df.columns and url_col not in desired_cols:
          desired_cols.append(url_col)

      filtered = filtered[[c for c in desired_cols if c in filtered.columns]]
      formatted = format_dataframe_for_display(
          filtered,
          is_overall=False,
          task_key=task_key_clean,
          add_rank=True,
      )
      return (
          gr.update(
              value=formatted,
              column_widths=resolve_table_column_widths(formatted),
          ),
          gr.update(visible=formatted.empty),
          write_summary_csv(formatted, prefix=csv_prefix),
      )

    def sync_task_from_global(
        new_df: pd.DataFrame,
        search_query: str,
        user_pref_subsets: Optional[List[str]] = None,
    ) -> Tuple[Any, ...]:
      new_ds_cols = extract_dataset_cols(new_df)
      new_subsets = get_available_task_subsets(task_key_clean, new_ds_cols)
      if user_pref_subsets is None:
        selected_subsets = new_subsets
      else:
        selected_set = set(user_pref_subsets)
        selected_subsets = [s for s in new_subsets if s in selected_set]

      formatted, notice, csv_path = render_task_view(
          new_df, new_ds_cols, search_query, selected_subsets
      )
      return (
          new_df,
          new_ds_cols,
          render_task_header_html(task_spec, dataset_count=len(new_ds_cols)),
          gr.update(choices=new_subsets, value=selected_subsets),
          "Deselect all" if selected_subsets else "Select all",
          formatted,
          notice,
          csv_path,
      )

    search_box.input(
        fn=render_task_view,
        inputs=[base_df_state, dataset_cols_state, search_box, col_selector],
        outputs=[table, empty_notice_html, csv_download_btn],
    )

    def on_task_col_change(
        current_df: pd.DataFrame,
        available_datasets: List[str],
        search_query: str,
        selected_subsets: Optional[List[str]],
    ) -> Tuple[Optional[List[str]], Any, Any, str, str]:
      selected = selected_subsets if selected_subsets is not None else []
      available_subsets = get_available_task_subsets(
          task_key_clean, available_datasets
      )
      if available_subsets and set(selected) >= set(available_subsets):
        user_pref: Optional[List[str]] = None
      else:
        user_pref = list(selected)
      updated_df, notice, csv_path = render_task_view(
          current_df, available_datasets, search_query, selected
      )
      btn_label = (
          "Select all" if not selected or len(selected) == 0 else "Deselect all"
      )
      return user_pref, updated_df, notice, btn_label, csv_path

    col_selector.input(
        fn=on_task_col_change,
        inputs=[base_df_state, dataset_cols_state, search_box, col_selector],
        outputs=[
            user_subsets_state,
            table,
            empty_notice_html,
            toggle_btn,
            csv_download_btn,
        ],
    )

    def on_task_toggle_click(
        current_df: pd.DataFrame,
        available_datasets: List[str],
        search_query: str,
        current_selected: Optional[List[str]],
    ) -> Tuple[Optional[List[str]], List[str], str, Any, Any, str]:
      available_subsets = get_available_task_subsets(
          task_key_clean, available_datasets
      )
      if current_selected and len(current_selected) > 0:
        new_selected = []
        new_label = "Select all"
        user_pref: Optional[List[str]] = []
      else:
        new_selected = available_subsets
        new_label = "Deselect all" if new_selected else "Select all"
        user_pref = None
      updated_df, notice, csv_path = render_task_view(
          current_df, available_datasets, search_query, new_selected
      )
      return user_pref, new_selected, new_label, updated_df, notice, csv_path

    toggle_btn.click(
        fn=on_task_toggle_click,
        inputs=[base_df_state, dataset_cols_state, search_box, col_selector],
        outputs=[
            user_subsets_state,
            col_selector,
            toggle_btn,
            table,
            empty_notice_html,
            csv_download_btn,
        ],
    )

  if return_handles:
    return {
        "tab": tab,
        "task_key": task_key_clean,
        "base_df_state": base_df_state,
        "dataset_cols_state": dataset_cols_state,
        "user_subsets_state": user_subsets_state,
        "header_html": header_html,
        "col_selector": col_selector,
        "toggle_btn": toggle_btn,
        "search_box": search_box,
        "table": table,
        "empty_notice_html": empty_notice_html,
        "csv_download_btn": csv_download_btn,
        "sync_task_from_global": sync_task_from_global,
        "on_task_col_change": on_task_col_change,
        "on_task_toggle_click": on_task_toggle_click,
    }
  return tab
