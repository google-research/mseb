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

from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import pandas as pd
from src.config import ORDERED_TASK_KEYS
from src.data.aggregator import compute_dynamic_overall_average
from src.data.aggregator import filter_leaderboard_df
from src.data.models import LeaderboardData
from src.ui.components import build_display_meta
from src.ui.components import create_column_selector
from src.ui.components import create_leaderboard_table
from src.ui.components import resolve_selection_toggle_label
from src.ui.components import table_payload
from src.utils.formatting import build_csv_export_df
from src.utils.formatting import format_dataframe_for_display
from src.utils.formatting import score_header_labels
from src.utils.formatting import write_summary_csv


def _empty_notice_html(visible: bool) -> Any:
  return gr.update(
      value=(
          '<div class="empty-filter-banner">'
          "No models match the active filters or search query. Clear the search"
          " box or click <strong>Reset</strong> in the Filters pane to restore"
          " all models."
          "</div>"
      ),
      visible=visible,
  )


def create_overall_tab(
    data: LeaderboardData,
    *,
    initial_overall_df: Optional[pd.DataFrame] = None,
    initial_available_cols: Optional[List[str]] = None,
    search_box: Optional[gr.Textbox] = None,
    column_selector: Optional[gr.CheckboxGroup] = None,
    column_toggle_btn: Optional[gr.Button] = None,
    return_handles: bool = False,
) -> Any:
  """Constructs the Overall summary leaderboard tab.

  Args:
    data: Loaded leaderboard data.
    initial_overall_df: Initial (filtered) Overall frame.
    initial_available_cols: Task columns with data under the initial filters.
    search_box: Shared Model Name filter rendered elsewhere (e.g. sidebar).
    column_selector: Visible Task Columns checkbox group rendered elsewhere (the
      Filters pane); created inside the tab when None.
    column_toggle_btn: Clear / All button for ``column_selector``; required when
      ``column_selector`` is given.
    return_handles: Return component handles instead of the TabItem.

  Returns:
    The TabItem, or a dict of handles when ``return_handles`` is True.
  """
  base_initial = (
      initial_overall_df if initial_overall_df is not None else data.overall_df
  )
  task_column_choices = [t.capitalize() for t in ORDERED_TASK_KEYS]
  if initial_available_cols is not None:
    resolved_initial_cols = [
        c for c in task_column_choices if c in set(initial_available_cols)
    ]
  else:
    resolved_initial_cols = [
        c
        for c in task_column_choices
        if c in base_initial.columns and base_initial[c].notna().any()
    ]
    if not resolved_initial_cols:
      resolved_initial_cols = list(task_column_choices)

  with gr.TabItem("Overall", id="tab-overall") as tab:
    gr.Markdown(
        """
            ## Overall MSEB Leaderboard
            Models are ranked by their **Average ↑** score — the macro-average
            of normalized task scores (scaled to 0–100 where higher is better).
            Header arrows show which direction is better (↑ higher, ↓ lower).
            Choose visible task columns, filter models by name, and refine
            scope from the **Filters** pane.
            """,
        elem_classes=["markdown-text"],
    )

    base_df_state = gr.State(value=base_initial)
    has_task_filter_state = gr.State(value=False)
    available_cols_state = gr.State(value=list(resolved_initial_cols))
    user_cols_state = gr.State(value=None)

    initial_cols_subset = [
        c
        for c in (
            ["Model", "Tags", "Average ⬆️"]
            + resolved_initial_cols
            + ["entry_id", "top_model", "sub_config", "url"]
            + [f"{c}__url" for c in resolved_initial_cols]
        )
        if c in base_initial.columns
    ]
    initial_display_df = format_dataframe_for_display(
        base_initial[initial_cols_subset]
        if not base_initial.empty and initial_cols_subset
        else base_initial,
        is_overall=True,
        add_rank=True,
        numeric_scores=True,
    )
    initial_labels = score_header_labels(initial_display_df.columns)
    initial_display_meta: Dict[str, Any] = {
        **build_display_meta(base_initial, initial_display_df, "Average ⬆️"),
        "avg_cols": list(resolved_initial_cols),
    }
    display_meta_state = gr.State(value=initial_display_meta)

    if search_box is None:
      # Standalone use (e.g. tests): a hidden, always-empty model filter.
      search_box = gr.Textbox(value="", visible=False)

    selector_in_tab = column_selector is None
    panel_classes = ["filter-panel"]
    if not selector_in_tab:
      # Only the Download CSV button remains here: no card, right-aligned.
      panel_classes.append("mseb-csv-only-panel")
    with gr.Row(elem_classes=panel_classes):
      with gr.Column():
        with gr.Row(elem_classes=["column-selector-header"]):
          if selector_in_tab:
            gr.Markdown(
                "**Visible Task Columns:**", elem_classes=["selector-label"]
            )
            toggle_btn = gr.Button(
                resolve_selection_toggle_label(
                    resolved_initial_cols, resolved_initial_cols
                ),
                size="sm",
                variant="secondary",
                scale=0,
                min_width=64,
                elem_classes=["toggle-all-btn", "mseb-compact-btn"],
            )
          else:
            toggle_btn = column_toggle_btn
          csv_download_btn = gr.DownloadButton(
              label="📥 Download CSV",
              value=write_summary_csv(
                  build_csv_export_df(
                      base_initial, initial_display_df.columns, initial_labels
                  ),
                  prefix="mseb_overall_",
              ),
              size="sm",
              variant="secondary",
              scale=0,
              elem_classes=["mseb-compact-btn", "mseb-csv-btn"],
          )
        if selector_in_tab:
          col_selector = create_column_selector(
              choices=resolved_initial_cols,
              default_selected=resolved_initial_cols,
              label="Visible Task Columns:",
              show_label=False,
              elem_id="mseb-ov-cols",
          )
        else:
          col_selector = column_selector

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

    table = create_leaderboard_table(initial_display_df, initial_labels)

    def _empty_view() -> Tuple[Any, Any, str, Dict[str, Any]]:
      empty_df = pd.DataFrame(columns=["Rank", "Model", "Tags", "Average ⬆️"])
      return (
          gr.update(**table_payload(empty_df)),
          _empty_notice_html(True),
          write_summary_csv(empty_df, prefix="mseb_overall_"),
          {
              "entry_ids": [],
              "columns": list(empty_df.columns),
              "avg_cols": [],
              "avg_by_entry_id": {},
          },
      )

    def render_overall_view(
        base_df: pd.DataFrame,
        search_query: str,
        selected_tasks: Optional[List[str]],
        has_task_filter: bool = False,
    ) -> Tuple[Any, Any, str, Dict[str, Any]]:
      """Returns (table update, empty notice, CSV path, detail-pane meta)."""
      if selected_tasks is None:
        selected_tasks = task_column_choices
      if base_df is None or base_df.empty:
        return _empty_view()

      filtered = filter_leaderboard_df(
          base_df,
          search_query=search_query,
          selected_columns=None,
      )
      if filtered.empty:
        return _empty_view()

      if selected_tasks and has_task_filter:
        non_empty_tasks = [
            c
            for c in selected_tasks
            if c in base_df.columns and base_df[c].notna().any()
        ]
        avg_cols = non_empty_tasks if non_empty_tasks else list(selected_tasks)
      else:
        avg_cols = list(selected_tasks)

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
          numeric_scores=True,
      )
      labels = score_header_labels(formatted.columns)
      meta = {
          **build_display_meta(filtered, formatted, "Average ⬆️"),
          "avg_cols": list(avg_cols),
      }
      return (
          gr.update(**table_payload(formatted, labels)),
          _empty_notice_html(formatted.empty),
          write_summary_csv(
              build_csv_export_df(filtered, formatted.columns, labels),
              prefix="mseb_overall_",
          ),
          meta,
      )

    def sync_overall_with_columns(
        new_df: pd.DataFrame,
        search_query: str,
        available_task_cols: List[str],
        user_pref_cols: Optional[List[str]],
        has_task_filter: bool = False,
    ) -> Tuple[Any, bool, List[str], Any, str, Any, Any, str, Dict[str, Any]]:
      """Re-renders the tab after global filters change available columns."""
      ordered_avail = [
          c for c in task_column_choices if c in set(available_task_cols)
      ]
      if user_pref_cols is None:
        selected_cols = list(ordered_avail)
      else:
        pref_set = set(user_pref_cols)
        selected_cols = [c for c in ordered_avail if c in pref_set]
      disp, notice, csv_path, meta = render_overall_view(
          new_df,
          search_query,
          selected_cols,
          has_task_filter=bool(has_task_filter),
      )
      return (
          new_df,
          bool(has_task_filter),
          ordered_avail,
          gr.update(choices=ordered_avail, value=selected_cols),
          resolve_selection_toggle_label(selected_cols, ordered_avail),
          disp,
          notice,
          csv_path,
          meta,
      )

    search_box.input(
        fn=render_overall_view,
        inputs=[
            base_df_state,
            search_box,
            col_selector,
            has_task_filter_state,
        ],
        outputs=[table, empty_banner, csv_download_btn, display_meta_state],
    )

    def on_col_selector_change(
        base_df: pd.DataFrame,
        search_query: str,
        selected_tasks: Optional[List[str]],
        has_task_filter: bool,
        available_cols: Optional[List[str]],
    ) -> Tuple[Optional[List[str]], Any, Any, str, str, Dict[str, Any]]:
      """Handles manual column selection; None user_pref means "all"."""
      selected = selected_tasks if selected_tasks is not None else []
      avail = available_cols or []
      if avail and set(selected).issuperset(avail):
        user_pref: Optional[List[str]] = None
      else:
        user_pref = list(selected)
      updated_df, notice, csv_path, meta = render_overall_view(
          base_df,
          search_query,
          selected,
          has_task_filter=has_task_filter,
      )
      btn_label = resolve_selection_toggle_label(selected, avail)
      return user_pref, updated_df, notice, btn_label, csv_path, meta

    col_selector.input(
        fn=on_col_selector_change,
        inputs=[
            base_df_state,
            search_box,
            col_selector,
            has_task_filter_state,
            available_cols_state,
        ],
        outputs=[
            user_cols_state,
            table,
            empty_banner,
            toggle_btn,
            csv_download_btn,
            display_meta_state,
        ],
    )

    def on_toggle_btn_click(
        base_df: pd.DataFrame,
        search_query: str,
        current_selected: Optional[List[str]],
        has_task_filter: bool,
        available_cols: Optional[List[str]],
    ) -> Tuple[
        Optional[List[str]], List[str], str, Any, Any, str, Dict[str, Any]
    ]:
      """Toggles between all and no visible task columns (Clear / All)."""
      avail = available_cols or []
      if resolve_selection_toggle_label(current_selected, avail) == "Clear":
        new_selected: List[str] = []
        user_pref: Optional[List[str]] = []
      else:
        new_selected = list(avail)
        user_pref = None
      new_label = resolve_selection_toggle_label(new_selected, avail)
      updated_df, notice, csv_path, meta = render_overall_view(
          base_df,
          search_query,
          new_selected,
          has_task_filter=has_task_filter,
      )
      return (
          user_pref,
          new_selected,
          new_label,
          updated_df,
          notice,
          csv_path,
          meta,
      )

    toggle_btn.click(
        fn=on_toggle_btn_click,
        inputs=[
            base_df_state,
            search_box,
            col_selector,
            has_task_filter_state,
            available_cols_state,
        ],
        outputs=[
            user_cols_state,
            col_selector,
            toggle_btn,
            table,
            empty_banner,
            csv_download_btn,
            display_meta_state,
        ],
    )

  if return_handles:
    return {
        "tab": tab,
        "base_df_state": base_df_state,
        "has_task_filter_state": has_task_filter_state,
        "available_cols_state": available_cols_state,
        "user_cols_state": user_cols_state,
        "display_meta_state": display_meta_state,
        "search_box": search_box,
        "col_selector": col_selector,
        "toggle_btn": toggle_btn,
        "empty_banner": empty_banner,
        "table": table,
        "csv_download_btn": csv_download_btn,
        "render_overall_view": render_overall_view,
        "sync_overall_with_columns": sync_overall_with_columns,
        "on_col_selector_change": on_col_selector_change,
        "on_toggle_btn_click": on_toggle_btn_click,
    }
  return tab
