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

"""MSEB Multi-Tab Gradio Leaderboard Application.

Provides an always-visible sticky top navigation bar (Home, Benchmarks, Models,
Tasks, GitHub, Documentation) and a hideable right Filters pane grouped into
Model Filters and Task Filters.
"""

from __future__ import annotations

import logging
import os
from typing import Any, List, Optional, Sequence, Tuple

import gradio as gr
from src.config import classify_task_facets
from src.config import DOMAIN_OPTIONS
from src.config import DURATION_TYPE_OPTIONS
from src.config import get_language_group
from src.config import get_model_facet_info
from src.config import LANGUAGE_GROUP_ORDER
from src.config import LANGUAGE_NAMES
from src.config import MODEL_TYPE_OPTIONS
from src.config import normalize_lang_code
from src.config import ORDERED_TASK_KEYS
from src.config import ORGANIZATIONS_ORDER
from src.config import resolve_results_dir
from src.config import SPEAKING_STYLE_OPTIONS
from src.config import TASK_VISIBILITY_OPTIONS
from src.data.aggregator import build_leaderboard_tables
from src.data.aggregator import compute_filtered_views
from src.ui.components import render_brand_html
from src.ui.components import render_hero_card_html
from src.ui.components import render_topbar_links_html
from src.ui.components import resolve_table_column_widths
from src.ui.styles import CUSTOM_CSS
from src.ui.tabs.directory_tabs import create_home_view
from src.ui.tabs.directory_tabs import create_models_view
from src.ui.tabs.directory_tabs import create_tasks_view
from src.ui.tabs.overall_tab import create_overall_tab
from src.ui.tabs.task_tab import create_task_tab

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DO_NOT_TRACK"] = "1"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("mseb_leaderboard")


def _ordered_options(
    seen: set[str], preferred_order: Sequence[str]
) -> list[str]:
  """Orders discovered facet values by preferred order, then alphabetically."""
  preferred = [item for item in preferred_order if item in seen]
  extras = sorted(seen - set(preferred_order))
  return preferred + extras


def _discover_filter_choices(data) -> dict[str, list[Any]]:
  """Collects ordered UI filter choices from loaded models and records."""
  seen_model_types: set[str] = set()
  seen_orgs: set[str] = set()
  for m in data.models:
    info = get_model_facet_info(m.top_model, m.sub_config, m.metadata)
    seen_model_types.add(str(info["model_type"]))
    seen_orgs.add(str(info["org"]))

  seen_langs: set[str] = set()
  seen_groups: set[str] = set()
  seen_domains: set[str] = set()
  for rec in data.records:
    for lang in rec.eval_langs or []:
      norm = normalize_lang_code(lang)
      if norm:
        seen_langs.add(norm)
        seen_groups.add(get_language_group(norm))
    tm = rec.task_metadata
    facets = classify_task_facets(
        rec.dataset_name,
        raw_domains=tm.domains if tm else [],
        fine_type=tm.type if tm else "",
    )
    seen_domains.update(facets["domains"])

  lang_choices = [
      (LANGUAGE_NAMES.get(code, code), code)
      for code in sorted(
          seen_langs,
          key=lambda c: (LANGUAGE_NAMES.get(c, c).lower(), c.lower()),
      )
  ]
  return {
      "model_types": _ordered_options(seen_model_types, MODEL_TYPE_OPTIONS),
      "orgs": _ordered_options(seen_orgs, ORGANIZATIONS_ORDER),
      "lang_groups": _ordered_options(seen_groups, LANGUAGE_GROUP_ORDER),
      "langs": lang_choices,
      "domains": _ordered_options(seen_domains, DOMAIN_OPTIONS),
      "styles": list(SPEAKING_STYLE_OPTIONS),
      "durations": list(DURATION_TYPE_OPTIONS),
      "visibilities": (
          list(TASK_VISIBILITY_OPTIONS)
          if any(r.is_internal for r in data.records)
          else []
      ),
  }


def _filters_toggle_label(
    is_open: bool, active_count: int
) -> Tuple[str, list[str]]:
  suffix = f" ({active_count})" if active_count > 0 else ""
  if is_open:
    return (
        f"Hide Filters{suffix} ▸",
        ["mseb-filters-toggle-btn", "mseb-filters-toggle-active"],
    )
  return (
      f"◂ Filters{suffix}",
      ["mseb-filters-toggle-btn"],
  )


def create_app(
    results_dir: Optional[str] = None,
    internal_result_prefix: Optional[str] = None,
) -> gr.Blocks:
  """Constructs and returns the full MSEB Gradio Leaderboard Blocks app."""
  logger.info("Initializing MSEB Leaderboard dataset and models...")
  resolved_results_dir = resolve_results_dir(results_dir)
  logger.info("Loading evaluation records from: %s", resolved_results_dir)

  data = build_leaderboard_tables(
      results_dir=resolved_results_dir,
      internal_result_prefix=internal_result_prefix,
  )
  logger.info(
      "Loaded %d model configurations across %d tasks.",
      len(data.models),
      len(data.task_dfs),
  )

  # Default state: asr=truth hidden until toggled ON.
  initial_views = compute_filtered_views(data, show_asr_truth=False)
  choices = _discover_filter_choices(data)

  theme = gr.themes.Soft(
      primary_hue="blue",
      secondary_hue="slate",
      font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "sans-serif"],
      font_mono=[
          gr.themes.GoogleFont("JetBrains Mono"),
          "ui-monospace",
          "monospace",
      ],
  )

  head_js = """
    <script>
    // Allow native browser right-click context menu inside tables and links
    window.addEventListener('contextmenu', function(e) {
        if (e.target && (e.target.closest('.leaderboard-table') || e.target.closest('table') || e.target.closest('td') || e.target.closest('th') || e.target.closest('a'))) {
            e.stopImmediatePropagation();
        }
    }, true);
    </script>
    """

  with gr.Blocks(
      title="MSEB Leaderboard",
      css=CUSTOM_CSS,
      head=head_js,
      theme=theme,
      analytics_enabled=False,
  ) as app_demo:
    active_nav_state = gr.State(value="Benchmarks")
    filters_open_state = gr.State(value=True)
    active_filter_count_state = gr.State(
        value=initial_views["kpis"]["active_filter_count"]
    )

    # 1. Always-Visible Sticky Top Bar
    with gr.Row(elem_classes=["mseb-topbar"]):
      gr.HTML(render_brand_html())
      nav_home_btn = gr.Button(
          "Home", size="sm", scale=0, elem_classes=["mseb-nav-btn"]
      )
      nav_benchmarks_btn = gr.Button(
          "Benchmarks",
          size="sm",
          scale=0,
          elem_classes=["mseb-nav-btn", "mseb-nav-active"],
      )
      nav_models_btn = gr.Button(
          "Models", size="sm", scale=0, elem_classes=["mseb-nav-btn"]
      )
      nav_tasks_btn = gr.Button(
          "Tasks", size="sm", scale=0, elem_classes=["mseb-nav-btn"]
      )
      gr.HTML(
          '<div aria-hidden="true"></div>', elem_classes=["mseb-topbar-spacer"]
      )
      gr.HTML(render_topbar_links_html())
      init_lbl, init_cls = _filters_toggle_label(
          True, initial_views["kpis"]["active_filter_count"]
      )
      filters_toggle_btn = gr.Button(
          init_lbl,
          size="sm",
          scale=0,
          elem_classes=init_cls,
      )

    # 2. Main Two-Column Workspace (Content Left + Hideable Filters Right)
    with gr.Row(elem_classes=["mseb-workspace-row"]):
      with gr.Column(scale=12, min_width=0, elem_classes=["mseb-main-col"]):
        # Home View
        with gr.Column(visible=False) as home_container:
          home_hero_html = gr.HTML(
              render_hero_card_html(
                  initial_views["kpis"],
                  section_title="MSEB Home",
                  section_desc=(
                      "Overview, evaluation methodology, BibTeX citation, and"
                      " submission guide."
                  ),
              )
          )
          create_home_view()

        # Benchmarks View (Default)
        with gr.Column(visible=True) as benchmarks_container:
          bench_hero_html = gr.HTML(
              render_hero_card_html(
                  initial_views["kpis"],
                  section_title="MSEB Benchmarks",
                  section_desc=(
                      "Multilingual evaluation across speech, audio, and"
                      " multimodal embedding & ASR tasks."
                  ),
              )
          )
          with gr.Tabs(elem_classes=["tab-buttons"]):
            overall_handles = create_overall_tab(
                data,
                initial_overall_df=initial_views["overall_df"],
                return_handles=True,
            )
            task_handles_list = []
            for task_key in ORDERED_TASK_KEYS:
              task_handles_list.append(
                  create_task_tab(
                      task_key,
                      data,
                      initial_task_df=initial_views["task_dfs"].get(task_key),
                      return_handles=True,
                  )
              )

        # Models View
        with gr.Column(visible=False) as models_container:
          models_handles = create_models_view(initial_views["models_df"])

        # Tasks View
        with gr.Column(visible=False) as tasks_container:
          tasks_handles = create_tasks_view(initial_views["tasks_df"])

      # Hideable Right Filters Pane (Grouped: Model Filters + Task Filters)
      with gr.Column(
          scale=4,
          min_width=310,
          visible=True,
          elem_classes=["mseb-filters-sidebar"],
      ) as filters_sidebar:
        with gr.Row(elem_classes=["mseb-sidebar-header"]):
          gr.HTML('<div class="mseb-sidebar-title">Filters</div>')
          reset_filters_btn = gr.Button(
              "↺ Reset", size="sm", scale=0, elem_classes=["mseb-compact-btn"]
          )
          hide_sidebar_btn = gr.Button(
              "Hide ▸", size="sm", scale=0, elem_classes=["mseb-compact-btn"]
          )

        # Group 1: Model Filters
        with gr.Column(elem_classes=["mseb-filter-group"]):
          gr.HTML('<div class="mseb-filter-group-title">Model Filters</div>')
          with gr.Column(elem_classes=["mseb-subfilter-card"]):
            with gr.Row(elem_classes=["mseb-subfilter-header"]):
              gr.HTML('<span class="mseb-subfilter-label">Model Type</span>')
              clear_model_types_btn = gr.Button(
                  "Clear", size="sm", scale=0, elem_classes=["mseb-compact-btn"]
              )
            f_model_types = gr.CheckboxGroup(
                choices=choices["model_types"],
                value=[],
                show_label=False,
                elem_classes=["mseb-pill-group"],
                interactive=True,
            )
          with gr.Column(elem_classes=["mseb-subfilter-card"]):
            gr.HTML(
                '<div class="mseb-subfilter-header">'
                '<span class="mseb-subfilter-label">Weights</span>'
                "</div>"
            )
            f_weights = gr.Radio(
                choices=["All", "Open Weight", "Closed Weight"],
                value="All",
                show_label=False,
                elem_classes=["mseb-segmented-radio"],
                interactive=True,
            )
          with gr.Column(elem_classes=["mseb-subfilter-card"]):
            with gr.Row(elem_classes=["mseb-subfilter-header"]):
              gr.HTML('<span class="mseb-subfilter-label">Organization</span>')
              clear_orgs_btn = gr.Button(
                  "Clear", size="sm", scale=0, elem_classes=["mseb-compact-btn"]
              )
            f_orgs = gr.CheckboxGroup(
                choices=choices["orgs"],
                value=[],
                show_label=False,
                elem_classes=["mseb-pill-group"],
                interactive=True,
            )
          f_asr_truth = gr.Checkbox(
              value=False,
              label="Show asr=truth results",
              elem_classes=["mseb-switch-toggle"],
              interactive=True,
          )

        # Group 2: Task Filters
        with gr.Column(elem_classes=["mseb-filter-group"]):
          gr.HTML('<div class="mseb-filter-group-title">Task Filters</div>')

          # Visibility (shown when internal records are present)
          with gr.Column(
              visible=bool(choices["visibilities"]),
              elem_classes=["mseb-subfilter-card"],
          ):
            with gr.Row(elem_classes=["mseb-subfilter-header"]):
              gr.HTML('<span class="mseb-subfilter-label">Visibility</span>')
              clear_visibility_btn = gr.Button(
                  "Clear", size="sm", scale=0, elem_classes=["mseb-compact-btn"]
              )
            f_visibility = gr.CheckboxGroup(
                choices=choices["visibilities"],
                value=[],
                show_label=False,
                elem_classes=["mseb-pill-group"],
                interactive=True,
            )
          # Language Groups (First)
          with gr.Column(elem_classes=["mseb-subfilter-card"]):
            with gr.Row(elem_classes=["mseb-subfilter-header"]):
              gr.HTML(
                  '<span class="mseb-subfilter-label">Language Groups</span>'
              )
              clear_lg_btn = gr.Button(
                  "Clear", size="sm", scale=0, elem_classes=["mseb-compact-btn"]
              )
            f_lang_groups = gr.CheckboxGroup(
                choices=choices["lang_groups"],
                value=[],
                show_label=False,
                elem_classes=["mseb-pill-group"],
                interactive=True,
            )

          # Individual Languages (Second)
          with gr.Column(elem_classes=["mseb-subfilter-card"]):
            with gr.Row(elem_classes=["mseb-subfilter-header"]):
              gr.HTML(
                  '<span class="mseb-subfilter-label">Individual'
                  " Languages</span>"
              )
              clear_langs_btn = gr.Button(
                  "Clear", size="sm", scale=0, elem_classes=["mseb-compact-btn"]
              )
            with gr.Column(elem_classes=["lang-item-scroll"]):
              f_langs = gr.CheckboxGroup(
                  choices=choices["langs"],
                  value=[],
                  show_label=False,
                  elem_classes=["mseb-pill-group"],
                  interactive=True,
              )

          # Domain (Health, Financial, etc.)
          with gr.Column(elem_classes=["mseb-subfilter-card"]):
            with gr.Row(elem_classes=["mseb-subfilter-header"]):
              gr.HTML('<span class="mseb-subfilter-label">Domain</span>')
              clear_domains_btn = gr.Button(
                  "Clear", size="sm", scale=0, elem_classes=["mseb-compact-btn"]
              )
            f_domains = gr.CheckboxGroup(
                choices=choices["domains"],
                value=[],
                show_label=False,
                elem_classes=["mseb-pill-group"],
                interactive=True,
            )

          # Type: Speaking Style (Dictation, Spontaneous) + Length (Short, Long)
          with gr.Column(elem_classes=["mseb-subfilter-card"]):
            with gr.Row(elem_classes=["mseb-subfilter-header"]):
              gr.HTML(
                  '<span class="mseb-subfilter-label">Type — Style &amp;'
                  " Length</span>"
              )
              clear_types_btn = gr.Button(
                  "Clear", size="sm", scale=0, elem_classes=["mseb-compact-btn"]
              )
            f_styles = gr.CheckboxGroup(
                choices=choices["styles"],
                value=[],
                show_label=False,
                elem_classes=["mseb-pill-group"],
                interactive=True,
            )
            f_durations = gr.CheckboxGroup(
                choices=choices["durations"],
                value=[],
                show_label=False,
                elem_classes=["mseb-pill-group"],
                interactive=True,
            )

    # 3. Navigation Switching (Home | Benchmarks | Models | Tasks)
    def _switch_nav(target: str) -> Tuple[Any, ...]:
      nav_names = ("Home", "Benchmarks", "Models", "Tasks")
      btn_updates = [
          gr.update(
              elem_classes=(
                  ["mseb-nav-btn", "mseb-nav-active"]
                  if name == target
                  else ["mseb-nav-btn"]
              )
          )
          for name in nav_names
      ]
      vis_updates = [gr.update(visible=(name == target)) for name in nav_names]
      return (target, *btn_updates, *vis_updates)

    nav_outputs = [
        active_nav_state,
        nav_home_btn,
        nav_benchmarks_btn,
        nav_models_btn,
        nav_tasks_btn,
        home_container,
        benchmarks_container,
        models_container,
        tasks_container,
    ]
    nav_home_btn.click(
        fn=lambda: _switch_nav("Home"), inputs=[], outputs=nav_outputs
    )
    nav_benchmarks_btn.click(
        fn=lambda: _switch_nav("Benchmarks"), inputs=[], outputs=nav_outputs
    )
    nav_models_btn.click(
        fn=lambda: _switch_nav("Models"), inputs=[], outputs=nav_outputs
    )
    nav_tasks_btn.click(
        fn=lambda: _switch_nav("Tasks"), inputs=[], outputs=nav_outputs
    )

    # 4. Hideable Filters Sidebar Toggle
    def _toggle_filters_sidebar(
        is_open: bool, active_cnt: int
    ) -> Tuple[bool, Any, Any]:
      new_open = not is_open
      lbl, cls = _filters_toggle_label(new_open, active_cnt)
      return (
          new_open,
          gr.update(visible=new_open),
          gr.update(value=lbl, elem_classes=cls),
      )

    filters_toggle_btn.click(
        fn=_toggle_filters_sidebar,
        inputs=[filters_open_state, active_filter_count_state],
        outputs=[filters_open_state, filters_sidebar, filters_toggle_btn],
    )
    hide_sidebar_btn.click(
        fn=_toggle_filters_sidebar,
        inputs=[filters_open_state, active_filter_count_state],
        outputs=[filters_open_state, filters_sidebar, filters_toggle_btn],
    )

    # 5. Global Filter Sync Across Hero KPIs, Tabs, Models, and Tasks
    filter_controls = [
        f_model_types,
        f_weights,
        f_orgs,
        f_asr_truth,
        f_lang_groups,
        f_langs,
        f_domains,
        f_styles,
        f_durations,
        f_visibility,
    ]
    sync_inputs = [
        *filter_controls,
        filters_open_state,
        overall_handles["search_box"],
        overall_handles["col_selector"],
        models_handles["search_box"],
        tasks_handles["search_box"],
        *[th["search_box"] for th in task_handles_list],
        *[th["user_subsets_state"] for th in task_handles_list],
    ]
    sync_outputs = [
        active_filter_count_state,
        filters_toggle_btn,
        home_hero_html,
        bench_hero_html,
        overall_handles["base_df_state"],
        overall_handles["has_task_filter_state"],
        overall_handles["table"],
        overall_handles["empty_banner"],
        overall_handles["csv_download_btn"],
        models_handles["state"],
        models_handles["count_md"],
        models_handles["empty_html"],
        models_handles["table"],
        tasks_handles["state"],
        tasks_handles["count_md"],
        tasks_handles["empty_html"],
        tasks_handles["table"],
    ]
    for th in task_handles_list:
      sync_outputs.extend([
          th["base_df_state"],
          th["dataset_cols_state"],
          th["header_html"],
          th["col_selector"],
          th["toggle_btn"],
          th["table"],
          th["empty_notice_html"],
          th["csv_download_btn"],
      ])

    def _apply_all_filters(
        model_types: List[str],
        weights: str,
        orgs: List[str],
        asr_truth: bool,
        lang_groups: List[str],
        langs: List[str],
        domains: List[str],
        styles: List[str],
        durations: List[str],
        visibilities: List[str],
        is_sidebar_open: bool,
        ov_search: str,
        ov_cols: Optional[List[str]],
        models_search: str,
        tasks_search: str,
        *task_args: Any,
    ) -> Tuple[Any, ...]:
      views = compute_filtered_views(
          data,
          selected_model_types=model_types,
          show_asr_truth=bool(asr_truth),
          weight_filter=weights or "All",
          selected_orgs=orgs,
          selected_lang_groups=lang_groups,
          selected_langs=langs,
          selected_domains=domains,
          selected_styles=styles,
          selected_durations=durations,
          selected_visibilities=visibilities,
      )
      kpis = views["kpis"]
      cnt = kpis["active_filter_count"]
      lbl, cls = _filters_toggle_label(is_sidebar_open, cnt)

      home_h = render_hero_card_html(
          kpis,
          section_title="MSEB Home",
          section_desc=(
              "Overview, evaluation methodology, BibTeX citation, and"
              " submission guide."
          ),
      )
      bench_h = render_hero_card_html(
          kpis,
          section_title="MSEB Benchmarks",
          section_desc=(
              "Multilingual evaluation across speech, audio, and multimodal"
              " embedding & ASR tasks."
          ),
      )

      ov_df, has_tf, ov_disp, ov_empty, ov_csv_path = overall_handles[
          "sync_overall_from_global"
      ](
          views["overall_df"],
          ov_search,
          ov_cols,
          views["has_task_filter"],
      )

      m_full = views["models_df"]
      m_disp = models_handles["filter_fn"](m_full, models_search)
      t_full = views["tasks_df"]
      t_disp = tasks_handles["filter_fn"](t_full, tasks_search)

      out: List[Any] = [
          cnt,
          gr.update(value=lbl, elem_classes=cls),
          home_h,
          bench_h,
          ov_df,
          has_tf,
          ov_disp,
          ov_empty,
          ov_csv_path,
          m_full,
          f"## Models ({len(m_disp)} matching)",
          gr.update(visible=m_disp.empty),
          gr.update(
              value=m_disp,
              column_widths=resolve_table_column_widths(m_disp),
          ),
          t_full,
          f"## Tasks ({len(t_disp)} matching)",
          gr.update(visible=t_disp.empty),
          gr.update(
              value=t_disp,
              column_widths=resolve_table_column_widths(t_disp),
          ),
      ]

      n_tasks = len(task_handles_list)
      task_searches = task_args[:n_tasks]
      task_user_prefs = task_args[n_tasks : 2 * n_tasks]
      for th, t_q, t_pref in zip(
          task_handles_list,
          task_searches,
          task_user_prefs,
      ):
        new_t_df = views["task_dfs"].get(th["task_key"])
        out.extend(th["sync_task_from_global"](new_t_df, t_q, t_pref))

      return tuple(out)

    for ctrl in filter_controls:
      ctrl.input(
          fn=_apply_all_filters,
          inputs=sync_inputs,
          outputs=sync_outputs,
      )

    # Clear & Reset Handlers (deterministic single round-trip)
    _filter_defaults: Tuple[Any, ...] = (
        [],
        "All",
        [],
        False,
        [],
        [],
        [],
        [],
        [],
        [],
    )

    def _reset_all(*rest_args: Any) -> Tuple[Any, ...]:
      synced = _apply_all_filters(*_filter_defaults, *rest_args)
      return (*_filter_defaults, *synced)

    reset_filters_btn.click(
        fn=_reset_all,
        inputs=sync_inputs[len(filter_controls) :],
        outputs=[*filter_controls, *sync_outputs],
    )

    def _make_clear_handler(clear_indices: Tuple[int, ...]):
      def _clear(*all_args: Any) -> Tuple[Any, ...]:
        num_filters = len(filter_controls)
        vals = list(all_args[:num_filters])
        rest_args = all_args[num_filters:]
        for idx in clear_indices:
          vals[idx] = []
        synced = _apply_all_filters(*vals, *rest_args)
        return (*[vals[i] for i in clear_indices], *synced)

      return _clear

    clear_model_types_btn.click(
        fn=_make_clear_handler((0,)),
        inputs=sync_inputs,
        outputs=[f_model_types, *sync_outputs],
    )
    clear_orgs_btn.click(
        fn=_make_clear_handler((2,)),
        inputs=sync_inputs,
        outputs=[f_orgs, *sync_outputs],
    )
    clear_lg_btn.click(
        fn=_make_clear_handler((4,)),
        inputs=sync_inputs,
        outputs=[f_lang_groups, *sync_outputs],
    )
    clear_langs_btn.click(
        fn=_make_clear_handler((5,)),
        inputs=sync_inputs,
        outputs=[f_langs, *sync_outputs],
    )
    clear_domains_btn.click(
        fn=_make_clear_handler((6,)),
        inputs=sync_inputs,
        outputs=[f_domains, *sync_outputs],
    )
    clear_types_btn.click(
        fn=_make_clear_handler((7, 8)),
        inputs=sync_inputs,
        outputs=[f_styles, f_durations, *sync_outputs],
    )
    clear_visibility_btn.click(
        fn=_make_clear_handler((9,)),
        inputs=sync_inputs,
        outputs=[f_visibility, *sync_outputs],
    )

  return app_demo


demo = create_app()


def main() -> None:
  """Standalone CLI entrypoint to boot the MSEB Gradio Leaderboard server."""
  port = int(os.environ.get("PORT", "7860"))
  server_name = os.environ.get("SERVER_NAME", "0.0.0.0")

  logger.info("Launching server on %s:%d...", server_name, port)
  demo.launch(
      server_name=server_name,
      server_port=port,
      show_error=True,
      share=False,
      ssr_mode=False,
  )


if __name__ == "__main__":
  main()
