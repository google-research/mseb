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
Tasks, Analysis, GitHub, Documentation) and a hideable Filters pane grouped into
Model Filters and Task Filters.
"""

from __future__ import annotations

import html
import json
import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import gradio as gr
from src.config import classify_task_facets
from src.config import DOMAIN_OPTIONS
from src.config import DURATION_TYPE_OPTIONS
from src.config import get_available_task_subsets
from src.config import get_language_group
from src.config import get_model_facet_info
from src.config import get_task_subset
from src.config import LANGUAGE_GROUP_ORDER
from src.config import LANGUAGE_NAMES
from src.config import MODEL_TYPE_OPTIONS
from src.config import MSEB_TASKS
from src.config import normalize_lang_code
from src.config import ORDERED_TASK_KEYS
from src.config import ORGANIZATIONS_ORDER
from src.config import resolve_results_dir
from src.config import SPEAKING_STYLE_OPTIONS
from src.config import TASK_VISIBILITY_OPTIONS
from src.data.aggregator import build_leaderboard_tables
from src.data.aggregator import classify_dataset_visibility
from src.data.aggregator import collect_datasets_by_task
from src.data.aggregator import compute_filtered_views
from src.data.aggregator import filter_models_by_facets
from src.data.aggregator import filter_records_by_facets
from src.ui.analysis_assets import ANALYSIS_CSS
from src.ui.analysis_assets import ANALYSIS_HEAD_JS
from src.ui.components import create_search_bar
from src.ui.components import extract_choice_values
from src.ui.components import render_brand_html
from src.ui.components import render_hero_card_html
from src.ui.components import render_topbar_links_html
from src.ui.components import reset_sync_preferences
from src.ui.components import resolve_selection_toggle_label
from src.ui.detail_pane import build_overall_cell_detail
from src.ui.detail_pane import build_task_cell_detail
from src.ui.detail_pane import resolve_selected_row_idx
from src.ui.styles import CUSTOM_CSS
from src.ui.styles import HEAD_CSS
from src.ui.tabs.analysis_tab import create_analysis_view
from src.ui.tabs.directory_tabs import create_home_view
from src.ui.tabs.directory_tabs import create_models_view
from src.ui.tabs.directory_tabs import create_tasks_view
from src.ui.tabs.directory_tabs import render_models_view
from src.ui.tabs.directory_tabs import render_tasks_view
from src.ui.tabs.overall_tab import create_overall_tab
from src.ui.tabs.task_tab import create_task_tab
from src.ui.tabs.task_tab import extract_dataset_cols

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DO_NOT_TRACK"] = "1"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("mseb_leaderboard")

# Model/Task Filters pane toggle labels: up collapses an open pane, down
# expands a closed one.
PANE_OPEN_LABEL = "▲"
PANE_CLOSED_LABEL = "▼"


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


def _build_lang_group_index(
    lang_choices: Sequence[Tuple[str, str]],
) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
  """Maps each language group to its locale codes and each code to its label."""
  group_to_langs: Dict[str, List[str]] = {}
  code_to_label: Dict[str, str] = {}
  for label, code in lang_choices:
    code_to_label[code] = label
    group = get_language_group(code)
    group_to_langs.setdefault(group, []).append(code)
  return group_to_langs, code_to_label


def _derive_lang_groups_from_langs(
    selected_langs: Optional[Sequence[str]],
    all_lang_groups: Sequence[str],
    group_to_langs: Dict[str, List[str]],
) -> Tuple[List[str], Set[str], Dict[str, Tuple[int, int]]]:
  """Derives checked and partially-selected language groups from locale codes."""
  sel_set = set(selected_langs or [])
  checked_groups: List[str] = []
  partial_groups: Set[str] = set()
  counts: Dict[str, Tuple[int, int]] = {}
  for group in all_lang_groups:
    g_langs = group_to_langs.get(group, [])
    tot = len(g_langs)
    sel = sum(1 for code in g_langs if code in sel_set)
    counts[group] = (sel, tot)
    if sel > 0:
      checked_groups.append(group)
      if sel < tot:
        partial_groups.add(group)
  return checked_groups, partial_groups, counts


def _sync_langs_from_group_change(
    new_groups: Optional[Sequence[str]],
    prev_groups: Optional[Sequence[str]],
    cur_langs: Optional[Sequence[str]],
    all_lang_codes: Sequence[str],
    all_lang_groups: Sequence[str],
    group_to_langs: Dict[str, List[str]],
) -> Tuple[List[str], List[str], Set[str]]:
  """Updates individual languages when language group checkboxes change."""
  new_set = set(new_groups or [])
  prev_set = set(prev_groups or [])
  lang_set = set(cur_langs or [])
  for added_group in new_set - prev_set:
    lang_set.update(group_to_langs.get(added_group, ()))
  for removed_group in prev_set - new_set:
    lang_set.difference_update(group_to_langs.get(removed_group, ()))
  ordered_langs = [code for code in all_lang_codes if code in lang_set]
  derived_groups, partial_groups, _ = _derive_lang_groups_from_langs(
      ordered_langs, all_lang_groups, group_to_langs
  )
  return ordered_langs, derived_groups, partial_groups


def _detail_scope(
    views: Dict[str, Any], rec_index: Dict[int, int]
) -> Dict[str, List[int]]:
  """Returns filtered views' records as compact indices into data.records.

  Storing indices (not records) keeps per-session gr.State small while
  reproducing the exact per-record filtering of the tables.

  Args:
    views: Output of compute_filtered_views.
    rec_index: Map from id(record) to its index in data.records.

  Returns:
    Dict with "scoped" and "task_only" record index lists.
  """
  return {
      "scoped": [rec_index[id(r)] for r in views["records"]],
      "task_only": [rec_index[id(r)] for r in views["task_only_records"]],
  }


def _render_pill_states_html(
    states_map: Dict[str, Dict[str, Dict[str, str]]],
) -> str:
  """Serializes cross-filter pill states for client-side tri-state styling."""
  encoded = html.escape(
      json.dumps(states_map, separators=(",", ":")), quote=True
  )
  return (
      f'<div id="mseb-pill-states" data-states="{encoded}"'
      ' style="display:none"></div>'
  )


def _filters_toggle_label(active_count: int) -> Tuple[str, list[str]]:
  """Returns the (label, classes) of the collapsed Filters rail button."""
  classes = ["mseb-filters-toggle-btn"]
  if active_count > 0:
    classes.append("mseb-filters-toggle-active")
    return f"Filters ({active_count}) ▸", classes
  return "Filters ▸", classes


def _build_theme() -> gr.themes.Base:
  """Returns the leaderboard Gradio theme."""
  return gr.themes.Soft(
      primary_hue="blue",
      secondary_hue="slate",
      font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "sans-serif"],
      font_mono=[
          gr.themes.GoogleFont("JetBrains Mono"),
          "ui-monospace",
          "monospace",
      ],
  )


def _build_head_html() -> str:
  """Returns the <head> CSS and JS injected into every page."""
  head_html = f"<style>{HEAD_CSS}</style>" + """
    <script>
    // Gradio 6 injects head scripts after window "load" has fired, so run
    // load-time setup immediately when the page has already loaded.
    window.msebOnLoad = function(fn) {
        if (document.readyState === 'complete') {
            setTimeout(fn, 0);
        } else {
            window.addEventListener('load', fn);
        }
    };
    // Gradio focuses the table wrapper on cell click without preventScroll;
    // the wrapper is taller than the viewport, so the page jumped to its top.
    (function() {
        const origFocus = HTMLElement.prototype.focus;
        HTMLElement.prototype.focus = function(opts) {
            if (this.classList && this.classList.contains('table-wrap') &&
                this.closest('.leaderboard-table')) {
                return origFocus.call(
                    this, Object.assign({}, opts, {preventScroll: true})
                );
            }
            return origFocus.call(this, opts);
        };
    })();

    // Allow native browser right-click context menu inside tables and links
    window.addEventListener('contextmenu', function(e) {
        if (e.target && (e.target.closest('.leaderboard-table') || e.target.closest('table') || e.target.closest('td') || e.target.closest('th') || e.target.closest('a'))) {
            e.stopImmediatePropagation();
        }
    }, true);

    (function() {
        function applyMsebPillStates() {
            const holder = document.getElementById('mseb-pill-states');
            if (!holder) return;
            let states = {};
            try {
                states = JSON.parse(holder.getAttribute('data-states') || '{}');
            } catch (e) {
                return;
            }
            const knownRoots = document.querySelectorAll(
                '.mseb-pill-group, .column-selector-group'
            );
            knownRoots.forEach((root) => {
                const map = (root.id && states[root.id]) ? states[root.id] : {};
                root.querySelectorAll('label').forEach((label) => {
                    const span = label.querySelector('span');
                    const txt = (
                        span ? span.textContent : (label.textContent || '')
                    ).trim();
                    const info = map[txt];
                    const state = info ? info.s : 'normal';
                    const tip = info ? (info.t || '') : '';
                    const input = label.querySelector('input[type="checkbox"]');
                    const isChecked = !!(input && input.checked);
                    const isPartial = isChecked && state === 'partial';
                    const isUnavailable = isChecked && state === 'unavailable';
                    if (label.classList.contains('mseb-pill-partial') !== isPartial) {
                        label.classList.toggle('mseb-pill-partial', isPartial);
                    }
                    if (label.classList.contains('mseb-pill-unavailable') !== isUnavailable) {
                        label.classList.toggle('mseb-pill-unavailable', isUnavailable);
                    }
                    if (input) {
                        if (input.indeterminate !== isPartial) {
                            input.indeterminate = isPartial;
                        }
                        const ariaVal = isPartial
                            ? 'mixed'
                            : (isChecked ? 'true' : 'false');
                        if (input.getAttribute('aria-checked') !== ariaVal) {
                            input.setAttribute('aria-checked', ariaVal);
                        }
                    }
                    if (tip && isChecked) {
                        if (label.getAttribute('title') !== tip) {
                            label.setAttribute('title', tip);
                        }
                    } else if (label.hasAttribute('title')) {
                        label.removeAttribute('title');
                    }
                });
            });
        }

        let rafScheduled = false;
        function scheduleApply() {
            if (rafScheduled) return;
            rafScheduled = true;
            requestAnimationFrame(() => {
                rafScheduled = false;
                applyMsebPillStates();
            });
        }

        const observer = new MutationObserver(scheduleApply);
        function startObserver() {
            if (document.body) {
                observer.observe(document.body, {
                    childList: true,
                    subtree: true,
                    attributes: true,
                    attributeFilter: ['data-states'],
                });
                scheduleApply();
            }
        }
        if (document.readyState === 'loading') {
            document.addEventListener('DOMContentLoaded', startObserver);
        } else {
            startObserver();
        }
        window.msebOnLoad(scheduleApply);
        document.addEventListener('change', scheduleApply, true);
    })();

    // Sticky side panes start below the sticky top bar, whose height grows
    // when its links wrap on narrow windows.
    (function() {
        function syncStickyTop() {
            const bar = document.querySelector('.mseb-topbar');
            if (!bar) return;
            const top = Math.ceil(bar.getBoundingClientRect().height) + 12;
            document.documentElement.style.setProperty(
                '--mseb-sticky-top', top + 'px'
            );
        }
        function start() {
            const bar = document.querySelector('.mseb-topbar');
            if (!bar) {
                setTimeout(start, 250);
                return;
            }
            syncStickyTop();
            new ResizeObserver(syncStickyTop).observe(bar);
        }
        window.msebOnLoad(start);
    })();

    // Fit each visible leaderboard table into the viewport space below its top
    // edge (or below the sticky top bar once scrolled past it), so its bottom
    // edge and horizontal scrollbar are on screen. Recomputed on scroll,
    // resize, and DOM changes (tab switches, filter updates).
    (function() {
        const MIN_PX = 240;
        const GAP_PX = 12;
        let scheduled = false;
        function fitTables() {
            scheduled = false;
            const bar = document.querySelector('.mseb-topbar');
            const barBottom = (bar && getComputedStyle(bar).position === 'sticky')
                ? bar.getBoundingClientRect().bottom : 0;
            document.querySelectorAll('.leaderboard-table').forEach((t) => {
                if (!t.offsetParent) return;
                const sc = t.querySelector('.virtual-table-viewport');
                // Measure from the scroller, below any DataFrame toolbar.
                const top = Math.max(
                    (sc || t).getBoundingClientRect().top, barBottom
                );
                const px = Math.max(
                    MIN_PX, Math.floor(window.innerHeight - top - GAP_PX)
                );
                const val = px + 'px';
                if (t.style.getPropertyValue('--mseb-table-max') !== val) {
                    t.style.setProperty('--mseb-table-max', val);
                }
                // Width of the first column, for the second pinned column.
                const firstTh = t.querySelector('.header-table th');
                if (firstTh) {
                    const w = Math.round(firstTh.getBoundingClientRect().width) + 'px';
                    if (t.style.getPropertyValue('--mseb-pin1-w') !== w) {
                        t.style.setProperty('--mseb-pin1-w', w);
                    }
                }
                // Reserve the table's full (scrolled-to-top-bar) height below
                // it while it is capped, so the page can scroll freely and the
                // table grows into that space. The reserved space is always
                // below the fold. Short tables that fit need no reserve.
                let reserve = '';
                if (sc) {
                    // Natural (uncapped) table height: rows plus the
                    // horizontal scrollbar. scrollHeight equals it whether or
                    // not the table currently overflows, so the reserve does
                    // not jump when the cap passes it.
                    const content = sc.scrollHeight
                        + (sc.offsetHeight - sc.clientHeight);
                    if (content > px + 1) {
                        const full = Math.floor(
                            window.innerHeight - barBottom - GAP_PX
                        );
                        // Space above the scroller inside the table block;
                        // not offsetHeight, which already includes the reserve.
                        const chrome = sc.getBoundingClientRect().top
                            - t.getBoundingClientRect().top + 16;
                        // Never reserve more than the table can grow into.
                        const grow = Math.min(Math.max(px, full), content);
                        reserve = Math.ceil(grow + chrome) + 'px';
                    }
                }
                if (t.style.minHeight !== reserve) t.style.minHeight = reserve;
            });
        }
        function schedule() {
            if (scheduled) return;
            scheduled = true;
            requestAnimationFrame(fitTables);
        }
        // Resizes and zoom changes move the table and the scroll position over
        // several frames (reflow, scroll anchoring, Gradio re-measuring), so a
        // single pass can read an intermediate layout. Re-fit until it settles.
        let settleTimers = [];
        function scheduleSettled() {
            schedule();
            settleTimers.forEach(clearTimeout);
            settleTimers = [100, 300, 700].map((ms) => setTimeout(schedule, ms));
        }
        function watchZoom() {
            // Fires when devicePixelRatio changes (browser zoom, moving the
            // window to another display); re-arm for the new ratio.
            const mq = matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`);
            mq.addEventListener('change', () => {
                scheduleSettled();
                watchZoom();
            }, {once: true});
        }
        window.addEventListener('scroll', schedule, {passive: true});
        window.addEventListener('resize', scheduleSettled);
        if (window.visualViewport) {
            window.visualViewport.addEventListener('resize', scheduleSettled);
        }
        watchZoom();
        window.msebOnLoad(() => {
            scheduleSettled();
            // Layout changes without DOM changes (hero reflow, top bar wrap).
            new ResizeObserver(schedule).observe(document.documentElement);
            // Gradio shows tabs and views by toggling style/class, not by
            // adding nodes; a table's size changes from 0 when it appears.
            const tableObserver = new ResizeObserver(schedule);
            const observed = new WeakSet();
            const observeTables = () => {
                document.querySelectorAll('.leaderboard-table').forEach((t) => {
                    if (observed.has(t)) return;
                    observed.add(t);
                    tableObserver.observe(t);
                });
            };
            observeTables();
            new MutationObserver(() => {
                observeTables();
                schedule();
            }).observe(document.body, {childList: true, subtree: true});
        });
    })();

    // On narrow windows the expanded Filters pane stacks above the table, so
    // start collapsed there (clicking keeps the server-side state in sync).
    (function() {
        function collapseOnNarrow(tries) {
            if (window.innerWidth > 1080) return;
            const btn = document.getElementById('mseb-hide-filters-btn');
            if (!btn) {
                if (tries < 40) setTimeout(() => collapseOnNarrow(tries + 1), 250);
                return;
            }
            if (btn.offsetParent !== null) btn.click();
        }
        window.msebOnLoad(() => collapseOnNarrow(0));
    })();

    // Drag the inner edge of the Filters (left) or Details (right) pane to
    // resize it. Widths live in CSS variables on <html> (so they survive
    // Gradio re-renders) and persist in localStorage.
    (function() {
        const EDGE_PX = 8;
        const PANES = [
            {sel: '.mseb-filters-sidebar', edge: 'right',
             cssVar: '--mseb-filters-w', min: 240, max: 640},
            {sel: '.mseb-detail-pane', edge: 'left',
             cssVar: '--mseb-detail-w', min: 300, max: 960},
        ];
        const root = document.documentElement;
        PANES.forEach((p) => {
            const saved = parseInt(localStorage.getItem(p.cssVar) || '', 10);
            if (saved >= p.min && saved <= p.max) {
                root.style.setProperty(p.cssVar, saved + 'px');
            }
        });
        function hitPane(e) {
            if (window.innerWidth <= 1080) return null;
            for (const p of PANES) {
                const el = e.target.closest && e.target.closest(p.sel);
                if (!el) continue;
                const r = el.getBoundingClientRect();
                const dist = p.edge === 'right'
                    ? r.right - e.clientX : e.clientX - r.left;
                if (dist >= 0 && dist <= EDGE_PX) return {p, el, r};
            }
            return null;
        }
        let hot = null;
        let drag = null;
        document.addEventListener('mousemove', (e) => {
            if (drag) {
                const dx = e.clientX - drag.x0;
                const w = drag.p.edge === 'right' ? drag.w0 + dx : drag.w0 - dx;
                const clamped = Math.max(drag.p.min, Math.min(drag.p.max, w));
                root.style.setProperty(drag.p.cssVar, clamped + 'px');
                return;
            }
            const hit = hitPane(e);
            const el = hit ? hit.el : null;
            if (hot && hot !== el) {
                hot.classList.remove('mseb-resize-hot');
                hot.style.cursor = '';
            }
            if (el) {
                el.classList.add('mseb-resize-hot');
                el.style.cursor = 'col-resize';
            }
            hot = el;
        });
        document.addEventListener('mousedown', (e) => {
            const hit = hitPane(e);
            if (!hit || e.button !== 0) return;
            e.preventDefault();
            drag = {p: hit.p, x0: e.clientX, w0: hit.r.width};
            document.body.classList.add('mseb-resizing');
        }, true);
        document.addEventListener('mouseup', () => {
            if (!drag) return;
            const w = parseInt(
                getComputedStyle(root).getPropertyValue(drag.p.cssVar), 10
            );
            if (w) localStorage.setItem(drag.p.cssVar, String(w));
            drag = null;
            document.body.classList.remove('mseb-resizing');
        });
    })();
    </script>
    """
  head_html += f"<script>{ANALYSIS_HEAD_JS}</script>"
  return head_html


def launch_style_kwargs() -> Dict[str, Any]:
  """Returns the theme, css and head arguments for ``gr.Blocks.launch``.

  Gradio 6 takes these in ``launch()`` rather than the ``gr.Blocks``
  constructor.
  """
  return {
      "theme": _build_theme(),
      "css": CUSTOM_CSS + ANALYSIS_CSS,
      "head": _build_head_html(),
  }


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

  # Default state: asr=truth hidden until toggled ON; all pill filters selected.
  initial_views = compute_filtered_views(data, show_asr_truth=False)
  choices = _discover_filter_choices(data)

  all_model_types = extract_choice_values(choices["model_types"])
  all_orgs = extract_choice_values(choices["orgs"])
  all_lang_groups = extract_choice_values(choices["lang_groups"])
  all_lang_codes = extract_choice_values(choices["langs"])
  all_domains = extract_choice_values(choices["domains"])
  all_styles = extract_choice_values(choices["styles"])
  all_durations = extract_choice_values(choices["durations"])
  all_visibilities = extract_choice_values(choices["visibilities"])
  group_to_langs, lang_code_to_label = _build_lang_group_index(choices["langs"])

  all_recs = data.records or []
  rec_index = {id(r): i for i, r in enumerate(all_recs)}
  total_ds_by_task = collect_datasets_by_task(all_recs)
  initial_available_ov_cols = [
      t.capitalize() for t in ORDERED_TASK_KEYS if total_ds_by_task.get(t)
  ]
  if not initial_available_ov_cols:
    initial_available_ov_cols = [t.capitalize() for t in ORDERED_TASK_KEYS]

  total_ds_by_task_subset: Dict[str, Dict[str, Set[str]]] = {}
  for t_key, ds_set in total_ds_by_task.items():
    sub_map: Dict[str, Set[str]] = {}
    for ds_name in ds_set:
      sub = get_task_subset(t_key, ds_name)
      sub_map.setdefault(sub, set()).add(ds_name)
    total_ds_by_task_subset[t_key] = sub_map

  has_internal_records = bool(all_visibilities)
  dataset_visibility_all = (
      classify_dataset_visibility(all_recs) if has_internal_records else None
  )

  # Precompute per-dataset facet membership once for fast cross-filter states.
  ds_meta: Dict[str, Dict[str, Any]] = {}
  for rec in all_recs:
    tname = rec.task_name.lower().strip()
    spec = MSEB_TASKS.get(tname)
    if spec is not None and not spec.is_active:
      continue
    if rec.dataset_name in ds_meta:
      continue
    tm = rec.task_metadata
    facets = classify_task_facets(
        rec.dataset_name,
        raw_domains=tm.domains if tm else [],
        fine_type=tm.type if tm else "",
    )
    langs_norm = {normalize_lang_code(l) for l in rec.eval_langs or [] if l}
    langs_norm.discard("")
    ds_meta[rec.dataset_name] = {
        "langs": langs_norm,
        "lang_groups": {get_language_group(l) for l in langs_norm},
        "domains": set(facets["domains"]),
        "styles": set(facets["styles"]),
        "durations": set(facets["durations"]),
        "visibility": (
            dataset_visibility_all.get(rec.dataset_name, "Public")
            if dataset_visibility_all is not None
            else "Public"
        ),
    }

  total_ds_by_vis: Dict[str, Set[str]] = {v: set() for v in all_visibilities}
  total_ds_by_lg: Dict[str, Set[str]] = {g: set() for g in all_lang_groups}
  total_ds_by_lang: Dict[str, Set[str]] = {c: set() for c in all_lang_codes}
  total_ds_by_domain: Dict[str, Set[str]] = {d: set() for d in all_domains}
  total_ds_by_style: Dict[str, Set[str]] = {s: set() for s in all_styles}
  total_ds_by_dur: Dict[str, Set[str]] = {d: set() for d in all_durations}
  for ds_name, meta in ds_meta.items():
    if meta["visibility"] in total_ds_by_vis:
      total_ds_by_vis[meta["visibility"]].add(ds_name)
    for g in meta["lang_groups"]:
      if g in total_ds_by_lg:
        total_ds_by_lg[g].add(ds_name)
    for c in meta["langs"]:
      if c in total_ds_by_lang:
        total_ds_by_lang[c].add(ds_name)
    for d in meta["domains"]:
      if d in total_ds_by_domain:
        total_ds_by_domain[d].add(ds_name)
    for s in meta["styles"]:
      if s in total_ds_by_style:
        total_ds_by_style[s].add(ds_name)
    for dur in meta["durations"]:
      if dur in total_ds_by_dur:
        total_ds_by_dur[dur].add(ds_name)

  model_info_by_id: Dict[str, Dict[str, Any]] = {
      m.entry_id: get_model_facet_info(m.top_model, m.sub_config, m.metadata)
      for m in data.models
  }

  with gr.Blocks(
      title="MSEB Leaderboard",
      fill_width=True,
      analytics_enabled=False,
  ) as app_demo:
    active_nav_state = gr.State(value="Benchmarks")
    filters_open_state = gr.State(value=True)
    model_filters_open_state = gr.State(value=True)
    task_filters_open_state = gr.State(value=True)
    prev_lang_groups_state = gr.State(value=list(all_lang_groups))
    active_filter_count_state = gr.State(
        value=initial_views["kpis"]["active_filter_count"]
    )
    # Store only compact record keys per session; records stay in the closure.
    detail_scope_state = gr.State(value=_detail_scope(initial_views, rec_index))
    pill_states_html = gr.HTML(value=_render_pill_states_html({}))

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
      nav_analysis_btn = gr.Button(
          "Analysis", size="sm", scale=0, elem_classes=["mseb-nav-btn"]
      )
      gr.HTML(
          '<div aria-hidden="true"></div>', elem_classes=["mseb-topbar-spacer"]
      )
      gr.HTML(render_topbar_links_html())

    # 2. Workspace: hideable Filters pane (left; a collapsed rail button
    # reopens it), main content, then the Details pane.
    with gr.Row(elem_classes=["mseb-workspace-row"]):
      with gr.Column(
          scale=0,
          min_width=0,
          visible=False,
          elem_classes=["mseb-filters-rail"],
      ) as filters_rail:
        init_lbl, init_cls = _filters_toggle_label(
            initial_views["kpis"]["active_filter_count"]
        )
        filters_toggle_btn = gr.Button(
            init_lbl,
            size="sm",
            scale=0,
            elem_classes=init_cls,
        )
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
          create_home_view(initial_views["kpis"])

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
          # Shared model-name filter: created here so the tabs can wire it,
          # rendered later inside the Model Filters pane.
          model_search_box = create_search_bar(
              placeholder="🔍 e.g. gemini, whisper, gemma",
              label="Model name filter",
          )
          model_search_box.unrender()
          # Overall's Visible Task Columns: also rendered in the Filters pane
          # (first Task Filters card).
          ov_col_toggle_btn = gr.Button(
              resolve_selection_toggle_label(
                  initial_available_ov_cols, initial_available_ov_cols
              ),
              size="sm",
              scale=0,
              elem_classes=["mseb-compact-btn"],
          )
          ov_col_toggle_btn.unrender()
          ov_col_selector = gr.CheckboxGroup(
              choices=initial_available_ov_cols,
              value=list(initial_available_ov_cols),
              show_label=False,
              elem_id="mseb-ov-cols",
              elem_classes=["mseb-pill-group"],
              interactive=True,
          )
          ov_col_selector.unrender()
          # Inactive tasks without results (e.g. Segmentation) get no tab.
          tab_task_keys = [
              t
              for t in ORDERED_TASK_KEYS
              if MSEB_TASKS[t].is_active or total_ds_by_task.get(t)
          ]
          # Each task tab's subset selector is also rendered in the Filters
          # pane (shown only while that tab is active).
          task_subset_controls: Dict[str, Tuple[Any, Any]] = {}
          for task_key in tab_task_keys:
            subsets = get_available_task_subsets(
                task_key,
                extract_dataset_cols(initial_views["task_dfs"].get(task_key)),
            )
            subset_toggle = gr.Button(
                resolve_selection_toggle_label(subsets, subsets),
                size="sm",
                scale=0,
                elem_classes=["mseb-compact-btn"],
            )
            subset_toggle.unrender()
            subset_selector = gr.CheckboxGroup(
                choices=subsets,
                value=list(subsets),
                show_label=False,
                elem_id=f"mseb-task-subsets-{task_key}",
                elem_classes=["mseb-pill-group"],
                interactive=True,
            )
            subset_selector.unrender()
            task_subset_controls[task_key] = (subset_selector, subset_toggle)
          with gr.Tabs(elem_classes=["tab-buttons"]):
            overall_handles = create_overall_tab(
                data,
                initial_overall_df=initial_views["overall_df"],
                initial_available_cols=initial_available_ov_cols,
                search_box=model_search_box,
                column_selector=ov_col_selector,
                column_toggle_btn=ov_col_toggle_btn,
                return_handles=True,
            )
            task_handles_list = []
            for task_key in tab_task_keys:
              subset_selector, subset_toggle = task_subset_controls[task_key]
              task_handles_list.append(
                  create_task_tab(
                      task_key,
                      data,
                      initial_task_df=initial_views["task_dfs"].get(task_key),
                      search_box=model_search_box,
                      column_selector=subset_selector,
                      column_toggle_btn=subset_toggle,
                      return_handles=True,
                  )
              )

        # Models View
        with gr.Column(visible=False) as models_container:
          models_handles = create_models_view(
              initial_views["models_df"], name_filter_box=model_search_box
          )

        # Tasks View
        with gr.Column(visible=False) as tasks_container:
          tasks_handles = create_tasks_view(initial_views["tasks_df"])

        # Analysis View (cross-model / cross-language charts)
        with gr.Column(visible=False) as analysis_container:
          create_analysis_view(data)

      # Detailed Result Inspector Pane (appears on cell click, left of Filters)
      with gr.Column(
          scale=5,
          min_width=360,
          visible=False,
          elem_id="mseb-detail-pane",
          elem_classes=["mseb-detail-pane"],
      ) as detail_pane:
        with gr.Row(elem_classes=["mseb-dp-topbar"]):
          gr.HTML('<div class="mseb-dp-topbar-title">Details</div>')
          close_detail_btn = gr.Button(
              "✕",
              size="sm",
              scale=0,
              elem_id="mseb-detail-close-btn",
              elem_classes=["mseb-dp-close-btn"],
          )
        detail_pane_html = gr.HTML(
            value="",
            elem_id="mseb-detail-pane-body",
            elem_classes=["mseb-dp-body"],
        )

      # Hideable Filters Pane (Model Filters + Task Filters), shown leftmost via
      # CSS order so the Details pane stays next to the table.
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
              "◂ Hide",
              size="sm",
              scale=0,
              elem_id="mseb-hide-filters-btn",
              elem_classes=["mseb-compact-btn"],
          )

        # Group 1: Model Filters
        with gr.Column(elem_classes=["mseb-filter-group"]):
          with gr.Row(elem_classes=["mseb-subfilter-header"]):
            gr.HTML('<div class="mseb-filter-group-title">Model Filters</div>')
            model_pane_toggle_btn = gr.Button(
                PANE_OPEN_LABEL,
                size="sm",
                scale=0,
                elem_classes=["mseb-compact-btn", "mseb-pane-toggle"],
            )
          with gr.Column(
              visible=True, elem_classes=["mseb-filter-group-body"]
          ) as model_filters_body:
            with gr.Column(elem_classes=["mseb-subfilter-card"]):
              gr.HTML(
                  '<div class="mseb-subfilter-header">'
                  '<span class="mseb-subfilter-label">Model Name</span>'
                  "</div>"
              )
              model_search_box.render()
            with gr.Column(elem_classes=["mseb-subfilter-card"]):
              with gr.Row(elem_classes=["mseb-subfilter-header"]):
                gr.HTML('<span class="mseb-subfilter-label">Model Type</span>')
                toggle_model_types_btn = gr.Button(
                    resolve_selection_toggle_label(
                        all_model_types, choices["model_types"]
                    ),
                    size="sm",
                    scale=0,
                    elem_classes=["mseb-compact-btn"],
                )
              f_model_types = gr.CheckboxGroup(
                  choices=choices["model_types"],
                  value=list(all_model_types),
                  show_label=False,
                  elem_id="mseb-f-model-types",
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
                gr.HTML(
                    '<span class="mseb-subfilter-label">Organization</span>'
                )
                toggle_orgs_btn = gr.Button(
                    resolve_selection_toggle_label(all_orgs, choices["orgs"]),
                    size="sm",
                    scale=0,
                    elem_classes=["mseb-compact-btn"],
                )
              f_orgs = gr.CheckboxGroup(
                  choices=choices["orgs"],
                  value=list(all_orgs),
                  show_label=False,
                  elem_id="mseb-f-orgs",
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
          with gr.Row(elem_classes=["mseb-subfilter-header"]):
            gr.HTML('<div class="mseb-filter-group-title">Task Filters</div>')
            task_pane_toggle_btn = gr.Button(
                PANE_OPEN_LABEL,
                size="sm",
                scale=0,
                elem_classes=["mseb-compact-btn", "mseb-pane-toggle"],
            )
          with gr.Column(
              visible=True, elem_classes=["mseb-filter-group-body"]
          ) as task_filters_body:
            # Visible Task Columns (Overall table columns / average scope);
            # shown while the Overall tab is active.
            with gr.Column(
                elem_classes=["mseb-subfilter-card"]
            ) as ov_cols_card:
              with gr.Row(elem_classes=["mseb-subfilter-header"]):
                gr.HTML(
                    '<span class="mseb-subfilter-label">Visible Task'
                    " Columns</span>"
                )
                ov_col_toggle_btn.render()
              ov_col_selector.render()
            # Task subsets for the active task tab.
            task_subset_cards = []
            for task_key in tab_task_keys:
              subset_selector, subset_toggle = task_subset_controls[task_key]
              with gr.Column(
                  visible=False, elem_classes=["mseb-subfilter-card"]
              ) as subset_card:
                with gr.Row(elem_classes=["mseb-subfilter-header"]):
                  gr.HTML(
                      '<span class="mseb-subfilter-label">'
                      f"{html.escape(MSEB_TASKS[task_key].display_name)}"
                      " Subsets</span>"
                  )
                  subset_toggle.render()
                subset_selector.render()
              task_subset_cards.append(subset_card)
            # Visibility (shown when internal records are present)
            with gr.Column(
                visible=bool(choices["visibilities"]),
                elem_classes=["mseb-subfilter-card"],
            ):
              with gr.Row(elem_classes=["mseb-subfilter-header"]):
                gr.HTML('<span class="mseb-subfilter-label">Visibility</span>')
                toggle_visibility_btn = gr.Button(
                    resolve_selection_toggle_label(
                        all_visibilities, choices["visibilities"]
                    ),
                    size="sm",
                    scale=0,
                    elem_classes=["mseb-compact-btn"],
                )
              f_visibility = gr.CheckboxGroup(
                  choices=choices["visibilities"],
                  value=list(all_visibilities),
                  show_label=False,
                  elem_id="mseb-f-visibility",
                  elem_classes=["mseb-pill-group"],
                  interactive=True,
              )
            # Language Groups (First)
            with gr.Column(elem_classes=["mseb-subfilter-card"]):
              with gr.Row(elem_classes=["mseb-subfilter-header"]):
                gr.HTML(
                    '<span class="mseb-subfilter-label">Language Groups</span>'
                )
                toggle_lg_btn = gr.Button(
                    resolve_selection_toggle_label(
                        all_lang_groups, choices["lang_groups"]
                    ),
                    size="sm",
                    scale=0,
                    elem_classes=["mseb-compact-btn"],
                )
              f_lang_groups = gr.CheckboxGroup(
                  choices=choices["lang_groups"],
                  value=list(all_lang_groups),
                  show_label=False,
                  elem_id="mseb-f-lang-groups",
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
                toggle_langs_btn = gr.Button(
                    resolve_selection_toggle_label(
                        all_lang_codes, choices["langs"]
                    ),
                    size="sm",
                    scale=0,
                    elem_classes=["mseb-compact-btn"],
                )
              with gr.Column(elem_classes=["lang-item-scroll"]):
                f_langs = gr.CheckboxGroup(
                    choices=choices["langs"],
                    value=list(all_lang_codes),
                    show_label=False,
                    elem_id="mseb-f-langs",
                    elem_classes=["mseb-pill-group"],
                    interactive=True,
                )

            # Domain (Health, Financial, etc.)
            with gr.Column(elem_classes=["mseb-subfilter-card"]):
              with gr.Row(elem_classes=["mseb-subfilter-header"]):
                gr.HTML('<span class="mseb-subfilter-label">Domain</span>')
                toggle_domains_btn = gr.Button(
                    resolve_selection_toggle_label(
                        all_domains, choices["domains"]
                    ),
                    size="sm",
                    scale=0,
                    elem_classes=["mseb-compact-btn"],
                )
              f_domains = gr.CheckboxGroup(
                  choices=choices["domains"],
                  value=list(all_domains),
                  show_label=False,
                  elem_id="mseb-f-domains",
                  elem_classes=["mseb-pill-group"],
                  interactive=True,
              )

            # Type: Speaking Style and Length
            with gr.Column(elem_classes=["mseb-subfilter-card"]):
              with gr.Row(elem_classes=["mseb-subfilter-header"]):
                gr.HTML(
                    '<span class="mseb-subfilter-label">Type — Style &amp;'
                    " Length</span>"
                )
                toggle_types_btn = gr.Button(
                    resolve_selection_toggle_label(
                        [*all_styles, *all_durations],
                        [*choices["styles"], *choices["durations"]],
                    ),
                    size="sm",
                    scale=0,
                    elem_classes=["mseb-compact-btn"],
                )
              f_styles = gr.CheckboxGroup(
                  choices=choices["styles"],
                  value=list(all_styles),
                  show_label=False,
                  elem_id="mseb-f-styles",
                  elem_classes=["mseb-pill-group"],
                  interactive=True,
              )
              f_durations = gr.CheckboxGroup(
                  choices=choices["durations"],
                  value=list(all_durations),
                  show_label=False,
                  elem_id="mseb-f-durations",
                  elem_classes=["mseb-pill-group"],
                  interactive=True,
              )

    # 3. Navigation Switching (Home | Benchmarks | Models | Tasks | Analysis)
    def _switch_nav(target: str, filters_open: bool) -> Tuple[Any, ...]:
      nav_names = ("Home", "Benchmarks", "Models", "Tasks", "Analysis")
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
      # The Filters pane does not drive the Analysis charts (they have their
      # own controls), so hide it there and restore its state elsewhere.
      on_analysis = target == "Analysis"
      # Cell details belong to the previous view's tables, so hide them.
      return (
          target,
          *btn_updates,
          *vis_updates,
          gr.update(visible=False),
          gr.update(visible=filters_open and not on_analysis),
          gr.update(visible=not filters_open and not on_analysis),
      )

    nav_outputs = [
        active_nav_state,
        nav_home_btn,
        nav_benchmarks_btn,
        nav_models_btn,
        nav_tasks_btn,
        nav_analysis_btn,
        home_container,
        benchmarks_container,
        models_container,
        tasks_container,
        analysis_container,
        detail_pane,
        filters_sidebar,
        filters_rail,
    ]
    for nav_btn, nav_target in (
        (nav_home_btn, "Home"),
        (nav_benchmarks_btn, "Benchmarks"),
        (nav_models_btn, "Models"),
        (nav_tasks_btn, "Tasks"),
        (nav_analysis_btn, "Analysis"),
    ):
      nav_btn.click(
          fn=lambda is_open, t=nav_target: _switch_nav(t, is_open),
          inputs=[filters_open_state],
          outputs=nav_outputs,
      )

    # 4. Hideable Filters Sidebar Toggle
    def _toggle_filters_sidebar(is_open: bool) -> Tuple[bool, Any, Any]:
      new_open = not is_open
      return (
          new_open,
          gr.update(visible=new_open),
          gr.update(visible=not new_open),
      )

    for toggle_btn in (filters_toggle_btn, hide_sidebar_btn):
      toggle_btn.click(
          fn=_toggle_filters_sidebar,
          inputs=[filters_open_state],
          outputs=[filters_open_state, filters_sidebar, filters_rail],
      )

    def _toggle_filter_pane(is_open: bool) -> Tuple[bool, Any, str]:
      new_open = not is_open
      return (
          new_open,
          gr.update(visible=new_open),
          PANE_OPEN_LABEL if new_open else PANE_CLOSED_LABEL,
      )

    model_pane_toggle_btn.click(
        fn=_toggle_filter_pane,
        inputs=[model_filters_open_state],
        outputs=[
            model_filters_open_state,
            model_filters_body,
            model_pane_toggle_btn,
        ],
    )
    task_pane_toggle_btn.click(
        fn=_toggle_filter_pane,
        inputs=[task_filters_open_state],
        outputs=[
            task_filters_open_state,
            task_filters_body,
            task_pane_toggle_btn,
        ],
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
        model_search_box,
        overall_handles["user_cols_state"],
        models_handles["search_box"],
        tasks_handles["search_box"],
        *[th["user_subsets_state"] for th in task_handles_list],
    ]
    sync_outputs = [
        active_filter_count_state,
        filters_toggle_btn,
        home_hero_html,
        bench_hero_html,
        overall_handles["base_df_state"],
        overall_handles["has_task_filter_state"],
        overall_handles["available_cols_state"],
        overall_handles["col_selector"],
        overall_handles["toggle_btn"],
        overall_handles["table"],
        overall_handles["empty_banner"],
        overall_handles["csv_download_btn"],
        overall_handles["display_meta_state"],
        models_handles["state"],
        models_handles["count_md"],
        models_handles["empty_html"],
        models_handles["table"],
        tasks_handles["state"],
        tasks_handles["count_md"],
        tasks_handles["empty_html"],
        tasks_handles["table"],
    ]
    subfilter_specs = (
        (toggle_model_types_btn, ((0, all_model_types),)),
        (toggle_orgs_btn, ((2, all_orgs),)),
        (toggle_lg_btn, ((4, all_lang_groups), (5, all_lang_codes))),
        (toggle_langs_btn, ((4, all_lang_groups), (5, all_lang_codes))),
        (toggle_domains_btn, ((6, all_domains),)),
        (
            toggle_types_btn,
            ((7, all_styles), (8, all_durations)),
        ),
        (toggle_visibility_btn, ((9, all_visibilities),)),
    )
    subfilter_choice_map: Dict[int, List[Any]] = {
        0: all_model_types,
        2: all_orgs,
        4: all_lang_groups,
        5: all_lang_codes,
        6: all_domains,
        7: all_styles,
        8: all_durations,
        9: all_visibilities,
    }

    def _subfilter_toggle_label(
        filter_vals: Sequence[Any],
        group_pairs: Tuple[Tuple[int, List[Any]], ...],
    ) -> str:
      has_any_choices = any(c_vals for _, c_vals in group_pairs)
      if not has_any_choices:
        return "All"
      all_selected = all(
          not c_vals or set(filter_vals[idx] or []).issuperset(c_vals)
          for idx, c_vals in group_pairs
      )
      return "Clear" if all_selected else "All"

    def _effective_filter_opt(
        idx: int, selected: Optional[Sequence[str]]
    ) -> Optional[List[str]]:
      all_vals = subfilter_choice_map.get(idx, [])
      if not all_vals:
        return None
      vals = list(selected or [])
      if set(vals).issuperset(all_vals):
        return None
      return vals

    def _effective_type_opts(
        styles: Optional[Sequence[str]],
        durations: Optional[Sequence[str]],
    ) -> Tuple[Optional[List[str]], Optional[List[str]]]:
      s_vals = list(styles or [])
      d_vals = list(durations or [])
      if not s_vals and not d_vals:
        return [], []
      eff_s = (
          None if (not s_vals or set(s_vals).issuperset(all_styles)) else s_vals
      )
      eff_d = (
          None
          if (not d_vals or set(d_vals).issuperset(all_durations))
          else d_vals
      )
      return eff_s, eff_d

    def _compute_cross_filter_states(
        *,
        raw_vals: Sequence[Any],
        eff_model_types: Optional[List[str]],
        eff_orgs: Optional[List[str]],
        eff_langs: Optional[List[str]],
        eff_domains: Optional[List[str]],
        eff_styles: Optional[List[str]],
        eff_durations: Optional[List[str]],
        eff_vis: Optional[List[str]],
        weights_val: str,
        asr_truth_val: bool,
        task_only_records: Sequence[Any],
        has_task_filter: bool,
        active_ds_by_task: Dict[str, Set[str]],
        partial_lg: Set[str],
        lg_child_counts: Dict[str, Tuple[int, int]],
    ) -> Dict[str, Dict[str, Dict[str, str]]]:
      states: Dict[str, Dict[str, Dict[str, str]]] = {}

      def _set_state(elem_id: str, label: str, state: str, tip: str) -> None:
        states.setdefault(elem_id, {})[label] = {"s": state, "t": tip}

      # 1. Visible Task Columns: partial when active tasks < total tasks.
      for t_key in ORDERED_TASK_KEYS:
        tot_cnt = len(total_ds_by_task.get(t_key, set()))
        act_cnt = len(active_ds_by_task.get(t_key, set()))
        if 0 < act_cnt < tot_cnt:
          col = t_key.capitalize()
          _set_state(
              "mseb-ov-cols",
              col,
              "partial",
              f"{col}: {act_cnt} of {tot_cnt} tasks match active filters",
          )

      # 2. Per-task subsets: partial when active datasets in subset < total.
      for t_key, sub_totals in total_ds_by_task_subset.items():
        act_ds = active_ds_by_task.get(t_key, set())
        for sub_name, tot_set in sub_totals.items():
          act_cnt = len(act_ds & tot_set)
          if 0 < act_cnt < len(tot_set):
            _set_state(
                f"mseb-task-subsets-{t_key}",
                sub_name,
                "partial",
                f"{sub_name}: {act_cnt} of {len(tot_set)} datasets match",
            )

      # 3. Cross-facet Task Filter availability (disjunctive per facet).
      def _datasets_for_other_task_filters(skip_facet: str) -> Set[str]:
        recs = filter_records_by_facets(
            all_recs,
            allowed_entry_ids=None,
            selected_lang_groups=None,
            selected_langs=None if skip_facet == "lang" else eff_langs,
            selected_domains=None if skip_facet == "domain" else eff_domains,
            selected_styles=None if skip_facet == "type" else eff_styles,
            selected_durations=None if skip_facet == "type" else eff_durations,
            selected_visibilities=None if skip_facet == "vis" else eff_vis,
            dataset_visibility=dataset_visibility_all,
            strict_empty_selection=True,
        )
        return {r.dataset_name for r in recs if r.dataset_name in ds_meta}

      has_non_lang_task_filter = any(
          x is not None
          for x in (eff_domains, eff_styles, eff_durations, eff_vis)
      )
      if has_non_lang_task_filter:
        other_for_lang = _datasets_for_other_task_filters("lang")
      else:
        other_for_lang = None
      checked_lg_set = set(raw_vals[4] or [])
      for g in all_lang_groups:
        if g not in checked_lg_set:
          continue
        tot_set = total_ds_by_lg.get(g, set())
        act_cnt = (
            len(tot_set & other_for_lang)
            if other_for_lang is not None
            else len(tot_set)
        )
        if other_for_lang is not None and tot_set and act_cnt == 0:
          _set_state(
              "mseb-f-lang-groups",
              g,
              "unavailable",
              f"{g}: 0 tasks match other active filters",
          )
        elif g in partial_lg:
          sel_c, tot_c = lg_child_counts.get(g, (0, 0))
          _set_state(
              "mseb-f-lang-groups",
              g,
              "partial",
              f"{g}: {sel_c} of {tot_c} languages selected",
          )
        elif other_for_lang is not None and 0 < act_cnt < len(tot_set):
          _set_state(
              "mseb-f-lang-groups",
              g,
              "partial",
              f"{g}: {act_cnt} of {len(tot_set)} tasks match other filters",
          )

      if other_for_lang is not None:
        checked_langs = set(raw_vals[5] or [])
        for code in all_lang_codes:
          if code not in checked_langs:
            continue
          tot_set = total_ds_by_lang.get(code, set())
          act_cnt = len(tot_set & other_for_lang)
          lbl = lang_code_to_label.get(code, code)
          if tot_set and act_cnt == 0:
            _set_state(
                "mseb-f-langs",
                lbl,
                "unavailable",
                f"{lbl}: 0 tasks match other active filters",
            )
          elif 0 < act_cnt < len(tot_set):
            _set_state(
                "mseb-f-langs",
                lbl,
                "partial",
                f"{lbl}: {act_cnt} of {len(tot_set)} tasks match other filters",
            )

      if has_internal_records and any(
          x is not None
          for x in (eff_langs, eff_domains, eff_styles, eff_durations)
      ):
        other_for_vis = _datasets_for_other_task_filters("vis")
        checked_vis = set(raw_vals[9] or [])
        for v in all_visibilities:
          if v not in checked_vis:
            continue
          tot_set = total_ds_by_vis.get(v, set())
          act_cnt = len(tot_set & other_for_vis)
          if tot_set and act_cnt == 0:
            _set_state(
                "mseb-f-visibility",
                v,
                "unavailable",
                f"{v}: 0 tasks match other active filters",
            )
          elif 0 < act_cnt < len(tot_set):
            _set_state(
                "mseb-f-visibility",
                v,
                "partial",
                f"{v}: {act_cnt} of {len(tot_set)} tasks match other filters",
            )

      if any(
          x is not None for x in (eff_langs, eff_styles, eff_durations, eff_vis)
      ):
        other_for_dom = _datasets_for_other_task_filters("domain")
        checked_dom = set(raw_vals[6] or [])
        for dom in all_domains:
          if dom not in checked_dom:
            continue
          tot_set = total_ds_by_domain.get(dom, set())
          act_cnt = len(tot_set & other_for_dom)
          if tot_set and act_cnt == 0:
            _set_state(
                "mseb-f-domains",
                dom,
                "unavailable",
                f"{dom}: 0 tasks match other active filters",
            )
          elif 0 < act_cnt < len(tot_set):
            _set_state(
                "mseb-f-domains",
                dom,
                "partial",
                f"{dom}: {act_cnt} of {len(tot_set)} tasks match other filters",
            )

      if any(x is not None for x in (eff_langs, eff_domains, eff_vis)):
        other_for_type = _datasets_for_other_task_filters("type")
        checked_styles = set(raw_vals[7] or [])
        for st in all_styles:
          if st not in checked_styles:
            continue
          tot_set = total_ds_by_style.get(st, set())
          act_cnt = len(tot_set & other_for_type)
          if tot_set and act_cnt == 0:
            _set_state(
                "mseb-f-styles",
                st,
                "unavailable",
                f"{st}: 0 tasks match other active filters",
            )
          elif 0 < act_cnt < len(tot_set):
            _set_state(
                "mseb-f-styles",
                st,
                "partial",
                f"{st}: {act_cnt} of {len(tot_set)} tasks match other filters",
            )
        checked_durs = set(raw_vals[8] or [])
        for dur in all_durations:
          if dur not in checked_durs:
            continue
          tot_set = total_ds_by_dur.get(dur, set())
          act_cnt = len(tot_set & other_for_type)
          if tot_set and act_cnt == 0:
            _set_state(
                "mseb-f-durations",
                dur,
                "unavailable",
                f"{dur}: 0 tasks match other active filters",
            )
          elif 0 < act_cnt < len(tot_set):
            _set_state(
                "mseb-f-durations",
                dur,
                "partial",
                f"{dur}: {act_cnt} of {len(tot_set)} tasks match other filters",
            )

      # 4. Cross-facet Model Filter availability.
      task_eval_mids = (
          {r.model_entry.entry_id for r in task_only_records}
          if has_task_filter
          else None
      )
      base_models = filter_models_by_facets(
          data.models, show_asr_truth=asr_truth_val
      )
      tot_by_mt: Dict[str, Set[str]] = {mt: set() for mt in all_model_types}
      tot_by_org: Dict[str, Set[str]] = {org: set() for org in all_orgs}
      for m in base_models:
        info = model_info_by_id[m.entry_id]
        if info["model_type"] in tot_by_mt:
          tot_by_mt[info["model_type"]].add(m.entry_id)
        if info["org"] in tot_by_org:
          tot_by_org[info["org"]].add(m.entry_id)

      if (
          eff_orgs is not None
          or (weights_val or "All") != "All"
          or has_task_filter
      ):
        other_for_mt = filter_models_by_facets(
            data.models,
            show_asr_truth=asr_truth_val,
            weight_filter=weights_val or "All",
            selected_orgs=eff_orgs,
            strict_empty_selection=True,
        )
        other_mt_ids = {
            m.entry_id
            for m in other_for_mt
            if task_eval_mids is None or m.entry_id in task_eval_mids
        }
        checked_mts = set(raw_vals[0] or [])
        for mt in all_model_types:
          if mt not in checked_mts:
            continue
          tot_set = tot_by_mt.get(mt, set())
          act_cnt = len(tot_set & other_mt_ids)
          if tot_set and act_cnt == 0:
            _set_state(
                "mseb-f-model-types",
                mt,
                "unavailable",
                f"{mt}: 0 models match other active filters",
            )
          elif 0 < act_cnt < len(tot_set):
            _set_state(
                "mseb-f-model-types",
                mt,
                "partial",
                f"{mt}: {act_cnt} of {len(tot_set)} models match other filters",
            )

      if (
          eff_model_types is not None
          or (weights_val or "All") != "All"
          or has_task_filter
      ):
        other_for_org = filter_models_by_facets(
            data.models,
            selected_model_types=eff_model_types,
            show_asr_truth=asr_truth_val,
            weight_filter=weights_val or "All",
            strict_empty_selection=True,
        )
        other_org_ids = {
            m.entry_id
            for m in other_for_org
            if task_eval_mids is None or m.entry_id in task_eval_mids
        }
        checked_orgs = set(raw_vals[2] or [])
        for org in all_orgs:
          if org not in checked_orgs:
            continue
          tot_set = tot_by_org.get(org, set())
          act_cnt = len(tot_set & other_org_ids)
          if tot_set and act_cnt == 0:
            _set_state(
                "mseb-f-orgs",
                org,
                "unavailable",
                f"{org}: 0 models match other active filters",
            )
          elif 0 < act_cnt < len(tot_set):
            _set_state(
                "mseb-f-orgs",
                org,
                "partial",
                f"{org}: {act_cnt} of {len(tot_set)} models match other"
                " filters",
            )

      return states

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
          th["display_meta_state"],
      ])
    sync_outputs.extend(btn for btn, _ in subfilter_specs)
    sync_outputs.extend([detail_scope_state, detail_pane, pill_states_html])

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
        model_search: str,
        ov_user_cols: Optional[List[str]],
        models_search: str,
        tasks_search: str,
        *task_user_prefs: Any,
    ) -> Tuple[Any, ...]:
      _, partial_lg, lg_counts = _derive_lang_groups_from_langs(
          langs, all_lang_groups, group_to_langs
      )
      raw_filter_vals = (
          model_types,
          weights,
          orgs,
          asr_truth,
          lang_groups,
          langs,
          domains,
          styles,
          durations,
          visibilities,
      )
      eff_mt = _effective_filter_opt(0, model_types)
      eff_orgs = _effective_filter_opt(2, orgs)
      eff_langs = _effective_filter_opt(5, langs)
      eff_domains = _effective_filter_opt(6, domains)
      eff_styles, eff_durations = _effective_type_opts(styles, durations)
      eff_vis = _effective_filter_opt(9, visibilities)

      views = compute_filtered_views(
          data,
          selected_model_types=eff_mt,
          show_asr_truth=bool(asr_truth),
          weight_filter=weights or "All",
          selected_orgs=eff_orgs,
          selected_lang_groups=None,
          selected_langs=eff_langs,
          selected_domains=eff_domains,
          selected_styles=eff_styles,
          selected_durations=eff_durations,
          selected_visibilities=eff_vis,
          strict_empty_selection=True,
      )
      kpis = views["kpis"]
      cnt = kpis["active_filter_count"]
      lbl, cls = _filters_toggle_label(cnt)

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

      active_ds_by_task = collect_datasets_by_task(views["task_only_records"])
      available_ov_cols = [
          t.capitalize() for t in ORDERED_TASK_KEYS if active_ds_by_task.get(t)
      ]
      (
          ov_df,
          has_tf,
          ov_avail_cols,
          ov_col_upd,
          ov_toggle_lbl,
          ov_disp,
          ov_empty,
          ov_csv_path,
          ov_disp_meta,
      ) = overall_handles["sync_overall_with_columns"](
          views["overall_df"],
          model_search,
          available_ov_cols,
          ov_user_cols,
          views["has_task_filter"],
      )

      m_full = views["models_df"]
      t_full = views["tasks_df"]

      out: List[Any] = [
          cnt,
          gr.update(value=lbl, elem_classes=cls),
          home_h,
          bench_h,
          ov_df,
          has_tf,
          ov_avail_cols,
          ov_col_upd,
          ov_toggle_lbl,
          ov_disp,
          ov_empty,
          ov_csv_path,
          ov_disp_meta,
          m_full,
          *render_models_view(m_full, models_search, model_search),
          t_full,
          *render_tasks_view(t_full, tasks_search),
      ]

      for th, t_pref in zip(task_handles_list, task_user_prefs):
        new_t_df = views["task_dfs"].get(th["task_key"])
        out.extend(th["sync_task_from_global"](new_t_df, model_search, t_pref))
      out.extend(
          _subfilter_toggle_label(raw_filter_vals, pairs)
          for _, pairs in subfilter_specs
      )

      pill_states = _compute_cross_filter_states(
          raw_vals=raw_filter_vals,
          eff_model_types=eff_mt,
          eff_orgs=eff_orgs,
          eff_langs=eff_langs,
          eff_domains=eff_domains,
          eff_styles=eff_styles,
          eff_durations=eff_durations,
          eff_vis=eff_vis,
          weights_val=weights or "All",
          asr_truth_val=bool(asr_truth),
          task_only_records=views["task_only_records"],
          has_task_filter=views["has_task_filter"],
          active_ds_by_task=active_ds_by_task,
          partial_lg=partial_lg,
          lg_child_counts=lg_counts,
      )
      out.extend([
          _detail_scope(views, rec_index),
          gr.update(visible=False),  # Hide now-stale cell details.
          _render_pill_states_html(pill_states),
      ])

      return tuple(out)

    def _on_lang_groups_input(
        prev_lg: List[str], *all_args: Any
    ) -> Tuple[Any, ...]:
      num_filters = len(filter_controls)
      vals = list(all_args[:num_filters])
      rest_args = all_args[num_filters:]
      new_langs, derived_lg, _ = _sync_langs_from_group_change(
          vals[4],
          prev_lg,
          vals[5],
          all_lang_codes,
          all_lang_groups,
          group_to_langs,
      )
      vals[4] = derived_lg
      vals[5] = new_langs
      synced = _apply_all_filters(*vals, *rest_args)
      return (derived_lg, new_langs, derived_lg, *synced)

    def _on_langs_input(*all_args: Any) -> Tuple[Any, ...]:
      num_filters = len(filter_controls)
      vals = list(all_args[:num_filters])
      rest_args = all_args[num_filters:]
      derived_lg, _, _ = _derive_lang_groups_from_langs(
          vals[5], all_lang_groups, group_to_langs
      )
      vals[4] = derived_lg
      synced = _apply_all_filters(*vals, *rest_args)
      return (derived_lg, derived_lg, *synced)

    f_lang_groups.input(
        fn=_on_lang_groups_input,
        inputs=[prev_lang_groups_state, *sync_inputs],
        outputs=[
            f_lang_groups,
            f_langs,
            prev_lang_groups_state,
            *sync_outputs,
        ],
    )
    f_langs.input(
        fn=_on_langs_input,
        inputs=sync_inputs,
        outputs=[f_lang_groups, prev_lang_groups_state, *sync_outputs],
    )

    for idx, ctrl in enumerate(filter_controls):
      if idx in (4, 5):
        continue
      ctrl.input(
          fn=_apply_all_filters,
          inputs=sync_inputs,
          outputs=sync_outputs,
      )

    # Clear / All & Reset Handlers (deterministic single round-trip)
    _filter_defaults: Tuple[Any, ...] = (
        list(all_model_types),
        "All",
        list(all_orgs),
        False,
        list(all_lang_groups),
        list(all_lang_codes),
        list(all_domains),
        list(all_styles),
        list(all_durations),
        list(all_visibilities),
    )

    task_subset_states = [th["user_subsets_state"] for th in task_handles_list]

    def _reset_all(*rest_args: Any) -> Tuple[Any, ...]:
      rest_list = reset_sync_preferences(*rest_args)
      synced = _apply_all_filters(*_filter_defaults, *rest_list)
      return (
          *_filter_defaults,
          list(all_lang_groups),
          None,
          "",
          *([None] * len(task_subset_states)),
          *synced,
      )

    reset_filters_btn.click(
        fn=_reset_all,
        inputs=sync_inputs[len(filter_controls) :],
        outputs=[
            *filter_controls,
            prev_lang_groups_state,
            overall_handles["user_cols_state"],
            model_search_box,
            *task_subset_states,
            *sync_outputs,
        ],
    )

    def _make_subfilter_toggle_handler(
        group_pairs: Tuple[Tuple[int, List[Any]], ...],
    ):
      updates_lg_state = any(idx == 4 for idx, _ in group_pairs)

      def _toggle(*all_args: Any) -> Tuple[Any, ...]:
        num_filters = len(filter_controls)
        vals = list(all_args[:num_filters])
        rest_args = all_args[num_filters:]
        if _subfilter_toggle_label(vals, group_pairs) == "Clear":
          for idx, _ in group_pairs:
            vals[idx] = []
        else:
          for idx, c_vals in group_pairs:
            vals[idx] = list(c_vals)
        synced = _apply_all_filters(*vals, *rest_args)
        prefix = [vals[idx] for idx, _ in group_pairs]
        if updates_lg_state:
          prefix.append(list(vals[4]))
        return (*prefix, *synced)

      return _toggle

    for btn, group_pairs in subfilter_specs:
      btn_outputs: List[Any] = [filter_controls[idx] for idx, _ in group_pairs]
      if any(idx == 4 for idx, _ in group_pairs):
        btn_outputs.append(prev_lang_groups_state)
      btn_outputs.extend(sync_outputs)
      btn.click(
          fn=_make_subfilter_toggle_handler(group_pairs),
          inputs=sync_inputs,
          outputs=btn_outputs,
      )

    # 6. Rightmost Detailed Result Pane (Cell Click Handlers + Close Button)
    models_by_id = {m.entry_id: m for m in data.models}

    # Show only the active benchmark tab's column / subset card in Filters.
    # Gradio 6 does not fire gr.Tabs.select on tab clicks, so listen on each
    # gr.Tab instead (same order as the cards: Overall, then tab_task_keys).
    def _show_tab_selector(active: int) -> Tuple[Any, ...]:
      return tuple(
          gr.update(visible=(i == active))
          for i in range(1 + len(task_subset_cards))
      )

    benchmark_tab_blocks = [overall_handles["tab"]] + [
        th["tab"] for th in task_handles_list
    ]
    for tab_idx, tab_block in enumerate(benchmark_tab_blocks):
      tab_block.select(
          fn=lambda active=tab_idx: _show_tab_selector(active),
          inputs=[],
          outputs=[ov_cols_card, *task_subset_cards],
      )

    # Details describe one tab's cell; hide them when closed or the tab changes.
    hide_triggers = [close_detail_btn.click] + [
        tab_block.select for tab_block in benchmark_tab_blocks
    ]
    for hide_trigger in hide_triggers:
      hide_trigger(
          fn=lambda: gr.update(visible=False),
          inputs=[],
          outputs=[detail_pane],
      )

    def _scoped_records(
        scope: Optional[Dict[str, List[int]]],
    ) -> Tuple[List[Any], List[Any]]:
      """Rebuilds (scoped, task-only) records from a compact detail scope."""
      scope = scope or {}
      return (
          [all_recs[i] for i in scope.get("scoped") or []],
          [all_recs[i] for i in scope.get("task_only") or []],
      )

    def _on_overall_cell_select(
        evt: gr.SelectData,
        display_meta: Dict[str, Any],
        base_df: Any,
        scope: Dict[str, List[int]],
    ) -> Tuple[Any, Any]:
      if not isinstance(evt.index, (list, tuple)) or len(evt.index) < 2:
        return gr.update(), gr.update()
      meta = display_meta or {}
      scoped, task_only = _scoped_records(scope)
      rendered = build_overall_cell_detail(
          row_idx=resolve_selected_row_idx(
              getattr(evt, "row_value", None),
              int(evt.index[0]),
              len(meta.get("entry_ids") or []),
          ),
          col_idx=int(evt.index[1]),
          display_meta=meta,
          base_df=base_df,
          models_by_id=models_by_id,
          scoped_records=scoped,
          task_only_records=task_only,
      )
      if not rendered:
        return gr.update(), gr.update()
      return gr.update(visible=True), rendered

    overall_handles["table"].select(
        fn=_on_overall_cell_select,
        inputs=[
            overall_handles["display_meta_state"],
            overall_handles["base_df_state"],
            detail_scope_state,
        ],
        outputs=[detail_pane, detail_pane_html],
    )

    def _make_task_select_handler(t_key: str):
      def _on_task_cell_select(
          evt: gr.SelectData,
          display_meta: Dict[str, Any],
          base_df: Any,
          scope: Dict[str, List[int]],
      ) -> Tuple[Any, Any]:
        if not isinstance(evt.index, (list, tuple)) or len(evt.index) < 2:
          return gr.update(), gr.update()
        meta = display_meta or {}
        scoped, _ = _scoped_records(scope)
        rendered = build_task_cell_detail(
            task_key=t_key,
            row_idx=resolve_selected_row_idx(
                getattr(evt, "row_value", None),
                int(evt.index[0]),
                len(meta.get("entry_ids") or []),
            ),
            col_idx=int(evt.index[1]),
            display_meta=meta,
            base_df=base_df,
            models_by_id=models_by_id,
            scoped_records=scoped,
            dataset_visibility=dataset_visibility_all,
        )
        if not rendered:
          return gr.update(), gr.update()
        return gr.update(visible=True), rendered

      return _on_task_cell_select

    for th in task_handles_list:
      th["table"].select(
          fn=_make_task_select_handler(th["task_key"]),
          inputs=[
              th["display_meta_state"],
              th["base_df_state"],
              detail_scope_state,
          ],
          outputs=[detail_pane, detail_pane_html],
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
      **launch_style_kwargs(),
  )


if __name__ == "__main__":
  main()
