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

"""Analysis view: interactive charts of trends across models and languages.

The leaderboard tables list one column per dataset and locale, which makes
cross-language and cross-condition patterns hard to see. This view adds:

* Language-group profile: a Plotly radar (normalized scores) or grouped bars
  (raw metric, one dot per locale) with hover details and legend toggling, plus
  an interactive per-group bar chart for one model with a per-locale drill-down.
* Acoustic conditions: dumbbell, slope / bump, and dataset x condition views of
  the metric on clean audio and under each noise condition.

Every number comes from the result JSONL records (``data.records``). Titles
describe what is plotted and draw no conclusions.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gradio as gr
from src.config import MSEB_TASKS
from src.config import ORDERED_TASK_KEYS
from src.data import analysis
from src.data.models import LeaderboardData
from src.ui import analysis_conditions
from src.ui import analysis_figures

DEFAULT_MODEL_COUNT = 6
RADAR_VIEW = "Radar: normalized"
BARS_VIEW = "Grouped bars: raw metric"
COND_VIEWS = [
    ("Dumbbell", "dumbbell"),
    ("Slopes", "slope"),
    ("Matrix", "matrix"),
]
ROW_MODES = [
    ("By model", "model"),
    ("By language group", "group"),
    ("By dataset", "dataset"),
]
VALUE_MODES = [
    ("Absolute", "absolute"),
    ("Change from clean", "delta"),
    ("Rank", "rank"),
]


def _model_names(data: LeaderboardData) -> Dict[str, str]:
  return {m.entry_id: m.display_name for m in data.models}


def task_choices(data: LeaderboardData) -> List[Tuple[str, str]]:
  """(label, key) for tasks that have per-dataset results."""
  present = {r.task_name.lower() for r in data.records if not r.is_noise_slice}
  return [
      (MSEB_TASKS[t].display_name, t)
      for t in ORDERED_TASK_KEYS
      if t in present and t in MSEB_TASKS
  ]


def model_choices(
    data: LeaderboardData, task_key: str, subsets: Optional[Sequence[str]]
) -> Tuple[List[Tuple[str, str]], List[str]]:
  """Returns ((label, entry_id) choices, default selection) for a selection.

  Choices are models with results in the selection, best overall first, so the
  default is the top few base models (``asr=`` variants stay unselected).

  Args:
    data: Leaderboard data.
    task_key: Task key.
    subsets: Selected subsets.

  Returns:
    (choices, default entry_ids).
  """
  names = _model_names(data)
  entry_by_id = {m.entry_id: m for m in data.models}
  recs = analysis.task_records(data.records, task_key, subsets)
  ids = sorted({r.model_entry.entry_id for r in recs})
  profile = analysis.language_profile(data.records, task_key, subsets, ids)
  lower = profile.lower_is_better

  def _rank(eid: str) -> Tuple[float, str]:
    val = profile.overall.get(eid)
    if val is None:
      return (math.inf, names.get(eid, eid))
    return (val if lower else -val, names.get(eid, eid))

  ordered = sorted(ids, key=_rank)
  choices = [(names.get(e, e), e) for e in ordered]
  base = [
      e
      for e in ordered
      if e in profile.overall and not entry_by_id[e].sub_config
  ]
  return choices, base[:DEFAULT_MODEL_COUNT]


def create_analysis_view(data: LeaderboardData) -> Dict[str, Any]:
  """Builds the Analysis view inside the current Blocks context.

  Args:
    data: Leaderboard data.

  Returns:
    Component handles.
  """
  names = _model_names(data)
  tasks = task_choices(data)
  keys = [k for _, k in tasks]
  task0 = (
      "transcription" if "transcription" in keys else (keys[0] if keys else "")
  )
  subsets_all = analysis.available_subsets(data.records, task0)
  subsets0 = analysis.default_subsets(subsets_all)
  models_choices0, models0 = model_choices(data, task0, subsets0)

  def _profile(
      task_key: str,
      subsets: Optional[List[str]],
      entry_ids: Optional[List[str]],
  ) -> Tuple[analysis.LanguageProfile, List[str]]:
    entry_ids = list(entry_ids or [])
    profile = analysis.language_profile(
        data.records, task_key, subsets or [], entry_ids
    )
    return profile, entry_ids

  def _lang_plot(
      task_key: str,
      subsets: Optional[List[str]],
      entry_ids: Optional[List[str]],
      view: str,
  ) -> Any:
    profile, entry_ids = _profile(task_key, subsets, entry_ids)
    if view == BARS_VIEW:
      return analysis_figures.grouped_bar_figure(profile, entry_ids, names)
    return analysis_figures.radar_figure(profile, entry_ids, names)

  def _lang(
      task_key: str,
      subsets: Optional[List[str]],
      entry_ids: Optional[List[str]],
      view: str,
  ) -> Tuple[Any, str]:
    profile, ids = _profile(task_key, subsets, entry_ids)
    return (
        _lang_plot(task_key, subsets, entry_ids, view),
        analysis_figures.tower_html(profile, ids, names),
    )

  def _cond(
      task_key: str,
      subsets: Optional[List[str]],
      entry_ids: Optional[List[str]],
      mode: str,
      row_mode: str,
      value_mode: str,
      focal: Optional[str],
  ) -> Tuple[Any, ...]:
    entry_ids = list(entry_ids or [])
    cdata = analysis.condition_data(
        data.records, task_key, subsets or [], entry_ids
    )
    charted = [e for e in entry_ids if e in cdata.cells]
    focal_choices = [
        ("Mean of selected models", analysis_conditions.MEAN_FOCAL)
    ] + [(names.get(e, e), e) for e in charted]
    if focal not in {v for _, v in focal_choices}:
      focal = analysis_conditions.MEAN_FOCAL
    colors = analysis_figures.color_map(entry_ids)
    out = analysis_conditions.conditions_html(
        cdata,
        entry_ids,
        names,
        colors,
        mode=mode,
        value_mode=value_mode,
        row_mode=row_mode,
        focal=focal,
    )
    needs_focal = mode == "matrix" or (
        mode == "dumbbell" and row_mode == "dataset"
    )
    return (
        out,
        gr.update(visible=mode == "dumbbell"),
        gr.update(visible=mode == "slope"),
        gr.update(choices=focal_choices, value=focal, visible=needs_focal),
    )

  lang0 = _lang(task0, subsets0, models0, RADAR_VIEW)
  cond0 = _cond(task0, subsets0, models0, "dumbbell", "model", "absolute", None)

  with gr.Column(elem_classes=["mseb-analysis", "mseb-analysis-root"]):
    with gr.Row(elem_classes=["mseb-an-controls"]):
      task_dd = gr.Dropdown(
          choices=tasks,
          value=task0,
          label="Task",
          interactive=True,
          scale=1,
          min_width=180,
      )
      subsets_cb = gr.CheckboxGroup(
          choices=subsets_all,
          value=subsets0,
          label="Task subsets",
          interactive=True,
          elem_classes=["mseb-pill-group"],
          scale=2,
      )
      models_dd = gr.Dropdown(
          choices=models_choices0,
          value=models0,
          multiselect=True,
          label="Models",
          interactive=True,
          scale=3,
      )

    with gr.Column(elem_classes=["mseb-an-section"]):
      gr.HTML(
          '<div class="mseb-an-title">Language-group profile</div><div'
          ' class="mseb-an-desc">Scores grouped by language family. Hover for'
          " per-group values and the best and worst locale; click legend"
          " entries to hide a model, double-click to show only that"
          " model.</div>"
      )
      lang_view = gr.Radio(
          choices=[RADAR_VIEW, BARS_VIEW],
          value=RADAR_VIEW,
          show_label=False,
          interactive=True,
          elem_classes=["mseb-segmented-radio"],
      )
      lang_plot = gr.Plot(
          value=lang0[0],
          show_label=False,
          container=False,
          elem_classes=["mseb-analysis-plot"],
      )
      gr.HTML(
          '<div class="mseb-an-title mseb-an-title-sub">Per-group metric for'
          ' one model</div><div class="mseb-an-desc">Pick a model; click a'
          " group to compare its locales across the selected models.</div>"
      )
      tower = gr.HTML(lang0[1])

    with gr.Column(elem_classes=["mseb-an-section"]):
      gr.HTML(
          '<div class="mseb-an-title">Acoustic conditions</div>'
          '<div class="mseb-an-desc">The metric on clean audio and under each'
          " noise condition, from the per-condition slices in the SVQ result"
          " files.</div>"
      )
      with gr.Row(elem_classes=["mseb-an-subcontrols"]):
        cond_mode = gr.Radio(
            choices=COND_VIEWS,
            value="dumbbell",
            label="View",
            interactive=True,
            elem_classes=["mseb-segmented-radio"],
            scale=2,
        )
        row_mode = gr.Dropdown(
            choices=ROW_MODES,
            value="model",
            label="Rows",
            interactive=True,
            scale=1,
            min_width=170,
        )
        value_mode = gr.Dropdown(
            choices=VALUE_MODES,
            value="absolute",
            label="Value",
            interactive=True,
            visible=False,
            scale=1,
            min_width=170,
        )
        focal_dd = gr.Dropdown(
            label="Model",
            interactive=True,
            visible=False,
            scale=1,
            min_width=200,
            choices=cond0[3]["choices"],
            value=analysis_conditions.MEAN_FOCAL,
        )
      cond_html = gr.HTML(cond0[0])

  scope = [task_dd, subsets_cb, models_dd]
  lang_inputs = [*scope, lang_view]
  cond_inputs = [*scope, cond_mode, row_mode, value_mode, focal_dd]
  cond_outputs = [cond_html, row_mode, value_mode, focal_dd]

  def _all(task_key, subsets, entry_ids, view, mode, rows, value, focal):
    return (
        *_lang(task_key, subsets, entry_ids, view),
        *_cond(task_key, subsets, entry_ids, mode, rows, value, focal),
    )

  all_inputs = [*scope, lang_view, cond_mode, row_mode, value_mode, focal_dd]
  all_outputs = [lang_plot, tower, *cond_outputs]

  def _on_task(task_key: str, *rest: Any) -> Tuple[Any, ...]:
    subsets = analysis.available_subsets(data.records, task_key)
    selected = analysis.default_subsets(subsets)
    choices, models = model_choices(data, task_key, selected)
    return (
        gr.update(choices=subsets, value=selected),
        gr.update(choices=choices, value=models),
        *_all(task_key, selected, models, *rest),
    )

  task_dd.input(
      fn=_on_task,
      inputs=[task_dd, lang_view, cond_mode, row_mode, value_mode, focal_dd],
      outputs=[subsets_cb, models_dd, *all_outputs],
  )

  def _on_subsets(task_key, subsets, entry_ids, *rest):
    choices, defaults = model_choices(data, task_key, subsets)
    valid = {e for _, e in choices}
    kept = [e for e in entry_ids or [] if e in valid] or defaults
    return (
        gr.update(choices=choices, value=kept),
        *_all(task_key, subsets, kept, *rest),
    )

  subsets_cb.input(
      fn=_on_subsets, inputs=all_inputs, outputs=[models_dd, *all_outputs]
  )
  models_dd.input(fn=_all, inputs=all_inputs, outputs=all_outputs)
  lang_view.input(
      fn=_lang_plot,
      inputs=lang_inputs,
      outputs=[lang_plot],
  )
  for ctrl in (cond_mode, row_mode, value_mode, focal_dd):
    ctrl.input(fn=_cond, inputs=cond_inputs, outputs=cond_outputs)

  return {
      "task": task_dd,
      "subsets": subsets_cb,
      "models": models_dd,
      "lang_plot": lang_plot,
      "tower": tower,
      "conditions": cond_html,
  }
