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

"""Aggregations behind the leaderboard Analysis view.

Pure Python (no Gradio): groups per-dataset results by language group and by
acoustic condition so the Analysis view can chart trends across models and
languages that are hard to see in the wide per-dataset tables.
"""

from __future__ import annotations

import collections
import dataclasses
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from src.config import get_available_task_subsets
from src.config import get_language_group
from src.config import get_task_subset
from src.config import LANGUAGE_GROUP_ORDER
from src.config import LANGUAGE_NAMES
from src.config import MetricDirection
from src.config import MSEB_TASKS
from src.config import normalize_lang_code
from src.data.models import EvaluationRecord

# Acoustic conditions reported per SVQ dataset (EvaluationRecord.
# condition_scores), in display order. "clean" is the reference.
CONDITION_ORDER: Tuple[str, ...] = (
    "clean",
    "media_noise",
    "traffic_noise",
    "background_speech",
)
CONDITION_LABELS: Dict[str, str] = {
    "clean": "Clean",
    "media_noise": "Media noise",
    "traffic_noise": "Traffic noise",
    "background_speech": "Background speech",
}


@dataclasses.dataclass(frozen=True)
class LocaleScore:
  """One model's score on one locale (mean over its datasets)."""

  lang_code: str
  lang_name: str
  value: float
  dataset_count: int


@dataclasses.dataclass(frozen=True)
class GroupScore:
  """One model's scores within one language group."""

  group: str
  mean: float
  minimum: float
  maximum: float
  locales: Tuple[LocaleScore, ...]


@dataclasses.dataclass(frozen=True)
class LanguageProfile:
  """Per-model language-group scores for one task selection.

  Attributes:
    metric: Primary metric name, e.g. "WER".
    lower_is_better: Whether smaller metric values are better.
    groups: Language groups with data, in canonical order.
    scores: entry_id -> group -> GroupScore.
    overall: entry_id -> mean over all locales.
    percent: Whether values are percentages.
    group_locale_counts: group -> distinct locales any charted model has.
  """

  metric: str
  lower_is_better: bool
  groups: Tuple[str, ...]
  scores: Dict[str, Dict[str, GroupScore]]
  overall: Dict[str, float]
  percent: bool = True
  group_locale_counts: Dict[str, int] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class NoiseProfile:
  """Per-model mean metric under each acoustic condition.

  Attributes:
    metric: Primary metric name.
    lower_is_better: Whether smaller metric values are better.
    conditions: Conditions with data, in display order.
    scores: entry_id -> condition -> mean over ``datasets``.
    datasets: Datasets used, i.e. those every charted model has all
      ``conditions`` for, so models are compared on the same data.
    percent: Whether values are percentages.
    excluded: Models with condition results but no dataset covering every
      condition; they are left out so they do not empty the shared datasets.
  """

  metric: str
  lower_is_better: bool
  conditions: Tuple[str, ...]
  scores: Dict[str, Dict[str, float]]
  datasets: Tuple[str, ...]
  percent: bool = True
  excluded: Tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class ConditionData:
  """Per-dataset acoustic-condition results for a task selection.

  Attributes:
    metric: Primary metric name.
    lower_is_better: Whether smaller metric values are better.
    percent: Whether values are percentages.
    conditions: Conditions with data, in display order.
    cells: entry_id -> dataset -> condition -> value.
    dataset_labels: dataset -> (short label, language group).
    shared: NoiseProfile over the datasets every model has all conditions for.
  """

  metric: str
  lower_is_better: bool
  percent: bool
  conditions: Tuple[str, ...]
  cells: Dict[str, Dict[str, Dict[str, float]]]
  dataset_labels: Dict[str, Tuple[str, str]]
  shared: NoiseProfile


def _finite(val: Any) -> Optional[float]:
  try:
    fval = float(val)
  except (TypeError, ValueError):
    return None
  return fval if math.isfinite(fval) else None


def task_metric(task_key: str) -> Tuple[str, bool, float]:
  """Returns (metric name, lower_is_better, display scale) for a task."""
  spec = MSEB_TASKS.get((task_key or "").strip().lower())
  if spec is None:
    return "Score", False, 1.0
  scale = 100.0 if spec.default_unit == "percentage" else 1.0
  lower = spec.metric_direction == MetricDirection.LOWER_IS_BETTER
  return spec.primary_metric, lower, scale


def normalized_score(value: float, lower_is_better: bool) -> float:
  """Maps a display-scale value onto 0-100 where higher is better.

  Lower-is-better metrics (WER) become ``100 - value``, clamped to [0, 100], so
  error rates above 100% count as 0 rather than going negative.

  Args:
    value: Display-scale (percent) metric value.
    lower_is_better: Whether smaller values are better.

  Returns:
    The normalized score.
  """
  if lower_is_better:
    return max(0.0, min(100.0, 100.0 - value))
  return max(0.0, min(100.0, value))


def task_records(
    records: Iterable[EvaluationRecord],
    task_key: str,
    subsets: Optional[Sequence[str]] = None,
    entry_ids: Optional[Sequence[str]] = None,
) -> List[EvaluationRecord]:
  """Returns a task's dataset records, optionally limited to subsets/models."""
  tkey = (task_key or "").strip().lower()
  subset_set = set(subsets) if subsets is not None else None
  id_set = set(entry_ids) if entry_ids is not None else None
  out = []
  for rec in records:
    if rec.task_name.lower() != tkey or rec.is_noise_slice:
      continue
    if id_set is not None and rec.model_entry.entry_id not in id_set:
      continue
    if (
        subset_set is not None
        and get_task_subset(tkey, rec.dataset_name) not in subset_set
    ):
      continue
    out.append(rec)
  return out


def available_subsets(
    records: Iterable[EvaluationRecord], task_key: str
) -> List[str]:
  """Returns the task's subsets that have results, in canonical order."""
  datasets = sorted({r.dataset_name for r in task_records(records, task_key)})
  return get_available_task_subsets(task_key, datasets)


def default_subsets(subsets: Sequence[str]) -> List[str]:
  """Default subset selection: SVQ only when present (one locale per set)."""
  svq = [s for s in subsets if s.startswith("SVQ")]
  return svq or list(subsets)


def _single_locale(rec: EvaluationRecord) -> Optional[str]:
  langs = {normalize_lang_code(lang) for lang in rec.eval_langs or [] if lang}
  langs.discard("")
  return next(iter(langs)) if len(langs) == 1 else None


def _per_dataset_values(
    recs: Iterable[EvaluationRecord], scale: float
) -> Dict[Tuple[str, str], float]:
  """(entry_id, dataset) -> mean display-scale main score."""
  acc: Dict[Tuple[str, str], List[float]] = collections.defaultdict(list)
  for rec in recs:
    val = _finite(rec.main_score_value)
    if val is not None:
      acc[(rec.model_entry.entry_id, rec.dataset_name)].append(val * scale)
  return {k: sum(v) / len(v) for k, v in acc.items()}


def language_profile(
    records: Iterable[EvaluationRecord],
    task_key: str,
    subsets: Optional[Sequence[str]],
    entry_ids: Sequence[str],
) -> LanguageProfile:
  """Groups each model's per-locale scores by language group.

  Only single-locale datasets count (multilingual sets have no one group).
  A locale's value is the mean over that model's datasets in the locale; a
  group's mean is the unweighted mean over its locales.

  Args:
    records: All evaluation records.
    task_key: Task key, e.g. "transcription".
    subsets: Task subsets to include (None for all).
    entry_ids: Models to include.

  Returns:
    The LanguageProfile.
  """
  metric, lower, scale = task_metric(task_key)
  recs = task_records(records, task_key, subsets, entry_ids)
  locale_of = {}
  for rec in recs:
    loc = _single_locale(rec)
    if loc:
      locale_of[rec.dataset_name] = loc
  values = _per_dataset_values(recs, scale)

  by_locale: Dict[Tuple[str, str], List[float]] = collections.defaultdict(list)
  for (eid, dataset), val in values.items():
    loc = locale_of.get(dataset)
    if loc:
      by_locale[(eid, loc)].append(val)

  scores: Dict[str, Dict[str, GroupScore]] = {}
  overall: Dict[str, float] = {}
  groups_seen = set()
  for eid in entry_ids:
    locs = sorted(
        (
            LocaleScore(
                lang_code=loc,
                lang_name=LANGUAGE_NAMES.get(loc, loc),
                value=sum(v) / len(v),
                dataset_count=len(v),
            )
            for (e, loc), v in by_locale.items()
            if e == eid
        ),
        key=lambda s: s.lang_name,
    )
    if not locs:
      continue
    by_group: Dict[str, List[LocaleScore]] = collections.defaultdict(list)
    for loc in locs:
      by_group[get_language_group(loc.lang_code)].append(loc)
    scores[eid] = {
        g: GroupScore(
            group=g,
            mean=sum(s.value for s in ls) / len(ls),
            minimum=min(s.value for s in ls),
            maximum=max(s.value for s in ls),
            locales=tuple(ls),
        )
        for g, ls in by_group.items()
    }
    overall[eid] = sum(s.value for s in locs) / len(locs)
    groups_seen.update(by_group)

  order = {g: i for i, g in enumerate(LANGUAGE_GROUP_ORDER)}
  groups = tuple(
      sorted(groups_seen, key=lambda g: (order.get(g, len(order)), g))
  )
  locale_sets: Dict[str, Set[str]] = collections.defaultdict(set)
  for by_group in scores.values():
    for g, score in by_group.items():
      locale_sets[g].update(loc.lang_code for loc in score.locales)
  return LanguageProfile(
      metric=metric,
      lower_is_better=lower,
      groups=groups,
      scores=scores,
      overall=overall,
      percent=scale == 100.0,
      group_locale_counts={g: len(v) for g, v in locale_sets.items()},
  )


def _shared_profile(
    cells: Mapping[str, Mapping[str, Mapping[str, float]]],
    entry_ids: Sequence[str],
    conditions: Sequence[str],
    metric: str,
    lower_is_better: bool,
    percent: bool,
) -> NoiseProfile:
  """Averages each model's condition values over the datasets all share.

  Args:
    cells: entry_id -> dataset -> condition -> value.
    entry_ids: Models to include, in display order.
    conditions: Conditions a dataset must have to count for a model.
    metric: Primary metric name.
    lower_is_better: Whether smaller metric values are better.
    percent: Whether values are percentages.

  Returns:
    The NoiseProfile over the datasets every included model has all
    ``conditions`` for. Models with no such dataset are listed in ``excluded``.
  """
  complete: Dict[str, Set[str]] = {}
  for eid in entry_ids:
    if eid in cells:
      complete[eid] = {
          ds
          for ds, conds in cells[eid].items()
          if all(c in conds for c in conditions)
      }
  models = [eid for eid, datasets in complete.items() if datasets]
  excluded = tuple(eid for eid, datasets in complete.items() if not datasets)
  shared = set.intersection(*(complete[e] for e in models)) if models else set()
  datasets = tuple(sorted(shared))
  scores: Dict[str, Dict[str, float]] = {}
  if datasets:
    for eid in models:
      scores[eid] = {
          c: sum(cells[eid][d][c] for d in datasets) / len(datasets)
          for c in conditions
      }
  return NoiseProfile(
      metric=metric,
      lower_is_better=lower_is_better,
      conditions=tuple(conditions) if datasets else (),
      scores=scores,
      datasets=datasets,
      percent=percent,
      excluded=excluded,
  )


def noise_profile(
    records: Iterable[EvaluationRecord],
    task_key: str,
    subsets: Optional[Sequence[str]],
    entry_ids: Sequence[str],
) -> NoiseProfile:
  """Averages each model's metric per acoustic condition on shared datasets.

  Args:
    records: All evaluation records.
    task_key: Task key, e.g. "transcription".
    subsets: Task subsets to include (None for all).
    entry_ids: Models to include.

  Returns:
    The NoiseProfile. Models with no condition results are left out; the
    datasets are those every remaining model has all conditions for.
  """
  return condition_data(records, task_key, subsets, entry_ids).shared


def short_dataset_label(dataset_name: str) -> str:
  """Drops the task-type suffix, e.g. SVQEnUsSpeechTranscription -> SVQEnUs."""
  for suffix in (
      "SpeechTranscription",
      "Transcription",
      "Classification",
      "Clustering",
      "Reasoning",
      "Reranking",
      "Retrieval",
      "Segmentation",
  ):
    if dataset_name.endswith(suffix) and len(dataset_name) > len(suffix):
      return dataset_name[: -len(suffix)]
  return dataset_name


def condition_data(
    records: Iterable[EvaluationRecord],
    task_key: str,
    subsets: Optional[Sequence[str]],
    entry_ids: Sequence[str],
) -> ConditionData:
  """Collects per-dataset condition results for the selected models.

  Args:
    records: All evaluation records.
    task_key: Task key, e.g. "transcription".
    subsets: Task subsets to include (None for all).
    entry_ids: Models to include.

  Returns:
    The ConditionData.
  """
  metric, lower, scale = task_metric(task_key)
  cells: Dict[str, Dict[str, Dict[str, float]]] = collections.defaultdict(dict)
  labels: Dict[str, Tuple[str, str]] = {}
  for rec in task_records(records, task_key, subsets, entry_ids):
    conds = {}
    for cond, raw in (rec.condition_scores or {}).items():
      val = _finite(raw)
      if val is not None:
        conds[cond] = val * scale
    if not conds:
      continue
    cells[rec.model_entry.entry_id][rec.dataset_name] = conds
    loc = _single_locale(rec)
    labels[rec.dataset_name] = (
        short_dataset_label(rec.dataset_name),
        get_language_group(loc) if loc else "Multilingual",
    )
  seen: Set[str] = set()
  for by_ds in cells.values():
    for conds in by_ds.values():
      seen.update(conds)
  # Shared means use the standard conditions only: requiring a condition that
  # a few datasets report would drop every model without it.
  core = tuple(c for c in CONDITION_ORDER if c in seen)
  conditions = core + tuple(sorted(seen - set(CONDITION_ORDER)))
  percent = scale == 100.0
  return ConditionData(
      metric=metric,
      lower_is_better=lower,
      percent=percent,
      conditions=conditions,
      cells=dict(cells),
      dataset_labels=labels,
      shared=_shared_profile(
          cells, entry_ids, core or conditions, metric, lower, percent
      ),
  )
