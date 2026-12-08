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

"""MSEB Metric Aggregation, SVQ Macro-Averaging, and DataFrame Matrix Engine.

This module aggregates raw EvaluationRecord data across tasks and datasets,
computes task averages, normalizes metric directions for overall SVQ
macro-averaging, generates wide task DataFrames and the Overall summary
leaderboard DataFrame, and provides interactive search and column filtering.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from src.config import ACTIVE_TASK_KEYS
from src.config import classify_task_facets
from src.config import get_language_group
from src.config import get_model_facet_info
from src.config import get_source_file_url
from src.config import LANGUAGE_NAMES
from src.config import MSEB_TASKS
from src.config import NON_DATASET_COLS
from src.config import normalize_lang_code
from src.config import normalize_metric_for_svq
from src.config import ORDERED_TASK_KEYS
from src.config import resolve_results_dir
from src.config import TASK_PRIMARY_METRICS
from src.data.models import EvaluationRecord
from src.data.models import LeaderboardData
from src.data.models import ModelEntry
from src.data.models import ModelScores
from src.data.models import TaskMetadata
from src.data.models import TaskScoreSummary
from src.data.parser import discover_models
from src.data.parser import load_all_evaluation_data

logger = logging.getLogger(__name__)


def format_score_for_task_table(val: Optional[float]) -> float:
  """Formats a raw score for display in a task-specific DataFrame."""
  if val is None:
    return np.nan
  try:
    f_val = float(val)
  except (ValueError, TypeError):
    return np.nan
  if math.isnan(f_val):
    return np.nan
  return round(f_val * 100.0, 2)


def _get_base_model_name(entry: ModelEntry) -> str:
  """Returns the base model name without sub_config suffix."""
  name = entry.display_name or entry.top_model
  if entry.sub_config and name.endswith(f" ({entry.sub_config})"):
    return name[: -len(f" ({entry.sub_config})")].strip()
  return name


def _format_model_tags(entry: ModelEntry) -> str:
  """Builds comma-separated model type and cascade sub-config tags."""
  info = get_model_facet_info(entry.top_model, entry.sub_config, entry.metadata)
  tags = [str(info["model_type"])]
  if entry.sub_config:
    tags.append(entry.sub_config)
  return ", ".join(tags)


def format_dataset_display_name(dataset_name: str, task_key: str) -> str:
  """Formats dataset display name for task tables and column selectors."""
  match task_key.lower().strip():
    case "transcription":
      return dataset_name.replace("SpeechTranscription", "")
    case "classification":
      return dataset_name.replace("Classification", "")
    case "clustering":
      return dataset_name.replace("Clustering", "")
    case "reasoning":
      return dataset_name.replace("Reasoning", "")
    case "reranking":
      return dataset_name.replace("Reranking", "")
    case "retrieval":
      return dataset_name.replace("Retrieval", "")
    case _:
      # Optional: handle default or unmatched keys
      return dataset_name


def collect_datasets_by_task(
    records: Sequence[EvaluationRecord],
) -> Dict[str, set[str]]:
  """Maps each ordered task key to dataset names present in active tasks.

  This is the shared imputation denominator: every builder that averages over
  a task's datasets imputes the datasets in this set that a model is missing.

  Args:
    records: Evaluation records (typically filtered only by task facets).

  Returns:
    Dict from every key in ORDERED_TASK_KEYS to its active dataset names.
  """
  by_task: Dict[str, set[str]] = {t: set() for t in ORDERED_TASK_KEYS}
  for rec in records:
    tname = rec.task_name.lower().strip()
    if tname in by_task and _is_active_task(tname):
      by_task[tname].add(rec.dataset_name)
  return by_task


def mean_main_score(records: Sequence[EvaluationRecord]) -> Optional[float]:
  """Returns the mean finite main score across records, or None if none."""
  vals: List[float] = []
  for rec in records:
    try:
      val = float(rec.main_score_value)
    except (TypeError, ValueError):
      continue
    if math.isfinite(val):
      vals.append(val)
  return sum(vals) / len(vals) if vals else None


def build_overall_dataframe(
    records: Optional[List[EvaluationRecord]] = None,
    models: Optional[List[ModelEntry]] = None,
    all_datasets_by_task: Optional[Dict[str, set[str]]] = None,
) -> pd.DataFrame:
  """Builds the master summary DataFrame for the Overall Leaderboard tab.

  Args:
      records: List of parsed EvaluationRecord objects.
      models: Optional list of discovered ModelEntry objects. If None, extracted
        from records.
      all_datasets_by_task: Optional mapping from task key to active dataset
        names used as the denominator when imputing missing datasets in task
        means. Defaults to all datasets discovered in ``records``.

  Returns:
      pd.DataFrame sorted descending by 'Average ⬆️' with task score columns,
      metadata columns, and NaN for unevaluated tasks.
  """
  task_cols = [t.capitalize() for t in ORDERED_TASK_KEYS]

  if not records and not models:
    return pd.DataFrame(columns=["Model", "Tags", "Average ⬆️"] + task_cols)

  # 1. Index models
  models_dict: Dict[str, ModelEntry] = {}
  if models:
    for m in models:
      models_dict[m.entry_id] = m
  for rec in records or []:
    if rec.model_entry.entry_id not in models_dict:
      models_dict[rec.model_entry.entry_id] = rec.model_entry

  if not models_dict:
    return pd.DataFrame(columns=["Model", "Tags", "Average ⬆️"] + task_cols)

  # 2. Accumulate raw and SVQ scores per model, task, and dataset
  raw_dataset_scores: Dict[str, Dict[str, Dict[str, List[float]]]] = {
      mid: {t: {} for t in ORDERED_TASK_KEYS} for mid in models_dict
  }
  svq_dataset_scores: Dict[str, Dict[str, Dict[str, List[float]]]] = {
      mid: {t: {} for t in ORDERED_TASK_KEYS} for mid in models_dict
  }

  task_source_files: Dict[str, Dict[str, str]] = {
      mid: {} for mid in models_dict
  }

  for rec in records or []:
    mid = rec.model_entry.entry_id
    tname = rec.task_name
    if tname not in raw_dataset_scores[mid]:
      continue
    if tname in MSEB_TASKS and not MSEB_TASKS[tname].is_active:
      continue

    val = rec.main_score_value
    if val is None or math.isnan(val):
      continue

    if rec.source_file:
      task_source_files[mid][tname] = rec.source_file

    ds = rec.dataset_name
    raw_dataset_scores[mid][tname].setdefault(ds, []).append(val)

    # Compute normalized SVQ score
    norm_s = normalize_metric_for_svq(val, rec.main_score_name)
    if not math.isnan(norm_s):
      svq_dataset_scores[mid][tname].setdefault(ds, []).append(norm_s)

  discovered_ds_by_task = (
      all_datasets_by_task
      if all_datasets_by_task is not None
      else collect_datasets_by_task(records or [])
  )

  # 3. Build row per model
  rows: List[Dict[str, Any]] = []
  for mid, entry in models_dict.items():
    row: Dict[str, Any] = {
        "Model": _get_base_model_name(entry),
        "Tags": _format_model_tags(entry),
        "entry_id": entry.entry_id,
        "top_model": entry.top_model,
        "sub_config": entry.sub_config or "",
        "url": entry.url,
    }

    for t in ORDERED_TASK_KEYS:
      col_name = t.capitalize()
      t_raw_ds = raw_dataset_scores[mid][t]

      src_f = task_source_files[mid].get(t)
      if src_f:
        row[f"{col_name}__url"] = get_source_file_url(src_f)

      if t_raw_ds:
        # Average per dataset first (handles multiple noise runs/subtasks),
        # then impute missing active datasets in this task (0.0 for
        # higher-is-better tasks; 1.0 = 100% WER = 0.0 normalized score for
        # lower-is-better transcription).
        task_ds_pool = sorted(
            set(discovered_ds_by_task.get(t, set())) | set(t_raw_ds.keys())
        )
        missing_impute = 1.0 if t == "transcription" else 0.0
        ds_means = [
            sum(t_raw_ds[ds]) / len(t_raw_ds[ds])
            if t_raw_ds.get(ds)
            else missing_impute
            for ds in task_ds_pool
        ]
        task_raw_mean = sum(ds_means) / len(ds_means)
        row[col_name] = format_score_for_task_table(task_raw_mean)
      else:
        row[col_name] = np.nan

    # SVQ Macro-average across all active tasks, treating missing tasks as 0.0
    task_norm_scores: List[float] = []
    for t in ACTIVE_TASK_KEYS:
      col_name = t.capitalize()
      disp_val = row.get(col_name)
      if pd.notna(disp_val):
        try:
          f_val = float(disp_val)
          if t == "transcription":
            # Clamp to match normalize_metric_for_svq so WER > 100% does not
            # score below missing tasks (0.0).
            norm_val = max(0.0, 100.0 - f_val)
          else:
            norm_val = f_val
          task_norm_scores.append(norm_val)
        except (ValueError, TypeError):
          task_norm_scores.append(0.0)
      else:
        task_norm_scores.append(0.0)

    if task_norm_scores:
      row["Average ⬆️"] = round(float(np.mean(task_norm_scores)), 2)
    else:
      row["Average ⬆️"] = 0.0

    rows.append(row)

  df = pd.DataFrame(rows)
  if not df.empty:
    meta_cols = ["entry_id", "top_model", "sub_config", "url"]
    task_cols = [
        t.capitalize()
        for t in ORDERED_TASK_KEYS
        if t.capitalize() in df.columns
    ]
    url_cols = [c for c in df.columns if c.endswith("__url")]
    other_cols = [
        c
        for c in df.columns
        if c
        not in ["Model", "Tags", "Average ⬆️"]
        + meta_cols
        + task_cols
        + url_cols
    ]
    ordered_cols = (
        ["Model", "Tags", "Average ⬆️"]
        + task_cols
        + [m for m in meta_cols if m in df.columns]
        + url_cols
        + other_cols
    )
    df = df[[c for c in ordered_cols if c in df.columns]]
    if "Average ⬆️" in df.columns:
      df = df.sort_values(by=["Average ⬆️"], ascending=False).reset_index(
          drop=True
      )
  return df


def build_task_dataframe(
    records: Optional[List[EvaluationRecord]],
    task_name: str,
    models: Optional[List[ModelEntry]] = None,
    all_datasets_by_task: Optional[Dict[str, set[str]]] = None,
) -> pd.DataFrame:
  """Builds a fine-grained DataFrame for an individual MSEB task tab.

  Args:
      records: List of parsed EvaluationRecord objects.
      task_name: Normalized task key (e.g. 'reasoning', 'classification').
      models: Optional list of discovered ModelEntry objects.
      all_datasets_by_task: Optional mapping from task key to the active dataset
        names that define the imputation denominator (and columns), matching
        ``build_overall_dataframe``. Defaults to datasets present in
        ``records``.

  Returns:
      pd.DataFrame with columns ['Model', 'Tags', <Dataset_1>, ..., <Dataset_N>,
      'Task Average']
      sorted descending by 'Task Average'.
  """
  del models
  t_clean = task_name.lower().strip()
  if t_clean in MSEB_TASKS and not MSEB_TASKS[t_clean].is_active:
    return pd.DataFrame(columns=["Model", "Tags", "Task Average"])

  task_records = [r for r in records or [] if r.task_name == t_clean]

  if not task_records:
    return pd.DataFrame(columns=["Model", "Tags", "Task Average"])

  # Discover all active datasets for this task (evaluated by any visible model
  # plus any active dataset in the shared imputation denominator).
  pool_names = {r.dataset_name for r in task_records}
  if all_datasets_by_task is not None:
    pool_names |= set(all_datasets_by_task.get(t_clean, set()))
  all_datasets = sorted(
      {format_dataset_display_name(ds, t_clean) for ds in pool_names}
  )

  # Index models evaluated in this task
  model_recs: Dict[str, Tuple[ModelEntry, Dict[str, List[float]]]] = {}
  dataset_source_files: Dict[str, Dict[str, str]] = {}
  for r in task_records:
    mid = r.model_entry.entry_id
    ds_name = format_dataset_display_name(r.dataset_name, t_clean)
    if mid not in model_recs:
      model_recs[mid] = (r.model_entry, {})
      dataset_source_files[mid] = {}
    if r.source_file:
      dataset_source_files[mid][ds_name] = r.source_file

    val = r.main_score_value
    if val is not None:
      try:
        f_val = float(val)
        if not math.isnan(f_val):
          model_recs[mid][1].setdefault(ds_name, []).append(f_val)
      except (ValueError, TypeError):
        pass

  rows: List[Dict[str, Any]] = []
  for mid, (entry, ds_dict) in model_recs.items():
    row: Dict[str, Any] = {
        "Model": _get_base_model_name(entry),
        "Tags": _format_model_tags(entry),
        "entry_id": entry.entry_id,
        "top_model": entry.top_model,
        "sub_config": entry.sub_config or "",
        "url": entry.url,
    }
    dataset_vals: List[float] = []

    for ds in all_datasets:
      src_f = dataset_source_files.get(mid, {}).get(ds)
      if src_f:
        row[f"{ds}__url"] = get_source_file_url(src_f)

      scores = ds_dict.get(ds, [])
      if scores:
        mean_s = sum(scores) / len(scores)
        # Per-dataset values are rounded for display before averaging, so the
        # Task Average can differ from the Overall task column by <= 0.01.
        disp_s = format_score_for_task_table(mean_s)
        row[ds] = disp_s
        dataset_vals.append(disp_s)
      else:
        row[ds] = np.nan
        # Impute missing datasets as 0.0 normalized score (100.0% WER for
        # lower-is-better transcription, 0.0 for higher-is-better tasks).
        dataset_vals.append(100.0 if t_clean == "transcription" else 0.0)

    if dataset_vals:
      avg_val = float(np.mean(dataset_vals))
      if t_clean == "transcription":
        row["Task Average"] = round(max(0.0, 100.0 - avg_val), 2)
      else:
        row["Task Average"] = round(avg_val, 2)
    else:
      row["Task Average"] = 0.0

    rows.append(row)

  df = pd.DataFrame(rows)
  if not df.empty:
    meta_cols = ["entry_id", "top_model", "sub_config", "url"]
    ds_cols = [d for d in all_datasets if d in df.columns]
    url_cols = [c for c in df.columns if c.endswith("__url")]
    ordered_cols = (
        ["Model", "Tags", "Task Average"]
        + ds_cols
        + [m for m in meta_cols if m in df.columns]
        + url_cols
    )
    df = df[[c for c in ordered_cols if c in df.columns]]
    if "Task Average" in df.columns:
      spec = MSEB_TASKS.get(t_clean)
      if t_clean == "transcription":
        is_lib = False  # Transcription value is 100-val.
      elif spec:
        is_lib = spec.metric_direction.name == "LOWER_IS_BETTER"
      else:
        is_lib = False
      df = df.sort_values(
          by=["Task Average"], ascending=is_lib, na_position="last"
      ).reset_index(drop=True)
  return df


def _build_typed_model_scores(
    records: Optional[List[EvaluationRecord]],
    models: List[ModelEntry],
    overall_df: pd.DataFrame,
) -> List[ModelScores]:
  """Constructs typed ModelScores and TaskScoreSummary objects."""
  recs = records or []
  # Map entry_id to overall_svq_score from overall_df
  overall_scores_map: Dict[str, float] = {}
  if (
      not overall_df.empty
      and "entry_id" in overall_df.columns
      and "Average ⬆️" in overall_df.columns
  ):
    for _, r in overall_df.iterrows():
      if pd.notna(r["Average ⬆️"]):
        overall_scores_map[r["entry_id"]] = float(r["Average ⬆️"])

  # Group records by (mid, task)
  rec_group: Dict[str, Dict[str, List[EvaluationRecord]]] = {
      m.entry_id: {t: [] for t in ORDERED_TASK_KEYS} for m in models
  }
  for r in recs:
    mid = r.model_entry.entry_id
    t = r.task_name.lower().strip()
    if t in MSEB_TASKS and not MSEB_TASKS[t].is_active:
      continue
    if mid in rec_group and t in rec_group[mid]:
      rec_group[mid][t].append(r)

  result: List[ModelScores] = []
  for m in models:
    mid = m.entry_id
    task_summaries: Dict[str, TaskScoreSummary] = {}
    total_eval_datasets = 0
    total_recs = 0

    for t in ORDERED_TASK_KEYS:
      t_recs = rec_group[mid][t]
      total_recs += len(t_recs)
      primary_metric = TASK_PRIMARY_METRICS.get(t, "Score")

      if not t_recs:
        task_summaries[t] = TaskScoreSummary(
            task_name=t,
            primary_metric=primary_metric,
        )
        continue

      # Group scores by dataset
      ds_raw_scores: Dict[str, List[float]] = {}
      ds_svq_scores: Dict[str, List[float]] = {}
      for r in t_recs:
        if r.main_score_value is not None:
          try:
            f_val = float(r.main_score_value)
            if not math.isnan(f_val):
              ds_name = format_dataset_display_name(r.dataset_name, t)
              ds_raw_scores.setdefault(ds_name, []).append(f_val)
              norm_s = normalize_metric_for_svq(f_val, r.main_score_name)
              if not math.isnan(norm_s):
                ds_svq_scores.setdefault(ds_name, []).append(norm_s)
          except (ValueError, TypeError):
            pass

      ds_means: Dict[str, float] = {
          ds: float(np.mean(vals)) for ds, vals in ds_raw_scores.items() if vals
      }
      svq_means: Dict[str, float] = {
          ds: float(np.mean(vals)) for ds, vals in ds_svq_scores.items() if vals
      }

      all_mean = float(np.mean(list(ds_means.values()))) if ds_means else None
      svq_mean = float(np.mean(list(svq_means.values()))) if svq_means else None

      total_eval_datasets += len(ds_means)

      task_summaries[t] = TaskScoreSummary(
          task_name=t,
          primary_metric=primary_metric,
          all_mean=round(all_mean, 4) if all_mean is not None else None,
          svq_mean=round(svq_mean, 4) if svq_mean is not None else None,
          normalized_svq_score=round(svq_mean, 4)
          if svq_mean is not None
          else None,
          dataset_scores=ds_means,
          dataset_count=len(ds_means),
          svq_dataset_count=len(svq_means),
      )

    eval_task_cnt = sum(
        1 for ts in task_summaries.values() if ts.dataset_count > 0
    )

    result.append(
        ModelScores(
            model_entry=m,
            task_summaries=task_summaries,
            overall_svq_score=overall_scores_map.get(mid),
            evaluated_task_count=eval_task_cnt,
            evaluated_dataset_count=total_eval_datasets,
            records_count=total_recs,
        )
    )

  return result


def build_leaderboard_tables(
    records: Optional[List[EvaluationRecord]] = None,
    results_dir: Optional[str] = None,
    models: Optional[List[ModelEntry]] = None,
    internal_result_prefix: Optional[str] = None,
) -> LeaderboardData:
  """High-level coordinator that ingests results and constructs all leaderboard tables.

  Args:
      records: Optional list of parsed EvaluationRecord objects.
      results_dir: Optional directory path to search for results if records is
        None.
      models: Optional list of ModelEntry objects.
      internal_result_prefix: Optional subdirectory prefix under results_dir
        whose records should be merged and marked as internal.

  Returns:
      LeaderboardData dataclass containing overall_df, task_dfs, models, and
      model_scores.
  """
  if records is None:
    resolved_dir = resolve_results_dir(results_dir)
    models = discover_models(
        resolved_dir, internal_result_prefix=internal_result_prefix
    )
    records = load_all_evaluation_data(
        resolved_dir, internal_result_prefix=internal_result_prefix
    )

  if models is None:
    models_map = {r.model_entry.entry_id: r.model_entry for r in records or []}
    models = list(models_map.values())

  overall_df = build_overall_dataframe(records=records, models=models)

  task_dfs: Dict[str, pd.DataFrame] = {}
  for t in ORDERED_TASK_KEYS:
    task_dfs[t] = build_task_dataframe(
        records=records, task_name=t, models=models
    )

  model_scores = _build_typed_model_scores(
      records=records, models=models, overall_df=overall_df
  )

  return LeaderboardData(
      overall_df=overall_df,
      task_dfs=task_dfs,
      models=models,
      model_scores=model_scores,
      records=list(records or []),
  )


def filter_leaderboard_df(
    df: pd.DataFrame,
    search_query: str = "",
    selected_columns: Optional[List[str]] = None,
    cant_deselect: Optional[List[str]] = None,
) -> pd.DataFrame:
  """Filters a leaderboard DataFrame by model name search query and visible column selection.

  Args:
      df: Input DataFrame.
      search_query: Search string to filter Model names.
      selected_columns: Subset of columns to display.
      cant_deselect: Mandatory columns that cannot be hidden (e.g., 'Model').

  Returns:
      Filtered pd.DataFrame with reset index.
  """
  if df.empty:
    return df.copy()

  filtered = df.copy()

  # 1. Search Query Filtering
  query = (search_query or "").strip()
  if query:
    mask = pd.Series(False, index=filtered.index)
    if "Model" in filtered.columns:
      mask |= (
          filtered["Model"]
          .astype(str)
          .str.contains(query, case=False, regex=False)
      )
    if "Tags" in filtered.columns:
      mask |= (
          filtered["Tags"]
          .astype(str)
          .str.contains(query, case=False, regex=False)
      )
    if "top_model" in filtered.columns:
      mask |= (
          filtered["top_model"]
          .astype(str)
          .str.contains(query, case=False, regex=False)
      )
    if "sub_config" in filtered.columns:
      mask |= (
          filtered["sub_config"]
          .astype(str)
          .str.contains(query, case=False, regex=False)
      )
    if "entry_id" in filtered.columns:
      mask |= (
          filtered["entry_id"]
          .astype(str)
          .str.contains(query, case=False, regex=False)
      )
    filtered = filtered[mask]

  # 2. Column Selection & Retention
  if selected_columns is not None:
    raw_keep = list(selected_columns)
    if cant_deselect:
      for c in reversed(cant_deselect):
        if c in df.columns and c not in raw_keep:
          raw_keep.insert(0, c)
    # Deduplicate while preserving order
    keep = []
    for c in raw_keep:
      if c not in keep and c in filtered.columns:
        keep.append(c)
    if keep:
      filtered = filtered[keep]

  return filtered.reset_index(drop=True)


def compute_dynamic_overall_average(
    df: pd.DataFrame,
    selected_task_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
  """Dynamically recalculates the 'Average ⬆️' column.

  Computes the macro-average of the currently selected task columns for each
  model row, properly taking metric orientation into account (e.g. inverting
  lower-is-better WER for Transcription), and re-sorting rows by the dynamic
  Average in descending order.

  Args:
      df: Overall leaderboard DataFrame containing model rows and task columns.
      selected_task_columns: List of visible task column names (e.g.
        ['Classification', 'Reasoning']).

  Returns:
      pd.DataFrame with recomputed 'Average ⬆️' sorted descending.
  """
  if df.empty:
    return df.copy()

  df_copy = df.copy()
  task_keys = [t.capitalize() for t in ACTIVE_TASK_KEYS]

  if selected_task_columns is None:
    active_tasks = [c for c in task_keys if c in df_copy.columns]
  elif len(selected_task_columns) == 0:
    active_tasks = []
  else:
    active_tasks = [
        c
        for c in selected_task_columns
        if c in df_copy.columns and c in task_keys
    ]

  averages: List[float] = []
  for _, row in df_copy.iterrows():
    row_scores: List[float] = []
    for col in active_tasks:
      val = row[col]
      if pd.notna(val):
        try:
          f_val = float(val)
          t_key = col.lower().strip()
          if t_key == "transcription":
            # Clamped as in build_overall_dataframe.
            norm_val = max(0.0, 100.0 - f_val)
          else:
            norm_val = f_val
          row_scores.append(norm_val)
        except (ValueError, TypeError):
          row_scores.append(0.0)
      else:
        row_scores.append(0.0)

    if active_tasks:
      averages.append(round(float(np.mean(row_scores)), 2))
    else:
      averages.append(np.nan)

  df_copy["Average ⬆️"] = averages

  # Sort descending by Average ⬆️ with NaN at bottom
  if "Average ⬆️" in df_copy.columns:
    df_copy = df_copy.sort_values(
        by=["Average ⬆️"],
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)

  return df_copy


def compute_dynamic_task_average(
    df: pd.DataFrame,
    selected_dataset_columns: Optional[List[str]] = None,
    task_key: str = "",
) -> pd.DataFrame:
  """Dynamically recalculates the 'Task Average' column.

  Computes the average of the currently selected dataset score columns for
  each model row in a task tab, and re-sorts rows by the dynamic Task Average.

  Args:
      df: Task DataFrame containing model rows and dataset columns.
      selected_dataset_columns: List of visible dataset column names.
      task_key: Normalized task key (e.g. 'classification', 'transcription').

  Returns:
      pd.DataFrame with recomputed 'Task Average' sorted appropriately.
  """
  if df.empty:
    return df.copy()

  df_copy = df.copy()
  all_dataset_cols = [
      c
      for c in df_copy.columns
      if c not in NON_DATASET_COLS and not c.endswith("__url")
  ]

  if selected_dataset_columns is None:
    active_datasets = all_dataset_cols
  elif len(selected_dataset_columns) == 0:
    active_datasets = []
  else:
    active_datasets = [
        c
        for c in selected_dataset_columns
        if c in df_copy.columns and c in all_dataset_cols
    ]

  averages: List[float] = []
  for _, row in df_copy.iterrows():
    row_scores: List[float] = []
    for col in active_datasets:
      val = row[col]
      if pd.notna(val):
        try:
          f_val = float(val)
          row_scores.append(f_val)
        except (ValueError, TypeError):
          row_scores.append(0.0)
      else:
        # Impute missing datasets as 0.0 normalized score (100.0% WER for
        # lower-is-better transcription, 0.0 for higher-is-better tasks).
        row_scores.append(
            100.0 if task_key.lower().strip() == "transcription" else 0.0
        )

    if active_datasets:
      avg_val = float(np.mean(row_scores))
      t_clean = task_key.lower().strip()
      if t_clean == "transcription":
        averages.append(round(100.0 - avg_val, 2))
      else:
        averages.append(round(avg_val, 2))
    else:
      averages.append(np.nan)

  df_copy["Task Average"] = averages

  # Sort appropriately by Task Average
  if "Task Average" in df_copy.columns:
    t_clean = task_key.lower().strip()
    spec = MSEB_TASKS.get(t_clean)
    if t_clean == "transcription":
      is_lib = False  # Transcription value is 100-val.
    elif spec:
      is_lib = spec.metric_direction.name == "LOWER_IS_BETTER"
    else:
      is_lib = False
    df_copy = df_copy.sort_values(
        by=["Task Average"],
        ascending=is_lib,
        na_position="last",
    ).reset_index(drop=True)

  return df_copy


def parse_lang_selection(
    selected_langs: Optional[List[str]],
) -> set[str]:
  """Extracts normalized BCP-47 locale codes from UI multi-select labels."""
  out: set[str] = set()
  for item in selected_langs or []:
    raw = str(item or "").strip()
    if not raw:
      continue
    direct = normalize_lang_code(raw)
    if direct in LANGUAGE_NAMES:
      out.add(direct)
      continue
    token = raw.split(" (", 1)[0].split(" — ", 1)[0].strip()
    norm = normalize_lang_code(token)
    if norm:
      out.add(norm)
  return out


def filter_models_by_facets(
    models: List[ModelEntry],
    *,
    selected_model_types: Optional[List[str]] = None,
    show_asr_truth: bool = False,
    weight_filter: str = "All",
    selected_orgs: Optional[List[str]] = None,
    search_query: str = "",
    strict_empty_selection: bool = False,
) -> List[ModelEntry]:
  """Filters ModelEntry objects by model type, asr=truth, weight, org, and query."""
  if strict_empty_selection:
    if selected_model_types is not None and not selected_model_types:
      return []
    if selected_orgs is not None and not selected_orgs:
      return []
  type_set = {str(t).strip() for t in selected_model_types or [] if t}
  org_set = {str(o).strip() for o in selected_orgs or [] if o}
  w_norm = (weight_filter or "All").strip().lower()
  query = (search_query or "").strip().lower()

  out: List[ModelEntry] = []
  for m in models:
    info = get_model_facet_info(m.top_model, m.sub_config, m.metadata)
    if not show_asr_truth and info["is_asr_truth"]:
      continue
    if type_set and info["model_type"] not in type_set:
      continue
    if "open" in w_norm and not info["open_weights"]:
      continue
    if "closed" in w_norm and info["open_weights"]:
      continue
    if org_set and info["org"] not in org_set:
      continue
    if query:
      haystack = " ".join([
          m.display_name or "",
          m.top_model or "",
          m.sub_config or "",
          m.entry_id or "",
          str(info["model_type"]),
          str(info["org"]),
          str(info["architecture"]),
      ]).lower()
      if query not in haystack:
        continue
    out.append(m)
  return out


def classify_dataset_visibility(
    records: List[EvaluationRecord],
) -> Dict[str, str]:
  """Maps each dataset_name to 'Public' (canonical) or 'Internal'."""
  public_datasets = {r.dataset_name for r in records if not r.is_internal}
  return {
      r.dataset_name: (
          "Public" if r.dataset_name in public_datasets else "Internal"
      )
      for r in records
  }


def filter_records_by_facets(
    records: List[EvaluationRecord],
    *,
    allowed_entry_ids: Optional[set[str]] = None,
    selected_lang_groups: Optional[List[str]] = None,
    selected_langs: Optional[List[str]] = None,
    selected_domains: Optional[List[str]] = None,
    selected_styles: Optional[List[str]] = None,
    selected_durations: Optional[List[str]] = None,
    selected_visibilities: Optional[List[str]] = None,
    dataset_visibility: Optional[Dict[str, str]] = None,
    strict_empty_selection: bool = False,
) -> List[EvaluationRecord]:
  """Filters EvaluationRecord entries by model IDs and task facets."""
  if strict_empty_selection:
    if selected_visibilities is not None and not selected_visibilities:
      return []
    if selected_langs is not None and not selected_langs:
      return []
    if (
        selected_langs is None
        and selected_lang_groups is not None
        and not selected_lang_groups
    ):
      return []
    if selected_domains is not None and not selected_domains:
      return []
    if (
        selected_styles is not None
        and not selected_styles
        and selected_durations is not None
        and not selected_durations
    ):
      return []
  group_set = {str(g).strip() for g in selected_lang_groups or [] if g}
  lang_set = parse_lang_selection(selected_langs)
  has_lang_filter = bool(group_set or lang_set)
  domain_set = {str(d).strip() for d in selected_domains or [] if d}
  style_set = {str(s).strip() for s in selected_styles or [] if s}
  dur_set = {str(d).strip() for d in selected_durations or [] if d}
  vis_set = {str(v).strip() for v in selected_visibilities or [] if v}
  resolved_vis = (
      dataset_visibility
      if dataset_visibility is not None
      else (classify_dataset_visibility(records) if vis_set else {})
  )

  out: List[EvaluationRecord] = []
  for rec in records:
    if (
        allowed_entry_ids is not None
        and rec.model_entry.entry_id not in allowed_entry_ids
    ):
      continue

    if vis_set and resolved_vis.get(rec.dataset_name, "Public") not in vis_set:
      continue
    if has_lang_filter:
      rec_langs = [normalize_lang_code(l) for l in rec.eval_langs or [] if l]
      matches_lang = any(
          (l in lang_set) or (get_language_group(l) in group_set)
          for l in rec_langs
      )
      if not matches_lang:
        continue

    if domain_set or style_set or dur_set:
      tm = rec.task_metadata
      facets = classify_task_facets(
          rec.dataset_name,
          raw_domains=tm.domains if tm else [],
          fine_type=tm.type if tm else "",
      )
      if domain_set and not (set(facets["domains"]) & domain_set):
        continue
      if style_set and not (set(facets["styles"]) & style_set):
        continue
      if dur_set and not (set(facets["durations"]) & dur_set):
        continue

    out.append(rec)
  return out


def build_models_catalog_df(
    models: List[ModelEntry],
    records: List[EvaluationRecord],
    overall_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
  """Builds a curated Models directory DataFrame for the Models view."""
  score_by_eid: Dict[str, float] = {}
  if (
      overall_df is not None
      and not overall_df.empty
      and "entry_id" in overall_df.columns
  ):
    for _, row in overall_df.iterrows():
      eid = str(row.get("entry_id") or "")
      if eid and pd.notna(row.get("Average ⬆️")):
        score_by_eid[eid] = float(row["Average ⬆️"])

  cats_by_eid: Dict[str, set[str]] = {}
  ds_by_eid: Dict[str, set[str]] = {}
  for rec in records:
    tname = rec.task_name.lower().strip()
    if tname in MSEB_TASKS and not MSEB_TASKS[tname].is_active:
      continue
    eid = rec.model_entry.entry_id
    cats_by_eid.setdefault(eid, set()).add(tname.capitalize())
    ds_by_eid.setdefault(eid, set()).add(rec.dataset_name)

  rows: List[Dict[str, Any]] = []
  for m in models:
    info = get_model_facet_info(m.top_model, m.sub_config, m.metadata)
    name = m.display_name or m.top_model
    model_cell = (
        f"[{name}]({m.url})"
        if (m.url and m.url.startswith(("http://", "https://")))
        else name
    )
    cats = sorted(cats_by_eid.get(m.entry_id, set()))
    avg = score_by_eid.get(m.entry_id)
    rows.append({
        "Model": model_cell,
        "Type": info["model_type"],
        "Organization": info["org"],
        "Weights": info["weight_label"],
        "Variant": m.sub_config or "Native",
        "Params": info["params"],
        "Architecture": info["architecture"],
        "Overall Avg ⬆️": avg if avg is not None else float("nan"),
        "Datasets": len(ds_by_eid.get(m.entry_id, set())),
        "Evaluated Categories": ", ".join(cats) if cats else "—",
        "_sort_avg": avg if avg is not None else -1.0,
    })

  df = pd.DataFrame(rows)
  if not df.empty:
    df = (
        df.sort_values(by=["_sort_avg", "Datasets"], ascending=[False, False])
        .drop(columns=["_sort_avg"])
        .reset_index(drop=True)
    )
  else:
    df = pd.DataFrame(
        columns=[
            "Model",
            "Type",
            "Organization",
            "Weights",
            "Variant",
            "Params",
            "Architecture",
            "Overall Avg ⬆️",
            "Datasets",
            "Evaluated Categories",
        ]
    )
  return df


def _dataset_url(tm: Optional[TaskMetadata]) -> Optional[str]:
  """Returns the task's reference URL, else its dataset URL (e.g. HF hub).

  Some references are BibTeX (e.g. FSD50K), so fall back to dataset.path.

  Args:
    tm: The record's task metadata.

  Returns:
    An http(s) URL, or None.
  """
  if tm is None:
    return None
  candidates = [str(tm.reference or "").strip()]
  if tm.dataset and tm.dataset.path:
    path = str(tm.dataset.path).strip()
    candidates.append(path)
    if re.fullmatch(r"[\w.-]+/[\w.-]+", path):
      candidates.append(f"https://huggingface.co/datasets/{path}")
  for url in candidates:
    if url.startswith(("http://", "https://")):
      return url
  return None


def build_tasks_catalog_df(
    records: List[EvaluationRecord],
    dataset_visibility: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
  """Builds a curated Tasks directory DataFrame for the Tasks view."""
  by_ds: Dict[str, Dict[str, Any]] = {}
  for rec in records:
    tname = rec.task_name.lower().strip()
    if tname in MSEB_TASKS and not MSEB_TASKS[tname].is_active:
      continue
    ds = rec.dataset_name
    entry = by_ds.get(ds)
    if entry is None:
      tm = rec.task_metadata
      facets = classify_task_facets(
          ds,
          raw_domains=tm.domains if tm else [],
          fine_type=tm.type if tm else "",
      )
      langs = sorted(
          {normalize_lang_code(l) for l in rec.eval_langs or [] if l}
      )
      groups = sorted({get_language_group(l) for l in langs if l})
      ds_url = _dataset_url(tm)
      ds_cell = f"[{ds}]({ds_url})" if ds_url else ds
      by_ds[ds] = {
          "Dataset": ds_cell,
          "Category": tname.capitalize(),
          **(
              {"Visibility": dataset_visibility.get(ds, "Public")}
              if dataset_visibility is not None
              else {}
          ),
          "Domain(s)": ", ".join(facets["domains"]),
          "Type": ", ".join(facets["styles"] + facets["durations"]),
          "Language(s)": ", ".join(langs) if langs else "—",
          "Language Group(s)": ", ".join(groups) if groups else "—",
          "Primary Metric": (
              rec.main_score_name or TASK_PRIMARY_METRICS.get(tname, "—")
          ),
          "_models": {rec.model_entry.entry_id},
          "_ds_name": ds,
      }
    else:
      entry["_models"].add(rec.model_entry.entry_id)

  rows: List[Dict[str, Any]] = []
  for item in by_ds.values():
    item_copy = dict(item)
    item_copy["Models Evaluated"] = len(item_copy.pop("_models"))
    rows.append(item_copy)

  df = pd.DataFrame(rows)
  if not df.empty:
    df = (
        df.sort_values(by=["Category", "_ds_name"])
        .drop(columns=["_ds_name"])
        .reset_index(drop=True)
    )
  else:
    df = pd.DataFrame(
        columns=[
            "Dataset",
            "Category",
            *(["Visibility"] if dataset_visibility is not None else []),
            "Domain(s)",
            "Type",
            "Language(s)",
            "Language Group(s)",
            "Primary Metric",
            "Models Evaluated",
        ]
    )
  return df


def _collect_normalized_langs(records: List[EvaluationRecord]) -> set[str]:
  """Collects normalized non-empty BCP-47 locale codes from evaluation records."""
  langs: set[str] = set()
  for rec in records:
    for lang in rec.eval_langs or []:
      if lang:
        norm = normalize_lang_code(lang)
        if norm:
          langs.add(norm)
  return langs


def _is_active_task(task_name: str) -> bool:
  """Returns True when a task name is active (or unknown to MSEB_TASKS)."""
  tname = task_name.lower().strip()
  return not (tname in MSEB_TASKS and not MSEB_TASKS[tname].is_active)


def _count_non_asr_truth_models(models: List[ModelEntry]) -> int:
  """Counts models excluding oracle asr=truth variants."""
  return sum(
      1
      for m in models
      if not get_model_facet_info(m.top_model, m.sub_config, m.metadata)[
          "is_asr_truth"
      ]
  )


def compute_filtered_views(
    data: LeaderboardData,
    *,
    selected_model_types: Optional[List[str]] = None,
    show_asr_truth: bool = False,
    weight_filter: str = "All",
    selected_orgs: Optional[List[str]] = None,
    selected_lang_groups: Optional[List[str]] = None,
    selected_langs: Optional[List[str]] = None,
    selected_domains: Optional[List[str]] = None,
    selected_styles: Optional[List[str]] = None,
    selected_durations: Optional[List[str]] = None,
    selected_visibilities: Optional[List[str]] = None,
    strict_empty_selection: bool = False,
) -> Dict[str, Any]:
  """Recomputes Overall, per-task, Models, Tasks, and KPIs under active filters."""
  filtered_models = filter_models_by_facets(
      data.models,
      selected_model_types=selected_model_types,
      show_asr_truth=show_asr_truth,
      weight_filter=weight_filter,
      selected_orgs=selected_orgs,
      search_query="",
      strict_empty_selection=strict_empty_selection,
  )
  allowed_ids = {m.entry_id for m in filtered_models}

  all_recs = data.records or []
  has_internal_tasks = any(r.is_internal for r in all_recs)
  dataset_visibility = (
      classify_dataset_visibility(all_recs) if has_internal_tasks else None
  )

  def _is_active_sel(sel: Optional[List[str]]) -> bool:
    return sel is not None if strict_empty_selection else bool(sel)

  has_task_filter = bool(
      _is_active_sel(selected_lang_groups)
      or _is_active_sel(selected_langs)
      or _is_active_sel(selected_domains)
      or _is_active_sel(selected_styles)
      or _is_active_sel(selected_durations)
      or _is_active_sel(selected_visibilities)
  )

  task_only_records = filter_records_by_facets(
      all_recs,
      allowed_entry_ids=None,
      selected_lang_groups=selected_lang_groups,
      selected_langs=selected_langs,
      selected_domains=selected_domains,
      selected_styles=selected_styles,
      selected_durations=selected_durations,
      selected_visibilities=selected_visibilities,
      dataset_visibility=dataset_visibility,
      strict_empty_selection=strict_empty_selection,
  )
  scoped_records = [
      r for r in task_only_records if r.model_entry.entry_id in allowed_ids
  ]

  if has_task_filter:
    eval_mids = {r.model_entry.entry_id for r in scoped_records}
    active_models = [m for m in filtered_models if m.entry_id in eval_mids]
  else:
    active_models = filtered_models

  active_ds_by_task = collect_datasets_by_task(task_only_records)

  overall_df = build_overall_dataframe(
      records=scoped_records,
      models=active_models,
      all_datasets_by_task=active_ds_by_task,
  )
  if has_task_filter and not overall_df.empty:
    scoped_cat_cols = [
        t.capitalize()
        for t in ORDERED_TASK_KEYS
        if t.capitalize() in overall_df.columns
        and overall_df[t.capitalize()].notna().any()
    ]
    if scoped_cat_cols:
      overall_df = compute_dynamic_overall_average(
          overall_df,
          selected_task_columns=scoped_cat_cols,
      )

  task_dfs: Dict[str, pd.DataFrame] = {}
  for t in ORDERED_TASK_KEYS:
    task_dfs[t] = build_task_dataframe(
        records=scoped_records,
        task_name=t,
        models=active_models,
        all_datasets_by_task=active_ds_by_task,
    )

  models_df = build_models_catalog_df(
      active_models,
      scoped_records,
      overall_df=overall_df,
  )
  if show_asr_truth:
    tasks_catalog_records = task_only_records
  else:
    tasks_catalog_records = [
        r
        for r in task_only_records
        if not get_model_facet_info(
            r.model_entry.top_model,
            r.model_entry.sub_config,
            r.model_entry.metadata,
        )["is_asr_truth"]
    ]
  tasks_df = build_tasks_catalog_df(
      tasks_catalog_records,
      dataset_visibility=dataset_visibility,
  )

  total_langs = len(_collect_normalized_langs(all_recs))
  active_langs = len(_collect_normalized_langs(scoped_records))
  active_all_recs = [r for r in all_recs if _is_active_task(r.task_name)]
  active_scoped_recs = [
      r for r in scoped_records if _is_active_task(r.task_name)
  ]
  total_tasks = len({r.dataset_name for r in active_all_recs})
  active_tasks = len({r.dataset_name for r in active_scoped_recs})
  active_types = len({r.task_name for r in active_scoped_recs})
  total_types = len(ACTIVE_TASK_KEYS)

  type_filter_active = _is_active_sel(selected_styles) or _is_active_sel(
      selected_durations
  )
  # The UI treats "Type — Style & Length" as one filter card (strict mode), so
  # it counts once; legacy non-strict callers count styles and durations
  # separately to preserve the existing KPI semantics.
  if strict_empty_selection:
    type_filter_count = 1 if type_filter_active else 0
  else:
    type_filter_count = (1 if selected_styles else 0) + (
        1 if selected_durations else 0
    )
  active_filter_count = (
      (1 if _is_active_sel(selected_model_types) else 0)
      + (1 if show_asr_truth else 0)
      + (1 if (weight_filter or "All") != "All" else 0)
      + (1 if _is_active_sel(selected_orgs) else 0)
      + (1 if _is_active_sel(selected_lang_groups) else 0)
      + (1 if _is_active_sel(selected_langs) else 0)
      + (1 if _is_active_sel(selected_domains) else 0)
      + type_filter_count
      + (1 if _is_active_sel(selected_visibilities) else 0)
  )

  return {
      "overall_df": overall_df,
      "task_dfs": task_dfs,
      "models_df": models_df,
      "tasks_df": tasks_df,
      "records": scoped_records,
      "task_only_records": task_only_records,
      "models": active_models,
      "has_task_filter": has_task_filter,
      "kpis": {
          "active_langs": active_langs,
          "total_langs": total_langs,
          "active_tasks": active_tasks,
          "total_tasks": total_tasks,
          "active_types": active_types,
          "total_types": total_types,
          "active_models": _count_non_asr_truth_models(active_models),
          "total_models": _count_non_asr_truth_models(data.models),
          "active_filter_count": active_filter_count,
      },
  }
