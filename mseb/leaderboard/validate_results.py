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

"""Validates MSEB leaderboard result submissions and prints summary scores.

Usage:
  python mseb/leaderboard/validate_results.py --model=<model-slug>
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import json
import math
import os
import pathlib
import sys
from typing import TypeGuard
from urllib import parse as urllib_parse

from absl import app
from absl import flags
import pandas as pd

_LEADERBOARD_DIR = os.path.dirname(os.path.abspath(__file__))
if _LEADERBOARD_DIR not in sys.path:
  sys.path.append(_LEADERBOARD_DIR)

# Space-root imports resolved via sys.path and BUILD imports=["."].
# pylint: disable=g-import-not-at-top
from src import config  # pyrefly: ignore[missing-import]
from src.data import aggregator  # pyrefly: ignore[missing-import]
# pylint: enable=g-import-not-at-top

_NON_FULL_FILE_SUFFIXES = ('debug.jsonl', 'compact.jsonl')
_NON_FULL_TASK_SUFFIXES = ('debug', 'compact')
_ERROR_RATE_METRICS = frozenset(
    {'NoResultRate', 'MissingResultRate', 'InvalidResultRate'}
)
_HIDDEN_DISPLAY_COLUMNS = frozenset(
    {'entry_id', 'top_model', 'sub_config', 'url'}
)
_UNSAFE_URL_CHARS = frozenset('"\'<>`\\()')
_UNSAFE_DISPLAY_CHARS = frozenset('<>[]`\\')
_DEFAULT_MAX_WARNINGS = 20

_MODEL = flags.DEFINE_string(
    'model',
    '',
    'Model directory slug under --results_dir to validate (e.g. "my-model-v1"'
    ' or "my-model-v1/asr=whisper"). If empty, validates all model'
    ' directories.',
)
_RESULTS_DIR = flags.DEFINE_string(
    'results_dir',
    '',
    'Path to the MSEB results directory. Defaults to MSEB_RESULTS_DIR or'
    ' mseb/results.',
)
_ALLOW_NON_FULL = flags.DEFINE_bool(
    'allow_non_full',
    False,
    'Allow *Debug.jsonl and *Compact.jsonl files under the model directory.',
)
_STRICT_ERROR_RATES = flags.DEFINE_bool(
    'strict_error_rates',
    True,
    'Fail validation when any NoResultRate, MissingResultRate, or'
    ' InvalidResultRate metric is non-zero. Pass --nostrict_error_rates to'
    ' report them as warnings instead.',
)


@dataclasses.dataclass(frozen=True)
class _ModelTarget:
  """Normalized model validation target inside a results directory."""

  entry_id: str
  top_model: str
  sub_config: str | None
  target_dir: pathlib.Path


@dataclasses.dataclass(frozen=True)
class TaskAverageSummary:
  """Summary of one model entry's average score on a leaderboard task.

  Attributes:
    task_key: Canonical MSEB task key (e.g. "transcription").
    entry_id: Model entry identifier including optional sub-configuration.
    task_average: Aggregated task average score.
  """

  task_key: str
  entry_id: str
  task_average: float


@dataclasses.dataclass(frozen=True)
class ValidationResult:
  """Outcome of validating leaderboard result submissions.

  Attributes:
    results_dir: Resolved results root directory.
    models_checked: Model directory slugs or entry IDs checked.
    errors: Blocking validation error messages.
    warnings: Non-blocking warning messages.
    overall_table: Formatted overall leaderboard rows for checked models.
    task_averages: Per-task average summaries for checked models.
  """

  results_dir: pathlib.Path
  models_checked: tuple[str, ...]
  errors: tuple[str, ...]
  warnings: tuple[str, ...]
  overall_table: str
  task_averages: tuple[TaskAverageSummary, ...]


def resolve_results_dir(custom_path: str = '') -> pathlib.Path:
  """Resolves the MSEB results directory across Space and repo layouts.

  Args:
    custom_path: Optional explicit results directory path override.

  Returns:
    Resolved filesystem path to the MSEB results directory.
  """
  if custom_path:
    return pathlib.Path(custom_path).resolve()
  env_path = os.environ.get('MSEB_RESULTS_DIR')
  if env_path:
    return pathlib.Path(env_path).resolve()
  module_dir = pathlib.Path(__file__).resolve().parent
  for candidate in (module_dir / 'results', module_dir.parent / 'results'):
    if candidate.is_dir():
      return candidate
  return pathlib.Path(config.resolve_results_dir()).resolve()


def _is_non_empty_str(value: object) -> TypeGuard[str]:
  return isinstance(value, str) and bool(value.strip())


def _has_unsafe_display_chars(value: str) -> bool:
  return any(
      ord(ch) < 0x20 or ord(ch) == 0x7F or ch in _UNSAFE_DISPLAY_CHARS
      for ch in value
  )


def _is_finite_number(value: object) -> TypeGuard[int | float]:
  return (
      isinstance(value, (int, float))
      and not isinstance(value, bool)
      and math.isfinite(float(value))
  )


def _is_valid_http_url(url: str) -> bool:
  """Returns True only for safe http(s) URLs with a valid hostname."""
  if not url:
    return False
  if any(
      ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F
      or ch in _UNSAFE_URL_CHARS
      for ch in url
  ):
    return False
  try:
    parsed = urllib_parse.urlsplit(url)
  except ValueError:
    return False
  if parsed.scheme not in ('http', 'https') or not parsed.netloc:
    return False
  if (
      parsed.username is not None
      or parsed.password is not None
      or '@' in parsed.netloc
  ):
    return False
  host = (parsed.hostname or '').lower().strip()
  if not host:
    return False
  return '.' in host or host in ('localhost', '::1')


def _is_path_contained(
    path: pathlib.Path, resolved_root: pathlib.Path
) -> bool:
  """Returns True when `path` is not a symlink and resolves under root."""
  if path.is_symlink():
    return False
  try:
    return path.resolve().is_relative_to(resolved_root)
  except OSError:
    return False


def _validate_model_json_payload(
    payload: object, source: str
) -> tuple[str, ...]:
  """Pure validation for a parsed `model.json` payload."""
  if not isinstance(payload, Mapping):
    return (f'Expected a JSON object in {source}.',)
  errors: list[str] = []
  if not _is_non_empty_str(payload.get('name')):
    errors.append(f"Missing or empty 'name' field in {source}.")
  url = payload.get('url')
  if not isinstance(url, str) or not url.strip():
    errors.append(f"Missing or empty 'url' field in {source}.")
  elif not _is_valid_http_url(url):
    errors.append(
        f"Invalid 'url' field in {source}: expected a safe http:// or https://"
        f' URL with a valid host, got {url!r}.'
    )
  for field in ('org', 'architecture', 'params'):
    val = payload.get(field)
    if not _is_non_empty_str(val):
      errors.append(f"Missing or empty '{field}' field in {source}.")
    elif _has_unsafe_display_chars(val):
      errors.append(
          f"Invalid '{field}' field in {source}: control characters and"
          ' HTML/Markdown markup characters (<, >, [, ], `, \\) are not'
          ' allowed.'
      )
  model_type = payload.get('model_type')
  if not _is_non_empty_str(model_type):
    errors.append(f"Missing or empty 'model_type' field in {source}.")
  elif model_type not in config.MODEL_TYPE_OPTIONS:
    allowed_types = ', '.join(config.MODEL_TYPE_OPTIONS)
    errors.append(
        f"Invalid 'model_type' field in {source}: expected one of"
        f' [{allowed_types}], got {model_type!r}.'
    )
  if not isinstance(payload.get('open_weights'), bool):
    errors.append(
        f"Missing or invalid 'open_weights' field in {source}: expected a"
        ' boolean.'
    )
  return tuple(errors)


def _validate_model_json_file(
    model_json: pathlib.Path, resolved_root: pathlib.Path
) -> tuple[str, ...]:
  """Reads and validates a single `model.json` file within `resolved_root`."""
  if model_json.is_symlink():
    return (f'Symlinks are not allowed in results: {model_json}',)
  if not model_json.is_file():
    return (f'Missing required metadata file: {model_json}',)
  if not _is_path_contained(model_json, resolved_root):
    return (f'Path escapes results directory: {model_json}',)
  try:
    payload = json.loads(model_json.read_text(encoding='utf-8'))
  except (
      OSError,
      UnicodeDecodeError,
      json.JSONDecodeError,
      RecursionError,
  ) as e:
    return (f'Invalid JSON in {model_json}: {e}',)
  return _validate_model_json_payload(payload, str(model_json))


def _validate_error_rate(
    metric: str,
    value: object,
    loc: str,
    *,
    strict_error_rates: bool,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
  """Validates an error-rate metric value and routes non-zero rates."""
  if not _is_finite_number(value):
    return (
        (f'Invalid non-finite or non-numeric {metric}={value!r} in {loc}.',),
        (),
    )
  val = float(value)
  if not (0.0 <= val <= 1.0):
    return (
        (f'Out-of-range {metric}={val!r} (expected [0, 1]) in {loc}.',),
        (),
    )
  if val > 0.0:
    msg = f'Non-zero {metric}={val:.6f} in {loc}'
    return ((msg,), ()) if strict_error_rates else ((), (msg,))
  return ((), ())


def _validate_record(
    record: object,
    loc: str,
    *,
    allow_non_full: bool,
    strict_error_rates: bool,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
  """Pure validation for a single parsed MSEB evaluation JSONL record."""
  if not isinstance(record, Mapping):
    return ((f'Expected JSON object in {loc}.',), ())
  errors: list[str] = []
  warnings: list[str] = []
  for field in ('name', 'sub_task_name'):
    if not _is_non_empty_str(record.get(field)):
      errors.append(f'Missing or empty {field!r} field in {loc}.')

  task_meta = record.get('task_metadata')
  main_score = ''
  if not isinstance(task_meta, Mapping):
    errors.append(f"Missing or invalid 'task_metadata' object in {loc}.")
  else:
    for field in ('name', 'type', 'main_score'):
      if not _is_non_empty_str(task_meta.get(field)):
        errors.append(f"Missing or empty 'task_metadata.{field}' in {loc}.")
    task_name = task_meta.get('name')
    if (
        not allow_non_full
        and isinstance(task_name, str)
        and task_name.strip().lower().endswith(_NON_FULL_TASK_SUFFIXES)
    ):
      errors.append(
          f'Non-full Debug/Compact task_metadata.name={task_name!r} in {loc}.'
      )
    raw_main_score = task_meta.get('main_score')
    if _is_non_empty_str(raw_main_score):
      main_score = raw_main_score

  scores = record.get('scores')
  if not isinstance(scores, list) or not scores:
    errors.append(f"Missing or empty 'scores' list in {loc}.")
    return tuple(errors), tuple(warnings)

  seen_metrics: set[str] = set()
  for idx, score in enumerate(scores):
    if not isinstance(score, Mapping):
      errors.append(f'Expected score object at scores[{idx}] in {loc}.')
      continue
    metric = score.get('metric')
    if not _is_non_empty_str(metric):
      errors.append(f'Missing or empty metric name at scores[{idx}] in {loc}.')
      continue
    seen_metrics.add(metric)
    value = score.get('value')
    if metric in _ERROR_RATE_METRICS:
      rate_errors, rate_warnings = _validate_error_rate(
          metric, value, loc, strict_error_rates=strict_error_rates
      )
      errors.extend(rate_errors)
      warnings.extend(rate_warnings)
    elif not _is_finite_number(value):
      errors.append(
          f'Invalid non-finite or non-numeric score value for {metric!r}:'
          f' {value!r} in {loc}.'
      )

  if main_score and main_score not in seen_metrics:
    errors.append(
        f'Primary metric {main_score!r} missing from scores in {loc}.'
    )
  return tuple(errors), tuple(warnings)


def _validate_jsonl_lines(
    lines: Iterable[str],
    source: str,
    *,
    allow_non_full: bool,
    strict_error_rates: bool,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
  """Streams and validates lines from a `.jsonl` evaluation file."""
  errors: list[str] = []
  warnings: list[str] = []
  non_empty_lines = 0
  for line_no, raw_line in enumerate(lines, start=1):
    line = raw_line.strip()
    if not line:
      continue
    non_empty_lines += 1
    loc = f'{source}:{line_no}'
    try:
      record = json.loads(line)
    except (json.JSONDecodeError, RecursionError) as e:
      errors.append(f'Invalid JSON in {loc}: {e}')
      continue
    rec_errors, rec_warnings = _validate_record(
        record,
        loc,
        allow_non_full=allow_non_full,
        strict_error_rates=strict_error_rates,
    )
    errors.extend(rec_errors)
    warnings.extend(rec_warnings)
  if non_empty_lines == 0:
    errors.append(f'Empty JSONL file: {source}')
  return tuple(errors), tuple(warnings)


def _discover_model_files(
    root_dir: pathlib.Path, resolved_root: pathlib.Path
) -> tuple[tuple[pathlib.Path, ...], tuple[pathlib.Path, ...], tuple[str, ...]]:
  """Walks `root_dir` without following symlinks and rejects escaping paths."""
  jsonl_files: list[pathlib.Path] = []
  model_jsons: list[pathlib.Path] = []
  errors: list[str] = []
  for current_root, dirnames, filenames in os.walk(
      root_dir, followlinks=False
  ):
    current_path = pathlib.Path(current_root)
    safe_dirnames: list[str] = []
    for dirname in sorted(dirnames):
      if dirname.startswith('.'):
        continue
      subdir = current_path / dirname
      if not _is_path_contained(subdir, resolved_root):
        errors.append(
            f'Symlink or out-of-root directory is not allowed: {subdir}'
        )
        continue
      safe_dirnames.append(dirname)
    dirnames[:] = safe_dirnames

    for filename in sorted(filenames):
      if filename.startswith('.'):
        continue
      file_path = current_path / filename
      if filename != 'model.json' and not filename.endswith('.jsonl'):
        continue
      if not _is_path_contained(file_path, resolved_root):
        errors.append(
            f'Symlink or out-of-root file is not allowed: {file_path}'
        )
        continue
      if filename == 'model.json':
        model_jsons.append(file_path)
      else:
        jsonl_files.append(file_path)
  return tuple(sorted(jsonl_files)), tuple(sorted(model_jsons)), tuple(errors)


def _normalize_model_target(
    results_dir: pathlib.Path, model: str
) -> tuple[_ModelTarget | None, str | None]:
  """Normalizes `--model` and verifies containment inside `results_dir`.

  Args:
    results_dir: Root MSEB results directory.
    model: Raw model slug or `<model-slug>/<sub-config>` string.

  Returns:
    `(target, None)` on success, or `(None, error_message)` when `model` is
    malformed, points to a symlink, or escapes `results_dir`.
  """
  cleaned = model.strip().rstrip('/')
  if not cleaned:
    return None, f'Invalid empty model slug: {model!r}.'
  raw_path = pathlib.Path(cleaned)
  if raw_path.is_absolute() or '\\' in cleaned:
    return None, f'Model slug must be relative to results_dir, got {model!r}.'
  parts = cleaned.split('/')
  if len(parts) > 2 or any(
      not part or part in ('.', '..') or part.startswith('.') for part in parts
  ):
    return (
        None,
        f'Invalid model slug {model!r}: expected "<model-slug>" or'
        ' "<model-slug>/<sub-config>".',
    )
  resolved_root = results_dir.resolve()
  top_dir = results_dir / parts[0]
  target_dir = results_dir / cleaned
  if top_dir.is_symlink() or target_dir.is_symlink():
    return None, f'Symlink model path is not allowed: {model!r}.'
  if not _is_path_contained(target_dir, resolved_root):
    return None, f'Model path escapes results directory: {model!r}.'
  top_model = parts[0]
  sub_config = parts[1] if len(parts) == 2 else None
  return (
      _ModelTarget(
          entry_id=cleaned,
          top_model=top_model,
          sub_config=sub_config,
          target_dir=target_dir,
      ),
      None,
  )


def _resolve_targets(
    results_dir: pathlib.Path, model: str
) -> tuple[tuple[_ModelTarget, ...], tuple[str, ...]]:
  """Resolves model targets under `results_dir`, rejecting symlink escapes."""
  if model:
    target, err = _normalize_model_target(results_dir, model)
    if err is not None or target is None:
      return (), (err or f'Invalid model slug: {model!r}.',)
    return (target,), ()

  resolved_root = results_dir.resolve()
  targets: list[_ModelTarget] = []
  errors: list[str] = []
  for path in sorted(results_dir.iterdir()):
    if path.name.startswith('.'):
      continue
    if path.is_symlink():
      errors.append(f'Symlink directory is not allowed in results: {path}')
      continue
    if not path.is_dir():
      continue
    if not _is_path_contained(path, resolved_root):
      errors.append(f'Model directory escapes results root: {path}')
      continue
    targets.append(
        _ModelTarget(
            entry_id=path.name,
            top_model=path.name,
            sub_config=None,
            target_dir=path,
        )
    )
  if not targets and not errors:
    return (), (f'No model directories found under {results_dir}.',)
  return tuple(targets), tuple(errors)


def _validate_target_files(
    results_dir: pathlib.Path,
    target: _ModelTarget,
    *,
    allow_non_full: bool,
    strict_error_rates: bool,
    allow_empty_placeholder: bool,
) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
  """Validates metadata and JSONL files for one target directory."""
  resolved_root = results_dir.resolve()
  if target.target_dir.is_symlink():
    return (
        (f'Symlink directory is not allowed: {target.target_dir}',),
        (),
        False,
    )
  if not target.target_dir.is_dir():
    return (f'Model directory does not exist: {target.target_dir}',), (), False
  if not _is_path_contained(target.target_dir, resolved_root):
    return (
        (f'Model directory escapes results root: {target.target_dir}',),
        (),
        False,
    )

  errors: list[str] = []
  warnings: list[str] = []
  top_model_json = results_dir / target.top_model / 'model.json'
  errors.extend(_validate_model_json_file(top_model_json, resolved_root))

  jsonl_files, nested_model_jsons, discovery_errors = _discover_model_files(
      target.target_dir, resolved_root
  )
  errors.extend(discovery_errors)
  top_model_json_resolved = (
      top_model_json.resolve() if not top_model_json.is_symlink() else None
  )
  for override_json in nested_model_jsons:
    if (
        top_model_json_resolved is None
        or override_json.resolve() != top_model_json_resolved
    ):
      errors.extend(_validate_model_json_file(override_json, resolved_root))

  if not jsonl_files:
    msg = f'No .jsonl result files found under {target.target_dir}.'
    if allow_empty_placeholder:
      warnings.append(
          f'Skipping placeholder directory with no JSONL files:'
          f' {target.entry_id}'
      )
      return tuple(errors), tuple(warnings), False
    errors.append(msg)
    return tuple(errors), tuple(warnings), False

  if not allow_non_full:
    non_full = [
        str(path)
        for path in jsonl_files
        if path.name.lower().endswith(_NON_FULL_FILE_SUFFIXES)
    ]
    if non_full:
      errors.append(
          f'Non-full Debug/Compact JSONL files found: {", ".join(non_full)}'
      )

  for jsonl_path in jsonl_files:
    try:
      with jsonl_path.open('r', encoding='utf-8') as handle:
        file_errors, file_warnings = _validate_jsonl_lines(
            handle,
            str(jsonl_path),
            allow_non_full=allow_non_full,
            strict_error_rates=strict_error_rates,
        )
    except (OSError, UnicodeDecodeError) as e:
      errors.append(f'Failed to read {jsonl_path}: {e}')
      continue
    errors.extend(file_errors)
    warnings.extend(file_warnings)
  return tuple(errors), tuple(warnings), True


def _target_matches_entry(
    target: _ModelTarget, top_model: str, entry_id: str
) -> bool:
  if target.sub_config is not None:
    return entry_id == target.entry_id
  return top_model == target.top_model


def _filter_df_for_targets(
    df: pd.DataFrame, targets: Sequence[_ModelTarget]
) -> pd.DataFrame:
  """Filters a leaderboard DataFrame to rows matching any target."""
  if (
      df.empty
      or 'top_model' not in df.columns
      or 'entry_id' not in df.columns
  ):
    return df.iloc[0:0]
  mask = df.apply(
      lambda row: any(
          _target_matches_entry(
              target, str(row['top_model']), str(row['entry_id'])
          )
          for target in targets
      ),
      axis=1,
  )
  return df[mask]


def _collect_leaderboard_summary(
    results_dir: pathlib.Path,
    targets: Sequence[_ModelTarget],
) -> tuple[
    str, tuple[TaskAverageSummary, ...], tuple[str, ...], tuple[str, ...]
]:
  """Runs leaderboard aggregation and verifies checked targets are present."""
  data = aggregator.build_leaderboard_tables(results_dir=str(results_dir))
  matches = _filter_df_for_targets(data.overall_df, targets)
  errors: list[str] = []
  warnings: list[str] = []

  matched_pairs = [
      (str(row['top_model']), str(row['entry_id']))
      for _, row in matches.iterrows()
  ]
  for target in targets:
    if not any(
        _target_matches_entry(target, top_model, entry_id)
        for top_model, entry_id in matched_pairs
    ):
      errors.append(
          f'Model {target.entry_id!r} was not discovered in leaderboard'
          f' aggregation under {results_dir}.'
      )

  for model_score in data.model_scores:
    if not any(
        _target_matches_entry(
            target,
            model_score.model_entry.top_model,
            model_score.model_entry.entry_id,
        )
        for target in targets
    ):
      continue
    if model_score.records_count == 0:
      errors.append(
          f'Model {model_score.model_entry.entry_id!r} produced 0 parsed'
          ' evaluation records.'
      )
    elif model_score.evaluated_task_count == 0:
      warnings.append(
          f'Model {model_score.model_entry.entry_id!r} has'
          f' {model_score.records_count} record(s) but 0 active leaderboard'
          ' tasks.'
      )

  display_cols = [
      col
      for col in matches.columns
      if not col.endswith('__url') and col not in _HIDDEN_DISPLAY_COLUMNS
  ]
  display_df = matches[display_cols] if display_cols else matches
  overall_table = display_df.to_string(index=False) if not matches.empty else ''

  task_averages: list[TaskAverageSummary] = []
  for task_key, task_df in data.task_dfs.items():
    for _, row in _filter_df_for_targets(task_df, targets).iterrows():
      task_averages.append(
          TaskAverageSummary(
              task_key=task_key,
              entry_id=str(row['entry_id']),
              task_average=float(row['Task Average']),
          )
      )
  return overall_table, tuple(task_averages), tuple(errors), tuple(warnings)


def _error_result(
    results_dir: pathlib.Path,
    models_checked: tuple[str, ...],
    errors: Sequence[str],
    warnings: Sequence[str] = (),
) -> ValidationResult:
  return ValidationResult(
      results_dir=results_dir,
      models_checked=models_checked,
      errors=tuple(errors),
      warnings=tuple(warnings),
      overall_table='',
      task_averages=(),
  )


def validate_submission(
    results_dir: pathlib.Path,
    *,
    model: str = '',
    allow_non_full: bool = False,
    strict_error_rates: bool = True,
) -> ValidationResult:
  """Validates submission files and verifies leaderboard aggregation.

  Args:
    results_dir: Root MSEB results directory containing model subdirectories.
    model: Optional `<model-slug>` or `<model-slug>/<sub-config>` to validate.
      If empty, validates all model directories under `results_dir`.
    allow_non_full: Whether to allow `*Debug` / `*Compact` files and tasks.
    strict_error_rates: If True, fail on non-zero error-rate metrics; otherwise
      report them as warnings.

  Returns:
    A `ValidationResult` with errors, warnings, formatted overall rows, and
    per-task averages.
  """
  if not results_dir.is_dir():
    return _error_result(
        results_dir,
        (model,) if model else (),
        (f'Results directory does not exist: {results_dir}',),
    )

  targets, resolve_errors = _resolve_targets(results_dir, model)
  if not targets:
    return _error_result(
        results_dir, (model,) if model else (), resolve_errors
    )

  errors: list[str] = list(resolve_errors)
  warnings: list[str] = []
  targets_with_jsonl: list[_ModelTarget] = []
  allow_empty_placeholder = not bool(model)
  for target in targets:
    file_errors, file_warnings, has_jsonl = _validate_target_files(
        results_dir,
        target,
        allow_non_full=allow_non_full,
        strict_error_rates=strict_error_rates,
        allow_empty_placeholder=allow_empty_placeholder,
    )
    errors.extend(file_errors)
    warnings.extend(file_warnings)
    if has_jsonl:
      targets_with_jsonl.append(target)

  models_checked = tuple(target.entry_id for target in targets)
  if errors or not targets_with_jsonl:
    return _error_result(results_dir, models_checked, errors, warnings)

  # Ensure no sibling symlink in results_dir can be traversed by
  # aggregator.build_leaderboard_tables (which walks results_dir globally).
  resolved_root = results_dir.resolve()
  _, _, root_symlink_errors = _discover_model_files(
      resolved_root, resolved_root
  )
  if root_symlink_errors:
    errors.extend(root_symlink_errors)
    return _error_result(results_dir, models_checked, errors, warnings)

  overall_table, task_averages, agg_errors, agg_warnings = (
      _collect_leaderboard_summary(results_dir, targets_with_jsonl)
  )
  errors.extend(agg_errors)
  warnings.extend(agg_warnings)
  return ValidationResult(
      results_dir=results_dir,
      models_checked=models_checked,
      errors=tuple(errors),
      warnings=tuple(warnings),
      overall_table=overall_table,
      task_averages=task_averages,
  )


def format_report(
    result: ValidationResult, *, max_warnings: int = _DEFAULT_MAX_WARNINGS
) -> str:
  """Formats a human-readable validation report.

  Args:
    result: Validation result returned by `validate_submission`.
    max_warnings: Maximum number of individual warnings to include before
      summarizing the remainder.

  Returns:
    Formatted multiline report text (empty string if there is nothing to show).
  """
  lines: list[str] = []
  if result.overall_table:
    lines.append('=== Overall Leaderboard Row(s) ===')
    lines.append(result.overall_table)
  for summary in result.task_averages:
    lines.append(
        f'Task [{summary.task_key}] ({summary.entry_id}):'
        f' Task Average = {summary.task_average}'
    )
  shown_warnings = result.warnings[:max_warnings]
  for warning in shown_warnings:
    lines.append(f'WARNING: {warning}')
  omitted = len(result.warnings) - len(shown_warnings)
  if omitted > 0:
    lines.append(f'WARNING: ... and {omitted} more warning(s) omitted.')
  return '\n'.join(lines)


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError('Too many command-line arguments.')
  results_dir = resolve_results_dir(_RESULTS_DIR.value)
  result = validate_submission(
      results_dir,
      model=_MODEL.value,
      allow_non_full=_ALLOW_NON_FULL.value,
      strict_error_rates=_STRICT_ERROR_RATES.value,
  )
  report = format_report(result)
  if report:
    print(report)
  if result.errors:
    for err in result.errors:
      print(f'ERROR: {err}', file=sys.stderr)
    raise SystemExit(1)


if __name__ == '__main__':
  app.run(main)
