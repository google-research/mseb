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

"""Fleurs dataset implementation for MSEB.

Reads the FLEURS speech dataset (v2) from local Parquet shards or Hugging Face
Hub (`google/fleurs`, Parquet shards under `parquet-data/<locale>/` on `main`).

Fleurs paper: https://arxiv.org/abs/2205.12446
"""

import collections
from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import enum
import glob
import io
import os
import posixpath
import re
import threading
from typing import Any, Protocol

import apache_beam as beam
from etils import epath
import huggingface_hub
from mseb import dataset as dataset_lib
from mseb import types
from mseb.datasets import base

import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow import parquet as pq
import soundfile

DEFAULT_BASE_PATH: str | None = None

_HF_REPO_ID = 'google/fleurs'
_HF_PARQUET_REVISION = 'main'
_HEX_SHA_RE = re.compile(r'[0-9a-f]{40}')
_SPLITS = frozenset({'train', 'test', 'validation'})
_FLEURS_SAMPLE_RATE = 16000  # Fleurs audio is 16kHz.
_AUDIO_COLUMN = 'audio'
_SOUND_CONTEXT_COLUMNS = tuple(
    f.name for f in dataclasses.fields(types.SoundContextParams)
)

_FLEURS_LANGUAGE_CODES = """
    af_za am_et ar_eg as_in ast_es az_az be_by bg_bg bn_in bs_ba ca_es ceb_ph
    ckb_iq cmn_hans_cn cs_cz cy_gb da_dk de_de el_gr en_us es_419 et_ee fa_ir
    ff_sn fi_fi fil_ph fr_fr ga_ie gl_es gu_in ha_ng he_il hi_in hr_hr hu_hu
    hy_am id_id ig_ng is_is it_it ja_jp jv_id ka_ge kam_ke kea_cv kk_kz km_kh
    kn_in ko_kr ky_kg lb_lu lg_ug ln_cd lo_la lt_lt luo_ke lv_lv mi_nz mk_mk
    ml_in mn_mn mr_in ms_my mt_mt my_mm nb_no ne_np nl_nl nso_za ny_mw oc_fr
    om_et or_in pa_in pl_pl ps_af pt_br ro_ro ru_ru sd_in sk_sk sl_si sn_zw
    so_so sr_rs sv_se sw_ke ta_in te_in tg_tj th_th tr_tr uk_ua umb_ao ur_pk
    uz_uz vi_vn wo_sn xh_za yo_ng yue_hant_hk zu_za
"""
FLEURS_LOCALES = frozenset(_FLEURS_LANGUAGE_CODES.split())


class _Backend(enum.Enum):
  LOCAL_PARQUET = 'local_parquet'
  HF_PARQUET = 'hf_parquet'


class _FleursBackend(Protocol):
  """Protocol for pluggable storage backends delegated by `FleursDataset`."""

  @property
  def base_path(self) -> str | None:
    ...

  def get_task_data(self) -> pd.DataFrame:
    ...

  def get_sound(self, record: Mapping[str, Any]) -> types.Sound:
    ...

  def get_task_sounds_beam(self) -> beam.PTransform:
    ...

  def close(self) -> None:
    ...


def validate_base_path_and_streaming(
    base_path: str | None, streaming: bool
) -> None:
  """Validates `base_path` and `streaming` arguments for FLEURS loaders."""
  if streaming and base_path is not None:
    raise ValueError('Cannot specify both base_path and streaming=True.')
  if base_path is not None and not base_path:
    raise ValueError('base_path must be a non-empty path or None.')


def _optional_str(value: Any) -> str | None:
  if value is None or pd.isna(value):
    return None
  return str(value)


def _optional_int(value: Any) -> int | None:
  if value is None or pd.isna(value):
    return None
  return int(value)


def _extract_audio_bytes(audio_cell: Any) -> bytes:
  """Extracts raw encoded audio bytes from a Parquet `audio` cell."""
  if isinstance(audio_cell, Mapping):
    raw = audio_cell.get('bytes')
  else:
    raw = audio_cell
  if not isinstance(raw, (bytes, bytearray, memoryview)):
    raise ValueError(
        'FLEURS Parquet shards must contain embedded audio bytes; got'
        f' {type(raw).__name__} in audio cell.'
    )
  if not raw:
    raise ValueError('Empty audio bytes in FLEURS Parquet record.')
  return bytes(raw)


def _decode_audio_bytes(audio_bytes: bytes) -> tuple[np.ndarray, int]:
  """Decodes encoded audio bytes to a mono `float32` waveform."""
  waveform, sample_rate = soundfile.read(
      io.BytesIO(audio_bytes), dtype='float32'
  )
  if waveform.ndim > 1:
    waveform = np.mean(waveform, axis=1).astype(np.float32)
  return waveform, int(sample_rate)


def _parquet_metadata_columns(schema: pa.Schema) -> list[str]:
  """Returns metadata columns to read, projecting `audio.path` without bytes."""
  columns = [name for name in schema.names if name != _AUDIO_COLUMN]
  if _AUDIO_COLUMN in schema.names:
    audio_type = schema.field(_AUDIO_COLUMN).type
    if (
        pa.types.is_struct(audio_type)
        and audio_type.get_field_index('path') >= 0
    ):
      columns.append(f'{_AUDIO_COLUMN}.path')
  return columns


def _row_to_context(
    row: Mapping[str, Any], locale: str
) -> types.SoundContextParams:
  """Converts a non-audio FLEURS Parquet row to a SoundContextParams object."""
  raw_id = row.get('id')
  if raw_id is None or pd.isna(raw_id):
    raise ValueError(f'Missing required `id` field in FLEURS row: {row!r}.')
  raw_path = row.get('path')
  if not isinstance(raw_path, str) or not raw_path:
    audio_meta = row.get(_AUDIO_COLUMN)
    if isinstance(audio_meta, Mapping):
      raw_path = audio_meta.get('path')
  if not isinstance(raw_path, str) or not raw_path:
    raise ValueError(f'Missing required `path` field in FLEURS row: {row!r}.')
  basename = os.path.basename(raw_path)
  if not basename:
    raise ValueError(f'Invalid `path` without filename in FLEURS row: {row!r}.')
  raw_text = row.get('transcription')
  if raw_text is None or pd.isna(raw_text):
    raise ValueError(
        f'Missing required `transcription` field in FLEURS row: {row!r}.'
    )

  num_samples = _optional_int(row.get('num_samples'))
  length = num_samples if num_samples is not None else 0
  return types.SoundContextParams(
      id=f'{raw_id}:{basename}',
      sample_rate=_FLEURS_SAMPLE_RATE,
      length=length,
      speaker_gender=_optional_int(row.get('gender')),
      language=locale,
      language_name=_optional_str(row.get('language')),
      text=str(raw_text),
      waveform_start_second=0.0,
      waveform_end_second=length / _FLEURS_SAMPLE_RATE,
  )


def _build_sound_from_parquet(
    context: types.SoundContextParams, audio_cell: Any
) -> types.Sound:
  """Decodes a Parquet audio cell and pairs it with preloaded metadata."""
  waveform, sample_rate = _decode_audio_bytes(_extract_audio_bytes(audio_cell))
  updated_context = dataclasses.replace(
      context,
      sample_rate=sample_rate,
      length=len(waveform),
      waveform_start_second=0.0,
      waveform_end_second=(
          len(waveform) / sample_rate if sample_rate > 0 else 0.0
      ),
  )
  # jaxtyping Float[np.ndarray, ...] annotation is not narrowed by Pyrefly.
  return types.Sound(waveform=waveform, context=updated_context)  # pyrefly: ignore[bad-argument-type]


def _read_parquet_row_group_audio(
    parquet_path: str, row_group: int
) -> list[Any]:
  """Reads the `audio` column for one row group of a Parquet shard."""
  with epath.Path(parquet_path).open('rb') as f:
    table = pq.ParquetFile(f).read_row_group(row_group, columns=[_AUDIO_COLUMN])
  return table.column(0).to_pylist()


def _hf_allow_patterns(locale: str, split: str) -> tuple[str, ...]:
  """Returns Hugging Face `main` allow-patterns for `(locale, split)`."""
  return (
      f'parquet-data/{locale}/{split}-*.parquet',
      f'parquet-data/{locale}/{split}.parquet',
  )


def _resolve_hf_commit_sha(
    repo_id: str, revision: str, token: str | None = None
) -> str:
  """Resolves `revision` to an immutable 40-char commit SHA via `HfApi`."""
  if _HEX_SHA_RE.fullmatch(revision):
    return revision
  info = huggingface_hub.HfApi().dataset_info(
      repo_id=repo_id, revision=revision, token=token
  )
  sha = info.sha
  if not isinstance(sha, str) or not _HEX_SHA_RE.fullmatch(sha):
    raise ValueError(
        f'Could not resolve commit SHA for {repo_id}@{revision!r}: got {sha!r}.'
    )
  return sha


def _download_hf_snapshot(
    repo_id: str,
    revision: str,
    locale: str,
    split: str,
    token: str | None = None,
) -> str:
  """Downloads or resolves from cache the Hub Parquet shards for a split."""
  return huggingface_hub.snapshot_download(
      repo_id=repo_id,
      repo_type='dataset',
      revision=revision,
      allow_patterns=list(_hf_allow_patterns(locale, split)),
      token=token,
  )


class _LoadParquetRowGroupFn(beam.DoFn):
  """Beam DoFn that reads one Parquet row group's audio and yields Sounds."""

  def __init__(
      self,
      *,
      repo_id: str | None = None,
      revision: str | None = None,
      locale: str | None = None,
      split: str | None = None,
  ):
    super().__init__()
    self._repo_id = repo_id
    self._revision = revision
    self._locale = locale
    self._split = split
    self._snapshot_dir: str | None = None

  def __getstate__(self) -> dict[str, Any]:
    state = self.__dict__.copy()
    state['_snapshot_dir'] = None
    return state

  def _resolve_path(self, shard_ref: str) -> str:
    if self._repo_id is None:
      return shard_ref
    if self._snapshot_dir is None:
      assert (
          self._revision is not None
          and self._locale is not None
          and self._split is not None
      )
      self._snapshot_dir = _download_hf_snapshot(
          repo_id=self._repo_id,
          revision=self._revision,
          locale=self._locale,
          split=self._split,
          token=None,
      )
    return os.path.join(self._snapshot_dir, *shard_ref.split('/'))

  def process(
      self,
      item: tuple[
          tuple[str, int], Sequence[tuple[int, types.SoundContextParams]]
      ],
  ) -> Iterable[types.Sound]:
    (shard_ref, row_group), indexed_contexts = item
    parquet_path = self._resolve_path(shard_ref)
    audio_cells = _read_parquet_row_group_audio(parquet_path, row_group)
    for row_in_group, context in indexed_contexts:
      yield _build_sound_from_parquet(context, audio_cells[row_in_group])


def _glob_parquet_paths(pattern_path: str) -> list[str]:
  """Expands a single- or multi-segment glob pattern to sorted Parquet files."""
  parts = pattern_path.split(os.sep)
  first_magic = next(
      (i for i, part in enumerate(parts) if glob.has_magic(part)), len(parts)
  )
  if first_magic == 0:
    prefix_str = '.'
  elif first_magic == 1 and not parts[0]:
    prefix_str = os.sep
  else:
    prefix_str = os.sep.join(parts[:first_magic])
  rel_pattern = os.sep.join(parts[first_magic:])
  prefix = epath.Path(prefix_str)
  if not prefix.exists():
    return []
  return sorted(
      os.fspath(p)
      for p in prefix.glob(rel_pattern)
      if os.fspath(p).endswith('.parquet') and not p.is_dir()
  )


def _find_local_parquet_paths(
    base_path: str, locale: str, split: str
) -> list[str]:
  """Discovers local Parquet shards for `(locale, split)` under `base_path`.

  Supports an explicit `.parquet` file, an explicit glob pattern, or the
  canonical `google/fleurs@main` directory layout (`parquet-data/<locale>/`).

  Args:
    base_path: Local directory, `.parquet` file, or glob pattern.
    locale: FLEURS locale identifier.
    split: Dataset split (`'train'`, `'test'`, or `'validation'`).

  Returns:
    Sorted list of matching local Parquet shard paths.
  """
  if glob.has_magic(base_path):
    return _glob_parquet_paths(base_path)

  root = epath.Path(base_path)
  if base_path.endswith('.parquet') and not root.is_dir():
    return [base_path] if root.exists() else []

  locale_dir = root / 'parquet-data' / locale
  if not locale_dir.is_dir():
    return []
  matches: set[str] = set()
  for pattern in (f'{split}-*.parquet', f'{split}.parquet'):
    for candidate in locale_dir.glob(pattern):
      if not candidate.is_dir():
        matches.add(os.fspath(candidate))
  return sorted(matches)


class FleursDataset(base.MsebDataset):
  """Fleurs dataset reader supporting Parquet shards and Hugging Face Hub."""

  base_path: str | None

  def __init__(
      self,
      locale: str,
      split: str = 'test',
      base_path: str | None = None,
      streaming: bool = False,
      repo_id: str = _HF_REPO_ID,
      revision: str = _HF_PARQUET_REVISION,
      token: str | None = None,
  ):
    """Initializes the Fleurs dataset.

    Args:
      locale: The locale of the dataset (e.g., `'en_us'`).
      split: The dataset split (`'train'`, `'test'`, or `'validation'`).
      base_path: Optional local dataset directory (`parquet-data/<locale>/`),
        explicit `.parquet` file, or glob pattern. Must be `None` when
        `streaming=True`. When `streaming=False` and `base_path` is `None`,
        resolves `--dataset_basepath`, then `DEFAULT_BASE_PATH` if configured,
        or falls back to Hugging Face Hub (`self.streaming` is True).
      streaming: If True, ignores `--dataset_basepath` and `DEFAULT_BASE_PATH`
        and downloads/caches Parquet shards from Hugging Face Hub.
      repo_id: Hugging Face dataset repository ID.
      revision: Hugging Face revision containing Parquet shards.
      token: Optional Hugging Face authentication token.

    Raises:
      ValueError: If `locale` or `split` is invalid, if both `base_path` and
        `streaming=True` are passed, or if `base_path` / `--dataset_basepath`
        is an empty string.
    """
    if locale not in FLEURS_LOCALES:
      raise ValueError(
          f'Unknown FLEURS locale {locale!r}; expected one of'
          f' {len(FLEURS_LOCALES)} supported locales.'
      )
    if split not in _SPLITS:
      raise ValueError(
          f'Split must be one of {sorted(_SPLITS)}, got {split!r}.'
      )
    validate_base_path_and_streaming(base_path, streaming)

    if streaming:
      raw_base_path = None
    else:
      raw_base_path = dataset_lib.get_optional_base_path(
          base_path, default_basepath=DEFAULT_BASE_PATH
      )
    if raw_base_path is not None and not raw_base_path:
      raise ValueError('base_path must be a non-empty path or None.')

    delegate: _FleursBackend | None = None
    if raw_base_path is None:
      full_path: str | None = None
      backend = _Backend.HF_PARQUET
    else:
      full_path = raw_base_path
      backend = _Backend.LOCAL_PARQUET

    self.locale = locale
    super().__init__(base_path=full_path, split=split)
    self._backend = backend
    self._delegate = delegate
    self.repo_id = repo_id
    self.revision = revision
    self.token = token
    self._resolved_revision: str | None = (
        revision if _HEX_SHA_RE.fullmatch(revision) else None
    )
    self._init_lock = threading.Lock()
    self._task_data: pd.DataFrame | None = None
    self._snapshot_dir: str | None = None
    self._parquet_paths: tuple[str, ...] | None = None
    # record_id -> (shard_ref, row_group, row_in_group, SoundContextParams).
    # For `HF_PARQUET`, `shard_ref` is POSIX-relative to `_snapshot_dir`.
    self._id_to_parquet_entry: dict[
        str, tuple[str, int, int, types.SoundContextParams]
    ] = {}
    self._audio_cache: tuple[tuple[str, int], list[Any]] | None = None
    self._audio_cache_lock = threading.Lock()

  @property
  def streaming(self) -> bool:
    """Whether shards are fetched from Hugging Face Hub."""
    return self._backend is _Backend.HF_PARQUET

  def __getstate__(self) -> dict[str, Any]:
    state = self.__dict__.copy()
    # Never serialize plaintext authentication credentials into pickled state.
    state['token'] = None
    state['_audio_cache'] = None
    state.pop('_audio_cache_lock', None)
    state.pop('_init_lock', None)
    if self.streaming:
      # Drop driver-local HF cache paths so remote workers resolve locally.
      state['_snapshot_dir'] = None
      state['_parquet_paths'] = None
      state['_id_to_parquet_entry'] = {}
      state['_task_data'] = None
    return state

  def __setstate__(self, state: dict[str, Any]) -> None:
    self.__dict__.update(state)
    self._init_lock = threading.Lock()
    self._audio_cache = None
    self._audio_cache_lock = threading.Lock()

  def close(self) -> None:
    """Releases cached reader handles and buffered Parquet audio."""
    if self._delegate is not None:
      self._delegate.close()
      return
    with self._audio_cache_lock:
      self._audio_cache = None

  def _get_parquet_paths_locked(self) -> tuple[str, ...]:
    """Returns sorted local paths to the Parquet shards for this split."""
    if self._parquet_paths is not None:
      return self._parquet_paths

    if self.streaming:
      resolved_sha = self._resolved_revision or _resolve_hf_commit_sha(
          self.repo_id, self.revision, token=self.token
      )
      snapshot_dir = _download_hf_snapshot(
          repo_id=self.repo_id,
          revision=resolved_sha,
          locale=self.locale,
          split=self.split,
          token=self.token,
      )
      local_paths = tuple(
          _find_local_parquet_paths(snapshot_dir, self.locale, self.split)
      )
      if not local_paths:
        raise FileNotFoundError(
            f'No Parquet shards found for locale={self.locale!r},'
            f' split={self.split!r} in {self.repo_id}@{resolved_sha}.'
        )
      self._resolved_revision = resolved_sha
      self._snapshot_dir = snapshot_dir
    else:
      assert self.base_path is not None
      local_paths = tuple(
          _find_local_parquet_paths(self.base_path, self.locale, self.split)
      )
      if not local_paths:
        raise FileNotFoundError(
            f'No Parquet shards found for locale={self.locale!r},'
            f' split={self.split!r} under {self.base_path!r}.'
        )

    self._parquet_paths = local_paths
    return self._parquet_paths

  def _resolve_local_shard_path(self, shard_ref: str) -> str:
    if not self.streaming:
      return shard_ref
    assert self._snapshot_dir is not None
    return os.path.join(self._snapshot_dir, *shard_ref.split('/'))

  def _read_audio_cell(
      self, parquet_path: str, row_group: int, row_in_group: int
  ) -> Any:
    """Returns the cached `audio` cell for one Parquet row.

    Caches a single decoded row group assuming sequential iteration (random or
    shuffled access reloads the row group per miss). The I/O itself runs outside
    `_audio_cache_lock`, so concurrent misses may harmlessly duplicate a read.

    Args:
      parquet_path: Local path to the Parquet shard.
      row_group: Zero-based row-group index within `parquet_path`.
      row_in_group: Zero-based row index within `row_group`.
    """
    key = (parquet_path, row_group)
    with self._audio_cache_lock:
      cache = self._audio_cache
      if cache is not None and cache[0] == key:
        return cache[1][row_in_group]
    audio_cells = _read_parquet_row_group_audio(parquet_path, row_group)
    with self._audio_cache_lock:
      self._audio_cache = (key, audio_cells)
    return audio_cells[row_in_group]

  @property
  def metadata(self) -> types.DatasetMetadata:
    description = f'Fleurs dataset for speech transcription in {self.locale}.'
    if self.streaming and self._resolved_revision is not None:
      description = (
          f'Fleurs dataset for speech transcription in {self.locale}'
          f' ({self.repo_id}@{self._resolved_revision}).'
      )
    return types.DatasetMetadata(
        name=f'Fleurs_{self.locale}',
        description=description,
        homepage=f'https://huggingface.co/datasets/{self.repo_id}',
        version='2.0.0',
        license='CC BY 4.0',
        mseb_tasks=['speech_transcription'],
    )

  def __len__(self) -> int:
    return len(self.get_task_data())

  def get_sound(self, record: dict[str, Any]) -> types.Sound:
    """Retrieves a Sound object from a record (row) of the dataset."""
    if self._delegate is not None:
      return self._delegate.get_sound(record)

    self.get_task_data()
    record_id = str(record['id'])
    entry = self._id_to_parquet_entry.get(record_id)
    if entry is None:
      raise ValueError(f'Record {record} not found in dataset.')

    shard_ref, row_group, row_in_group, context = entry
    parquet_path = self._resolve_local_shard_path(shard_ref)
    audio_cell = self._read_audio_cell(parquet_path, row_group, row_in_group)
    return _build_sound_from_parquet(context, audio_cell)

  def _load_parquet_task_data_locked(self) -> pd.DataFrame:
    """Loads Parquet metadata and populates `_id_to_parquet_entry`."""
    sound_metadata: list[dict[str, Any]] = []
    id_to_entry: dict[str, tuple[str, int, int, types.SoundContextParams]] = {}
    for parquet_path in self._get_parquet_paths_locked():
      if self.streaming:
        assert self._snapshot_dir is not None
        rel = os.path.relpath(parquet_path, self._snapshot_dir)
        shard_ref = posixpath.join(*rel.split(os.sep))
      else:
        shard_ref = parquet_path
      with epath.Path(parquet_path).open('rb') as f:
        parquet_file = pq.ParquetFile(f)
        columns = _parquet_metadata_columns(parquet_file.schema_arrow)
        for row_group in range(parquet_file.num_row_groups):
          rows = parquet_file.read_row_group(
              row_group, columns=columns
          ).to_pylist()
          for row_in_group, row in enumerate(rows):
            context = _row_to_context(row, self.locale)
            record_id = context.id
            if record_id in id_to_entry:
              raise ValueError(
                  f'Duplicate record id {record_id!r} in FLEURS {self.locale}'
                  f' ({self.split}).'
              )
            id_to_entry[record_id] = (
                shard_ref,
                row_group,
                row_in_group,
                context,
            )
            sound_metadata.append(dataclasses.asdict(context))

    self._id_to_parquet_entry = id_to_entry
    if sound_metadata:
      self._task_data = pd.DataFrame(sound_metadata)
    else:
      self._task_data = pd.DataFrame(columns=list(_SOUND_CONTEXT_COLUMNS))
    return self._task_data

  def get_task_data(
      self,
      task_name: str | None = None,
      dtype: Mapping[str, Any] | None = None,
  ) -> pd.DataFrame:
    """Returns processed task data.

    Currently ignores task_name and dtype.

    Args:
      task_name: The name of the task. If None, returns the entire dataset.
      dtype: The data types of the columns.

    Returns:
      A pandas DataFrame containing the task data with columns for each
      SoundContextParams field.

    Raises:
      FileNotFoundError: If no shards match the configured path or Hugging Face
        repository revision.
      ValueError: If duplicate record IDs, missing required columns, or an
        unresolvable Hugging Face revision SHA are encountered.
    """
    del task_name, dtype
    if self._delegate is not None:
      return self._delegate.get_task_data()
    if self._task_data is not None:
      return self._task_data

    with self._init_lock:
      if self._task_data is not None:
        return self._task_data
      return self._load_parquet_task_data_locked()

  def get_task_sounds_beam(
      self, task_name: str | None = None
  ) -> beam.PTransform:
    """Returns a Beam PTransform loading `types.Sound` records for this split."""
    del task_name
    if self._delegate is not None:
      return self._delegate.get_task_sounds_beam()

    if self.streaming and self.token is not None:
      raise ValueError(
          'Passing an explicit Hugging Face `token` to'
          ' `get_task_sounds_beam()` is not supported; configure `HF_TOKEN` on'
          ' workers instead.'
      )

    self.get_task_data()
    grouped: dict[
        tuple[str, int], list[tuple[int, types.SoundContextParams]]
    ] = collections.defaultdict(list)
    for (
        shard_ref,
        row_group,
        row_in_group,
        context,
    ) in self._id_to_parquet_entry.values():
      grouped[(shard_ref, row_group)].append((row_in_group, context))
    items = [
        (key, sorted(rows, key=lambda entry: entry[0]))
        for key, rows in sorted(grouped.items())
    ]
    if self.streaming:
      assert self._resolved_revision is not None
      dofn = _LoadParquetRowGroupFn(
          repo_id=self.repo_id,
          revision=self._resolved_revision,
          locale=self.locale,
          split=self.split,
      )
    else:
      dofn = _LoadParquetRowGroupFn()
    return beam.Create(items) | 'LoadParquetRowGroup' >> beam.ParDo(dofn)
