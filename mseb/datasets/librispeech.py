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

"""LibriSpeech dataset implementation for MSEB.

Reads the LibriSpeech ASR corpus from local Parquet shards or Hugging Face Hub
(`openslr/librispeech_asr`, Parquet shards under `clean/` and `other/` on
`main`).

LibriSpeech: https://www.openslr.org/12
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
import types as py_types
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

SAMPLE_RATE = 16000
_HF_REPO_ID = 'openslr/librispeech_asr'
_HF_PARQUET_REVISION = 'main'
_HEX_SHA_RE = re.compile(r'[0-9a-f]{40}')
_AUDIO_COLUMN = 'audio'
_SOUND_CONTEXT_COLUMNS = tuple(
    f.name for f in dataclasses.fields(types.SoundContextParams)
)

_SPLIT_TO_HF_CONFIG_AND_SPLIT: Mapping[str, tuple[str, str]] = (
    py_types.MappingProxyType({
        'dev_clean': ('clean', 'validation'),
        'dev_other': ('other', 'validation'),
        'test_clean': ('clean', 'test'),
        'test_other': ('other', 'test'),
        'train_clean100': ('clean', 'train.100'),
        'train_clean360': ('clean', 'train.360'),
        'train_other500': ('other', 'train.500'),
    })
)
_VALID_SPLITS = tuple(_SPLIT_TO_HF_CONFIG_AND_SPLIT)


class _Backend(enum.Enum):
  LOCAL_PARQUET = 'local_parquet'
  HF_PARQUET = 'hf_parquet'


class _LibriSpeechBackend(Protocol):
  """Protocol for pluggable storage backends delegated by LibriSpeechDataset."""

  @property
  def base_path(self) -> str | None:
    ...

  def get_task_data(self) -> pd.DataFrame:
    ...

  def get_sound(self, record: Mapping[str, Any]) -> types.Sound:
    ...

  def close(self) -> None:
    ...


def validate_base_path_and_streaming(
    base_path: str | None, streaming: bool
) -> None:
  """Validates `base_path` and `streaming` arguments for LibriSpeech loaders."""
  if streaming and base_path is not None:
    raise ValueError('Cannot specify both base_path and streaming=True.')
  if base_path is not None and not base_path:
    raise ValueError('base_path must be a non-empty path or None.')


def _optional_str(value: Any) -> str | None:
  if value is None or pd.isna(value):
    return None
  return str(value)


def _extract_audio_bytes(audio_cell: Any) -> bytes:
  """Extracts raw encoded audio bytes from a Parquet `audio` cell."""
  if isinstance(audio_cell, Mapping):
    raw = audio_cell.get('bytes')
  else:
    raw = audio_cell
  if not isinstance(raw, (bytes, bytearray, memoryview)):
    raise ValueError(
        'LibriSpeech Parquet shards must contain embedded audio bytes; got'
        f' {type(raw).__name__} in audio cell.'
    )
  if not raw:
    raise ValueError('Empty audio bytes in LibriSpeech Parquet record.')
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
  """Returns metadata columns to read, skipping the `audio` payload column."""
  return [name for name in schema.names if name != _AUDIO_COLUMN]


def _row_to_context(row: Mapping[str, Any]) -> types.SoundContextParams:
  """Converts a non-audio LibriSpeech Parquet row to a SoundContextParams."""
  raw_id = row.get('id')
  if raw_id is None or pd.isna(raw_id) or not str(raw_id):
    raise ValueError(f'Missing required `id` field in LibriSpeech row: {row!r}')
  raw_text = row.get('text')
  if raw_text is None or pd.isna(raw_text):
    raise ValueError(
        f'Missing required `text` field in LibriSpeech row: {row!r}'
    )
  return types.SoundContextParams(
      id=str(raw_id),
      sample_rate=SAMPLE_RATE,
      length=0,
      speaker_id=_optional_str(row.get('speaker_id')),
      language='en_us',
      text=str(raw_text),
      waveform_start_second=0.0,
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


def _hf_allow_patterns(split: str) -> tuple[str, ...]:
  """Returns Hugging Face `main` allow-patterns for `split`."""
  config, hf_split = _SPLIT_TO_HF_CONFIG_AND_SPLIT[split]
  return (
      f'{config}/{hf_split}-*.parquet',
      f'{config}/{hf_split}.parquet',
      f'{config}/{hf_split}/*.parquet',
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
    split: str,
    token: str | None = None,
) -> str:
  """Downloads or resolves from cache the Hub Parquet shards for `split`."""
  return huggingface_hub.snapshot_download(
      repo_id=repo_id,
      repo_type='dataset',
      revision=revision,
      allow_patterns=list(_hf_allow_patterns(split)),
      token=token,
  )


class _LoadParquetRowGroupFn(beam.DoFn):
  """Beam DoFn that reads one Parquet row group's audio and yields Sounds."""

  def __init__(
      self,
      *,
      repo_id: str | None = None,
      revision: str | None = None,
      split: str | None = None,
  ):
    super().__init__()
    self._repo_id = repo_id
    self._revision = revision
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
      assert self._revision is not None and self._split is not None
      self._snapshot_dir = _download_hf_snapshot(
          repo_id=self._repo_id,
          revision=self._revision,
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


def _find_local_parquet_paths(base_path: str, split: str) -> list[str]:
  """Discovers local Parquet shards for `split` under `base_path`.

  Supports an explicit `.parquet` file, an explicit glob pattern, or the
  canonical `openslr/librispeech_asr` layout (`<config>/<hf_split>*.parquet` or
  `<config>/<hf_split>/*.parquet`).

  Args:
    base_path: Local directory, `.parquet` file, or glob pattern.
    split: LibriSpeech split name (e.g. `'test_clean'`).

  Returns:
    Sorted list of matching local Parquet shard paths.
  """
  if glob.has_magic(base_path):
    return _glob_parquet_paths(base_path)

  root = epath.Path(base_path)
  if base_path.endswith('.parquet') and not root.is_dir():
    return [base_path] if root.exists() else []

  config, hf_split = _SPLIT_TO_HF_CONFIG_AND_SPLIT[split]
  config_dir = root / config
  if not config_dir.is_dir():
    return []
  matches: set[str] = set()
  for pattern in (f'{hf_split}-*.parquet', f'{hf_split}.parquet'):
    for candidate in config_dir.glob(pattern):
      if not candidate.is_dir():
        matches.add(os.fspath(candidate))
  split_dir = config_dir / hf_split
  if split_dir.is_dir():
    for candidate in split_dir.glob('*.parquet'):
      if not candidate.is_dir():
        matches.add(os.fspath(candidate))
  return sorted(matches)


class LibriSpeechDataset(base.MsebDataset):
  """LibriSpeech dataset supporting Parquet shards and Hugging Face Hub."""

  base_path: str | None

  def __init__(
      self,
      split: str = 'test_clean',
      base_path: str | None = None,
      streaming: bool = False,
      repo_id: str = _HF_REPO_ID,
      revision: str = _HF_PARQUET_REVISION,
      token: str | None = None,
  ):
    """Initializes the LibriSpeech dataset.

    Args:
      split: The dataset split (`'dev_clean'`, `'dev_other'`, `'test_clean'`,
        `'test_other'`, `'train_clean100'`, `'train_clean360'`, or
        `'train_other500'`).
      base_path: Optional local dataset directory (`clean/` and `other/`),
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
      ValueError: If `split` is invalid, if both `base_path` and
        `streaming=True` are passed, or if `base_path` / `--dataset_basepath`
        is an empty string.
    """
    if split not in _SPLIT_TO_HF_CONFIG_AND_SPLIT:
      raise ValueError(f'Split must be one of {_VALID_SPLITS}, got {split!r}.')
    validate_base_path_and_streaming(base_path, streaming)

    if streaming:
      raw_base_path = None
    else:
      raw_base_path = dataset_lib.get_optional_base_path(
          base_path, default_basepath=DEFAULT_BASE_PATH
      )
    if raw_base_path is not None and not raw_base_path:
      raise ValueError('base_path must be a non-empty path or None.')

    delegate: _LibriSpeechBackend | None = None
    if raw_base_path is None:
      full_path: str | None = None
      backend = _Backend.HF_PARQUET
    else:
      full_path = raw_base_path
      backend = _Backend.LOCAL_PARQUET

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
          split=self.split,
          token=self.token,
      )
      local_paths = tuple(_find_local_parquet_paths(snapshot_dir, self.split))
      if not local_paths:
        raise FileNotFoundError(
            f'No Parquet shards found for split={self.split!r} in'
            f' {self.repo_id}@{resolved_sha} matching'
            f' {_hf_allow_patterns(self.split)}.'
        )
      self._resolved_revision = resolved_sha
      self._snapshot_dir = snapshot_dir
    else:
      assert self.base_path is not None
      local_paths = tuple(_find_local_parquet_paths(self.base_path, self.split))
      if not local_paths:
        raise FileNotFoundError(
            f'No Parquet shards found for split={self.split!r} under'
            f' {self.base_path!r} (expected {_hf_allow_patterns(self.split)} or'
            ' an explicit .parquet file/glob).'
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
    description = (
        f'LibriSpeech dataset ({self.split}) for English speech transcription.'
    )
    if self.streaming and self._resolved_revision is not None:
      description = (
          f'LibriSpeech dataset ({self.split}) for English speech transcription'
          f' ({self.repo_id}@{self._resolved_revision}).'
      )
    return types.DatasetMetadata(
        name=f'LibriSpeech_{self.split}',
        description=description,
        homepage=f'https://huggingface.co/datasets/{self.repo_id}',
        version='2.1.1',
        license='CC BY 4.0',
        mseb_tasks=['speech_transcription'],
    )

  def __len__(self) -> int:
    return len(self.get_task_data())

  def get_sound(self, record: dict[str, Any]) -> types.Sound:
    """Retrieves a `types.Sound` object for a record of the dataset."""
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
            context = _row_to_context(row)
            record_id = context.id
            if record_id in id_to_entry:
              raise ValueError(
                  f'Duplicate record id {record_id!r} in LibriSpeech'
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
    """Returns a DataFrame containing sound context metadata for the split.

    For Parquet shards (`openslr/librispeech_asr` has no duration column),
    `length` is `0` and `waveform_end_second` uses the `SoundContextParams`
    end-of-waveform sentinel until audio is decoded in `get_sound()`.

    Args:
      task_name: Unused task name argument for `MsebDataset` compatibility.
      dtype: Unused column dtype mapping for `MsebDataset` compatibility.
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
    if self._delegate is not None:
      return super().get_task_sounds_beam(task_name)

    del task_name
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
          split=self.split,
      )
    else:
      dofn = _LoadParquetRowGroupFn()
    return beam.Create(items) | 'LoadParquetRowGroup' >> beam.ParDo(dofn)
