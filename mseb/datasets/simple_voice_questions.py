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

"""Simple Voice Questions (SVQ) dataset."""

import fnmatch
import functools
import glob
import hashlib
import io
import json
import logging
import os
import posixpath
import re
import threading
from typing import Any, BinaryIO, Callable, Collection, Mapping

import apache_beam as beam
from array_record.python import array_record_module as array_record
from etils import epath
from mseb import dataset
from mseb import types
from mseb import utils
from mseb.datasets import base
from packaging import version
import pandas as pd
import pyarrow.parquet as pq

# Single source of truth for the SVQ dataset version/revision (referenced by
# task metadata `types.Dataset.revision`).
VERSION = "2.0.0"
DEFAULT_REPO_ID = "google/mseb_svq"

DEFAULT_BASE_PATH = None

LANGUAGES = [
    "ar",
    "bn",
    "en",
    "fi",
    "gu",
    "hi",
    "id",
    "ja",
    "kn",
    "ko",
    "ml",
    "mr",
    "ru",
    "sw",
    "ta",
    "te",
    "ur",
]

# Number of remote (streaming) parquet shards whose waveform columns are kept in
# memory by `_UttLookup`.
_MAX_CACHED_URL_SHARDS = 2


def _read_hf_parquet_waveforms(repo_id: str, filename: str) -> pd.Series:
  """Reads the waveform column from a remote Hugging Face Parquet shard."""
  with utils.open_hf_file(repo_id, filename) as parquet_f:
    return pd.read_parquet(parquet_f, columns=["waveform"])["waveform"]


def _extract_waveform_bytes(waveform: Any) -> bytes:
  """Extracts raw wav bytes from a Parquet waveform cell."""
  if isinstance(waveform, dict):
    wav_bytes = waveform.get("bytes")
    if isinstance(wav_bytes, bytes):
      return wav_bytes
    raise ValueError(
        f"Unexpected waveform['bytes'] type in parquet: {type(wav_bytes)}"
    )
  if isinstance(waveform, bytes):
    return waveform
  raise ValueError(f"Unexpected waveform type in parquet: {type(waveform)}")


class _UttLookup:
  """A helper class to efficiently look up utterances from array records."""

  def __init__(
      self,
      base_path: str | None,
      utt_index_df: pd.DataFrame,
      streaming: bool = False,
      repo_id: str = DEFAULT_REPO_ID,
  ):
    if not streaming and base_path is None:
      raise ValueError("base_path must be provided when streaming=False.")
    self.base_path = base_path
    self.streaming = streaming
    self.repo_id = repo_id
    self.utt_id_to_index = dict(
        zip(utt_index_df["utt_id"], utt_index_df["index"])
    )
    self.readers: dict[str, Any] = {}
    self._read_hf_waveforms = functools.lru_cache(
        maxsize=_MAX_CACHED_URL_SHARDS
    )(_read_hf_parquet_waveforms)

  def __call__(self, utt_id: str) -> bytes:
    """Retrieves the raw wav bytes for a given utterance ID."""
    if utt_id not in self.utt_id_to_index:
      raise ValueError(f"Utterance ID '{utt_id}' not found in index.")

    path, idx_str = self.utt_id_to_index[utt_id].rsplit(":", 1)
    idx = int(idx_str)

    if self.streaming:
      return _extract_waveform_bytes(
          self._read_hf_waveforms(self.repo_id, f"{path}.parquet").iloc[idx]
      )

    if path not in self.readers:
      assert self.base_path is not None
      parquet_path = os.path.join(self.base_path, f"{path}.parquet")
      array_record_path = os.path.join(self.base_path, f"{path}.array_record")

      if epath.Path(parquet_path).exists():
        with epath.Path(parquet_path).open("rb") as f:
          # Stream bytes natively via epath, restricting memory to 'waveform'
          self.readers[path] = (
              "parquet",
              pq.read_table(io.BytesIO(f.read()), columns=["waveform"]),
          )
      elif epath.Path(array_record_path).exists():
        self.readers[path] = (
            "array_record",
            array_record.ArrayRecordReader(array_record_path),
        )
      else:
        raise FileNotFoundError(
            f"Neither parquet nor array_record found for {path} in"
            f" {self.base_path}"
        )

    reader_type, reader = self.readers[path]
    if reader_type == "parquet":
      return _extract_waveform_bytes(reader["waveform"][idx].as_py())
    else:
      return reader.read([idx])[0]


_PARQUET_BATCH_SIZE = 128
_SOUND_COLUMNS = frozenset({
    "utt_id",
    "locale",
    "speaker_id",
    "speaker_age",
    "gender",
    "speaker_gender",
    "text",
    "waveform",
})


def _open_binary_file(
    file_path: str | epath.Path, streaming: bool, repo_id: str
):
  """Opens a local or Hugging Face file for binary reading."""
  if streaming:
    return utils.open_hf_file(repo_id, str(file_path))
  return epath.Path(file_path).open("rb")


def _parquet_version_from_schema(schema: Any) -> version.Version | None:
  if schema.metadata and b"mseb_version" in schema.metadata:
    return version.parse(schema.metadata[b"mseb_version"].decode("utf-8"))
  return None


def _match_hf_files(all_files: list[str], pattern: str) -> list[str]:
  """Matches Hugging Face repo-relative paths without `*` crossing `/`."""
  target_dir = posixpath.dirname(pattern)
  file_pattern = posixpath.basename(pattern)
  return sorted(
      f
      for f in all_files
      if posixpath.dirname(f) == target_dir
      and fnmatch.fnmatch(posixpath.basename(f), file_pattern)
  )


class _LoadAudioFn(beam.DoFn):
  """Loads audio for a single utterance."""

  def __init__(
      self,
      base_path: str | None,
      index_df: pd.DataFrame | None = None,
      streaming: bool = False,
      repo_id: str = DEFAULT_REPO_ID,
  ):
    self._base_path = base_path
    self._index_df = index_df
    self._streaming = streaming
    self._repo_id = repo_id
    self._utt_lookup: _UttLookup | None = None

  def _get_utt_lookup(self) -> _UttLookup:
    if self._utt_lookup is None:
      index_df = self._index_df
      if index_df is None:
        index_df = SimpleVoiceQuestionsDataset(  # pylint: disable=protected-access
            base_path=self._base_path,
            streaming=self._streaming,
            repo_id=self._repo_id,
        )._index
      self._utt_lookup = _UttLookup(
          self._base_path,
          index_df,
          streaming=self._streaming,
          repo_id=self._repo_id,
      )
    return self._utt_lookup

  def process(self, record: dict[str, Any]):
    record = dict(record)
    raw_waveform = record.pop("waveform", None)
    if isinstance(raw_waveform, dict) and isinstance(
        raw_waveform.get("bytes"), bytes
    ):
      wav_bytes = raw_waveform["bytes"]
    elif isinstance(raw_waveform, bytes):
      wav_bytes = raw_waveform
    else:
      wav_bytes = self._get_utt_lookup()(record["utt_id"])
    waveform, sr = utils.wav_bytes_to_waveform(wav_bytes)

    speaker_age_val = record.get("speaker_age")
    context = types.SoundContextParams(
        id=record["utt_id"],
        sample_rate=sr,
        length=len(waveform),
        language=record.get("locale"),
        speaker_id=str(record.get("speaker_id")),
        speaker_age=int(speaker_age_val) if pd.notna(speaker_age_val) else None,  # pyrefly: ignore[bad-argument-type]
        speaker_gender=record.get("gender") or record.get("speaker_gender"),
        text=record.get("text"),
        waveform_start_second=0.0,
        waveform_end_second=len(waveform) / sr if sr > 0 else 0.0,
    )
    sound = types.Sound(waveform=waveform, context=context)  # pyrefly: ignore[bad-argument-type]
    yield record | {"sound": sound}


class _ReadParquetRecordsFn(beam.DoFn):
  """Streams records from a parquet file in batches."""

  def __init__(
      self,
      columns: Collection[str] | None = None,
      streaming: bool = False,
      repo_id: str = DEFAULT_REPO_ID,
      size: str | None = None,
      size_fn: Callable[[str], bool] | None = None,
  ):
    self._columns = tuple(columns) if columns is not None else None
    self._streaming = streaming
    self._repo_id = repo_id
    self._size = size
    self._size_fn = size_fn

  def process(self, file_path: str):
    size_fn = self._size_fn
    if size_fn is None and self._size is not None:
      size_fn = get_size_filter(self._size)
    with _open_binary_file(
        file_path, self._streaming, self._repo_id
    ) as parquet_f:
      pf = pq.ParquetFile(parquet_f, pre_buffer=True)
      if size_fn is not None and set(SIZE_ID_COLUMNS).isdisjoint(
          pf.schema_arrow.names
      ):
        raise ValueError(
            f"No available columns for size {self._size!r} in"
            f" {pf.schema_arrow.names}"
        )
      read_columns = None
      if self._columns is not None:
        requested = _SOUND_COLUMNS | set(self._columns)
        if size_fn is not None:
          requested |= set(SIZE_ID_COLUMNS)
        read_columns = [c for c in pf.schema_arrow.names if c in requested]
      for batch in pf.iter_batches(
          batch_size=_PARQUET_BATCH_SIZE, columns=read_columns
      ):
        for record in batch.to_pylist():
          if size_fn is None or _record_matches_size_fn(record, size_fn):
            yield record


SIZE_ID_COLUMNS = (
    "span_context_id_cross_lang",
    "span_context_id_in_lang",
    "passage_id_cross_lang",
    "passage_id_in_lang",
)


def get_size_filter(size: str) -> Callable[[str], bool]:
  """Returns the membership predicate for a supported SVQ size split."""
  size_fn = _SIZE_FILTERS.get(size)
  if size_fn is None:
    raise ValueError(f"Unknown SVQ size: {size!r}")
  return size_fn


def _record_matches_size_fn(
    record: dict[str, Any], size_fn: Callable[[str], bool]
) -> bool:
  """Returns whether a task record matches `size_fn`.

  The first non-null column in `SIZE_ID_COLUMNS` decides membership, matching
  `DataFrame.bfill(axis=1)` in `filter_df_by_size`.

  Args:
    record: Task record mapping column names to values.
    size_fn: Membership predicate for the requested SVQ size split.

  Raises:
    ValueError: If no column in `SIZE_ID_COLUMNS` has a non-null value.
  """
  for col in SIZE_ID_COLUMNS:
    val = record.get(col)
    if val is not None and pd.notna(val):
      return size_fn(val)
  raise ValueError(
      f"Record {record.get('utt_id')!r} has no non-null ID in"
      f" {SIZE_ID_COLUMNS}."
  )


def filter_df_by_size(df: pd.DataFrame, size: str) -> pd.DataFrame:
  """Filters an SVQ task DataFrame to rows belonging to `size`."""
  size_fn = get_size_filter(size)
  available_cols = [col for col in SIZE_ID_COLUMNS if col in df.columns]
  if not available_cols:
    raise ValueError(
        f"No available columns for size {size!r} in {list(df.columns)}"
    )
  coalesced = df[available_cols].bfill(axis=1).iloc[:, 0]
  if coalesced.isna().any():
    raise ValueError(
        f"Found row(s) with no non-null ID in {SIZE_ID_COLUMNS}."
    )
  return df[coalesced.map(size_fn).astype(bool)]


class ReadTaskData(beam.PTransform):
  """A PTransform that reads task data and loads audio."""

  def __init__(
      self,
      base_path: str | None,
      index: pd.DataFrame | None,
      task_files: Collection[str],
      columns: Collection[str] | None = None,
      streaming: bool = False,
      repo_id: str = DEFAULT_REPO_ID,
      size: str | None = None,
  ):
    """Initializes the ReadTaskData transform.

    Args:
      base_path: Root directory containing the SVQ dataset files.
      index: Optional preloaded utterance index DataFrame.
      task_files: Resolved Parquet or JSONL task file paths.
      columns: Optional column names to project when reading Parquet task files;
        `_SOUND_COLUMNS` (and `SIZE_ID_COLUMNS` when `size` is set) are always
        retained.
      streaming: Whether to stream Parquet files from Hugging Face.
      repo_id: Hugging Face repository ID used when `streaming=True`.
      size: Optional size split name (`'debug'` or `'compact'`) to filter
        records by before shuffling and decoding audio. `None` disables size
        filtering.

    Raises:
      ValueError: If `size` is not a supported SVQ size split or `task_files` is
        invalid.
    """
    self._size_fn = get_size_filter(size) if size is not None else None
    self._base_path = base_path
    self._index = index
    self._task_files = list(task_files)
    self._columns = columns
    self._streaming = streaming
    self._repo_id = repo_id
    self._size = size
    if not self._task_files:
      raise ValueError("task_files must not be empty.")
    is_parquet = [f.endswith(".parquet") for f in self._task_files]
    if any(is_parquet) and not all(is_parquet):
      raise ValueError("task_files must not mix Parquet and non-Parquet files.")
    self._is_parquet = all(is_parquet)
    if self._streaming and not self._is_parquet:
      raise ValueError(
          "Streaming JSONL is not supported in ReadTaskData; use Parquet."
      )

  def expand(self, pcoll: beam.PCollection) -> beam.PCollection:
    if self._is_parquet:
      records = (
          pcoll
          | "CreateParquetFiles" >> beam.Create(self._task_files)
          | "ReadParquetRecords"
          >> beam.ParDo(
              _ReadParquetRecordsFn(
                  columns=self._columns,
                  streaming=self._streaming,
                  repo_id=self._repo_id,
                  size=self._size,
                  size_fn=self._size_fn,
              )
          )
          | "ReshuffleParquetRecords" >> beam.Reshuffle()
      )
    else:
      records = (
          pcoll
          | "CreateJsonFiles" >> beam.Create(self._task_files)
          | "ReadTaskJson" >> beam.io.ReadAllFromText()
          | "ParseTaskJson" >> beam.Map(json.loads)
      )
      if self._size_fn is not None:
        records = records | f"FilterRecordsBySize_{self._size}" >> beam.Filter(
            _record_matches_size_fn, self._size_fn
        )
    return records | "LoadAudio" >> beam.ParDo(
        _LoadAudioFn(
            self._base_path,
            self._index,
            streaming=self._streaming,
            repo_id=self._repo_id,
        )
    )


class SimpleVoiceQuestionsDataset(base.MsebDataset):
  """Simple Voice Questions (SVQ) dataset.

  This class lazily loads the corpus utterance index when needed and provides
  methods to access specific evaluation task files.
  """

  def __init__(
      self,
      base_path: str | None = None,
      split: str = "all",
      streaming: bool | None = None,
      repo_id: str = DEFAULT_REPO_ID,
  ):
    """Initializes the SimpleVoiceQuestionsDataset.

    Args:
      base_path: The root directory containing the SVQ dataset files. When
        `streaming=False`, if None, falls back to `--dataset_basepath`, then a
        built-in default if one is configured. When `streaming=True`, fallback
        resolution is skipped and `base_path` is unused.
      split: Dataset split to load.
      streaming: Whether to stream data from Hugging Face. When `None`
        (default), streams from Hugging Face if no `base_path`,
        `--dataset_basepath`, or `DEFAULT_BASE_PATH` is configured, and uses
        local reads otherwise.
      repo_id: Hugging Face repository ID.
    """
    super().__init__(base_path=base_path, split=split)
    if not streaming:
      # Auto-detect local vs streaming when `streaming=None`; explicit
      # `streaming=False` preserves the ValueError if no base path exists.
      try:
        self.base_path = dataset.get_base_path(
            self.base_path, default_basepath=DEFAULT_BASE_PATH
        )
      except ValueError:
        if streaming is not None:
          raise
        streaming = True
        logging.info(
            "No local base_path configured; defaulting to streaming from"
            " Hugging Face repo %s.",
            repo_id,
        )
      else:
        streaming = False
    self.streaming = streaming
    self.repo_id = repo_id
    self._init_lock = threading.Lock()
    self._index_df: pd.DataFrame | None = None
    self._utt_lookup_instance: _UttLookup | None = None
    self._utt_id_to_record_map: dict[str, dict[str, Any]] | None = None
    self._hf_files_cache: list[str] | None = None

  def __getstate__(self) -> dict[str, Any]:
    state = self.__dict__.copy()
    state.pop("_init_lock", None)
    state["_index_df"] = None
    state["_utt_lookup_instance"] = None
    state["_utt_id_to_record_map"] = None
    state["_hf_files_cache"] = None
    return state

  def __setstate__(self, state: dict[str, Any]) -> None:
    self.__dict__.update(state)
    self._init_lock = threading.Lock()

  def _get_or_load_index_locked(self) -> pd.DataFrame:
    if self._index_df is None:
      self._index_df = self._load_index()
    return self._index_df

  @property
  def _index(self) -> pd.DataFrame:
    with self._init_lock:
      return self._get_or_load_index_locked()

  @property
  def _utt_lookup(self) -> _UttLookup:
    with self._init_lock:
      if self._utt_lookup_instance is None:
        self._utt_lookup_instance = _UttLookup(
            self.base_path,
            self._get_or_load_index_locked(),
            streaming=self.streaming,
            repo_id=self.repo_id,
        )
      return self._utt_lookup_instance

  @property
  def utt_id_to_record(self) -> dict[str, dict[str, Any]]:
    with self._init_lock:
      if self._utt_id_to_record_map is None:
        self._utt_id_to_record_map = (
            self._get_or_load_index_locked()
            .set_index("utt_id")
            .to_dict("index")
        )
      return self._utt_id_to_record_map

  @property
  def metadata(self) -> types.DatasetMetadata:
    """Returns the structured metadata for SVQ."""
    return types.DatasetMetadata(
        name="Simple Voice Questions (SVQ)",
        description="A dataset for evaluating sound representations.",
        homepage="https://huggingface.co/datasets/google/mseb_svq",
        version=VERSION,
        license="CC BY 4.0",
        mseb_tasks=[
            "classification",
            "clustering",
            "reasoning",
            "reconstruction",
            "reranking",
            "retrieval",
            "segmentation",
        ],
    )

  def __len__(self) -> int:
    return len(self._index)

  def _load_index(self) -> pd.DataFrame:
    """Loads the master index of all unique utterances."""
    if self.streaming:
      try:
        with utils.open_hf_file(self.repo_id, "utt_index.jsonl") as index_f:
          return pd.read_json(index_f, lines=True)
      except Exception as e:  # pylint: disable=broad-except
        logging.warning(
            "Failed to load utt_index.jsonl from %s, falling back to"
            " scanning: %s",
            self.repo_id,
            e,
        )
        # Fallback to scanning utts_*.parquet
        all_files = self._list_hf_files_locked()
        files = _match_hf_files(all_files, "utts_*.parquet")
        if not files:
          raise FileNotFoundError(
              f"No utts_*.parquet files found in {self.repo_id}"
          ) from e
    else:
      utt_index_path = os.path.join(self.base_path, "utt_index.jsonl")  # pyrefly: ignore[no-matching-overload]
      if epath.Path(utt_index_path).exists():
        return pd.read_json(utt_index_path, lines=True)

      files = glob.glob(os.path.join(self.base_path, "utts_*.parquet"))  # pyrefly: ignore[no-matching-overload]

    cols = [
        "utt_id",
        "locale",
        "speaker_id",
        "speaker_age",
        "speaker_gender",
        "environment",
        "text",
    ]

    records = []
    for f in files:
      if self.streaming:
        with utils.open_hf_file(self.repo_id, f) as parquet_f:
          table = pd.read_parquet(parquet_f, columns=cols)
        rel_name = os.path.splitext(f)[
            0
        ]  # f is relative to repo root if list_hf_files returns relative
      else:
        with epath.Path(f).open("rb") as parquet_file:
          table = pq.read_table(io.BytesIO(parquet_file.read()), columns=cols)
        basename = os.path.basename(f)
        rel_name = os.path.splitext(basename)[0]

      pylist = (
          table.to_pylist() if not self.streaming else table.to_dict("records")
      )  # pandas.to_dict('records') is similar to pylist
      for idx, r in enumerate(pylist):
        r["index"] = f"{rel_name}:{idx}"
        records.append(r)

    if not records:
      raise FileNotFoundError("No utterances found")

    return pd.DataFrame(records)

  def get_sound(self, record: Mapping[str, Any]) -> types.Sound:
    """Retrieves a Sound object by its unique utterance ID."""
    utt_id = record["utt_id"]
    if utt_id not in self.utt_id_to_record:
      raise ValueError(f"Utterance ID '{utt_id}' not found in corpus.")
    record = self.utt_id_to_record[utt_id]
    # We need to manually add utt_id back as it's the index now
    record["utt_id"] = utt_id  # pyrefly: ignore[unsupported-operation]
    return self._get_sound(record)  # pyrefly: ignore[bad-argument-type]

  def _get_sound(self, record: dict[str, Any]) -> types.Sound:
    """Loads a single utterance from its record in the utterance index."""
    wav_bytes = self._utt_lookup(record["utt_id"])
    waveform, sr = utils.wav_bytes_to_waveform(wav_bytes)

    speaker_age_val = record.get("speaker_age")
    context = types.SoundContextParams(
        id=record["utt_id"],
        sample_rate=sr,
        length=len(waveform),
        language=record.get("locale"),
        speaker_id=str(record.get("speaker_id")),
        speaker_age=int(speaker_age_val) if pd.notna(speaker_age_val) else None,  # pyrefly: ignore[bad-argument-type]
        speaker_gender=record.get("gender"),
        text=record.get("text"),
        waveform_start_second=0.0,
        waveform_end_second=len(waveform) / sr if sr > 0 else 0.0,
    )
    return types.Sound(waveform=waveform, context=context)  # pyrefly: ignore[bad-argument-type]

  def _get_task_path(self, task_name: str) -> str:
    """Returns the path to the task file for the given task name.

    Args:
      task_name: The name or wildcard pattern of the task file (e.g.,
        "utts_en_us_clean" or "utts_en_us_*"). Supports wildcards to match
        multiple environment files across a locale. Parquet format is preferred;
        JSONL format is deprecated and will be removed in a future release.

    Returns:
      The path to the task file.

    Raises:
      ValueError: If `self.base_path` is None.
      FileNotFoundError: If the task file does not exist.
    """
    if self.base_path is None:
      raise ValueError("base_path must be provided to read local task files.")
    full_path_prefix = os.path.join(self.base_path, task_name)
    target_dir = os.path.dirname(full_path_prefix)
    file_pattern = os.path.basename(task_name)
    base_target = epath.Path(target_dir)

    parquet_paths = base_target.glob(f"{file_pattern}.parquet")
    if list(parquet_paths):
      return f"{full_path_prefix}.parquet"

    jsonl_paths = base_target.glob(f"{file_pattern}.jsonl")
    if list(jsonl_paths):
      return f"{full_path_prefix}.jsonl"

    raise FileNotFoundError(
        f"Task file not found for task '{task_name}' in {self.base_path}. "
        "Tried .parquet and .jsonl"
    )

  def _list_hf_files_locked(self) -> list[str]:
    if self._hf_files_cache is None:
      self._hf_files_cache = utils.list_hf_files(self.repo_id)
    return self._hf_files_cache

  def _list_hf_files(self) -> list[str]:
    with self._init_lock:
      return self._list_hf_files_locked()

  def _get_streaming_task_files(self, task_name: str) -> tuple[list[str], bool]:
    """Returns matching Hugging Face task files and whether they are Parquet."""
    all_files = self._list_hf_files()
    parquet_files = _match_hf_files(all_files, f"{task_name}.parquet")
    if parquet_files:
      return parquet_files, True
    jsonl_files = _match_hf_files(all_files, f"{task_name}.jsonl")
    if jsonl_files:
      return jsonl_files, False
    raise FileNotFoundError(
        f"Task file not found for task '{task_name}' in {self.repo_id}. "
        "Tried .parquet and .jsonl"
    )

  def get_parquet_version(
      self, file_path: epath.Path
  ) -> version.Version | None:
    with file_path.open("rb") as parquet_f:
      schema = pq.read_schema(parquet_f)
    return _parquet_version_from_schema(schema)

  def _read_task_parquet(
      self, parquet_f: BinaryIO, svq_version: version.Version
  ) -> pd.DataFrame:
    """Validates schema version and reads metadata from a Parquet file."""
    pf = pq.ParquetFile(parquet_f, pre_buffer=True)
    parquet_version = _parquet_version_from_schema(pf.schema_arrow)
    if parquet_version is None or parquet_version < svq_version:
      raise ValueError(
          f"Parquet files with version < {svq_version} are not supported."
      )
    # Audio is loaded on demand by `get_sound`.
    cols = [name for name in pf.schema_arrow.names if name != "waveform"]
    return pf.read(columns=cols).to_pandas()

  def _resolve_task_files(self, task_name: str) -> tuple[list[str], bool]:
    """Resolves matching task files and whether they are Parquet."""
    if self.streaming:
      return self._get_streaming_task_files(task_name)
    path = self._get_task_path(task_name)
    matched_files = [
        str(f)
        for f in sorted(
            epath.Path(os.path.dirname(path)).glob(os.path.basename(path))
        )
    ]
    if not matched_files:
      raise FileNotFoundError(f"No files matched '{path}'")
    return matched_files, path.endswith(".parquet")

  def get_task_data(
      self,
      task_name: str | None = None,
      dtype: Mapping[str, Any] | None = None,
      size: str | None = None,
  ) -> pd.DataFrame:
    """Loads the task data for the given task name.

    Args:
      task_name: The name or wildcard pattern of the task file (e.g.,
        "span_retrieval_cross_lang" or "utts_en_us_*"). Parquet format is
        preferred; JSONL format is deprecated and will be removed in a future
        release.
      dtype: The dtype for the columns (deprecated, only used for JSONL format).
      size: Optional size split name (`'debug'` or `'compact'`) to filter rows
        by. `None` disables size filtering.

    Returns:
      A pandas DataFrame containing the task data.

    Raises:
      FileNotFoundError: If the task file does not exist.
      ValueError: If `size` is unknown or required `SIZE_ID_COLUMNS` are missing
        or all-null.
    """
    if task_name is None:
      raise ValueError(
          "task_name must be provided for SimpleVoiceQuestionsDataset."
      )
    if size is not None:
      get_size_filter(size)
    matched_files, is_parquet = self._resolve_task_files(task_name)

    dfs = []
    if is_parquet:
      svq_version = version.parse(self.metadata.version)
      for f in matched_files:
        with _open_binary_file(f, self.streaming, self.repo_id) as parquet_f:
          dfs.append(self._read_task_parquet(parquet_f, svq_version))
    else:
      logging.warning(
          "Reading task data from JSONL is deprecated and will be removed in a"
          " future release. Please use Parquet format instead."
      )
      for f in matched_files:
        with _open_binary_file(f, self.streaming, self.repo_id) as jsonl_f:
          dfs.append(pd.read_json(jsonl_f, lines=True, dtype=dtype))  # pyrefly: ignore[no-matching-overload]
    df = pd.concat(dfs, ignore_index=True) if len(dfs) > 1 else dfs[0]
    if size is not None:
      df = filter_df_by_size(df, size)
    return df  # pyrefly: ignore[bad-return]

  def get_task_data_beam(
      self,
      task_name: str,
      columns: Collection[str] | None = None,
      size: str | None = None,
  ) -> beam.PTransform:
    """Loads the task data with audio for the given task name with beam.

    Args:
      task_name: The name or wildcard pattern of the task file.
      columns: Optional column names to project when reading Parquet task files;
        `_SOUND_COLUMNS` (and `SIZE_ID_COLUMNS` when `size` is set) are always
        retained.
      size: Optional size split name (`'debug'` or `'compact'`) to filter
        records by before decoding audio. `None` disables size filtering.

    Returns:
      A Beam PTransform yielding task records with `"sound"` populated.

    Raises:
      ValueError: If `size` is not a supported SVQ size split.
    """
    matched_files, _ = self._resolve_task_files(task_name)
    return ReadTaskData(
        self.base_path,
        None,
        matched_files,
        columns=columns,
        streaming=self.streaming,
        repo_id=self.repo_id,
        size=size,
    )

  def get_task_sounds_beam(
      self,
      task_name: str | None = None,
      locale: str | None = None,
      size: str | None = None,
  ) -> beam.PTransform:
    """Loads the task sounds with audio for the given task name with beam.

    Args:
      task_name: The name or wildcard pattern of the task file.
      locale: Optional locale tag (e.g., `'en_us'`) to filter sounds by.
      size: Optional size split name (`'debug'` or `'compact'`) to filter
        records by before decoding audio. `None` disables size filtering.

    Returns:
      A Beam PTransform yielding `types.Sound` objects.

    Raises:
      ValueError: If `task_name` is `None` or `size` is not a supported SVQ size
        split.
    """
    if task_name is None:
      raise ValueError(
          "task_name must be provided for SimpleVoiceQuestionsDataset."
      )
    transform = self.get_task_data_beam(
        task_name, columns=_SOUND_COLUMNS, size=size
    ) | "TakeSound" >> beam.Map(
        lambda x: x["sound"]
    )

    if locale:
      transform = transform | f"FilterSoundsByLocale_{locale}" >> beam.Filter(
          lambda x: x.context.language == locale
      )

    return transform


# Matches either:
# 1) Start of string: (?:^)
# 2) A delimiter (- or _) following alphanumeric/prefix characters:
#    (?<=[a-zA-Z0-9_])[-_]
# followed by an optional minus sign and a large run of digits
#    (default >= 6 digits):
_PASSAGE_ID_PATTERN = re.compile(r"(?:^|(?<=[a-zA-Z0-9_])[-_])(-?\d{6,})")


def parse_passage_id(passage_id: str, min_digits: int = 6) -> int:
  """Extracts the large signed integer ID from a passage ID string.

  Handles:
    - Positive IDs with prefixes (e.g. "korean-7766157635581715307-8")
    - Negative IDs with prefixes (e.g. "arabic--3663137242854443418-hardneg-0")
    - Standalone positive/negative IDs (e.g. "-7615928064691233550",
    "8484105171262018122")
    - Trailing suffixes (e.g. "-hardneg", "-hardneg-2", "-unanswerable")

  Args:
    passage_id: The input ID string.
    min_digits: Minimum digits required to distinguish the ID from small suffix
      numbers like `-8` or `-2` (default is 6; SVQ IDs are typically 18-19
      digits).

  Returns:
    The integer value of the large ID.

  Raises:
    ValueError: If no large ID number is found in `passage_id`.
  """
  clean_str = passage_id.strip("'\"“” \t\n")
  pattern = (
      _PASSAGE_ID_PATTERN
      if min_digits == 6
      else re.compile(rf"(?:^|(?<=[a-zA-Z0-9_])[-_])(-?\d{{{min_digits},}})")
  )
  match = pattern.search(clean_str)
  if not match:
    raise ValueError(f"No large ID number found in: {passage_id!r}")
  return int(match.group(1))


def is_member_of_debug(passage_id: str) -> bool:
  _debug_ids: frozenset[str] = frozenset([
      "1023841985531689286",  # english
      "6264265882157989975",  # finnish
  ])
  return str(parse_passage_id(passage_id)) in _debug_ids


def is_member_of_compact(passage_id: str) -> bool:
  digest = hashlib.sha256(
      str(parse_passage_id(passage_id)).encode("utf-8")
  ).digest()
  fp64 = int.from_bytes(digest[:8], byteorder="little")
  return fp64 % 10 == 0


_SIZE_FILTERS: Mapping[str, Callable[[str], bool]] = {
    "debug": is_member_of_debug,
    "compact": is_member_of_compact,
}
