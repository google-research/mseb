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

"""FSD50K dataset."""

from collections.abc import Callable, Mapping
import os
from typing import Any
import urllib.request

from absl import logging
from etils import epath
from mseb import dataset
from mseb import types
from mseb import utils
from mseb.datasets import base
import pandas as pd
from pyarrow import parquet as pq

_PARQUET_BATCH_SIZE = 1024
# Read Parquet column chunks in blocks of this size instead of all at once.
# Each read from remote storage has a high fixed cost, so smaller blocks are
# slower.
# In measurements, 1 GiB blocks were slower, too.
_PARQUET_BUFFER_SIZE = 256 * 1024 * 1024

# Single source of truth for the FSD50K dataset versions/revisions (referenced
# by task metadata `types.Dataset.revision`).
FULL_VERSION = '1.0.0'
COMMERCIAL_VERSION = '2.0.0'

# Parquet schema metadata marker written onto pre-filtered commercial-only
# Parquet caches so full and commercial tasks never silently load the wrong
# dataset.
COMMERCIAL_ONLY_PARQUET_METADATA_KEY = b'mseb_commercial_only'
COMMERCIAL_ONLY_PARQUET_METADATA_VALUE = b'true'

DEFAULT_BASE_PATH = None
DEFAULT_COMMERCIAL_BASE_PATH = None


class FSD50KDataset(base.MsebDataset):
  """FSD50K dataset loader that works with the Hugging Face repository."""

  _DEFAULT_BASE_PATH = DEFAULT_BASE_PATH
  _VERSION = FULL_VERSION
  _CLIP_LICENSE = 'per-clip Creative Commons licenses'
  _REQUIRE_COMMERCIAL_MARKER = False

  def __init__(
      self,
      split: str,
      base_path: str | None = None,
      repo_id: str = 'Fhrozen/FSD50k',
      streaming: bool = False,
      filter_fn: Callable[[Any], bool] | None = None,
  ):
    """Initializes the FSD50K dataset.

    Args:
      split: Dataset split ('validation' or 'test').
      base_path: Root directory containing the dataset files or cache. If None,
        falls back to `--dataset_basepath`, then a built-in default if one is
        configured.
      repo_id: Hugging Face repository ID.
      streaming: Whether to stream data from Hugging Face.
      filter_fn: Optional predicate over `fname` to filter loaded examples.
    """
    if split not in ['validation', 'test']:
      raise ValueError(f'Split must be validation or test, but got {split}.')

    super().__init__(base_path=base_path, split=split)
    self.base_path = dataset.get_base_path(
        self.base_path, default_basepath=self._DEFAULT_BASE_PATH
    )
    self._clip_dir = 'eval' if split == 'test' else 'dev'
    self.repo_id = repo_id
    self.streaming = streaming
    # If set, only the examples whose `fname` satisfies `filter_fn` are loaded.
    # `fname` is passed as stored, which is an `int` for the FSD50K metadata.
    self._filter_fn = filter_fn

    self._data = self._load_metadata()
    if self._filter_fn is not None and self._data.empty:
      logging.warning(
          'No FSD50K %s examples remain after filtering.',
          self.split,
      )
    self._load_vocabulary()

  def __len__(self) -> int:
    return len(self._data)

  @property
  def metadata(self) -> types.DatasetMetadata:
    return types.DatasetMetadata(
        name='FSD50K',
        description=(
            'FSD50K is an open dataset of 51,197 human-labeled sound events '
            'from Freesound, annotated with 200 classes from the AudioSet '
            'Ontology.'
        ),
        homepage='https://huggingface.co/datasets/Fhrozen/FSD50k',
        version=self._VERSION,
        license=f'CC BY 4.0 (dataset and annotations); {self._CLIP_LICENSE}',
        mseb_tasks=['classification', 'clustering', 'retrieval'],
        citation="""
@article{fonseca2022fsd50k,
  author    = {Eduardo Fonseca and Xavier Favory and Jordi Pons and Frederic Font and Xavier Serra},
  title     = {{FSD50K}: an Open Dataset of Human-Labeled Sound Events},
  journal   = {IEEE/ACM Transactions on Audio, Speech, and Language Processing},
  volume    = {30},
  pages     = {829--852},
  year      = {2021},
  doi       = {10.1109/TASLP.2022.3149014}
}
""",
    )

  @property
  def class_labels(self) -> list[str]:
    return self._class_labels

  def _path(self, *args):
    return os.path.join(self.base_path, *args)  # pyrefly: ignore[no-matching-overload]

  def _hf_path(self, *parts):
    """Constructs a URL for a file in the Hugging Face repository."""
    return f"https://huggingface.co/datasets/{self.repo_id}/resolve/main/{'/'.join(parts)}"

  def get_task_data(
      self, task_name: str | None = None, dtype: Mapping[str, Any] | None = None
  ) -> pd.DataFrame:
    return self._data

  @classmethod
  def load_class_labels(
      cls,
      base_path: str | None = None,
      repo_id: str = 'Fhrozen/FSD50k',
      streaming: bool = False,
  ) -> list[str]:
    """Loads FSD50K class labels directly from vocabulary.csv."""
    if streaming:
      vocab_path = (
          f'https://huggingface.co/datasets/{repo_id}/resolve/main/'
          'labels/vocabulary.csv'
      )
      vocab_df = pd.read_csv(
          vocab_path, header=None, names=['index', 'display_name', 'mid']
      )
    else:
      resolved_base_path = dataset.get_base_path(
          base_path, default_basepath=cls._DEFAULT_BASE_PATH
      )
      vocab_path = os.path.join(resolved_base_path, 'labels', 'vocabulary.csv')  # pyrefly: ignore[no-matching-overload]
      if not epath.Path(vocab_path).exists():
        raise FileNotFoundError(f'Vocabulary file not found at {vocab_path}.')
      with epath.Path(vocab_path).open('r') as f:
        vocab_df = pd.read_csv(
            f, header=None, names=['index', 'display_name', 'mid']
        )
    return vocab_df['display_name'].tolist()

  def _load_vocabulary(self) -> None:
    self._class_labels = self.load_class_labels(
        base_path=self.base_path,
        repo_id=self.repo_id,
        streaming=self.streaming,
    )
    self.label_to_id = {label: i for i, label in enumerate(self._class_labels)}

  def _load_csv(self):
    """Loads the appropriate FSD50K metadata CSV for the configured split.

    This method handles the logic for selecting and processing the correct
    metadata file based on the dataset's split.

    - For the 'test' split, it loads `eval.csv`, which contains only test data.
    - For the 'validation' split, it loads `dev.csv` and then filters it to
      only include rows where the 'split' column is marked as 'val'.

    Returns:
      A pandas DataFrame containing the metadata for the requested split.
    """
    if self.streaming:
      if self.split == 'test':
        csv_path = self._hf_path('labels', 'eval.csv')
        df = pd.read_csv(csv_path)
      elif self.split == 'validation':
        csv_path = self._hf_path('labels', 'dev.csv')
        df = pd.read_csv(csv_path)
        df = df[df['split'] == 'val']
    else:
      if self.split == 'test':
        csv_path = self._path('labels', 'eval.csv')
        with epath.Path(csv_path).open('r') as f:
          df = pd.read_csv(f)
      elif self.split == 'validation':
        csv_path = self._path('labels', 'dev.csv')
        with epath.Path(csv_path).open('r') as f:
          df = pd.read_csv(f)
        df = df[df['split'] == 'val']
      else:
        raise ValueError(f'Unsupported split {self.split} for _load_csv')
    return df  # pyrefly: ignore[unbound-name]

  def _load_metadata(self) -> pd.DataFrame:
    """Loads the dataset metadata, utilizing a parquet cache for speed.

    Checks `COMMERCIAL_ONLY_PARQUET_METADATA_KEY` on Parquet caches so that
    `FSD50KDataset` (full) and `FSD50KCommercialDataset` (commercial-only)
    refuse to silently load each other's caches.

    Returns:
      A pandas DataFrame containing the dataset's metadata.

    Raises:
      FileNotFoundError: If the cache file is missing when using the built-in
        default base path.
      ValueError: If a full dataset loads a commercial-only cache, or a
        commercial dataset loads a cache missing the commercial-only marker.
    """
    cache_path = self._path(f'{self.split}.parquet')
    if epath.Path(cache_path).exists():
      logging.info(
          'Loading FSD50K %s split from cache...', self.split
      )
      with epath.Path(cache_path).open('rb') as f:
        parquet_file = pq.ParquetFile(f, buffer_size=_PARQUET_BUFFER_SIZE)
        schema_metadata = parquet_file.schema_arrow.metadata or {}
        is_commercial_cache = (
            schema_metadata.get(COMMERCIAL_ONLY_PARQUET_METADATA_KEY)
            == COMMERCIAL_ONLY_PARQUET_METADATA_VALUE
        )
        if not self._REQUIRE_COMMERCIAL_MARKER and is_commercial_cache:
          raise ValueError(
              f'FSD50K Parquet cache at {cache_path} contains only '
              'commercial-licensed clips and cannot be loaded by FSD50KDataset.'
              ' Point --dataset_basepath to an unfiltered FSD50K directory or'
              ' use FSD50KCommercialDataset.'
          )
        if self._REQUIRE_COMMERCIAL_MARKER and not is_commercial_cache:
          raise ValueError(
              f'FSD50K Parquet cache at {cache_path} is not marked as '
              'commercial-only and cannot be loaded by '
              'FSD50KCommercialDataset. Point --dataset_basepath to the '
              'pre-filtered commercial FSD50K directory.'
          )
        num_matches = None
        if self._filter_fn is not None:
          fnames = parquet_file.read(columns=['fname'])['fname'].to_pylist()
          num_matches = sum(1 for fname in fnames if self._filter_fn(fname))
        dfs = []
        num_rows = 0
        for batch in parquet_file.iter_batches(batch_size=_PARQUET_BATCH_SIZE):
          if self._filter_fn is not None:
            batch = batch.filter(
                [self._filter_fn(fname) for fname in batch['fname'].to_pylist()]
            )
          dfs.append(batch.to_pandas())
          num_rows += batch.num_rows
          if num_rows == num_matches:
            break
        if not dfs:
          return pd.DataFrame()
        return pd.concat(dfs, ignore_index=True)  # pyrefly: ignore[bad-return]
    if self._REQUIRE_COMMERCIAL_MARKER:
      if self.streaming:
        raise ValueError(
            'FSD50KCommercialDataset does not support streaming=True; point'
            ' --dataset_basepath to a pre-filtered commercial Parquet cache.'
        )
      raise FileNotFoundError(
          'FSD50KCommercialDataset requires a pre-filtered commercial Parquet'
          f' cache at {cache_path}.'
      )
    if (
        not self.streaming
        and self.base_path is not None
        and self.base_path == self._DEFAULT_BASE_PATH
    ):
      raise FileNotFoundError(
          f'FSD50K cache file not found at {cache_path} in default base path.'
      )
    logging.info(
        'Cache not found. Processing FSD50K %s split from source...',
        self.split,
    )
    if not self.streaming:
      utils.download_from_hf(self.repo_id, self.base_path)  # pyrefly: ignore[bad-argument-type]
    df = self._load_csv()
    if not self.streaming:
      logging.info(
          'Saving FSD50K %s split to cache at %s', self.split, cache_path
      )
      with epath.Path(cache_path).open('wb') as f:
        df.to_parquet(f, row_group_size=32)
    if self._filter_fn is not None:
      df = df[df['fname'].apply(self._filter_fn)].reset_index(drop=True)
    return df

  def _load_wav_for_row(self, row):
    fname = row['fname']
    if self.streaming:
      clip_url = self._hf_path('clips', self._clip_dir, f'{fname}.wav')

      with urllib.request.urlopen(clip_url) as f:
        clip_bytes = f.read()
    else:
      clip_path = self._path('clips', self._clip_dir, f'{fname}.wav')
      with epath.Path(clip_path).open('rb') as f:
        clip_bytes = f.read()
    waveform, sr = utils.wav_bytes_to_waveform(clip_bytes)
    return waveform, sr

  def get_sound(self, record: dict[str, Any]) -> types.Sound:
    if 'waveform' in record and 'sample_rate' in record:
      waveform, sr = record['waveform'], record['sample_rate']
    else:
      waveform, sr = self._load_wav_for_row(record)
    context = types.SoundContextParams(
        id=str(record['fname']),
        sample_rate=sr,
        length=len(waveform),
        waveform_end_second=len(waveform) / sr if sr > 0 else 0.0,
    )
    return types.Sound(waveform=waveform, context=context)


class FSD50KCommercialDataset(FSD50KDataset):
  """Pre-filtered commercial-licensed FSD50K dataset (`v2.0.0`)."""

  _DEFAULT_BASE_PATH = DEFAULT_COMMERCIAL_BASE_PATH
  _VERSION = COMMERCIAL_VERSION
  _CLIP_LICENSE = (
      'CC0 1.0, CC BY 3.0, and CC BY 4.0 (commercial-use clip subset)'
  )
  _REQUIRE_COMMERCIAL_MARKER = True


def is_member_of_debug(fname: str | int) -> bool:
  """Returns whether the FSD50K file name is in the debug set."""
  debug_ids = frozenset(['37199', '175151', '329838', '1277'])
  return str(fname) in debug_ids


def is_member_of_multilabel_debug(fname: str | int) -> bool:
  """Returns whether the FSD50K file name is in the multi-label debug set.

  Contains 5 commercial-licensed eval clips <= 10s (3 single-label, 2
  multi-label) so tiny CLAP feature extraction stays deterministic.

  Args:
    fname: FSD50K file name or numeric ID.

  Returns:
    Whether ``fname`` is in the multi-label debug set.
  """
  debug_ids = frozenset(['37199', '340355', '417826', '235579', '131199'])
  return str(fname) in debug_ids
