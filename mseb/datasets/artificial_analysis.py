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

"""Artificial Analysis cleaned ASR test sets for MSEB.

Artificial Analysis (https://artificialanalysis.ai/speech-to-text) publishes
manually cleaned reference transcripts for popular English ASR test sets, e.g.
`ArtificialAnalysis/VoxPopuli-Cleaned-AA` on Hugging Face. Each dataset is a
repository (or local directory) with

  <name>_v1.jsonl   # one JSON object per utterance
  audio/<file>      # WAV (or MP3) audio referenced from the manifest
  README.md

where every manifest row contains at least `id`, `duration`, `transcript`,
`language` and `file_name` (relative to `audio/`).
"""

from collections.abc import Mapping
import ntpath
import os
import pathlib
import posixpath
import types as py_types
from typing import Any

from etils import epath
from huggingface_hub import hf_hub_download
from mseb import dataset as dataset_lib
from mseb import types
from mseb import utils
from mseb.datasets import base
import pandas as pd

DEFAULT_BASE_PATH: str | None = None
_REMOTE_PATH_PREFIXES = ()

# All Artificial Analysis cleaned test sets are English.
_LANGUAGE = 'en_us'

EARNINGS22_CLEANED_AA = 'earnings22_cleaned_aa'
EARNINGS22_CLEANED_AA_CHUNKED = 'earnings22_cleaned_aa_chunked'
VOXPOPULI_CLEANED_AA = 'voxpopuli_cleaned_aa'

_REPO_IDS: Mapping[str, str] = py_types.MappingProxyType({
    EARNINGS22_CLEANED_AA: 'ArtificialAnalysis/Earnings22-Cleaned-AA',
    EARNINGS22_CLEANED_AA_CHUNKED: (
        'ArtificialAnalysis/Earnings22-Cleaned-AA-chunked'
    ),
    VOXPOPULI_CLEANED_AA: 'ArtificialAnalysis/VoxPopuli-Cleaned-AA',
})

_HOMEPAGES: Mapping[str, str] = py_types.MappingProxyType({
    name: f'https://huggingface.co/datasets/{repo_id}'
    for name, repo_id in _REPO_IDS.items()
})

_DESCRIPTIONS: Mapping[str, str] = py_types.MappingProxyType({
    EARNINGS22_CLEANED_AA: (
        'English Earnings-22 long-form test set with reference transcripts'
        ' manually cleaned by Artificial Analysis for the AA-WER v2 benchmark.'
    ),
    EARNINGS22_CLEANED_AA_CHUNKED: (
        'Chunked English Earnings-22 test set with parent reference'
        ' transcripts manually cleaned by Artificial Analysis for the AA-WER'
        ' v2 benchmark.'
    ),
    VOXPOPULI_CLEANED_AA: (
        'English VoxPopuli test set with reference transcripts manually'
        ' cleaned by Artificial Analysis for the AA-WER v2 benchmark.'
    ),
})


def _is_remote_path(path: str) -> bool:
  return '://' in path or any(
      path.startswith(prefix) for prefix in _REMOTE_PATH_PREFIXES
  )


def _check_local_audio_containment(base_path: str, candidate: str) -> None:
  """Ensures a local POSIX `candidate` stays within `base_path/audio/`."""
  if _is_remote_path(base_path):
    return
  audio_root = pathlib.Path(os.path.join(base_path, 'audio')).resolve()
  try:
    resolved_target = pathlib.Path(candidate).resolve()
  except (OSError, RuntimeError) as err:
    raise ValueError(
        f'Resolved audio path {candidate!r} escapes audio directory'
        f' {str(audio_root)!r}.'
    ) from err
  if (
      not resolved_target.is_relative_to(audio_root)
      or resolved_target == audio_root
  ):
    raise ValueError(
        f'Resolved audio path {candidate!r} escapes audio directory'
        f' {str(audio_root)!r}.'
    )


def _validate_relative_audio_filename(file_name: Any) -> str:
  """Validates that `file_name` stays within the dataset `audio/` directory."""
  if (
      not isinstance(file_name, str)
      or not file_name
      or '\x00' in file_name
      or '\\' in file_name
      or ntpath.splitdrive(file_name)[0]
  ):
    raise ValueError(f'Invalid relative audio file_name: {file_name!r}.')
  normalized = posixpath.normpath(file_name)
  if (
      os.path.isabs(file_name)
      or posixpath.isabs(file_name)
      or normalized in ('.', '..')
      or normalized.startswith('../')
  ):
    raise ValueError(f'Invalid relative audio file_name: {file_name!r}.')
  return normalized


class ArtificialAnalysisDataset(base.MsebDataset):
  """Artificial Analysis cleaned ASR test set read from a JSONL manifest."""

  beam_load_threads = 16

  def __init__(
      self,
      name: str = VOXPOPULI_CLEANED_AA,
      base_path: str | None = None,
      split: str = 'test',
      target_sample_rate: int | None = None,
      streaming: bool = False,
  ):
    """Initializes the dataset.

    Args:
      name: Dataset name, e.g. `voxpopuli_cleaned_aa`. Determines the default
        subdirectory under `DEFAULT_BASE_PATH`, the Hugging Face repository ID,
        and the manifest file name `<name>_v1.jsonl`.
      base_path: Directory containing the manifest and the `audio/`
        subdirectory. Must be `None` when `streaming` is True. When `streaming`
        is False and `base_path` is None, resolves `--dataset_basepath`, then
        `DEFAULT_BASE_PATH/<name>` if configured, or falls back to lazy
        downloads from Hugging Face Hub (`self.streaming = True`).
      split: The dataset split. Only `test` exists upstream; the value is only
        propagated to the task data.
      target_sample_rate: If set, audio is resampled to this rate.
      streaming: If True, ignores `--dataset_basepath` and `DEFAULT_BASE_PATH`
        and fetches manifest and requested audio files lazily from Hugging Face
        Hub.

    Raises:
      ValueError: If both `base_path` and `streaming=True` are passed, or if
        `base_path` / `--dataset_basepath` is an empty string.
    """
    if streaming and base_path is not None:
      raise ValueError('Cannot specify both base_path and streaming=True.')
    if streaming:
      resolved_base_path: str | None = None
    else:
      default_dataset_path = (
          os.path.join(DEFAULT_BASE_PATH, name)
          if DEFAULT_BASE_PATH is not None
          else None
      )
      try:
        resolved_base_path = dataset_lib.get_base_path(
            base_path, default_basepath=default_dataset_path
        )
      except ValueError:
        resolved_base_path = None
      if resolved_base_path is not None and not resolved_base_path:
        raise ValueError('base_path must be a non-empty path or None.')
    super().__init__(base_path=resolved_base_path, split=split)
    self.base_path: str | None = resolved_base_path
    self.name = name
    self.target_sample_rate = target_sample_rate
    self.streaming = resolved_base_path is None
    if self.streaming:
      # Avoid bursty concurrent unauthenticated Hub requests on cold caches.
      self.beam_load_threads = 1
    self._task_data: pd.DataFrame | None = None
    self._parent_task_data: pd.DataFrame | None = None

  def __getstate__(self) -> dict[str, Any]:
    """Drops cached manifest DataFrames before Beam DoFn serialization."""
    state = self.__dict__.copy()
    state['_task_data'] = None
    state['_parent_task_data'] = None
    return state

  @property
  def _parent_name(self) -> str:
    return self.name.removesuffix('_chunked')

  @property
  def manifest_path(self) -> str | None:
    """Path to the local JSONL manifest, or None when streaming from HF Hub."""
    if self.base_path is None:
      return None
    return os.path.join(self.base_path, f'{self.name}_v1.jsonl')

  @property
  def parent_manifest_path(self) -> str | None:
    """Path to the local parent manifest, or None when streaming from HF Hub."""
    if self.base_path is None:
      return None
    return os.path.join(self.base_path, f'{self._parent_name}_v1.jsonl')

  @property
  def metadata(self) -> types.DatasetMetadata:
    return types.DatasetMetadata(
        name=self.name,
        description=_DESCRIPTIONS.get(
            self.name, 'Artificial Analysis cleaned ASR test set.'
        ),
        homepage=_HOMEPAGES.get(self.name, 'https://artificialanalysis.ai'),
        version='1.0',
        license='Apache-2.0',
        mseb_tasks=['asr'],
    )

  def __len__(self) -> int:
    return len(self.get_task_data())

  def _download_from_hf(
      self, filename: str, dataset_name: str | None = None
  ) -> str:
    """Downloads a single file from the dataset's Hugging Face Hub repo."""
    target_name = self.name if dataset_name is None else dataset_name
    repo_id = _REPO_IDS.get(target_name)
    if repo_id is None:
      raise ValueError(
          f'Unknown Artificial Analysis dataset {target_name!r}; pass'
          ' base_path to load a local dataset.'
      )
    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type='dataset',
    )

  def _resolve_audio_path(self, file_name: str) -> str:
    """Resolves `file_name` under `audio/`.

    For local `base_path` reads, prefers a sibling `.wav` file over `.mp3` when
    present. When streaming from Hugging Face Hub (`base_path is None`), returns
    the relative POSIX path `audio/<file_name>` without probing for `.wav`.

    Args:
      file_name: Audio filename relative to the dataset's `audio/` directory.

    Returns:
      Resolved local audio path or relative POSIX Hub path.
    """
    safe_name = _validate_relative_audio_filename(file_name)
    if self.base_path is None:
      return posixpath.join('audio', safe_name)
    path = os.path.join(self.base_path, 'audio', safe_name)
    root, ext = os.path.splitext(path)
    if ext.lower() == '.mp3':
      wav_path = f'{root}.wav'
      if epath.Path(wav_path).exists():
        _check_local_audio_containment(self.base_path, wav_path)
        return wav_path
    _check_local_audio_containment(self.base_path, path)
    return path

  def get_task_data(
      self,
      task_name: str | None = None,
      dtype: Mapping[str, Any] | None = None,
  ) -> pd.DataFrame:
    """Returns the manifest as a DataFrame with an added `path` column.

    Currently ignores task_name and dtype.

    Args:
      task_name: The name of the task. If None, returns the entire dataset.
      dtype: The data types of the columns.

    Raises:
      FileNotFoundError: If a local `base_path` is set and the manifest file
        does not exist.
    """
    del task_name, dtype
    if self._task_data is not None:
      return self._task_data

    if self.manifest_path is not None:
      if not epath.Path(self.manifest_path).exists():
        raise FileNotFoundError(f'Manifest not found at {self.manifest_path}.')
      manifest_file = self.manifest_path
    else:
      manifest_file = self._download_from_hf(f'{self.name}_v1.jsonl')
    with epath.Path(manifest_file).open('r') as f:
      df = pd.read_json(f, lines=True, dtype={'id': str, 'parent_id': str})
    df['path'] = [
        self._resolve_audio_path(file_name) for file_name in df['file_name']
    ]
    df['split'] = self.split
    self._task_data = df
    return self._task_data

  def get_parent_task_data(self) -> pd.DataFrame:
    """Returns the parent-utterance manifest as a DataFrame for chunked sets."""
    if self._parent_task_data is not None:
      return self._parent_task_data

    parent_filename = f'{self._parent_name}_v1.jsonl'
    if self.parent_manifest_path is not None:
      parent_path = epath.Path(self.parent_manifest_path)
      if not parent_path.exists():
        parent_repo = _REPO_IDS.get(self._parent_name)
        hint = (
            f' Copy {parent_filename} from {parent_repo} into {self.base_path}.'
            if parent_repo
            else ''
        )
        raise FileNotFoundError(
            f'Parent manifest not found at {self.parent_manifest_path}.{hint}'
        )
      manifest_file = self.parent_manifest_path
    else:
      # Upstream chunked repos do not bundle the parent transcript manifest.
      manifest_file = self._download_from_hf(
          parent_filename, dataset_name=self._parent_name
      )

    with epath.Path(manifest_file).open('r') as f:
      df = pd.read_json(f, lines=True, dtype={'id': str})
    df['split'] = self.split
    self._parent_task_data = df
    return self._parent_task_data

  def get_sound(self, record: dict[str, Any]) -> types.Sound:
    """Reads the audio file for a record and returns it as a Sound."""
    if self.base_path is None:
      safe_name = _validate_relative_audio_filename(record['file_name'])
      audio_path = self._download_from_hf(posixpath.join('audio', safe_name))
    else:
      audio_path = self._resolve_audio_path(record['file_name'])
    waveform, sample_rate = utils.read_audio(
        audio_path, target_sr=self.target_sample_rate
    )
    context = types.SoundContextParams(
        id=record['id'],
        sample_rate=sample_rate,
        length=len(waveform),
        language=_LANGUAGE,
        text=record.get('transcript'),
        waveform_start_second=0.0,
        waveform_end_second=len(waveform) / sample_rate,
    )
    return types.Sound(waveform=waveform, context=context)
