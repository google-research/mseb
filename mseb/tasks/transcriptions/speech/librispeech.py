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

"""LibriSpeech speech transcription tasks."""

from collections.abc import Iterable

import apache_beam as beam
from mseb import types
from mseb.datasets import librispeech
from mseb.evaluators import transcription_evaluator

from mseb.tasks import transcription

TranscriptionTask = transcription.TranscriptionTask
TranscriptTruth = transcription_evaluator.TranscriptTruth


def get_metadata(name: str, split: str) -> types.TaskMetadata:
  """Returns `TaskMetadata` for a LibriSpeech split task."""
  return types.TaskMetadata(
      name=name,
      description=f'LibriSpeech ({split}) speech transcription task.',
      reference='https://www.openslr.org/12',
      documentation_file=(
          'https://github.com/google-research/mseb/blob/main/docs/type_transcription.md'
      ),
      dataset_documentation_file=(
          'https://huggingface.co/datasets/openslr/librispeech_asr'
      ),
      type='SpeechTranscription',
      category='speech',
      main_score='WER',
      revision='1.0.0',
      dataset=types.Dataset(
          name='LibriSpeech',
          path='https://huggingface.co/datasets/openslr/librispeech_asr',
          revision='2.1.1',
      ),
      scores=[
          transcription_evaluator.wer(),
          transcription_evaluator.ser(),
      ],
      eval_splits=[split],
      eval_langs=['en-US'],
      domains=['speech', 'audiobook'],
      task_subtypes=['transcription'],
  )


class LibriSpeechSpeechTranscription(TranscriptionTask):
  """Base class for LibriSpeech speech transcription tasks.

  This should typically not be instantiated directly. Instead, use one of the
  split subclasses, e.g. `LibriSpeechTestCleanSpeechTranscription` or
  `LibriSpeechTestOtherSpeechTranscription`.
  """

  split: str

  def __init__(
      self,
      base_path: str | None = None,
      streaming: bool = False,
  ):
    """Initializes the task.

    Args:
      base_path: Local LibriSpeech dataset path. Defaults to
        `--dataset_basepath`, then the built-in default (or Hugging Face Hub
        when unconfigured).
      streaming: If True, downloads and caches Parquet shards from Hugging Face
        Hub, ignoring `--dataset_basepath` and any built-in default.

    Raises:
      ValueError: If metadata is not initialized, if both `base_path` and
        `streaming=True` are passed, or if `base_path` is an empty string.
    """
    super().__init__()
    if self.metadata is None:
      raise ValueError('Metadata is not initialized.')
    librispeech.validate_base_path_and_streaming(base_path, streaming)
    self._base_path = base_path
    self._streaming = streaming
    self._dataset: librispeech.LibriSpeechDataset | None = None

  def __init_subclass__(cls, split: str | None = None, **kwargs):
    super().__init_subclass__(**kwargs)
    if split is not None:
      cls.split = split
      cls.metadata = get_metadata(cls.__name__, split)

  def _get_dataset(self) -> librispeech.LibriSpeechDataset:
    if self._dataset is None:
      self._dataset = librispeech.LibriSpeechDataset(
          split=self.split,
          base_path=self._base_path,
          streaming=self._streaming,
      )
    return self._dataset

  @property
  def sub_tasks(self) -> list[str]:
    return ['speech_transcription']

  def close(self) -> None:
    """Releases buffered audio and cached reader handles on the dataset."""
    if self._dataset is not None:
      self._dataset.close()

  def multimodal_inputs(self) -> Iterable[types.Sound]:
    dataset = self._get_dataset()
    try:
      for record in dataset.get_task_data().to_dict('records'):
        yield dataset.get_sound(record)
    finally:
      dataset.close()

  def multimodal_inputs_beam(self) -> beam.PTransform:
    return self._get_dataset().get_task_sounds_beam()

  def examples(self, sub_task: str) -> Iterable[TranscriptTruth]:
    if sub_task != 'speech_transcription':
      raise ValueError(
          f'Unknown sub_task: {sub_task!r}. Expected "speech_transcription".'
      )
    dataset = self._get_dataset()
    for record in dataset.get_task_data().to_dict('records'):
      yield TranscriptTruth(
          sound_id=record['id'],
          text=record['text'],
          language=record['language'],
      )


class LibriSpeechDevCleanSpeechTranscription(
    LibriSpeechSpeechTranscription, split='dev_clean'
):
  pass


class LibriSpeechDevOtherSpeechTranscription(
    LibriSpeechSpeechTranscription, split='dev_other'
):
  pass


class LibriSpeechTestCleanSpeechTranscription(
    LibriSpeechSpeechTranscription, split='test_clean'
):
  pass


class LibriSpeechTestOtherSpeechTranscription(
    LibriSpeechSpeechTranscription, split='test_other'
):
  pass
