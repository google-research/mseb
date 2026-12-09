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

"""Fleurs speech transcription tasks.

Limitation for tonal Latin orthographies (`ig_ng`, `yo_ng`):
`FleursSpeechTranscription` delegates scoring to `TranscriptionEvaluator`, which
dispatches non-English locales to Whisper's `BasicTextNormalizer`. Because
`BasicTextNormalizer.remove_symbols` replaces every Unicode category `M`
combining mark (such as `U+0300`/`U+0301` on `ọ`/`ẹ` with no precomposed NFKC
form) with `' '`, mid-word tonal combining marks can split a word into multiple
tokens when computing `WER`.
"""

from collections.abc import Iterable

import apache_beam as beam
from mseb import types
from mseb.datasets import fleurs
from mseb.evaluators import transcription_evaluator
from mseb.tasks import transcription

_CER_LOCALES = frozenset({'cmn_hans_cn', 'ja_jp', 'ko_kr'})


def get_metadata(name: str, locale: str) -> types.TaskMetadata:
  """Builds MSEB TaskMetadata for a FLEURS speech transcription task.

  Args:
    name: Registered task class name (e.g. `FleursEnUsSpeechTranscription`).
    locale: FLEURS locale identifier (e.g. `en_us` or `cmn_hans_cn`).

  Returns:
    A populated `types.TaskMetadata` including `WER`, `SER`, and (for CJK
    locales) `CER`.
  """
  scores = [transcription_evaluator.wer(), transcription_evaluator.ser()]
  if locale in _CER_LOCALES:
    scores.append(transcription_evaluator.cer())

  return types.TaskMetadata(
      name=name,
      description='Fleurs speech transcription task.',
      reference='https://arxiv.org/abs/2205.12446',
      documentation_file=(
          'https://github.com/google-research/mseb/blob/main/docs/type_transcription.md'
      ),
      dataset_documentation_file=(
          'https://huggingface.co/datasets/google/fleurs'
      ),
      type='SpeechTranscription',
      category='speech',
      main_score='WER',
      revision='1.0.0',
      dataset=types.Dataset(
          name='Fleurs',
          path='https://huggingface.co/datasets/google/fleurs',
          revision='2.0.0',
      ),
      scores=scores,
      eval_splits=['test'],
      eval_langs=[locale],
      domains=['speech'],
      task_subtypes=['transcription'],
  )


class FleursSpeechTranscription(transcription.TranscriptionTask):
  """Fleurs speech transcription task.

  This should typically not be instantiated directly. Instead, use one of the
  subclasses, e.g. FleursArEgSpeechTranscription.
  """

  def __init__(
      self,
      base_path: str | None = None,
      streaming: bool = False,
  ):
    """Initializes the task.

    Args:
      base_path: Local FLEURS dataset path. Defaults to `--dataset_basepath`,
        then the built-in default (or Hugging Face Hub when unconfigured).
      streaming: If True, downloads and caches Parquet shards from Hugging Face
        Hub, ignoring `--dataset_basepath` and any built-in default.

    Raises:
      ValueError: If metadata is not initialized, if both `base_path` and
        `streaming=True` are passed, or if `base_path` is an empty string.
    """
    super().__init__()
    if self.metadata is None:
      raise ValueError('Metadata is not initialized.')
    fleurs.validate_base_path_and_streaming(base_path, streaming)
    self._base_path = base_path
    self._streaming = streaming
    self._dataset: fleurs.FleursDataset | None = None
    self._locale = self.metadata.eval_langs[0]

  def __init_subclass__(cls, locale: str, **kwargs):
    # This allows subclasses to automatically inherit the correct name and
    # locale in their metadata, reducing boilerplate.
    super().__init_subclass__(**kwargs)
    cls.metadata = get_metadata(cls.__name__, locale)

  def _get_dataset(self) -> fleurs.FleursDataset:
    if self._dataset is None:
      self._dataset = fleurs.FleursDataset(
          locale=self._locale,
          split='test',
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
      for example in dataset.get_task_data().to_dict('records'):
        yield dataset.get_sound(example)
    finally:
      dataset.close()

  def multimodal_inputs_beam(self) -> beam.PTransform:
    return self._get_dataset().get_task_sounds_beam()

  def examples(
      self, sub_task: str
  ) -> Iterable[transcription_evaluator.TranscriptTruth]:
    del sub_task
    dataset = self._get_dataset()
    for record in dataset.get_task_data().to_dict('records'):
      yield transcription_evaluator.TranscriptTruth(
          sound_id=record['id'],
          text=record['text'],
          language=record['language'],
      )


class FleursAfZaSpeechTranscription(FleursSpeechTranscription, locale='af_za'):
  pass


class FleursAmEtSpeechTranscription(FleursSpeechTranscription, locale='am_et'):
  pass


class FleursArEgSpeechTranscription(FleursSpeechTranscription, locale='ar_eg'):
  pass


class FleursCmnHansCnSpeechTranscription(
    FleursSpeechTranscription, locale='cmn_hans_cn'
):
  pass


class FleursDeDeSpeechTranscription(FleursSpeechTranscription, locale='de_de'):
  pass


class FleursEnUsSpeechTranscription(FleursSpeechTranscription, locale='en_us'):
  pass


class FleursEs419SpeechTranscription(
    FleursSpeechTranscription, locale='es_419'
):
  pass


class FleursFrFrSpeechTranscription(FleursSpeechTranscription, locale='fr_fr'):
  pass


class FleursHaNgSpeechTranscription(FleursSpeechTranscription, locale='ha_ng'):
  pass


class FleursHiInSpeechTranscription(FleursSpeechTranscription, locale='hi_in'):
  pass


class FleursIgNgSpeechTranscription(FleursSpeechTranscription, locale='ig_ng'):
  pass


class FleursItItSpeechTranscription(FleursSpeechTranscription, locale='it_it'):
  pass


class FleursJaJpSpeechTranscription(FleursSpeechTranscription, locale='ja_jp'):
  pass


class FleursKoKrSpeechTranscription(FleursSpeechTranscription, locale='ko_kr'):
  pass


class FleursOmEtSpeechTranscription(FleursSpeechTranscription, locale='om_et'):
  pass


class FleursPtBrSpeechTranscription(FleursSpeechTranscription, locale='pt_br'):
  pass


class FleursRuRuSpeechTranscription(FleursSpeechTranscription, locale='ru_ru'):
  pass


class FleursSoSoSpeechTranscription(FleursSpeechTranscription, locale='so_so'):
  pass


class FleursSwKeSpeechTranscription(FleursSpeechTranscription, locale='sw_ke'):
  pass


class FleursYoNgSpeechTranscription(FleursSpeechTranscription, locale='yo_ng'):
  pass


class FleursZuZaSpeechTranscription(FleursSpeechTranscription, locale='zu_za'):
  pass
