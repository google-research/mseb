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

"""Artificial Analysis speech transcription tasks."""

import collections
from collections.abc import Iterable, Mapping
import functools
import logging

import apache_beam as beam
from mseb import types
from mseb.datasets import artificial_analysis
from mseb.evaluators import transcription_evaluator
from mseb.tasks import transcription

TranscriptionTask = transcription.TranscriptionTask
TranscriptTruth = transcription_evaluator.TranscriptTruth

_DOCUMENTATION_FILE = (
    'https://github.com/google-research/mseb/blob/main/docs/type_transcription.md'
)


class ArtificialAnalysisSpeechTranscription(TranscriptionTask):
  """Base class for Artificial Analysis speech transcription tasks.

  This should typically not be instantiated directly. Instead, use one of the
  subclasses, e.g. AAVoxPopuliSpeechTranscription.
  """

  dataset_name: str

  def __init__(self, base_path: str | None = None, streaming: bool = False):
    """Initializes the task.

    Args:
      base_path: Local dataset directory. Must be `None` when `streaming` is
        True. Defaults to `--dataset_basepath`, then `DEFAULT_BASE_PATH` if
        configured, or lazy Hugging Face Hub downloads.
      streaming: If True, ignores `--dataset_basepath` and `DEFAULT_BASE_PATH`
        and fetches files lazily from Hugging Face Hub.
    """
    super().__init__()
    self._base_path = base_path
    self._streaming = streaming

  @functools.cached_property
  def _dataset(self) -> artificial_analysis.ArtificialAnalysisDataset:
    return artificial_analysis.ArtificialAnalysisDataset(
        name=self.dataset_name,
        base_path=self._base_path,
        streaming=self._streaming,
    )

  def _get_dataset(self) -> artificial_analysis.ArtificialAnalysisDataset:
    return self._dataset

  @property
  def sub_tasks(self) -> list[str]:
    return ['speech_transcription']

  def multimodal_inputs(self) -> Iterable[types.Sound]:
    dataset = self._get_dataset()
    for record in dataset.get_task_data().to_dict('records'):
      yield dataset.get_sound(record)

  def multimodal_inputs_beam(self) -> beam.PTransform:
    return self._get_dataset().get_task_sounds_beam()

  def examples(self, sub_task: str) -> Iterable[TranscriptTruth]:
    del sub_task
    for record in self._get_dataset().get_task_data().to_dict('records'):
      yield TranscriptTruth(
          sound_id=record['id'],
          text=record['transcript'],
          language='en_us',
      )


class AAEarnings22SpeechTranscription(ArtificialAnalysisSpeechTranscription):
  """Earnings-22 (long-form) with Artificial Analysis cleaned transcripts."""

  dataset_name = artificial_analysis.EARNINGS22_CLEANED_AA

  metadata = types.TaskMetadata(
      name='AAEarnings22SpeechTranscription',
      description=(
          'English Earnings-22 long-form speech transcription task with'
          ' reference transcripts manually cleaned by Artificial Analysis'
          ' (AA-WER v2).'
      ),
      reference='https://artificialanalysis.ai/articles/aa-wer-v2',
      documentation_file=_DOCUMENTATION_FILE,
      dataset_documentation_file=(
          'https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA'
      ),
      type='SpeechTranscription',
      category='speech',
      main_score='WER',
      revision='1.0.0',
      dataset=types.Dataset(
          name='Earnings22-Cleaned-AA',
          path='https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA',
          revision='1.0',
      ),
      scores=[
          transcription_evaluator.wer(),
          transcription_evaluator.ser(),
      ],
      eval_splits=['test'],
      eval_langs=['en-US'],
      domains=['speech'],
      task_subtypes=['transcription'],
  )


class AAEarnings22ChunkedSpeechTranscription(
    ArtificialAnalysisSpeechTranscription
):
  """Chunked Earnings-22 with Artificial Analysis parent reference transcripts.

  Audio is encoded at the chunk level
  (`earnings22_cleaned_aa_chunked_v1.jsonl`), and chunk hypotheses are grouped
  by `parent_id`, sorted by `chunk_index`, and concatenated before computing
  WER/SER against the parent-call reference transcripts
  (`earnings22_cleaned_aa_v1.jsonl`).
  """

  dataset_name = artificial_analysis.EARNINGS22_CLEANED_AA_CHUNKED

  metadata = types.TaskMetadata(
      name='AAEarnings22ChunkedSpeechTranscription',
      description=(
          'Chunked English Earnings-22 speech transcription task with parent'
          ' reference transcripts manually cleaned by Artificial Analysis'
          ' (AA-WER v2).'
      ),
      reference='https://artificialanalysis.ai/articles/aa-wer-v2',
      documentation_file=_DOCUMENTATION_FILE,
      dataset_documentation_file=(
          'https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA-chunked'
      ),
      type='SpeechTranscription',
      category='speech',
      main_score='WER',
      revision='1.0.0',
      dataset=types.Dataset(
          name='Earnings22-Cleaned-AA-chunked',
          path='https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA-chunked',
          revision='1.0',
      ),
      scores=[
          transcription_evaluator.wer(),
          transcription_evaluator.ser(),
      ],
      eval_splits=['test'],
      eval_langs=['en-US'],
      domains=['speech'],
      task_subtypes=['transcription'],
  )

  def examples(self, sub_task: str) -> Iterable[TranscriptTruth]:
    del sub_task
    for record in self._get_dataset().get_parent_task_data().to_dict('records'):
      yield TranscriptTruth(
          sound_id=record['id'],
          text=record['transcript'],
          language='en_us',
      )

  def _merge_chunk_predictions(
      self, chunk_predictions: types.MultiModalEmbeddingCache
  ) -> Mapping[str, types.TextPrediction]:
    """Merges chunk-level predictions into parent-call predictions."""
    chunks_by_parent: dict[str, list[tuple[int, str]]] = (
        collections.defaultdict(list)
    )
    for record in self._get_dataset().get_task_data().to_dict('records'):
      chunks_by_parent[str(record['parent_id'])].append(
          (int(record['chunk_index']), str(record['id']))
      )

    parent_predictions: dict[str, types.TextPrediction] = {}
    for parent_id, indexed_chunks in chunks_by_parent.items():
      indexed_chunks.sort(key=lambda item: item[0])
      chunk_texts: list[str] = []
      all_no_response = True
      for _, chunk_id in indexed_chunks:
        pred = chunk_predictions.get(chunk_id)
        if (
            not isinstance(pred, types.TextPrediction)
            or pred.prediction == types.LLM_NO_RESPONSE_STR
        ):
          continue
        all_no_response = False
        text = pred.prediction.strip()
        if text:
          chunk_texts.append(text)

      if all_no_response:
        merged_text = types.LLM_NO_RESPONSE_STR
      else:
        merged_text = ' '.join(chunk_texts)

      parent_predictions[parent_id] = types.TextPrediction(
          prediction=merged_text,
          context=types.PredictionContextParams(id=parent_id),
          streaming_stats=None,
      )
    return parent_predictions

  def compute_scores(
      self, embeddings: types.MultiModalEmbeddingCache
  ) -> dict[str, list[types.Score]]:
    if self._evaluator is None:
      raise ValueError('Evaluator is not initialized. Did you call setup?')

    if not embeddings:
      logging.warning('Embeddings cache is empty!')
      return {}

    if not isinstance(next(iter(embeddings.values())), types.TextPrediction):
      chunk_predictions = self._evaluator.compute_predictions(embeddings)
    else:
      chunk_predictions = embeddings

    parent_predictions = self._merge_chunk_predictions(chunk_predictions)
    return super().compute_scores(parent_predictions)


class AAVoxPopuliSpeechTranscription(ArtificialAnalysisSpeechTranscription):
  """VoxPopuli (English) with Artificial Analysis cleaned transcripts."""

  dataset_name = artificial_analysis.VOXPOPULI_CLEANED_AA

  metadata = types.TaskMetadata(
      name='AAVoxPopuliSpeechTranscription',
      description=(
          'English VoxPopuli speech transcription task with reference'
          ' transcripts manually cleaned by Artificial Analysis (AA-WER v2).'
      ),
      reference='https://artificialanalysis.ai/articles/aa-wer-v2',
      documentation_file=_DOCUMENTATION_FILE,
      dataset_documentation_file=(
          'https://huggingface.co/datasets/ArtificialAnalysis/VoxPopuli-Cleaned-AA'
      ),
      type='SpeechTranscription',
      category='speech',
      main_score='WER',
      revision='1.0.0',
      dataset=types.Dataset(
          name='VoxPopuli-Cleaned-AA',
          path='https://huggingface.co/datasets/ArtificialAnalysis/VoxPopuli-Cleaned-AA',
          revision='1.0',
      ),
      scores=[
          transcription_evaluator.wer(),
          transcription_evaluator.ser(),
      ],
      eval_splits=['test'],
      eval_langs=['en-US'],
      domains=['speech'],
      task_subtypes=['transcription'],
  )
