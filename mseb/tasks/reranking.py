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

"""Reranking super task."""

import abc
import logging
import os
from typing import Iterable, Sequence

from mseb import runner as runner_lib
from mseb import task
from mseb import types
from mseb.evaluators import reranking_evaluator


logger = logging.getLogger(__name__)


class RerankingTask(task.MSEBTask):
  """Reranking task."""

  def __init__(self):
    super().__init__()
    self._evaluator = None

  @property
  def embeddings_dir(self) -> str:
    """The directory where the candidate embeddings cache is stored."""
    return os.path.join(task.TASK_CACHE_BASEPATH.value, 'rerankings')  # pyrefly: ignore[no-matching-overload]

  def setup(
      self,
      runner: runner_lib.EncoderRunner | None = None,
      embeddings_cache: types.MultiModalEmbeddingCache | None = None,
  ):
    """Create the candidate embeddings cache."""
    try:
      logger.info(
          'Loading candidate embeddings cache from %s', self.embeddings_dir
      )
      embeddings_by_text = runner_lib.load_embeddings(
          os.path.join(self.embeddings_dir, 'embeddings')
      )
    except FileNotFoundError:
      if embeddings_cache is not None:
        embeddings_by_text = {}
        for _, candidate_list in self.candidate_lists():
          for candidate in candidate_list:
            embeddings_by_text[candidate.context.id] = embeddings_cache[
                candidate.context.id
            ]
        runner_lib.save_embeddings(
            os.path.join(self.embeddings_dir, 'embeddings'), embeddings_by_text
        )
      elif runner is not None:
        # Encoders that output text predictions rank the candidates themselves,
        # so there are no candidate embeddings to compute.
        embeddings_by_text = {}
        if runner.encoder_output_type() is not types.TextPrediction:
          unique_candidates = {}
          for _, candidate_list in self.candidate_lists():
            for candidate in candidate_list:
              unique_candidates[candidate.text] = candidate
          embeddings_by_text = runner.run(
              unique_candidates.values(), output_path=self.embeddings_dir
          )
      else:
        logger.warning(
            'Candidate embeddings cache not found in cache directory. Did you'
            ' create the cache by running run_task_setup?'
        )
        embeddings_by_text = {}

    embeddings_by_sound_id = {}
    if embeddings_by_text:
      for utt_id, candidates in self.candidate_lists():
        embeddings_by_sound_id[utt_id] = [
            embeddings_by_text[candidate.text] for candidate in candidates
        ]

    self._evaluator = reranking_evaluator.RerankingEvaluator(
        candidate_embeddings_by_sound_id=embeddings_by_sound_id
    )

  def compute_scores(
      self, embeddings: types.MultiModalEmbeddingCache
  ) -> dict[str, list[types.Score]]:
    if self._evaluator is None:
      raise ValueError('Evaluator is not initialized. Did you call setup?')

    if not isinstance(next(iter(embeddings.values())), types.TextPrediction):
      prediction_by_sound_id = self._evaluator.compute_predictions(embeddings)
    else:
      prediction_by_sound_id = {}
      for sound_id, example in embeddings.items():
        assert isinstance(example, types.TextPrediction)
        prediction = types.ListPrediction.from_json(example.prediction)
        prediction_by_sound_id[sound_id] = prediction

    scores = {}
    for sub_task in self.sub_tasks:
      scores[sub_task] = self._evaluator.compute_metrics(
          predictions=prediction_by_sound_id,
          candidates_batch=tuple(self.examples(sub_task)),
      )
    return scores

  @abc.abstractmethod
  def examples(
      self, sub_task: str
  ) -> Iterable[reranking_evaluator.RerankingCandidates]:
    """Get (utt_id, candidates) examples from dataset for a given sub-task."""

  @property
  @abc.abstractmethod
  def sub_tasks(self) -> list[str]:
    """Get the list of sub-tasks for the reranking task."""

  @abc.abstractmethod
  def candidate_lists(self) -> Iterable[tuple[str, Sequence[types.Text]]]:
    """Get the per-example lists of candidates for the reranking task."""

  def multimodal_objects_for_setup(self) -> Iterable[types.MultiModalObject]:
    """Get the candidates needed for setting up the reranking task."""
    for _, candidate_list in self.candidate_lists():
      for candidate in candidate_list:
        yield candidate
