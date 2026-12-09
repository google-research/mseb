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

"""Evaluator for reranking tasks."""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Hashable, Mapping, Sequence

import jaxtyping
from mseb import evaluator
from mseb import metrics
from mseb import types
import numpy as np
from sklearn import metrics as sklearn_metrics
from whisper.normalizers import basic
from whisper.normalizers import english


def map(value: float = 0.0, std: float | None = None):  # pylint: disable=redefined-builtin
  return types.Score(
      metric='MAP',
      description='Mean Average Precision',
      value=value,
      min=0,
      max=1,
      std=std,
  )


def mrr(value: float = 0.0, std: float | None = None):
  return types.Score(
      metric='MRR',
      description='Mean Reciprocal Rank',
      value=value,
      min=0,
      max=1,
      std=std,
  )


def wer(value: float = 0.0, std: float | None = None):
  return types.Score(
      metric='WER',
      description='Word Error Rate',
      value=value,
      min=0,
      max=float('inf'),
      std=std,
  )


def cer(value: float = 0.0, std: float | None = None):
  return types.Score(
      metric='CER',
      description='Candidate Error Rate',
      value=value,
      min=0,
      max=float('inf'),
      std=std,
  )


def ndcg(value: float = 0.0, std: float | None = None):
  return types.Score(
      metric='NDCG',
      description='Normalized Discounted Cumulative Gain',
      value=value,
      min=0,
      max=1,
      std=std,
  )


@dataclasses.dataclass
class RerankingCandidates:
  sound_id: str
  texts: Sequence[str]
  language: str  # For text normalization.
  candidate_texts: Sequence[str]


RerankingPredictionsCache = Mapping[str, types.ListPrediction]


def _normalize_predicted_items(
    items: Sequence[Mapping[str, Any]],
    candidate_texts: Sequence[str],
) -> list[dict[str, Any]]:
  """Deduplicates items by first occurrence of id and resolves text."""
  normalized: list[dict[str, Any]] = []
  seen_ids: set[Hashable] = set()
  num_candidates = len(candidate_texts)
  for item in items:
    raw_id = item.get('id')
    canonical_id: Hashable | None = None
    if raw_id is not None and not isinstance(raw_id, bool):
      try:
        canonical_id = int(raw_id)
      except (TypeError, ValueError):
        if isinstance(raw_id, Hashable):
          canonical_id = raw_id
    if canonical_id is not None:
      if canonical_id in seen_ids:
        continue
      seen_ids.add(canonical_id)
    resolved_item = dict(item)
    if 'text' not in resolved_item:
      if isinstance(canonical_id, int) and 0 <= canonical_id < num_candidates:
        resolved_item['text'] = candidate_texts[canonical_id]
      else:
        resolved_item['text'] = ''
    normalized.append(resolved_item)
  return normalized


class RerankingEvaluator:
  """Evaluator for reranking tasks."""

  def __init__(
      self,
      candidate_embeddings_by_sound_id: Mapping[
          str, Sequence[types.MultiModalEmbedding]
      ],
      distance_fn: evaluator.DistanceFn = evaluator.dot_product,
      predict_fn: evaluator.PredictFn = evaluator.top_inf,  # pyrefly: ignore[bad-function-definition]
      mrr_at_k: int = 10,
      ndcg_at_k: int = 3,
  ):
    """Initializes the reranking evaluator.

    Args:
      candidate_embeddings_by_sound_id: A dictionary mapping sound_id to a
        sequence of candidate embeddings.
      distance_fn: The distance function to use for computing the scores.
      predict_fn: The function to use for computing the predictions.
      mrr_at_k: Computes MRR @ `mrr_at_k`.
      ndcg_at_k: Computes NDCG @ `ndcg_at_k`.
    """
    self.candidate_embeddings_by_sound_id = candidate_embeddings_by_sound_id
    self.distance_fn = distance_fn
    self.predict_fn = predict_fn
    self.mrr_at_k = mrr_at_k
    self.ndcg_at_k = ndcg_at_k

  def compute_predictions(
      self, embeddings_by_sound_id: types.MultiModalEmbeddingCache
  ) -> RerankingPredictionsCache:
    """Evaluates reranking quality for a single example.

    Args:
      embeddings_by_sound_id: The embeddings to evaluate.

    Returns:
      A dictionary mapping sound_id to a tuple of (ranked_candidate_scores,
      ranked_candidate_texts).
    """
    predictions = {}
    for sound_id, embeddings in embeddings_by_sound_id.items():
      assert hasattr(embeddings, 'embedding')
      embedding: jaxtyping.Float[jaxtyping.Array, '1 D'] = embeddings.embedding  # pyrefly: ignore[bad-assignment]
      candidate_embeddings = self.candidate_embeddings_by_sound_id[sound_id]
      embeddings = []
      for embeds in candidate_embeddings:
        assert hasattr(embeds, 'embedding')
        embed: jaxtyping.Float[jaxtyping.Array, '1 D'] = embeds.embedding  # pyrefly: ignore[bad-assignment]
        embeddings.append(embed[0])
      scores = self.distance_fn(embedding[0], np.array(embeddings))  # pyrefly: ignore[bad-argument-type]
      ranked_candidate_scores, ranked_candidate_ids = self.predict_fn(scores)
      texts = [text.context.id for text in candidate_embeddings]
      ranked_candidate_texts: Sequence[str] = [
          texts[x] for x in ranked_candidate_ids
      ]
      predictions[sound_id] = types.ValidListPrediction(
          items=[
              {'id': i, 'score': s, 'text': t}
              for i, s, t in zip(
                  ranked_candidate_ids,
                  ranked_candidate_scores,
                  ranked_candidate_texts,
              )
          ]
      )
    return predictions

  def compute_metrics(
      self,
      predictions: RerankingPredictionsCache,
      candidates_batch: Sequence[RerankingCandidates],
  ) -> list[types.Score]:
    """Returns quality metrics of the predictions."""

    def text_transform(language: str) -> Callable[[str], str]:
      if language.split('_')[0].lower() == 'en':
        return english.EnglishTextNormalizer()
      else:
        return basic.BasicTextNormalizer()

    values_by_metric: dict[str, list[types.WeightedValue]] = {
        'map': [],
        'ndcg': [],
        'mrr': [],
        'wer': [],
        'cer': [],
        'invalid': [],
        'no_response': [],
    }
    for candidates in candidates_batch:
      prediction = predictions[candidates.sound_id]
      if isinstance(prediction, types.ValidListPrediction) and prediction.items:
        predicted_items = _normalize_predicted_items(
            prediction.items, candidates.candidate_texts
        )

        word_error_count, ref_word_count = metrics.compute_word_errors(
            truth=candidates.texts[0],
            hypothesis=predicted_items[0]['text'],
            text_transform=text_transform(candidates.language),
        )
        values_by_metric['wer'].append(
            types.WeightedValue(value=word_error_count, weight=ref_word_count)
        )
        values_by_metric['cer'].append(
            types.WeightedValue(
                value=float(
                    metrics.compute_word_errors(
                        truth=candidates.texts[0],
                        hypothesis=predicted_items[0]['text'],
                        text_transform=text_transform(candidates.language),
                    )[0]
                    != 0.0
                )
            )
        )
        values_by_metric['mrr'].append(
            types.WeightedValue(
                value=metrics.compute_reciprocal_rank(
                    candidates.texts[0],
                    [item['text'] for item in predicted_items[: self.mrr_at_k]],
                ),
            )
        )
        y_true = [
            item['text'] in candidates.texts for item in predicted_items
        ]
        # If score is not present, assign pseudo-scores to preserve the
        # predicted ranking.
        y_score = [
            item.get('score', 1 / n)
            for n, item in enumerate(predicted_items, 1)
        ]
        if not any(y_true):
          map_value = 0.0
          ndcg_value = 0.0
        elif len(predicted_items) == 1:
          map_value = 1.0
          ndcg_value = 1.0
        else:
          map_value = float(
              sklearn_metrics.average_precision_score(
                  y_true=y_true,
                  y_score=y_score,
              )
          )
          ndcg_value = float(
              sklearn_metrics.ndcg_score(
                  y_true=[y_true],
                  y_score=[y_score],
                  k=self.ndcg_at_k,
              )
          )
        values_by_metric['map'].append(types.WeightedValue(value=map_value))
        values_by_metric['ndcg'].append(
            types.WeightedValue(value=ndcg_value)
        )
        values_by_metric['invalid'].append(types.WeightedValue(value=0.0))
        values_by_metric['no_response'].append(types.WeightedValue(value=0.0))
      else:
        word_error_count, ref_word_count = metrics.compute_word_errors(
            truth=candidates.texts[0],
            hypothesis='',
            text_transform=text_transform(candidates.language),
        )
        values_by_metric['wer'].append(
            types.WeightedValue(value=word_error_count, weight=ref_word_count)
        )
        values_by_metric['cer'].append(types.WeightedValue(value=1.0))
        values_by_metric['mrr'].append(types.WeightedValue(value=0.0))
        values_by_metric['map'].append(types.WeightedValue(value=0.0))
        values_by_metric['ndcg'].append(types.WeightedValue(value=0.0))
        values_by_metric['invalid'].append(
            types.WeightedValue(
                value=float(
                    isinstance(prediction, types.InvalidAnswerListPrediction)
                )
            )
        )
        values_by_metric['no_response'].append(
            types.WeightedValue(
                value=float(
                    isinstance(prediction, types.NoResponseListPrediction)
                )
            )
        )

    map_score = map(
        *evaluator.compute_weighted_average_and_std(values_by_metric['map'])
    )
    ndcg_score = ndcg(
        *evaluator.compute_weighted_average_and_std(values_by_metric['ndcg'])
    )
    mrr_score = mrr(
        *evaluator.compute_weighted_average_and_std(values_by_metric['mrr'])
    )
    wer_score = wer(
        *evaluator.compute_weighted_average_and_std(values_by_metric['wer'])
    )
    cer_score = cer(
        *evaluator.compute_weighted_average_and_std(values_by_metric['cer'])
    )
    invalid_result_rate = evaluator.compute_weighted_average_and_std(
        values_by_metric['invalid']
    )
    invalid_result_score = types.Score(
        metric='InvalidResultRate',
        description='Invalid result rate',
        value=invalid_result_rate[0],
        min=0,
        max=1,
        std=invalid_result_rate[1],
    )
    no_result_rate = evaluator.compute_weighted_average_and_std(
        values_by_metric['no_response']
    )
    no_result_score = types.Score(
        metric='NoResultRate',
        description='No result rate',
        value=no_result_rate[0],
        min=0,
        max=1,
        std=no_result_rate[1],
    )
    return [
        map_score,
        ndcg_score,
        wer_score,
        cer_score,
        mrr_score,
        invalid_result_score,
        no_result_score,
    ]
