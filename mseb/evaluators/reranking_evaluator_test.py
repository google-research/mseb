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

from absl.testing import absltest
from absl.testing import parameterized
from mseb import types
import numpy as np
import numpy.testing as npt
import pytest

reranking_evaluator = pytest.importorskip('mseb.evaluators.reranking_evaluator')


@pytest.mark.whisper
@pytest.mark.optional
class RerankingEvaluatorTest(parameterized.TestCase):

  def test_compute_predictions(self):
    evaluator = reranking_evaluator.RerankingEvaluator(
        candidate_embeddings_by_sound_id={
            'test': [
                types.TextEmbedding(
                    embedding=np.array([[3.0, 4.0]], dtype=np.float32),
                    spans=np.array([[0, -1]]),  # pyrefly: ignore[bad-argument-type]
                    context=types.TextContextParams(id='b l i'),
                ),
                types.TextEmbedding(
                    embedding=np.array([[5.0, 6.0]], dtype=np.float32),
                    spans=np.array([[0, -1]]),  # pyrefly: ignore[bad-argument-type]
                    context=types.TextContextParams(id='b l a'),
                ),
                types.TextEmbedding(
                    embedding=np.array([[1.0, 2.0]], dtype=np.float32),
                    spans=np.array([[0, -1]]),  # pyrefly: ignore[bad-argument-type]
                    context=types.TextContextParams(id='x y z'),
                ),
            ]
        },
    )
    predictions = evaluator.compute_predictions(
        embeddings_by_sound_id={
            'test': types.SoundEmbedding(
                embedding=np.array([[2.5, 3.0]]),
                timestamps=np.array([[0.0, 1.0]]),  # pyrefly: ignore[bad-argument-type]
                context=types.SoundContextParams(
                    id='test',
                    sample_rate=16000,
                    length=100,
                    language='en',
                ),
            ),
        },
    )
    self.assertLen(predictions, 1)
    self.assertIn('test', predictions)
    npt.assert_equal(
        [item['score'] for item in predictions['test'].items], [30.5, 19.5, 8.5]
    )
    npt.assert_equal(
        [item['text'] for item in predictions['test'].items],
        ['b l a', 'b l i', 'x y z'],
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='no_rank_by_id',
          items=[
              {'id': 1, 'score': 1.0},  # b l a
              {'id': 0, 'score': 0.5},  # b l i
              {'id': 2, 'score': 0.0},  # x y z
          ],
          candidate_texts=['b l i', 'b l a', 'x y z'],
      ),
      dict(
          testcase_name='rank_by_id',
          items=[
              {'id': 2, 'score': 1.0},  # b l a
              {'id': 1, 'score': 0.5},  # b l i
              {'id': 0, 'score': 0.0},  # x y z
          ],
          candidate_texts=['x y z', 'b l i', 'b l a'],
      ),
  )
  def test_compute_metrics(self, items, candidate_texts):
    evaluator = reranking_evaluator.RerankingEvaluator(
        candidate_embeddings_by_sound_id={}, mrr_at_k=2
    )
    scores = evaluator.compute_metrics(
        predictions={'test': types.ValidListPrediction(items=items)},
        candidates_batch=[
            reranking_evaluator.RerankingCandidates(
                sound_id='test',
                texts=['b l i'],
                language='en',
                candidate_texts=candidate_texts,
            ),
        ],
    )
    npt.assert_equal(len(scores), 7)
    self.assertIn('MAP', scores[0].metric)
    npt.assert_equal(scores[0].value, 1 / 2)
    npt.assert_equal(scores[0].std, 0)
    self.assertIn('NDCG', scores[1].metric)
    npt.assert_equal(scores[1].std, 0)
    self.assertIn('WER', scores[2].metric)
    npt.assert_equal(scores[2].value, 1 / 3)
    npt.assert_equal(scores[2].std, 0)
    self.assertIn('CER', scores[3].metric)
    npt.assert_equal(scores[3].value, 1)
    npt.assert_equal(scores[3].std, 0)
    self.assertIn('MRR', scores[4].metric)
    npt.assert_equal(scores[4].value, 1 / 2)
    npt.assert_equal(scores[4].std, 0)
    self.assertIn('InvalidResultRate', scores[5].metric)
    npt.assert_equal(scores[5].value, 0)
    npt.assert_equal(scores[5].std, 0)
    self.assertIn('NoResultRate', scores[6].metric)
    npt.assert_equal(scores[6].value, 0)
    npt.assert_equal(scores[6].std, 0)

  @parameterized.named_parameters(
      dict(
          testcase_name='repeated_relevant_id_in_tail',
          items=[{'id': 0}, {'id': 1}, {'id': 0}, {'id': 2}, {'id': 0}],
          expected_map=1.0,
          expected_ndcg=1.0,
          expected_mrr=1.0,
          expected_wer=0.0,
          expected_cer=0.0,
      ),
      dict(
          testcase_name='repeated_irrelevant_id_before_relevant',
          items=[{'id': 1}, {'id': 1}, {'id': 0}, {'id': 2}],
          expected_map=0.5,
          expected_ndcg=1.0 / np.log2(3),
          expected_mrr=0.5,
          expected_wer=1 / 3,
          expected_cer=1.0,
      ),
      dict(
          testcase_name='mixed_str_and_int_duplicate_ids',
          items=[{'id': '0'}, {'id': 0}, {'id': 1}],
          expected_map=1.0,
          expected_ndcg=1.0,
          expected_mrr=1.0,
          expected_wer=0.0,
          expected_cer=0.0,
      ),
      dict(
          testcase_name='single_unique_relevant_id_after_dedup',
          items=[{'id': 0}, {'id': 0}, {'id': 0}],
          expected_map=1.0,
          expected_ndcg=1.0,
          expected_mrr=1.0,
          expected_wer=0.0,
          expected_cer=0.0,
      ),
      dict(
          testcase_name='single_unique_irrelevant_id_after_dedup',
          items=[{'id': 1}, {'id': 1}],
          expected_map=0.0,
          expected_ndcg=0.0,
          expected_mrr=0.0,
          expected_wer=1 / 3,
          expected_cer=1.0,
      ),
      dict(
          testcase_name='missing_relevant_id',
          items=[{'id': 1}, {'id': 2}],
          expected_map=0.0,
          expected_ndcg=0.0,
          expected_mrr=0.0,
          expected_wer=1 / 3,
          expected_cer=1.0,
      ),
      dict(
          testcase_name='empty_valid_prediction',
          items=[],
          expected_map=0.0,
          expected_ndcg=0.0,
          expected_mrr=0.0,
          expected_wer=1.0,
          expected_cer=1.0,
      ),
  )
  def test_compute_metrics_deduplication_and_edge_cases(
      self,
      items,
      expected_map,
      expected_ndcg,
      expected_mrr,
      expected_wer,
      expected_cer,
  ):
    evaluator = reranking_evaluator.RerankingEvaluator(
        candidate_embeddings_by_sound_id={}, mrr_at_k=10, ndcg_at_k=3
    )
    original_items = [dict(item) for item in items]
    prediction = types.ValidListPrediction(items=items)
    scores = {
        s.metric: s.value
        for s in evaluator.compute_metrics(
            predictions={'test': prediction},
            candidates_batch=[
                reranking_evaluator.RerankingCandidates(
                    sound_id='test',
                    texts=['b l i'],
                    language='en',
                    candidate_texts=['b l i', 'b l a', 'x y z'],
                ),
            ],
        )
    }
    self.assertAlmostEqual(scores['MAP'], expected_map)
    self.assertAlmostEqual(scores['NDCG'], expected_ndcg)
    self.assertAlmostEqual(scores['MRR'], expected_mrr)
    self.assertAlmostEqual(scores['WER'], expected_wer)
    self.assertAlmostEqual(scores['CER'], expected_cer)
    self.assertEqual(scores['InvalidResultRate'], 0.0)
    self.assertEqual(scores['NoResultRate'], 0.0)
    # compute_metrics must not mutate prediction.items in place.
    self.assertEqual(prediction.items, original_items)

  @parameterized.named_parameters(
      dict(
          testcase_name='negative_id_does_not_wrap_around',
          items=[{'id': -1}, {'id': 0}, {'id': 1}],
          expected_map=1 / 3,
          expected_ndcg=1.0 / np.log2(4),
          expected_mrr=1 / 3,
      ),
      dict(
          testcase_name='out_of_range_positive_id',
          items=[{'id': 99}, {'id': 1}, {'id': 0}],
          expected_map=0.5,
          expected_ndcg=1.0 / np.log2(3),
          expected_mrr=0.5,
      ),
      dict(
          testcase_name='boolean_id_treated_as_invalid',
          items=[{'id': True}, {'id': 1}, {'id': 0}],
          expected_map=0.5,
          expected_ndcg=1.0 / np.log2(3),
          expected_mrr=0.5,
      ),
  )
  def test_compute_metrics_bounds_checks(
      self,
      items,
      expected_map,
      expected_ndcg,
      expected_mrr,
  ):
    evaluator = reranking_evaluator.RerankingEvaluator(
        candidate_embeddings_by_sound_id={}, mrr_at_k=10, ndcg_at_k=3
    )
    scores = {
        s.metric: s.value
        for s in evaluator.compute_metrics(
            predictions={'test': types.ValidListPrediction(items=items)},
            candidates_batch=[
                reranking_evaluator.RerankingCandidates(
                    sound_id='test',
                    texts=['b l i'],
                    language='en',
                    candidate_texts=['b l a', 'b l i'],
                ),
            ],
        )
    }
    self.assertAlmostEqual(scores['MAP'], expected_map)
    self.assertAlmostEqual(scores['NDCG'], expected_ndcg)
    self.assertAlmostEqual(scores['MRR'], expected_mrr)
    self.assertEqual(scores['WER'], 1.0)
    self.assertEqual(scores['CER'], 1.0)


if __name__ == '__main__':
  absltest.main()
