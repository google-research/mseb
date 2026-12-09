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

import os
import pathlib
from typing import Iterable, Sequence
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
from mseb import runner as runner_lib
from mseb import types
import numpy as np
import pytest

text_encoder_with_prompt = pytest.importorskip(
    'mseb.encoders.text_encoder_with_prompt'
)
reranking = pytest.importorskip('mseb.tasks.reranking')
reranking_evaluator = pytest.importorskip('mseb.evaluators.reranking_evaluator')


@pytest.mark.embedding
@pytest.mark.optional
class RerankingTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent,
        'testdata',
    )

  def test_reranking_task_compute_scores(self):

    class MockRerankingTask(reranking.RerankingTask):

      @property
      def embeddings_dir(self) -> str:
        return os.path.join(super().embeddings_dir, 'svq_en_us_query_reranking')

      def multimodal_inputs(self) -> Iterable[types.Sound]:
        raise NotImplementedError()

      def examples(
          self, sub_task: str
      ) -> Iterable[reranking_evaluator.RerankingCandidates]:
        return [
            reranking_evaluator.RerankingCandidates(
                sound_id='utt_11697423627206642872',
                texts=['ref_1A'],
                language='en',
                candidate_texts=['ref_1A', 'ref_1B'],
            ),
            reranking_evaluator.RerankingCandidates(
                sound_id='utt_15041124811443622614',
                texts=['ref_2A'],
                language='en',
                candidate_texts=['ref_2A', 'ref_2B', 'ref_2C'],
            ),
        ]

      def candidate_lists(self) -> Iterable[tuple[str, Sequence[types.Text]]]:
        for example in self.examples(sub_task='test'):
          yield (
              example.sound_id,
              [
                  types.Text(
                      text=text,
                      context=types.TextContextParams(id=text),
                  )
                  for text in example.candidate_texts
              ],
          )

      @property
      def sub_tasks(self) -> list[str]:
        return ['test']

    embeddings = {
        'utt_11697423627206642872': types.SoundEmbedding(
            context=types.SoundContextParams(
                sample_rate=16000,
                length=10,
                id='utt_11697423627206642872',
                language='en',
            ),
            embedding=np.zeros((1, 3)),
            timestamps=np.zeros((1, 2)),
        ),
        'utt_15041124811443622614': types.SoundEmbedding(
            context=types.SoundContextParams(
                sample_rate=16000,
                length=10,
                id='utt_15041124811443622614',
                language='en',
            ),
            embedding=np.ones((1, 3)),
            timestamps=np.zeros((1, 2)),
        ),
    }

    candidate_embeddings = {
        'ref_1A': types.TextEmbedding(
            embedding=np.zeros((1, 3)),
            spans=np.zeros((1, 2)),
            context=types.TextContextParams(id='ref_1A'),
        ),
        'ref_1B': types.TextEmbedding(
            embedding=np.ones((1, 3)),
            spans=np.zeros((1, 2)),
            context=types.TextContextParams(id='ref_1B'),
        ),
        'ref_2A': types.TextEmbedding(
            embedding=np.zeros((1, 3)),
            spans=np.zeros((1, 2)),
            context=types.TextContextParams(id='ref_2A'),
        ),
        'ref_2B': types.TextEmbedding(
            embedding=np.ones((1, 3)),
            spans=np.zeros((1, 2)),
            context=types.TextContextParams(id='ref_2B'),
        ),
        'ref_2C': types.TextEmbedding(
            embedding=np.ones((1, 3)),
            spans=np.zeros((1, 2)),
            context=types.TextContextParams(id='ref_2C'),
        ),
    }
    cache_dir = self.create_tempdir().full_path
    runner_lib.save_embeddings(
        output_prefix=os.path.join(
            cache_dir, 'rerankings', 'svq_en_us_query_reranking', 'embeddings'
        ),
        embeddings=candidate_embeddings,
    )
    self.enter_context(
        flagsaver.flagsaver((reranking.task.TASK_CACHE_BASEPATH, cache_dir))
    )

    task = MockRerankingTask()
    task.setup()
    self.assertEqual(task.sub_tasks, ['test'])
    scores = task.compute_scores(embeddings=embeddings)
    self.assertLen(scores, 1)
    self.assertIn('test', scores)
    self.assertEqual(scores['test'][0].metric, 'MAP')
    self.assertEqual(scores['test'][1].metric, 'NDCG')
    self.assertEqual(scores['test'][2].metric, 'WER')
    self.assertEqual(scores['test'][3].metric, 'CER')
    self.assertEqual(scores['test'][4].metric, 'MRR')

  def test_reranking_task_setup(self):

    class MockRerankingTask(reranking.RerankingTask):

      def candidate_lists(self) -> Iterable[tuple[str, Sequence[types.Text]]]:
        return [
            (
                'utt_11697423627206642872',
                [
                    types.Text(
                        text='ref_1A',
                        context=types.TextContextParams(id='ref_1A'),
                    ),
                    types.Text(
                        text='ref_1B',
                        context=types.TextContextParams(id='ref_1B'),
                    ),
                ],
            ),
            (
                'utt_15041124811443622614',
                [
                    types.Text(
                        text='ref_2A',
                        context=types.TextContextParams(id='ref_2A'),
                    ),
                    types.Text(
                        text='ref_2B',
                        context=types.TextContextParams(id='ref_2B'),
                    ),
                    types.Text(
                        text='ref_2C',
                        context=types.TextContextParams(id='ref_2C'),
                    ),
                ],
            ),
        ]

      def multimodal_inputs(self) -> Iterable[types.Sound]:
        raise NotImplementedError()

      def examples(
          self, sub_task: str
      ) -> Iterable[reranking_evaluator.RerankingCandidates]:
        assert sub_task == 'test'
        return [
            reranking_evaluator.RerankingCandidates(
                sound_id='utt_11697423627206642872',
                texts=['ref_1A'],
                language='en',
                candidate_texts=['ref_1A', 'ref_1B'],
            ),
            reranking_evaluator.RerankingCandidates(
                sound_id='utt_15041124811443622614',
                texts=['ref_2A'],
                language='en',
                candidate_texts=['ref_2A', 'ref_2B', 'ref_2C'],
            ),
        ]

      @property
      def sub_tasks(self) -> list[str]:
        return ['test']

    self.enter_context(
        flagsaver.flagsaver((
            reranking.task.TASK_CACHE_BASEPATH,
            self.create_tempdir().full_path,
        ))
    )
    task = MockRerankingTask()
    task.setup(
        runner=runner_lib.DirectRunner(
            encoder=text_encoder_with_prompt.MockTextEncoder()
        )
    )
    self.assertIsNotNone(task._evaluator)
    self.assertIsNotNone(task._evaluator.candidate_embeddings_by_sound_id)
    self.assertLen(task._evaluator.candidate_embeddings_by_sound_id, 2)
    self.assertEqual(task._evaluator.mrr_at_k, 10)

  def test_multimodal_objects_for_setup_yields_candidates(self):
    class MockRerankingTask(reranking.RerankingTask):

      def candidate_lists(self):
        return [
            (
                'utt_1',
                [
                    types.Text(
                        text='ref_1A',
                        context=types.TextContextParams(id='ref_1A'),
                    ),
                    types.Text(
                        text='ref_1B',
                        context=types.TextContextParams(id='ref_1B'),
                    ),
                ],
            ),
            (
                'utt_2',
                [
                    types.Text(
                        text='ref_2A',
                        context=types.TextContextParams(id='ref_2A'),
                    ),
                ],
            ),
        ]

      def multimodal_inputs(self):
        raise NotImplementedError()

      def examples(self, sub_task):
        raise NotImplementedError()

      @property
      def sub_tasks(self):
        return ['test']

    task = MockRerankingTask()
    objects = list(task.multimodal_objects_for_setup())
    self.assertLen(objects, 3)
    self.assertEqual(objects[0].text, 'ref_1A')
    self.assertEqual(objects[2].text, 'ref_2A')
    self.assertIsInstance(objects[0], types.Text)

  def test_setup_with_embeddings_cache(self):
    class MockRerankingTask(reranking.RerankingTask):

      def candidate_lists(self):
        return [
            (
                'utt_1',
                [
                    types.Text(
                        text='ref_1A',
                        context=types.TextContextParams(id='ref_1A'),
                    ),
                    types.Text(
                        text='ref_1B',
                        context=types.TextContextParams(id='ref_1B'),
                    ),
                ],
            ),
        ]

      def multimodal_inputs(self):
        raise NotImplementedError()

      def examples(self, sub_task):
        return [
            reranking_evaluator.RerankingCandidates(
                sound_id='utt_1',
                texts=['ref_1A'],
                language='en',
                candidate_texts=['ref_1A', 'ref_1B'],
            ),
        ]

      @property
      def sub_tasks(self):
        return ['test']

    self.enter_context(
        flagsaver.flagsaver((
            reranking.task.TASK_CACHE_BASEPATH,
            self.create_tempdir().full_path,
        ))
    )
    embeddings_cache = {
        'ref_1A': types.TextEmbedding(
            embedding=np.zeros((1, 3)),
            spans=np.zeros((1, 2)),
            context=types.TextContextParams(id='ref_1A'),
        ),
        'ref_1B': types.TextEmbedding(
            embedding=np.ones((1, 3)),
            spans=np.zeros((1, 2)),
            context=types.TextContextParams(id='ref_1B'),
        ),
    }
    task = MockRerankingTask()
    task.setup(embeddings_cache=embeddings_cache)
    self.assertIsNotNone(task._evaluator)
    self.assertIsNotNone(task._evaluator.candidate_embeddings_by_sound_id)
    self.assertLen(task._evaluator.candidate_embeddings_by_sound_id, 1)

  def test_setup_skips_candidate_encoding_for_text_prediction_encoder(self):
    class MockRerankingTask(reranking.RerankingTask):

      def candidate_lists(self):
        return [
            (
                'utt_1',
                [
                    types.Text(
                        text='ref_1A',
                        context=types.TextContextParams(id='ref_1A'),
                    ),
                    types.Text(
                        text='ref_1B',
                        context=types.TextContextParams(id='ref_1B'),
                    ),
                ],
            ),
        ]

      def multimodal_inputs(self):
        raise NotImplementedError()

      def examples(self, sub_task):
        return [
            reranking_evaluator.RerankingCandidates(
                sound_id='utt_1',
                texts=['ref_1A'],
                language='en',
                candidate_texts=['ref_1B', 'ref_1A'],
            ),
        ]

      @property
      def sub_tasks(self):
        return ['test']

    self.enter_context(
        flagsaver.flagsaver((
            reranking.task.TASK_CACHE_BASEPATH,
            self.create_tempdir().full_path,
        ))
    )
    runner = mock.create_autospec(runner_lib.EncoderRunner, instance=True)
    runner.encoder_output_type.return_value = types.TextPrediction

    task = MockRerankingTask()
    task.setup(runner=runner)

    runner.run.assert_not_called()
    self.assertEmpty(task._evaluator.candidate_embeddings_by_sound_id)
    scores = task.compute_scores(
        embeddings={
            'utt_1': types.TextPrediction(
                prediction=types.ValidListPrediction(
                    [{'id': 1}, {'id': 0}]
                ).to_json(),
                context=types.PredictionContextParams(id='utt_1'),
            ),
        }
    )
    self.assertEqual(scores['test'][0].metric, 'MAP')
    self.assertEqual(scores['test'][0].value, 1.0)


if __name__ == '__main__':
  absltest.main()
