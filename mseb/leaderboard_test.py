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

import json
from typing import Sequence
import unittest
from unittest import mock

import mseb
from mseb import encoder as encoder_lib
from mseb import leaderboard
from mseb import runner as runner_lib
from mseb import task as task_lib
from mseb import types
from mseb.encoders import encoder_registry


def _score(metric: str = 'accuracy', value: float = 0.9) -> types.Score:
  return types.Score(
      metric=metric,
      description='test description',
      value=value,
      min=0,
      max=1,
  )


def _make_task_metadata(
    scores: Sequence[types.Score] | None = None,
    task_subtypes: Sequence[str] = (),
) -> types.TaskMetadata:
  return types.TaskMetadata(
      name='test_task',
      description='test description',
      reference='test reference',
      type='test type',
      category='test category',
      main_score='accuracy',
      revision='test revision',
      dataset=types.Dataset(path='test path', revision='test revision'),
      scores=list(scores) if scores is not None else [_score()],
      eval_splits=['test'],
      eval_langs=['en'],
      task_subtypes=list(task_subtypes),
  )


class LeaderboardTest(unittest.TestCase):

  def test_leaderboard_task_evaluation_result_json_conversion(self):
    """Test that to_json and from_json work correctly."""
    scores = [_score('accuracy', 0.9), _score('f1', 0.8)]
    result = leaderboard.LeaderboardResult(
        name='test_encoder',
        sub_task_name='test_sub_task',
        task_metadata=_make_task_metadata(scores=scores),
        scores=scores,
        mseb_version='0.5.0',
    )

    json_str = result.to_json()
    new_result = leaderboard.LeaderboardResult.from_json(json_str)
    self.assertEqual(result, new_result)

  def test_from_json_without_mseb_version(self):
    """Results written before `mseb_version` existed still load."""
    result = leaderboard.LeaderboardResult(
        name='test_encoder',
        sub_task_name='test_sub_task',
        task_metadata=_make_task_metadata(),
        scores=[],
    )
    data = json.loads(result.to_json())
    del data['mseb_version']
    new_result = leaderboard.LeaderboardResult.from_json(json.dumps(data))
    self.assertIsNone(new_result.mseb_version)
    self.assertEqual(new_result, result)

  def test_evaluate_task_records_mseb_version(self):
    task = mock.create_autospec(task_lib.MSEBTask, instance=True)
    task.metadata = _make_task_metadata()
    task.compute_scores.return_value = {'test_sub_task': [_score()]}
    embeddings = {
        'id': mock.MagicMock(
            encoding_stats=types.EncodingStats(
                input_size_bytes=10, embedding_size_bytes=8, flops=0
            )
        )
    }
    with mock.patch.object(mseb, '__version__', '9.9.9'):
      results = leaderboard.evaluate_task(
          encoder_name='test_encoder',
          task=task,
          embeddings=embeddings,
          runner=mock.MagicMock(encoder=None),
      )
    self.assertEqual(len(results), 1)
    self.assertEqual(results[0].mseb_version, '9.9.9')

  def test_flatten_leaderboard_results(self):
    """Test that flatten_leaderboard_results works correctly."""
    result = leaderboard.LeaderboardResult(
        name='test_encoder',
        sub_task_name='test_sub_task',
        task_metadata=_make_task_metadata(
            scores=[_score('accuracy', 0.0)], task_subtypes=['test_subtype']
        ),
        scores=[_score()],
    )

    flattened = leaderboard.flatten_leaderboard_results([result.to_json()])
    self.assertEqual(len(flattened), 1)
    self.assertEqual(flattened[0].task_subtypes, ['test_subtype'])
    self.assertEqual(flattened[0].task_type, 'test type')

  def test_flatten_leaderboard_results_with_url(self):
    """Test that flatten_leaderboard_results correctly handles URLs."""
    result = leaderboard.LeaderboardResult(
        name='test_encoder',
        sub_task_name='test_sub_task',
        task_metadata=_make_task_metadata(),
        scores=[_score()],
        url='https://example.com',
    )
    flattened = leaderboard.flatten_leaderboard_results([result.to_json()])
    self.assertEqual(len(flattened), 1)
    self.assertEqual(flattened[0].url, 'https://example.com')

  def _make_fake_task(self) -> task_lib.MSEBTask:
    class _FakeTask(task_lib.MSEBTask):
      metadata = types.TaskMetadata(
          name='fake_task',
          description='Fake task',
          reference='Fake reference',
          type='FakeType',
          category='FakeCategory',
          main_score='accuracy',
          revision='1.0',
          dataset=types.Dataset(path='fake/path', revision='1.0'),
          scores=[
              types.Score(
                  metric='accuracy',
                  description='Fake accuracy',
                  value=1.0,
                  min=0,
                  max=1,
              ),
          ],
          eval_splits=['test'],
          eval_langs=['en'],
      )

      def multimodal_inputs(self) -> list[types.Text]:
        return [
            types.Text(
                text='hello',
                context=types.TextContextParams(id='ex1'),
            )
        ]

      def compute_scores(
          self, embeddings: types.MultiModalEmbeddingCache
      ) -> dict[str, list[types.Score]]:
        return {
            'test': [
                types.Score(
                    metric='accuracy',
                    description='Fake accuracy',
                    value=float(len(embeddings)),
                    min=0,
                    max=10,
                )
            ]
        }

    return _FakeTask()

  def _make_fake_encoder_cls(self):
    class _FakeEncoder(encoder_lib.MultiModalEncoder):

      def _setup(self):
        pass

      def _check_input_types(
          self, batch: Sequence[types.MultiModalObject]
      ) -> None:
        pass

      def _encode(
          self, batch: Sequence[types.MultiModalObject]
      ) -> Sequence[types.TextPrediction]:
        return [
            types.TextPrediction(
                prediction=f'pred:{item.context.id}',
                context=types.PredictionContextParams(id=item.context.id),
            )
            for item in batch
        ]

    return _FakeEncoder

  def test_run_benchmark_default_runner(self):
    metadata = encoder_registry.EncoderMetadata(
        name='fake_encoder',
        encoder=self._make_fake_encoder_cls(),
        params=lambda: {},
        url='https://example.com/encoder',
        base_model='fake_base',
        tags=('speech', 'asr'),
    )
    task = self._make_fake_task()

    with mock.patch.object(
        encoder_registry,
        'get_encoder_metadata',
        autospec=True,
        return_value=metadata,
    ) as mock_get_metadata:
      results = leaderboard.run_benchmark(
          encoder_name='fake_encoder',
          task=task,
      )

    mock_get_metadata.assert_called_once_with('fake_encoder')
    self.assertEqual(len(results), 1)
    self.assertEqual(results[0].name, 'fake_encoder')
    self.assertEqual(results[0].sub_task_name, 'test')
    self.assertEqual(results[0].url, 'https://example.com/encoder')
    self.assertEqual(results[0].base_model, 'fake_base')
    self.assertEqual(results[0].tags, ['speech', 'asr'])

  def test_run_benchmark_default_runner_respects_explicit_metadata(self):
    metadata = encoder_registry.EncoderMetadata(
        name='fake_encoder',
        encoder=self._make_fake_encoder_cls(),
        params=lambda: {},
        url='https://example.com/default',
        base_model='default_base',
        tags=('default_tag',),
    )
    task = self._make_fake_task()

    with mock.patch.object(
        encoder_registry,
        'get_encoder_metadata',
        autospec=True,
        return_value=metadata,
    ):
      results = leaderboard.run_benchmark(
          encoder_name='fake_encoder',
          task=task,
          url='https://example.com/override',
          base_model='override_base',
          tags=['override_tag'],
      )

    self.assertEqual(len(results), 1)
    self.assertEqual(results[0].url, 'https://example.com/override')
    self.assertEqual(results[0].base_model, 'override_base')
    self.assertEqual(results[0].tags, ['override_tag'])

  def test_run_benchmark_default_runner_unknown_encoder(self):
    task = self._make_fake_task()
    with self.assertRaises(ValueError):
      leaderboard.run_benchmark(
          encoder_name='nonexistent_encoder_name',
          task=task,
      )

  def test_run_benchmark_explicit_runner(self):
    encoder = self._make_fake_encoder_cls()()
    runner = runner_lib.DirectRunner(encoder=encoder)
    task = self._make_fake_task()

    results = leaderboard.run_benchmark(
        encoder_name='unregistered_custom_encoder',
        runner=runner,
        task=task,
    )

    self.assertEqual(len(results), 1)
    self.assertEqual(results[0].name, 'unregistered_custom_encoder')
    self.assertEqual(results[0].sub_task_name, 'test')

  def test_run_benchmark_default_runner_sets_up_task_and_loads_encoder(self):
    setup_task_calls = []
    compute_scores_calls = 0

    class _SetupRequiredTask(task_lib.MSEBTask):
      metadata = _make_task_metadata()

      def __init__(self):
        self._evaluator = None

      def setup(
          self,
          runner: runner_lib.EncoderRunner | None = None,
          embeddings_cache: types.MultiModalEmbeddingCache | None = None,
      ):
        del embeddings_cache
        setup_task_calls.append(runner)
        self._evaluator = object()

      def multimodal_inputs(self) -> list[types.Text]:
        return [
            types.Text(
                text='hello',
                context=types.TextContextParams(id='ex1'),
            )
        ]

      def compute_scores(
          self, embeddings: types.MultiModalEmbeddingCache
      ) -> dict[str, list[types.Score]]:
        nonlocal compute_scores_calls
        if self._evaluator is None:
          raise ValueError('Evaluator is not initialized. Did you call setup?')
        compute_scores_calls += 1
        return {'test': [_score('accuracy', float(len(embeddings)))]}

    init_calls = 0
    setup_calls = 0
    encode_calls = 0

    class _CountingEncoder(encoder_lib.MultiModalEncoder):

      def __init__(self):
        nonlocal init_calls
        super().__init__()
        init_calls += 1

      def _setup(self):
        nonlocal setup_calls
        setup_calls += 1

      def _check_input_types(
          self, batch: Sequence[types.MultiModalObject]
      ) -> None:
        pass

      def _encode(
          self, batch: Sequence[types.MultiModalObject]
      ) -> Sequence[types.TextPrediction]:
        nonlocal encode_calls
        encode_calls += 1
        return [
            types.TextPrediction(
                prediction=f'pred:{item.context.id}',
                context=types.PredictionContextParams(id=item.context.id),
            )
            for item in batch
        ]

    metadata = encoder_registry.EncoderMetadata(
        name='counting_encoder',
        encoder=_CountingEncoder,
        params=lambda: {},
        tags=('speech',),
    )
    task = _SetupRequiredTask()

    with mock.patch.object(
        encoder_registry,
        'get_encoder_metadata',
        autospec=True,
        return_value=metadata,
    ):
      first = leaderboard.run_benchmark(
          encoder_name='counting_encoder',
          task=task,
      )
      second = leaderboard.run_benchmark(
          encoder_name='counting_encoder',
          task=task,
          tags=[],
      )
      second_task = _SetupRequiredTask()
      third = leaderboard.run_benchmark(
          encoder_name='counting_encoder',
          task=second_task,
      )

    # Each default-runner call loads and sets up a fresh encoder and task.
    self.assertEqual(init_calls, 3)
    self.assertEqual(setup_calls, 3)
    self.assertEqual(encode_calls, 3)
    self.assertEqual(compute_scores_calls, 3)
    self.assertEqual(len(setup_task_calls), 3)
    for runner in setup_task_calls:
      self.assertIsInstance(runner, runner_lib.DirectRunner)
    self.assertEqual(first[0].tags, ['speech'])
    self.assertEqual(second[0].tags, [])
    self.assertEqual(first[0].scores, third[0].scores)


if __name__ == '__main__':
  unittest.main()
