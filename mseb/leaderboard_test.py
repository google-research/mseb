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
from mseb import leaderboard
from mseb import task as task_lib
from mseb import types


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


if __name__ == '__main__':
  unittest.main()
