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

from typing import Iterable
from unittest import mock

from absl.testing import absltest
from mseb import types
import numpy as np
import pytest


transcription = pytest.importorskip('mseb.tasks.transcription')
transcription_evaluator = pytest.importorskip(
    'mseb.evaluators.transcription_evaluator'
)


class MockTranscriptionTask(transcription.TranscriptionTask):

  def multimodal_inputs(self) -> Iterable[types.Sound]:
    return [
        types.Sound(
            waveform=np.zeros(16000),
            context=types.SoundContextParams(
                sample_rate=16000,
                length=10,
                id='utt_11697423627206642872',
            ),
        ),
        types.Sound(
            waveform=np.ones(16000),
            context=types.SoundContextParams(
                sample_rate=16000,
                length=10,
                id='utt_15041124811443622614',
            ),
        ),
    ]

  def examples(
      self, sub_task: str
  ) -> Iterable[transcription_evaluator.TranscriptTruth]:
    return [
        transcription_evaluator.TranscriptTruth(
            sound_id='utt_11697423627206642872',
            text='This is a test.',
            language='en_us',
        ),
        transcription_evaluator.TranscriptTruth(
            sound_id='utt_15041124811443622614',
            text='This is another test.',
            language='en_us',
        ),
    ]

  @property
  def sub_tasks(self) -> list[str]:
    return ['test']


@pytest.mark.whisper
@pytest.mark.optional
class RetrievalTest(absltest.TestCase):

  def test_transcription_task_compute_scores(self):
    embeddings = {
        'utt_11697423627206642872': types.SoundEmbedding(
            context=types.SoundContextParams(
                sample_rate=16000,
                length=10,
                id='utt_11697423627206642872',
            ),
            embedding=np.array(['This is a test.']),
            timestamps=np.zeros((1, 2)),
        ),
        'utt_15041124811443622614': types.SoundEmbedding(
            context=types.SoundContextParams(
                sample_rate=16000,
                length=10,
                id='utt_15041124811443622614',
            ),
            embedding=np.array(['This is a different test.']),
            timestamps=np.zeros((1, 2)),
        ),
    }

    task = MockTranscriptionTask()
    task.setup()
    self.assertEqual(task.sub_tasks, ['test'])
    scores = task.compute_scores(embeddings=embeddings)
    self.assertLen(scores, len(task.sub_tasks))
    self.assertIn('test', scores)
    self.assertLen(scores['test'], 7)
    self.assertEqual(scores['test'][0].metric, 'WER')
    self.assertEqual(scores['test'][0].value, 0.25)
    self.assertEqual(scores['test'][1].metric, 'SER')
    self.assertEqual(scores['test'][1].value, 0.5)
    self.assertEqual(scores['test'][2].metric, 'NoResultRate')
    self.assertEqual(scores['test'][3].metric, 'UtteranceCount')
    self.assertEqual(scores['test'][3].value, 2.0)
    self.assertEqual(scores['test'][4].metric, 'WordCount')
    self.assertEqual(scores['test'][4].value, 8.0)
    self.assertEqual(scores['test'][5].metric, 'CER')
    # 'this is a test' (14 chars, 0 edits) + 'this is another test' (20 chars)
    # vs 'this is a different test' ('another' -> 'a different': 8 edits).
    self.assertAlmostEqual(scores['test'][5].value, 8 / 34)
    self.assertEqual(scores['test'][6].metric, 'CharCount')
    self.assertEqual(scores['test'][6].value, 34.0)

  def test_transcription_task_setup(self):
    task = MockTranscriptionTask()
    task.setup()
    self.assertIsNotNone(task._evaluator)

  def _text_predictions(self) -> dict[str, types.TextPrediction]:
    return {
        utt_id: types.TextPrediction(
            prediction='This is a test.',
            context=types.PredictionContextParams(id=utt_id),
        )
        for utt_id in ('utt_11697423627206642872', 'utt_15041124811443622614')
    }

  def test_compute_scores_skips_sub_tasks_without_examples(self):
    task = MockTranscriptionTaskWithEmptySubTask()
    task.setup()
    scores = task.compute_scores(embeddings=self._text_predictions())
    self.assertEqual(list(scores), ['test'])

  def test_compute_scores_raises_on_nan_with_examples(self):
    task = MockTranscriptionTask()
    task.setup()
    nan_score = types.Score(
        metric='WER', description='WER', value=float('nan'), min=0, max=1
    )
    with mock.patch.object(
        task._evaluator, 'compute_metrics', return_value=[nan_score]
    ):
      with self.assertRaisesRegex(ValueError, r"NaN scores for \['WER'\]"):
        task.compute_scores(embeddings=self._text_predictions())


class MockTranscriptionTaskWithEmptySubTask(MockTranscriptionTask):

  def examples(
      self, sub_task: str
  ) -> Iterable[transcription_evaluator.TranscriptTruth]:
    return [] if sub_task == 'empty' else super().examples(sub_task)

  @property
  def sub_tasks(self) -> list[str]:
    return ['test', 'empty']


if __name__ == '__main__':
  absltest.main()
