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

"""Tests for Artificial Analysis speech transcription tasks."""

import json
import os
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
import apache_beam as beam
from apache_beam.testing import test_pipeline
from apache_beam.testing import util as beam_util
from mseb import task as task_lib
from mseb import types
from mseb.datasets import artificial_analysis
from mseb.tasks.transcriptions.speech import artificial_analysis as aa_tasks
import numpy as np
from scipy.io import wavfile


class AAVoxPopuliSpeechTranscriptionTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.base_path = self.create_tempdir().full_path
    os.makedirs(os.path.join(self.base_path, 'audio'))
    self.rows: list[dict[str, Any]] = [
        {
            'id': 'utt_1',
            'gender': 'female',
            'duration': 1.0,
            'transcript': 'hello world',
            'language': 'en',
            'url': 'audio/a.wav',
            'dataset': 'voxpopuli_en_test',
            'file_name': 'a.wav',
        },
        {
            'id': 'utt_2',
            'gender': 'male',
            'duration': 1.0,
            'transcript': 'goodbye world',
            'language': 'en',
            'url': 'audio/b.wav',
            'dataset': 'voxpopuli_en_test',
            'file_name': 'b.wav',
        },
    ]
    manifest = os.path.join(
        self.base_path,
        f'{artificial_analysis.VOXPOPULI_CLEANED_AA}_v1.jsonl',
    )
    with open(manifest, 'w') as f:
      for row in self.rows:
        f.write(json.dumps(row) + '\n')
    for row in self.rows:
      wavfile.write(
          os.path.join(self.base_path, 'audio', row['file_name']),
          16000,
          np.random.uniform(-0.5, 0.5, size=16000).astype(np.float32),
      )

    self.enter_context(flagsaver.flagsaver(dataset_basepath=self.base_path))
    self.task = aa_tasks.AAVoxPopuliSpeechTranscription()

  def test_metadata(self):
    self.assertEqual(
        self.task.metadata.name, 'AAVoxPopuliSpeechTranscription'
    )
    self.assertEqual(self.task.metadata.main_score, 'WER')
    self.assertEqual(
        self.task.metadata.dataset.path,
        'https://huggingface.co/datasets/ArtificialAnalysis/VoxPopuli-Cleaned-AA',
    )
    self.assertEqual(self.task.sub_tasks, ['speech_transcription'])
    self.assertIs(
        task_lib.get_task_by_name('AAVoxPopuliSpeechTranscription'),
        aa_tasks.AAVoxPopuliSpeechTranscription,
    )

  def test_multimodal_inputs(self):
    sounds = list(self.task.multimodal_inputs())
    self.assertLen(sounds, 2)
    self.assertEqual([s.context.id for s in sounds], ['utt_1', 'utt_2'])
    for sound in sounds:
      self.assertIsInstance(sound, types.Sound)
      self.assertEqual(sound.context.sample_rate, 16000)
      self.assertLen(sound.waveform, 16000)

  def test_multimodal_inputs_beam(self):
    with test_pipeline.TestPipeline() as p:
      summaries = (
          p
          | self.task.multimodal_inputs_beam()
          | beam.Map(
              lambda s: (
                  isinstance(s, types.Sound),
                  s.context.id,
                  s.context.language,
              )
          )
      )
      beam_util.assert_that(
          summaries,
          beam_util.equal_to([
              (True, 'utt_1', 'en_us'),
              (True, 'utt_2', 'en_us'),
          ]),
      )

  def test_constructor_forwards_base_path_and_streaming(self):
    with mock.patch.object(
        artificial_analysis, 'ArtificialAnalysisDataset', autospec=True
    ) as mock_dataset_cls:
      local_task = aa_tasks.AAVoxPopuliSpeechTranscription(
          base_path='/custom/aa'
      )
      self.assertIs(local_task._get_dataset(), mock_dataset_cls.return_value)
      streaming_task = aa_tasks.AAVoxPopuliSpeechTranscription(streaming=True)
      self.assertIs(
          streaming_task._get_dataset(), mock_dataset_cls.return_value
      )
    self.assertEqual(
        mock_dataset_cls.call_args_list,
        [
            mock.call(
                name=artificial_analysis.VOXPOPULI_CLEANED_AA,
                base_path='/custom/aa',
                streaming=False,
            ),
            mock.call(
                name=artificial_analysis.VOXPOPULI_CLEANED_AA,
                base_path=None,
                streaming=True,
            ),
        ],
    )

  def test_examples(self):
    examples = list(self.task.examples('speech_transcription'))
    self.assertLen(examples, 2)
    self.assertEqual(examples[0].sound_id, 'utt_1')
    self.assertEqual(examples[0].text, 'hello world')
    self.assertEqual(examples[0].language, 'en_us')
    self.assertEqual(examples[1].sound_id, 'utt_2')
    self.assertEqual(examples[1].text, 'goodbye world')


class AAEarnings22SpeechTranscriptionTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.base_path = self.create_tempdir().full_path
    os.makedirs(os.path.join(self.base_path, 'audio'))
    self.rows: list[dict[str, Any]] = [
        {
            'id': '4483046',
            'duration': 1.0,
            'transcript': 'good morning everyone',
            'language': 'en',
            'url': 'audio/call_1.mp3',
            'dataset': 'earnings_22_full_test',
            'file_name': 'call_1.mp3',
        },
    ]
    manifest = os.path.join(
        self.base_path,
        f'{artificial_analysis.EARNINGS22_CLEANED_AA}_v1.jsonl',
    )
    with open(manifest, 'w') as f:
      for row in self.rows:
        f.write(json.dumps(row) + '\n')
    wavfile.write(
        os.path.join(self.base_path, 'audio', 'call_1.wav'),
        16000,
        np.random.uniform(-0.5, 0.5, size=16000).astype(np.float32),
    )

    self.enter_context(flagsaver.flagsaver(dataset_basepath=self.base_path))
    self.task = aa_tasks.AAEarnings22SpeechTranscription()

  def test_metadata(self):
    self.assertEqual(
        self.task.metadata.name, 'AAEarnings22SpeechTranscription'
    )
    self.assertEqual(self.task.metadata.main_score, 'WER')
    self.assertEqual(
        self.task.metadata.dataset.path,
        'https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA',
    )
    self.assertEqual(self.task.sub_tasks, ['speech_transcription'])
    self.assertIs(
        task_lib.get_task_by_name('AAEarnings22SpeechTranscription'),
        aa_tasks.AAEarnings22SpeechTranscription,
    )

  def test_multimodal_inputs_and_examples(self):
    sounds = list(self.task.multimodal_inputs())
    self.assertLen(sounds, 1)
    self.assertEqual(sounds[0].context.id, '4483046')
    self.assertEqual(sounds[0].context.sample_rate, 16000)
    self.assertLen(sounds[0].waveform, 16000)

    examples = list(self.task.examples('speech_transcription'))
    self.assertLen(examples, 1)
    self.assertEqual(examples[0].sound_id, '4483046')
    self.assertEqual(examples[0].text, 'good morning everyone')
    self.assertEqual(examples[0].language, 'en_us')


class AAEarnings22ChunkedSpeechTranscriptionTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.base_path = self.create_tempdir().full_path
    os.makedirs(os.path.join(self.base_path, 'audio'))
    # Intentionally write chunks out of index order to verify sorting.
    self.chunk_rows: list[dict[str, Any]] = [
        {
            'id': '4483046_chunk_0001',
            'parent_id': '4483046',
            'chunk_index': 1,
            'chunk_start_seconds': 0.5,
            'chunk_end_seconds': 1.0,
            'duration': 0.5,
            'language': 'en',
            'file_name': 'call_1_chunk_1.wav',
        },
        {
            'id': '4483046_chunk_0000',
            'parent_id': '4483046',
            'chunk_index': 0,
            'chunk_start_seconds': 0.0,
            'chunk_end_seconds': 0.5,
            'duration': 0.5,
            'language': 'en',
            'file_name': 'call_1_chunk_0.wav',
        },
        {
            'id': '4474955_chunk_0000',
            'parent_id': '4474955',
            'chunk_index': 0,
            'chunk_start_seconds': 0.0,
            'chunk_end_seconds': 0.5,
            'duration': 0.5,
            'language': 'en',
            'file_name': 'call_2_chunk_0.wav',
        },
    ]
    self.parent_rows: list[dict[str, Any]] = [
        {
            'id': '4483046',
            'duration': 1.0,
            'transcript': 'good morning everyone',
            'language': 'en',
            'url': 'audio/call_1.mp3',
            'dataset': 'earnings_22_full_test',
            'file_name': 'call_1.mp3',
        },
        {
            'id': '4474955',
            'duration': 0.5,
            'transcript': 'thank you',
            'language': 'en',
            'url': 'audio/call_2.mp3',
            'dataset': 'earnings_22_full_test',
            'file_name': 'call_2.mp3',
        },
    ]
    chunk_manifest = os.path.join(
        self.base_path,
        f'{artificial_analysis.EARNINGS22_CLEANED_AA_CHUNKED}_v1.jsonl',
    )
    with open(chunk_manifest, 'w') as f:
      for row in self.chunk_rows:
        f.write(json.dumps(row) + '\n')
    parent_manifest = os.path.join(
        self.base_path,
        f'{artificial_analysis.EARNINGS22_CLEANED_AA}_v1.jsonl',
    )
    with open(parent_manifest, 'w') as f:
      for row in self.parent_rows:
        f.write(json.dumps(row) + '\n')
    for row in self.chunk_rows:
      wavfile.write(
          os.path.join(self.base_path, 'audio', row['file_name']),
          16000,
          np.random.uniform(-0.5, 0.5, size=8000).astype(np.float32),
      )

    self.enter_context(flagsaver.flagsaver(dataset_basepath=self.base_path))
    self.task = aa_tasks.AAEarnings22ChunkedSpeechTranscription()

  def test_metadata(self):
    self.assertEqual(
        self.task.metadata.name, 'AAEarnings22ChunkedSpeechTranscription'
    )
    self.assertEqual(self.task.metadata.main_score, 'WER')
    self.assertEqual(
        self.task.metadata.dataset.path,
        'https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA-chunked',
    )
    self.assertEqual(self.task.sub_tasks, ['speech_transcription'])
    self.assertIs(
        task_lib.get_task_by_name('AAEarnings22ChunkedSpeechTranscription'),
        aa_tasks.AAEarnings22ChunkedSpeechTranscription,
    )

  def test_multimodal_inputs_and_examples(self):
    sounds = list(self.task.multimodal_inputs())
    self.assertLen(sounds, 3)
    self.assertEqual(
        [s.context.id for s in sounds],
        ['4483046_chunk_0001', '4483046_chunk_0000', '4474955_chunk_0000'],
    )

    examples = list(self.task.examples('speech_transcription'))
    self.assertLen(examples, 2)
    self.assertEqual([e.sound_id for e in examples], ['4483046', '4474955'])
    self.assertEqual(
        [e.text for e in examples], ['good morning everyone', 'thank you']
    )

  def test_compute_scores_merges_chunks_and_discards_streaming_stats(self):
    self.task.setup()
    embeddings = {
        '4483046_chunk_0000': types.TextPrediction(
            prediction='good morning',
            context=types.PredictionContextParams(id='4483046_chunk_0000'),
            streaming_stats=types.StreamingStats(
                events=[
                    types.StreamingSpeechToTextEvent(
                        finalized='good',
                        partial='',
                        content_time=0.1,
                        wall_time=0.1,
                    )
                ]
            ),
        ),
        '4483046_chunk_0001': types.TextPrediction(
            prediction='everyone',
            context=types.PredictionContextParams(id='4483046_chunk_0001'),
        ),
        '4474955_chunk_0000': types.TextPrediction(
            prediction=types.LLM_NO_RESPONSE_STR,
            context=types.PredictionContextParams(id='4474955_chunk_0000'),
        ),
    }
    merged = self.task._merge_chunk_predictions(embeddings)
    self.assertEqual(merged['4483046'].prediction, 'good morning everyone')
    self.assertIsNone(merged['4483046'].streaming_stats)
    self.assertEqual(
        merged['4474955'].prediction, types.LLM_NO_RESPONSE_STR
    )

    scores = self.task.compute_scores(embeddings)['speech_transcription']
    score_by_metric = {s.metric: s.value for s in scores}
    # 4483046 has 0 errors / 3 words; 4474955 (NO_RESPONSE) has 2 errors / 2
    # words.
    self.assertAlmostEqual(score_by_metric['WER'], 2.0 / 5.0)
    self.assertAlmostEqual(score_by_metric['SER'], 0.5)
    self.assertAlmostEqual(score_by_metric['NoResultRate'], 0.5)
    self.assertEqual(score_by_metric['UtteranceCount'], 2.0)
    self.assertEqual(score_by_metric['WordCount'], 5.0)


if __name__ == '__main__':
  absltest.main()
