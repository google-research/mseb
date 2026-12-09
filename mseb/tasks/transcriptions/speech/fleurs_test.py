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

"""Tests for Fleurs speech transcription task."""

from collections.abc import Generator
import dataclasses
import os

from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
import apache_beam as beam
from apache_beam.testing import test_pipeline
from apache_beam.testing import util as beam_util
from mseb import task as task_lib
from mseb import types
from mseb.datasets import fleurs as fleurs_dataset
from mseb.datasets import fleurs_testutil

from mseb.tasks.transcriptions.speech import fleurs
import numpy as np

_AFRICAN_FLEURS_TASKS: tuple[tuple[str, str], ...] = (
    ('FleursAfZaSpeechTranscription', 'af_za'),
    ('FleursAmEtSpeechTranscription', 'am_et'),
    ('FleursHaNgSpeechTranscription', 'ha_ng'),
    ('FleursIgNgSpeechTranscription', 'ig_ng'),
    ('FleursOmEtSpeechTranscription', 'om_et'),
    ('FleursSoSoSpeechTranscription', 'so_so'),
    ('FleursSwKeSpeechTranscription', 'sw_ke'),
    ('FleursYoNgSpeechTranscription', 'yo_ng'),
    ('FleursZuZaSpeechTranscription', 'zu_za'),
)

_CJK_LOCALES = frozenset({'cmn_hans_cn', 'ja_jp', 'ko_kr'})


def prefix_sound_id(sound, task_name):
  new_context = dataclasses.replace(
      sound.context,
      id=f'{task_name}:{sound.context.id}',
      task_name=task_name,
  )
  return dataclasses.replace(sound, context=new_context)


class FleursSpeechTranscriptionTest(parameterized.TestCase):

  def test_parquet_examples_multimodal_inputs_beam_and_scoring(self):
    temp_dir = self.create_tempdir().full_path
    rng = np.random.default_rng(7)
    w0 = rng.uniform(-0.8, 0.8, size=1600).astype(np.float32)
    w1 = rng.uniform(-0.8, 0.8, size=1600).astype(np.float32)
    fleurs_testutil.write_parquet_shard(
        os.path.join(
            temp_dir, 'parquet-data', 'en_us', 'test-00000-of-00001.parquet'
        ),
        [
            fleurs_testutil.make_parquet_row(
                101, 'utt_a.wav', 'hello world', w0
            ),
            fleurs_testutil.make_parquet_row(
                102, 'utt_b.wav', 'goodbye world', w1
            ),
        ],
    )

    with flagsaver.flagsaver(dataset_basepath='/nonexistent'):
      task = fleurs.FleursEnUsSpeechTranscription(base_path=temp_dir)
      self.addCleanup(lambda: task._get_dataset().close())

      truths = list(task.examples('speech_transcription'))
      self.assertEqual(
          [(t.sound_id, t.text, t.language) for t in truths],
          [
              ('101:utt_a.wav', 'hello world', 'en_us'),
              ('102:utt_b.wav', 'goodbye world', 'en_us'),
          ],
      )

      sounds = list(task.multimodal_inputs())
      self.assertEqual(
          [s.context.id for s in sounds], ['101:utt_a.wav', '102:utt_b.wav']
      )
      np.testing.assert_allclose(sounds[0].waveform, w0)
      np.testing.assert_allclose(sounds[1].waveform, w1)
      # Exhausting multimodal_inputs() closes the dataset audio cache.
      self.assertIsNone(task._get_dataset()._audio_cache)

      # Breaking early out of multimodal_inputs() also releases the audio cache.
      gen = task.multimodal_inputs()
      self.assertIsInstance(gen, Generator)
      _ = next(gen)
      self.assertIsNotNone(task._get_dataset()._audio_cache)
      gen.close()
      self.assertIsNone(task._get_dataset()._audio_cache)

      task.close()

      task_name = task.metadata.name
      with test_pipeline.TestPipeline() as p:
        pcoll = p | task.multimodal_inputs_beam()
        beam_util.assert_that(
            pcoll
            | 'Summary'
            >> beam.Map(lambda s: (s.context.id, s.context.language)),
            beam_util.equal_to(
                [('101:utt_a.wav', 'en_us'), ('102:utt_b.wav', 'en_us')]
            ),
            label='CheckParquetBeamSounds',
        )
        prefixed = pcoll | 'Prefix' >> beam.Map(
            lambda s, tn=task_name: prefix_sound_id(s, tn).context.id
        )
        beam_util.assert_that(
            prefixed,
            beam_util.equal_to([
                'FleursEnUsSpeechTranscription:101:utt_a.wav',
                'FleursEnUsSpeechTranscription:102:utt_b.wav',
            ]),
            label='CheckPrefixedParquetBeamSounds',
        )

      task.setup()
      predictions = {
          '101:utt_a.wav': types.TextPrediction(
              prediction='hello world',
              context=types.PredictionContextParams(id='101:utt_a.wav'),
          ),
          '102:utt_b.wav': types.TextPrediction(
              prediction='goodbye there',
              context=types.PredictionContextParams(id='102:utt_b.wav'),
          ),
      }
      scores = task.compute_scores(predictions)
      by_metric = {s.metric: s.value for s in scores['speech_transcription']}
      self.assertAlmostEqual(by_metric['WER'], 0.25)
      self.assertAlmostEqual(by_metric['SER'], 0.5)
      self.assertEqual(by_metric['NoResultRate'], 0.0)
      self.assertEqual(by_metric['UtteranceCount'], 2.0)

  def test_constructor_forwards_base_path_and_streaming_and_validates(self):
    task = fleurs.FleursEnUsSpeechTranscription(streaming=True)
    dataset = task._get_dataset()
    self.addCleanup(dataset.close)
    self.assertTrue(dataset.streaming)
    self.assertIsNone(dataset.base_path)

    with self.assertRaisesRegex(
        ValueError, 'Cannot specify both base_path and streaming=True'
    ):
      fleurs.FleursEnUsSpeechTranscription(base_path='/tmp/x', streaming=True)
    with self.assertRaisesRegex(ValueError, 'non-empty'):
      fleurs.FleursEnUsSpeechTranscription(base_path='')

  @parameterized.named_parameters(*(
      dict(testcase_name=locale, task_name=task_name, locale=locale)
      for task_name, locale in _AFRICAN_FLEURS_TASKS
  ))
  def test_african_task_registration_metadata_and_dataset_path(
      self, task_name: str, locale: str
  ):
    task_cls = getattr(fleurs, task_name)
    self.assertTrue(issubclass(task_cls, fleurs.FleursSpeechTranscription))
    self.assertIs(task_lib.get_task_by_name(task_name), task_cls)

    task = task_cls()
    self.assertEqual(task.metadata.name, task_name)
    self.assertEqual(
        task.metadata.description, 'Fleurs speech transcription task.'
    )
    self.assertEqual(
        task.metadata.reference, 'https://arxiv.org/abs/2205.12446'
    )
    self.assertIsNotNone(task.metadata.documentation_file)
    self.assertStartsWith(
        task.metadata.documentation_file, ('http://', 'https://')
    )
    self.assertIsNotNone(task.metadata.dataset_documentation_file)
    self.assertStartsWith(
        task.metadata.dataset_documentation_file, ('http://', 'https://')
    )
    self.assertEqual(task.metadata.type, 'SpeechTranscription')
    self.assertEqual(task.metadata.category, 'speech')
    self.assertEqual(task.metadata.main_score, 'WER')
    self.assertEqual(task.metadata.revision, '1.0.0')
    self.assertEqual(
        task.metadata.dataset,
        types.Dataset(
            name='Fleurs',
            path='https://huggingface.co/datasets/google/fleurs',
            revision='2.0.0',
        ),
    )
    self.assertEqual([s.metric for s in task.metadata.scores], ['WER', 'SER'])
    self.assertEqual(task.metadata.eval_splits, ['test'])
    self.assertEqual(task.metadata.eval_langs, [locale])
    self.assertEqual(task.metadata.domains, ['speech'])
    self.assertEqual(task.metadata.task_subtypes, ['transcription'])
    self.assertEqual(task.sub_tasks, ['speech_transcription'])

    temp_base = self.create_tempdir().full_path
    with flagsaver.flagsaver(dataset_basepath=temp_base):
      dataset = task._get_dataset()
      self.addCleanup(dataset.close)
      self.assertEqual(dataset.locale, locale)
      self.assertEqual(dataset.split, 'test')
      self.assertEqual(dataset.base_path, temp_base)

  def test_registered_subclasses_invariants_and_base_class(self):
    self.assertIsNone(fleurs.FleursSpeechTranscription.metadata)
    self.assertNotIn('FleursSpeechTranscription', task_lib.get_name_to_task())
    with self.assertRaisesRegex(ValueError, 'Metadata is not initialized'):
      fleurs.FleursSpeechTranscription()

    subclasses = fleurs.FleursSpeechTranscription.__subclasses__()
    self.assertNotEmpty(subclasses)
    seen_locales: set[str] = set()
    for cls in subclasses:
      with self.subTest(task=cls.__name__):
        self.assertIsNotNone(cls.metadata)
        self.assertLen(cls.metadata.eval_langs, 1)
        locale = cls.metadata.eval_langs[0]
        self.assertNotIn(locale, seen_locales)
        seen_locales.add(locale)
        self.assertIn(locale, fleurs_dataset.FLEURS_LOCALES)
        self.assertIs(task_lib.get_task_by_name(cls.metadata.name), cls)
        self.assertIsNotNone(cls.metadata.documentation_file)
        self.assertStartsWith(
            cls.metadata.documentation_file, ('http://', 'https://')
        )
        self.assertIsNotNone(cls.metadata.dataset_documentation_file)
        self.assertStartsWith(
            cls.metadata.dataset_documentation_file, ('http://', 'https://')
        )
        expected_metrics = (
            ['WER', 'SER', 'CER'] if locale in _CJK_LOCALES else ['WER', 'SER']
        )
        self.assertEqual(
            [s.metric for s in cls.metadata.scores], expected_metrics
        )
    self.assertContainsSubset(_CJK_LOCALES, seen_locales)


if __name__ == '__main__':
  absltest.main()
