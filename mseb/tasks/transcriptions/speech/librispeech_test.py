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

"""Tests for public LibriSpeech speech transcription tasks."""

import io
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
import apache_beam as beam
from apache_beam.testing import test_pipeline
from apache_beam.testing import util as beam_util
from mseb import leaderboard
from mseb import task as task_lib
from mseb import types
from mseb.datasets import librispeech as librispeech_dataset
from mseb.tasks.transcriptions.speech import librispeech
import numpy as np
import pyarrow as pa
from pyarrow import parquet as pq
import soundfile
from whisper.normalizers import english


def _encode_flac(waveform: np.ndarray, sample_rate: int = 16000) -> bytes:
  buf = io.BytesIO()
  soundfile.write(buf, waveform, sample_rate, format='FLAC', subtype='PCM_16')
  return buf.getvalue()


def _write_split_parquet(
    root_dir: str,
    config: str,
    hf_split: str,
    ids: list[str],
    texts: list[str],
) -> None:
  shard_path = os.path.join(
      root_dir, config, f'{hf_split}-00000-of-00001.parquet'
  )
  os.makedirs(os.path.dirname(shard_path), exist_ok=True)
  schema = pa.schema([
      ('file', pa.string()),
      ('audio', pa.struct([('bytes', pa.binary()), ('path', pa.string())])),
      ('text', pa.string()),
      ('speaker_id', pa.int64()),
      ('chapter_id', pa.int64()),
      ('id', pa.string()),
  ])
  rows = [
      {
          'file': f'{utt_id}.flac',
          'audio': {
              'bytes': _encode_flac(
                  np.full(1600, 0.1 * (i + 1), dtype=np.float32)
              ),
              'path': f'{utt_id}.flac',
          },
          'text': text,
          'speaker_id': 1089,
          'chapter_id': 134686,
          'id': utt_id,
      }
      for i, (utt_id, text) in enumerate(zip(ids, texts, strict=True))
  ]
  pq.write_table(pa.Table.from_pylist(rows, schema=schema), shard_path)


class LibriSpeechSpeechTranscriptionTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.temp_dir = self.create_tempdir().full_path
    self.ids = ['1089-134686-0000', '1089-134686-0001']
    self.texts = [
        'MR SMITH HAS TWO APPLES',
        'HELLO WORLD',
    ]
    for config, hf_split in (
        ('clean', 'validation'),
        ('other', 'validation'),
        ('clean', 'test'),
        ('other', 'test'),
    ):
      _write_split_parquet(
          self.temp_dir, config, hf_split, self.ids, self.texts
      )
    self.enter_context(flagsaver.flagsaver(dataset_basepath=self.temp_dir))

  def test_tasks_registered(self):
    for task_name, expected_split in (
        ('LibriSpeechDevCleanSpeechTranscription', 'dev_clean'),
        ('LibriSpeechDevOtherSpeechTranscription', 'dev_other'),
        ('LibriSpeechTestCleanSpeechTranscription', 'test_clean'),
        ('LibriSpeechTestOtherSpeechTranscription', 'test_other'),
    ):
      task_cls = task_lib.get_task_by_name(task_name)
      task = task_cls()
      self.assertIsInstance(task, librispeech.LibriSpeechSpeechTranscription)
      self.assertEqual(task.split, expected_split)
      self.assertEqual(task.metadata.name, task_name)
      self.assertEqual(task.metadata.eval_splits, [expected_split])
      self.assertEqual(task.sub_tasks, ['speech_transcription'])
      self.assertEqual(
          task.metadata.dataset.path,
          'https://huggingface.co/datasets/openslr/librispeech_asr',
      )

  def test_examples_and_multimodal_inputs_closes_dataset(self):
    task = librispeech.LibriSpeechTestCleanSpeechTranscription()

    examples = list(task.examples('speech_transcription'))
    self.assertLen(examples, 2)
    self.assertEqual(examples[0].sound_id, self.ids[0])
    self.assertEqual(examples[0].text, self.texts[0])
    self.assertEqual(examples[0].language, 'en_us')
    self.assertIsInstance(
        examples[0].text_transform, english.EnglishTextNormalizer
    )
    self.assertEqual(
        examples[0].text_transform(examples[0].text),
        'mister smith has 2 apples',
    )

    dataset = task._get_dataset()
    with mock.patch.object(dataset, 'close', wraps=dataset.close) as mock_close:
      sounds = list(task.multimodal_inputs())
    mock_close.assert_called_once_with()
    self.assertLen(sounds, 2)
    self.assertEqual([s.context.id for s in sounds], self.ids)
    self.assertEqual(sounds[0].waveform.dtype, np.float32)

    # Early generator close also releases cached row-group audio via `finally`.
    with mock.patch.object(dataset, 'close', wraps=dataset.close) as mock_close:
      gen = iter(task.multimodal_inputs())
      _ = next(gen)
      gen.close()  # pyrefly: ignore[missing-attribute]
    mock_close.assert_called_once_with()
    self.assertIsNone(dataset._audio_cache)

  def test_multimodal_inputs_beam(self):
    task = librispeech.LibriSpeechTestOtherSpeechTranscription()

    with test_pipeline.TestPipeline() as p:
      projected = (
          p
          | task.multimodal_inputs_beam()
          | 'Project'
          >> beam.Map(
              lambda s: (
                  s.context.id,
                  s.context.language,
                  str(s.waveform.dtype),
              )
          )
      )
      beam_util.assert_that(
          projected,
          beam_util.equal_to(
              [(utt_id, 'en_us', 'float32') for utt_id in self.ids]
          ),
          label='CheckSounds',
      )

  def test_multimodal_inputs_beam_delegates_to_dataset(self):
    task = librispeech.LibriSpeechTestOtherSpeechTranscription()
    mock_dataset = mock.create_autospec(
        librispeech_dataset.LibriSpeechDataset, instance=True
    )
    sentinel_ptransform = object()
    mock_dataset.get_task_sounds_beam.return_value = sentinel_ptransform

    with mock.patch.object(task, '_get_dataset', return_value=mock_dataset):
      beam_transform = task.multimodal_inputs_beam()

    self.assertIs(beam_transform, sentinel_ptransform)
    mock_dataset.get_task_sounds_beam.assert_called_once_with()

  def test_compute_scores_and_leaderboard_evaluation(self):
    task = librispeech.LibriSpeechTestCleanSpeechTranscription()
    task.setup()
    sounds = list(task.multimodal_inputs())
    embeddings = {
        sounds[0].context.id: types.SoundEmbedding(
            embedding=np.array(['Mr. Smith has 2 apples.'], dtype=object),
            timestamps=np.array([[0.0, 0.1]], dtype=float),
            context=sounds[0].context,
            encoding_stats=types.EncodingStats(
                input_size_bytes=3200, embedding_size_bytes=8, flops=0
            ),
        ),
        sounds[1].context.id: types.SoundEmbedding(
            embedding=np.array(['hello world'], dtype=object),
            timestamps=np.array([[0.0, 0.1]], dtype=float),
            context=sounds[1].context,
            encoding_stats=types.EncodingStats(
                input_size_bytes=3200, embedding_size_bytes=8, flops=0
            ),
        ),
    }
    scores_by_subtask = task.compute_scores(embeddings)
    self.assertIn('speech_transcription', scores_by_subtask)
    by_metric = {
        s.metric: s.value for s in scores_by_subtask['speech_transcription']
    }
    self.assertEqual(by_metric['WER'], 0.0)
    self.assertEqual(by_metric['SER'], 0.0)
    self.assertEqual(by_metric['UtteranceCount'], 2.0)
    self.assertEqual(by_metric['WordCount'], 7.0)

    results = leaderboard.evaluate_task(
        encoder_name='whisper_speech_to_text',
        task=task,
        embeddings=embeddings,
        runner=absltest.mock.MagicMock(encoder=None),
    )
    self.assertLen(results, 1)

  def test_explicit_base_path_streaming_forwarding_and_validation(self):
    with flagsaver.flagsaver(
        dataset_basepath=os.path.join(self.temp_dir, 'nonexistent')
    ):
      task_local = librispeech.LibriSpeechDevCleanSpeechTranscription(
          base_path=self.temp_dir
      )
      self.assertEqual(task_local._get_dataset().base_path, self.temp_dir)
      self.assertLen(list(task_local.examples('speech_transcription')), 2)
      task_local.close()

    task = librispeech.LibriSpeechDevCleanSpeechTranscription(streaming=True)
    self.assertTrue(task._get_dataset().streaming)
    task.close()

    with self.assertRaisesRegex(ValueError, 'Cannot specify both'):
      librispeech.LibriSpeechDevCleanSpeechTranscription(
          base_path=self.temp_dir, streaming=True
      )
    with self.assertRaisesRegex(ValueError, 'non-empty'):
      librispeech.LibriSpeechDevCleanSpeechTranscription(base_path='')
    with self.assertRaisesRegex(ValueError, 'Metadata is not initialized'):
      librispeech.LibriSpeechSpeechTranscription()

  def test_invalid_sub_task_raises(self):
    task = librispeech.LibriSpeechTestCleanSpeechTranscription()
    with self.assertRaises(ValueError):
      list(task.examples('speech_transcription:invalid'))


if __name__ == '__main__':
  absltest.main()
