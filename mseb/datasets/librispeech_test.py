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

"""Tests for public LibriSpeech dataset Parquet and Hugging Face Hub loaders."""

from collections.abc import Mapping, Sequence
import io
import os
import pickle
import types as py_types
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
import apache_beam as beam
from apache_beam.testing import test_pipeline
from apache_beam.testing import util as beam_util
import huggingface_hub
from mseb import types
from mseb.datasets import librispeech
import numpy as np
import pyarrow as pa
from pyarrow import parquet as pq
import soundfile

_FAKE_COMMIT_SHA = '0123456789abcdef0123456789abcdef01234567'


def _encode_flac(waveform: np.ndarray, sample_rate: int = 16000) -> bytes:
  buf = io.BytesIO()
  soundfile.write(buf, waveform, sample_rate, format='FLAC', subtype='PCM_16')
  return buf.getvalue()


def _write_librispeech_parquet(
    parquet_path: str,
    records: Sequence[Mapping[str, Any]],
    *,
    row_group_size: int | None = None,
) -> None:
  os.makedirs(os.path.dirname(parquet_path), exist_ok=True)
  schema = pa.schema([
      ('file', pa.string()),
      (
          'audio',
          pa.struct([('bytes', pa.binary()), ('path', pa.string())]),
      ),
      ('text', pa.string()),
      ('speaker_id', pa.int64()),
      ('chapter_id', pa.int64()),
      ('id', pa.string()),
  ])
  table = pa.Table.from_pylist(list(records), schema=schema)
  pq.write_table(table, parquet_path, row_group_size=row_group_size)


def _make_stereo_matcher(expected_waveform: np.ndarray):
  """Returns a pickle-safe Beam matcher without capturing a TestCase `self`."""

  def _check_stereo(sounds: Sequence[types.Sound]) -> None:
    if len(sounds) != 1:
      raise AssertionError(f'Expected 1 sound, got {len(sounds)}.')
    if sounds[0].waveform.ndim != 1:
      raise AssertionError(
          f'Expected 1D mono waveform, got {sounds[0].waveform.ndim}D.'
      )
    np.testing.assert_allclose(sounds[0].waveform, expected_waveform, atol=1e-3)

  return _check_stereo


class LibriSpeechDatasetTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.temp_dir = self.create_tempdir().full_path
    self.ids = ['1089-134686-0000', '1089-134686-0001']
    self.texts = ['HE HOPED THERE WOULD BE STEW FOR DINNER', 'STUFFED INTO YOU']
    self.speaker_ids = [1089, 1089]
    self.waveforms = [
        np.linspace(-0.5, 0.5, 1600, dtype=np.float32),
        np.linspace(0.5, -0.5, 800, dtype=np.float32),
    ]
    self.records = [
        {
            'file': f'{utt_id}.flac',
            'audio': {
                'bytes': _encode_flac(wf),
                'path': f'{utt_id}.flac',
            },
            'text': text,
            'speaker_id': spk,
            'chapter_id': 134686,
            'id': utt_id,
        }
        for utt_id, text, spk, wf in zip(
            self.ids, self.texts, self.speaker_ids, self.waveforms, strict=True
        )
    ]

  def test_local_parquet_canonical_layout_and_row_group_cache(self):
    shard_path = os.path.join(
        self.temp_dir, 'clean', 'test-00000-of-00001.parquet'
    )
    _write_librispeech_parquet(shard_path, self.records, row_group_size=2)

    dataset = librispeech.LibriSpeechDataset(
        split='test_clean', base_path=self.temp_dir
    )
    self.addCleanup(dataset.close)
    self.assertFalse(dataset.streaming)
    self.assertEqual(dataset.metadata.name, 'LibriSpeech_test_clean')
    self.assertEqual(
        dataset.metadata.homepage,
        'https://huggingface.co/datasets/openslr/librispeech_asr',
    )

    task_data = dataset.get_task_data()
    self.assertLen(task_data, 2)
    self.assertEqual(list(task_data['id']), self.ids)
    self.assertEqual(list(task_data['text']), self.texts)
    self.assertEqual(list(task_data['speaker_id']), ['1089', '1089'])
    self.assertEqual(list(task_data['length']), [0, 0])
    self.assertEqual(
        list(task_data['waveform_end_second']),
        [np.finfo(np.float32).max, np.finfo(np.float32).max],
    )

    with mock.patch.object(
        librispeech,
        '_read_parquet_row_group_audio',
        wraps=librispeech._read_parquet_row_group_audio,
    ) as mock_read:
      first = dataset.get_sound({'id': self.ids[0]})
      second = dataset.get_sound({'id': self.ids[1]})
      # Both records share row group 0 so audio bytes are read only once.
      mock_read.assert_called_once()

    self.assertEqual(first.context.id, self.ids[0])
    self.assertEqual(first.context.text, self.texts[0])
    self.assertEqual(first.context.speaker_id, '1089')
    self.assertEqual(first.context.language, 'en_us')
    self.assertEqual(first.context.sample_rate, 16000)
    self.assertEqual(first.context.length, 1600)
    self.assertAlmostEqual(first.context.waveform_end_second, 0.1)
    self.assertEqual(first.waveform.dtype, np.float32)
    np.testing.assert_allclose(first.waveform, self.waveforms[0], atol=1e-4)
    np.testing.assert_allclose(second.waveform, self.waveforms[1], atol=1e-4)

    dataset.close()
    self.assertIsNone(dataset._audio_cache)

  def test_local_parquet_subdir_explicit_file_and_glob(self):
    subdir_shard = os.path.join(
        self.temp_dir, 'other', 'validation', '0000.parquet'
    )
    _write_librispeech_parquet(subdir_shard, self.records[:1])
    shard2 = os.path.join(self.temp_dir, 'other', 'validation', '0001.parquet')
    _write_librispeech_parquet(shard2, self.records[1:])

    ds_dir = librispeech.LibriSpeechDataset(
        split='dev_other', base_path=self.temp_dir
    )
    self.assertLen(ds_dir, 2)

    ds_file = librispeech.LibriSpeechDataset(
        split='dev_other', base_path=subdir_shard
    )
    self.assertLen(ds_file, 1)
    self.assertEqual(
        ds_file.get_sound({'id': self.ids[0]}).context.id, self.ids[0]
    )

    ds_glob = librispeech.LibriSpeechDataset(
        split='dev_other',
        base_path=os.path.join(
            self.temp_dir, 'other', 'validation', '*.parquet'
        ),
    )
    self.assertLen(ds_glob, 2)

    with flagsaver.flagsaver(dataset_basepath=self.temp_dir):
      ds_flag = librispeech.LibriSpeechDataset(split='dev_other')
      self.assertLen(ds_flag, 2)

  def test_oss_default_fallback_and_streaming_ignores_flag(self):
    with (
        mock.patch.object(librispeech, 'DEFAULT_BASE_PATH', None),
        flagsaver.flagsaver(dataset_basepath=None),
    ):
      dataset = librispeech.LibriSpeechDataset(split='test_clean')
    self.assertTrue(dataset.streaming)
    self.assertIsNone(dataset.base_path)

    with flagsaver.flagsaver(dataset_basepath=self.temp_dir):
      ds_streaming = librispeech.LibriSpeechDataset(
          split='test_clean', streaming=True
      )
    self.assertTrue(ds_streaming.streaming)
    self.assertIsNone(ds_streaming.base_path)

  def test_hf_hub_streaming_pins_commit_sha_and_loads_in_beam(self):
    snapshot_dir = os.path.join(self.temp_dir, 'hf_snapshot')
    shard_path = os.path.join(
        snapshot_dir, 'other', 'test-00000-of-00001.parquet'
    )
    _write_librispeech_parquet(shard_path, self.records, row_group_size=1)

    mock_api = mock.MagicMock()
    mock_api.dataset_info.return_value = py_types.SimpleNamespace(
        sha=_FAKE_COMMIT_SHA
    )

    with (
        mock.patch.object(huggingface_hub, 'HfApi', return_value=mock_api),
        mock.patch.object(
            huggingface_hub, 'snapshot_download', return_value=snapshot_dir
        ) as mock_download,
    ):
      dataset = librispeech.LibriSpeechDataset(
          split='test_other', streaming=True
      )
      self.assertTrue(dataset.streaming)
      self.assertLen(dataset, 2)
      self.assertIn(
          f'openslr/librispeech_asr@{_FAKE_COMMIT_SHA}',
          dataset.metadata.description,
      )
      mock_api.dataset_info.assert_called_once_with(
          repo_id='openslr/librispeech_asr', revision='main', token=None
      )
      expected_download_kwargs = dict(
          repo_id='openslr/librispeech_asr',
          repo_type='dataset',
          revision=_FAKE_COMMIT_SHA,
          allow_patterns=[
              'other/test-*.parquet',
              'other/test.parquet',
              'other/test/*.parquet',
          ],
          token=None,
      )
      mock_download.assert_called_once_with(**expected_download_kwargs)

      with test_pipeline.TestPipeline() as p:
        projected = (
            p
            | dataset.get_task_sounds_beam()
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
        )

      # Worker download also pins to the resolved commit SHA with token=None.
      self.assertGreaterEqual(mock_download.call_count, 2)
      for call in mock_download.call_args_list:
        self.assertEqual(call.kwargs, expected_download_kwargs)

  def test_hf_pre_pinned_sha_skips_dataset_info_rpc(self):
    snapshot_dir = os.path.join(self.temp_dir, 'hf_pinned')
    shard_path = os.path.join(snapshot_dir, 'clean', 'test.parquet')
    _write_librispeech_parquet(shard_path, self.records[:1])

    with (
        mock.patch.object(huggingface_hub, 'HfApi') as mock_api_cls,
        mock.patch.object(
            huggingface_hub, 'snapshot_download', return_value=snapshot_dir
        ) as mock_download,
    ):
      dataset = librispeech.LibriSpeechDataset(
          split='test_clean', streaming=True, revision=_FAKE_COMMIT_SHA
      )
      self.assertLen(dataset, 1)
    mock_api_cls.assert_not_called()
    mock_download.assert_called_once()

  def test_hf_unresolvable_sha_raises(self):
    mock_api = mock.MagicMock()
    mock_api.dataset_info.return_value = py_types.SimpleNamespace(sha=None)
    with mock.patch.object(huggingface_hub, 'HfApi', return_value=mock_api):
      dataset = librispeech.LibriSpeechDataset(
          split='test_clean', streaming=True
      )
      with self.assertRaisesRegex(ValueError, 'Could not resolve commit SHA'):
        dataset.get_task_data()

  def test_token_not_pickled_evicts_streaming_cache_and_rejected_in_beam(self):
    snapshot_dir = os.path.join(self.temp_dir, 'hf_pickle')
    shard_path = os.path.join(snapshot_dir, 'clean', 'test.parquet')
    _write_librispeech_parquet(shard_path, self.records)

    with mock.patch.object(
        huggingface_hub, 'snapshot_download', return_value=snapshot_dir
    ):
      dataset = librispeech.LibriSpeechDataset(
          split='test_clean',
          streaming=True,
          revision=_FAKE_COMMIT_SHA,
          token='hf_secret_token',
      )
      _ = dataset.get_sound({'id': self.ids[0]})
      self.assertIsNotNone(dataset._snapshot_dir)
      self.assertIsNotNone(dataset._audio_cache)
      self.assertNotEmpty(dataset._id_to_parquet_entry)

      # pylint: disable=g-unsafe-pickle-load
      unpickled = pickle.loads(pickle.dumps(dataset))
      # pylint: enable=g-unsafe-pickle-load
      self.assertIsNone(unpickled.token)
      self.assertIsNone(unpickled._snapshot_dir)
      self.assertIsNone(unpickled._parquet_paths)
      self.assertIsNone(unpickled._task_data)
      self.assertIsNone(unpickled._audio_cache)
      self.assertEmpty(unpickled._id_to_parquet_entry)
      self.assertEqual(unpickled._resolved_revision, _FAKE_COMMIT_SHA)

      reloaded = unpickled.get_sound({'id': self.ids[1]})
      self.assertEqual(reloaded.context.id, self.ids[1])
      np.testing.assert_allclose(
          reloaded.waveform, self.waveforms[1], atol=1e-4
      )

      with self.assertRaisesRegex(ValueError, 'token'):
        dataset.get_task_sounds_beam()

  def test_local_parquet_beam_loading_and_stereo_downmix(self):
    stereo = np.stack([self.waveforms[0], self.waveforms[0] * 0.5], axis=1)
    buf = io.BytesIO()
    soundfile.write(buf, stereo, 16000, format='WAV', subtype='PCM_16')
    shard = os.path.join(self.temp_dir, 'clean', 'test.parquet')
    _write_librispeech_parquet(
        shard,
        [{
            'file': 'stereo.wav',
            'audio': {'bytes': buf.getvalue(), 'path': 'stereo.wav'},
            'text': 'HELLO STEREO',
            'speaker_id': 42,
            'chapter_id': 1,
            'id': '42-1-0000',
        }],
    )
    dataset = librispeech.LibriSpeechDataset(
        split='test_clean', base_path=self.temp_dir
    )
    expected = self.waveforms[0] * 0.75
    with test_pipeline.TestPipeline() as p:
      pcoll = p | dataset.get_task_sounds_beam()
      beam_util.assert_that(pcoll, _make_stereo_matcher(expected))

  def test_empty_parquet_shard_returns_context_columns(self):
    empty_shard = os.path.join(self.temp_dir, 'empty.parquet')
    _write_librispeech_parquet(empty_shard, [])
    dataset = librispeech.LibriSpeechDataset(
        split='test_clean', base_path=empty_shard
    )
    task_data = dataset.get_task_data()
    self.assertEmpty(task_data)
    self.assertEqual(
        list(task_data.columns), list(librispeech._SOUND_CONTEXT_COLUMNS)
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='missing_id',
          row={'text': 'HELLO'},
          error_regex='Missing required `id`',
      ),
      dict(
          testcase_name='missing_text',
          row={'id': '1-2-0000', 'text': None},
          error_regex='Missing required `text`',
      ),
  )
  def test_row_to_context_rejects_missing_fields(
      self, row: Mapping[str, Any], error_regex: str
  ):
    with self.assertRaisesRegex(ValueError, error_regex):
      librispeech._row_to_context(row)

  @parameterized.named_parameters(
      dict(
          testcase_name='empty_bytes',
          audio_cell={'bytes': b''},
          error_regex='Empty audio bytes',
      ),
      dict(
          testcase_name='non_bytes_payload',
          audio_cell={'bytes': None},
          error_regex='embedded audio bytes',
      ),
  )
  def test_extract_audio_bytes_rejects_invalid_cells(
      self, audio_cell: Any, error_regex: str
  ):
    with self.assertRaisesRegex(ValueError, error_regex):
      librispeech._extract_audio_bytes(audio_cell)

  def test_validation_and_error_cases(self):
    with self.assertRaises(ValueError):
      librispeech.LibriSpeechDataset(
          split='invalid_split', base_path=self.temp_dir
      )
    with self.assertRaisesRegex(ValueError, 'Cannot specify both'):
      librispeech.LibriSpeechDataset(
          split='test_clean', base_path=self.temp_dir, streaming=True
      )
    with self.assertRaisesRegex(ValueError, 'non-empty'):
      librispeech.LibriSpeechDataset(split='test_clean', base_path='')
    with flagsaver.flagsaver(dataset_basepath=''):
      with self.assertRaisesRegex(ValueError, 'non-empty'):
        librispeech.LibriSpeechDataset(split='test_clean')

    # Missing local directory raises FileNotFoundError mentioning patterns.
    missing = librispeech.LibriSpeechDataset(
        split='test_clean',
        base_path=os.path.join(self.temp_dir, 'missing'),
    )
    with self.assertRaisesRegex(FileNotFoundError, 'clean/test'):
      missing.get_task_data()

    # Duplicate record IDs raise ValueError.
    dup_shard = os.path.join(self.temp_dir, 'dup.parquet')
    _write_librispeech_parquet(dup_shard, [self.records[0], self.records[0]])
    dup_ds = librispeech.LibriSpeechDataset(
        split='test_clean', base_path=dup_shard
    )
    with self.assertRaisesRegex(ValueError, 'Duplicate record id'):
      dup_ds.get_task_data()

    # Unknown record ID in get_sound raises ValueError.
    single_shard = os.path.join(self.temp_dir, 'single.parquet')
    _write_librispeech_parquet(single_shard, self.records[:1])
    single_ds = librispeech.LibriSpeechDataset(
        split='test_clean', base_path=single_shard
    )
    with self.assertRaisesRegex(ValueError, 'not found in dataset'):
      single_ds.get_sound({'id': 'missing-id'})


if __name__ == '__main__':
  absltest.main()
