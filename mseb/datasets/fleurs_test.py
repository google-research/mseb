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

"""Tests for Fleurs Parquet and Hugging Face dataset loader."""

import dataclasses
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
from mseb.datasets import fleurs
from mseb.datasets import fleurs_testutil
import numpy as np

_TEST_COMMIT_SHA = '0123456789abcdef0123456789abcdef01234567'


class FleursParquetDatasetTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.temp_dir = self.create_tempdir().full_path

    rng = np.random.default_rng(0)
    self.waveforms = [
        rng.uniform(-0.8, 0.8, size=1600).astype(np.float32),
        rng.uniform(-0.8, 0.8, size=2400).astype(np.float32),
    ]
    self.shard_path = os.path.join(
        self.temp_dir, 'parquet-data', 'en_us', 'test-00000-of-00001.parquet'
    )
    fleurs_testutil.write_parquet_shard(
        self.shard_path,
        [
            fleurs_testutil.make_parquet_row(
                1, 'dir/a.wav', 'hello world', self.waveforms[0]
            ),
            fleurs_testutil.make_parquet_row(
                2, 'dir/b.wav', 'goodbye world', self.waveforms[1]
            ),
        ],
    )

  def test_local_parquet_loading_metadata_and_get_sound(self):
    dataset = fleurs.FleursDataset(
        locale='en_us', split='test', base_path=self.temp_dir
    )
    self.addCleanup(dataset.close)
    self.assertFalse(dataset.streaming)
    self.assertLen(dataset, 2)
    self.assertEqual(dataset.metadata.license, 'CC BY 4.0')
    self.assertEqual(
        dataset.metadata.homepage,
        'https://huggingface.co/datasets/google/fleurs',
    )

    task_data = dataset.get_task_data()
    expected_columns = [
        f.name for f in dataclasses.fields(types.SoundContextParams)
    ]
    self.assertEqual(list(task_data.columns), expected_columns)
    self.assertEqual(list(task_data['id']), ['1:a.wav', '2:b.wav'])
    self.assertEqual(list(task_data['text']), ['hello world', 'goodbye world'])

    sound_full = dataset.get_sound(task_data.iloc[0].to_dict())
    self.assertEqual(sound_full.context.id, '1:a.wav')
    self.assertEqual(sound_full.context.text, 'hello world')
    self.assertEqual(sound_full.context.language, 'en_us')
    self.assertEqual(sound_full.context.language_name, 'English')
    self.assertEqual(sound_full.context.speaker_gender, 1)
    self.assertEqual(sound_full.context.sample_rate, 16000)
    self.assertEqual(sound_full.context.length, 1600)
    np.testing.assert_allclose(sound_full.waveform, self.waveforms[0])

    # Minimal dict with only `id` also resolves full context and waveform.
    sound_min = dataset.get_sound({'id': '2:b.wav'})
    self.assertEqual(sound_min.context.id, '2:b.wav')
    self.assertEqual(sound_min.context.text, 'goodbye world')
    self.assertEqual(sound_min.context.length, 2400)
    np.testing.assert_allclose(sound_min.waveform, self.waveforms[1])

    # Explicit file path works too.
    direct = fleurs.FleursDataset(
        locale='en_us', split='test', base_path=self.shard_path
    )
    self.addCleanup(direct.close)
    self.assertLen(direct, 2)

  def test_audio_path_fallback_and_nullable_metadata(self):
    main_root = os.path.join(self.temp_dir, 'hf_main')
    shard = os.path.join(
        main_root, 'parquet-data', 'en_us', 'test-00000-of-00001.parquet'
    )
    fleurs_testutil.write_parquet_shard(
        shard,
        [
            fleurs_testutil.make_parquet_row(
                7,
                None,
                'fallback path',
                self.waveforms[0],
                gender=None,
                language=None,
                audio_path='nested/clip_7.wav',
            ),
        ],
    )
    dataset = fleurs.FleursDataset(
        locale='en_us', split='test', base_path=main_root
    )
    self.addCleanup(dataset.close)
    task_data = dataset.get_task_data()
    self.assertEqual(list(task_data['id']), ['7:clip_7.wav'])
    sound = dataset.get_sound({'id': '7:clip_7.wav'})
    self.assertEqual(sound.context.text, 'fallback path')
    self.assertIsNone(sound.context.speaker_gender)
    self.assertIsNone(sound.context.language_name)
    np.testing.assert_allclose(sound.waveform, self.waveforms[0])

  def test_extract_audio_bytes_accepts_raw_bytes(self):
    raw_wav = fleurs_testutil.wav_bytes(self.waveforms[0])
    self.assertEqual(fleurs._extract_audio_bytes(raw_wav), raw_wav)

  def test_local_parquet_multi_shard_and_row_group_caching(self):
    flat_root = os.path.join(self.temp_dir, 'multi')
    rng = np.random.default_rng(7)
    w0 = rng.uniform(-0.5, 0.5, size=800).astype(np.float32)
    w1 = rng.uniform(-0.5, 0.5, size=800).astype(np.float32)
    w2 = rng.uniform(-0.5, 0.5, size=800).astype(np.float32)
    w3 = rng.uniform(-0.5, 0.5, size=800).astype(np.float32)

    shard0 = os.path.join(
        flat_root, 'parquet-data', 'en_us', 'test-00000-of-00002.parquet'
    )
    shard1 = os.path.join(
        flat_root, 'parquet-data', 'en_us', 'test-00001-of-00002.parquet'
    )
    fleurs_testutil.write_parquet_shard(
        shard0,
        [
            fleurs_testutil.make_parquet_row(10, 's0_a.wav', 'first', w0),
            fleurs_testutil.make_parquet_row(11, 's0_b.wav', 'second', w1),
            fleurs_testutil.make_parquet_row(12, 's0_c.wav', 'third', w2),
        ],
        row_group_size=2,
    )
    fleurs_testutil.write_parquet_shard(
        shard1,
        [fleurs_testutil.make_parquet_row(20, 's1_a.wav', 'fourth', w3)],
        row_group_size=1,
    )

    dataset = fleurs.FleursDataset(
        locale='en_us', split='test', base_path=flat_root
    )
    self.addCleanup(dataset.close)
    task_data = dataset.get_task_data()
    self.assertEqual(
        list(task_data['id']),
        ['10:s0_a.wav', '11:s0_b.wav', '12:s0_c.wav', '20:s1_a.wav'],
    )

    with mock.patch.object(
        fleurs,
        '_read_parquet_row_group_audio',
        autospec=True,
        wraps=fleurs._read_parquet_row_group_audio,
    ) as mock_read_rg:
      s0 = dataset.get_sound({'id': '10:s0_a.wav'})
      s1 = dataset.get_sound({'id': '11:s0_b.wav'})
      self.assertEqual(s0.context.text, 'first')
      self.assertEqual(s1.context.text, 'second')
      np.testing.assert_allclose(s0.waveform, w0)
      np.testing.assert_allclose(s1.waveform, w1)
      # Both rows share (shard0, row_group=0): audio column read only once.
      self.assertEqual(mock_read_rg.call_count, 1)

      # Second row group in shard0 causes a cache miss.
      s2 = dataset.get_sound({'id': '12:s0_c.wav'})
      self.assertEqual(s2.context.text, 'third')
      np.testing.assert_allclose(s2.waveform, w2)
      self.assertEqual(mock_read_rg.call_count, 2)

      # Cross-shard lookup evicts the shard0 row group.
      s3 = dataset.get_sound({'id': '20:s1_a.wav'})
      self.assertEqual(s3.context.text, 'fourth')
      np.testing.assert_allclose(s3.waveform, w3)
      self.assertEqual(mock_read_rg.call_count, 3)

      dataset.close()
      _ = dataset.get_sound({'id': '20:s1_a.wav'})
      self.assertEqual(mock_read_rg.call_count, 4)

  def test_missing_split_or_locale_raises_file_not_found(self):
    # `train` shards do not satisfy `test` split.
    train_only = os.path.join(self.temp_dir, 'train_only')
    fleurs_testutil.write_parquet_shard(
        os.path.join(
            train_only,
            'parquet-data',
            'en_us',
            'train-00000-of-00001.parquet',
        ),
        [fleurs_testutil.make_parquet_row(1, 'a.wav', 'hi', self.waveforms[0])],
    )
    train_only_ds = fleurs.FleursDataset(
        locale='en_us', split='test', base_path=train_only
    )
    self.addCleanup(train_only_ds.close)
    with self.assertRaises(FileNotFoundError):
      train_only_ds.get_task_data()

    # Different locale under the same root does not satisfy `fr_fr`.
    missing_locale_ds = fleurs.FleursDataset(
        locale='fr_fr', split='test', base_path=self.temp_dir
    )
    self.addCleanup(missing_locale_ds.close)
    with self.assertRaises(FileNotFoundError):
      missing_locale_ds.get_task_data()

  def test_explicit_glob_pattern_loading(self):
    for pattern in (
        os.path.join(self.temp_dir, 'parquet-data', 'en_us', '*.parquet'),
        os.path.join(self.temp_dir, 'parquet-data', 'en_us', 'test-*'),
        os.path.join(self.temp_dir, 'parquet-data', '*', 'test-*.parquet'),
    ):
      glob_ds = fleurs.FleursDataset(
          locale='en_us', split='test', base_path=pattern
      )
      self.addCleanup(glob_ds.close)
      self.assertLen(glob_ds, 2)

  def test_get_sound_before_get_task_data_lazily_builds_index(self):
    dataset = fleurs.FleursDataset(
        locale='en_us', split='test', base_path=self.temp_dir
    )
    self.addCleanup(dataset.close)
    sound = dataset.get_sound({'id': '2:b.wav'})
    self.assertEqual(sound.context.id, '2:b.wav')
    np.testing.assert_allclose(sound.waveform, self.waveforms[1])

  def test_stereo_audio_downmixed_to_mono(self):
    stereo_path = os.path.join(self.temp_dir, 'stereo', 'test.parquet')
    left = np.full((160, 1), 0.2, dtype=np.float32)
    right = np.full((160, 1), 0.6, dtype=np.float32)
    stereo = np.concatenate([left, right], axis=1)
    fleurs_testutil.write_parquet_shard(
        stereo_path,
        [fleurs_testutil.make_parquet_row(5, 'stereo.wav', 'stereo', stereo)],
    )
    dataset = fleurs.FleursDataset(
        locale='en_us', split='test', base_path=stereo_path
    )
    self.addCleanup(dataset.close)
    sound = dataset.get_sound({'id': '5:stereo.wav'})
    self.assertEqual(sound.waveform.ndim, 1)
    np.testing.assert_allclose(
        sound.waveform, np.full(160, 0.4, dtype=np.float32)
    )

  def test_get_task_sounds_beam_parquet(self):
    dataset = fleurs.FleursDataset(
        locale='en_us', split='test', base_path=self.temp_dir
    )
    self.addCleanup(dataset.close)
    with test_pipeline.TestPipeline() as p:
      pcoll = (
          p
          | dataset.get_task_sounds_beam()
          | 'ExtractSummary'
          >> beam.Map(
              lambda s: (
                  s.context.id,
                  s.context.text,
                  s.context.language,
                  s.context.length,
              )
          )
      )
      beam_util.assert_that(
          pcoll,
          beam_util.equal_to([
              ('1:a.wav', 'hello world', 'en_us', 1600),
              ('2:b.wav', 'goodbye world', 'en_us', 2400),
          ]),
      )

  def test_streaming_hf_parquet_resolves_sha_pins_beam_and_ignores_flag(self):
    hf_snapshot = os.path.join(self.temp_dir, 'hf_snapshot')
    fleurs_testutil.write_parquet_shard(
        os.path.join(
            hf_snapshot, 'parquet-data', 'en_us', 'test-00000-of-00001.parquet'
        ),
        [
            fleurs_testutil.make_parquet_row(
                3, 'c.wav', 'third', self.waveforms[0]
            ),
        ],
    )

    with (
        flagsaver.flagsaver(dataset_basepath='/ignored/flag/path'),
        mock.patch.object(
            huggingface_hub.HfApi,
            'dataset_info',
            autospec=True,
            return_value=py_types.SimpleNamespace(sha=_TEST_COMMIT_SHA),
        ) as mock_info,
        mock.patch.object(
            huggingface_hub,
            'snapshot_download',
            autospec=True,
            return_value=hf_snapshot,
        ) as mock_snap,
    ):
      dataset = fleurs.FleursDataset(
          locale='en_us', split='test', streaming=True
      )
      self.addCleanup(dataset.close)
      self.assertTrue(dataset.streaming)
      self.assertIsNone(dataset.base_path)
      task_data = dataset.get_task_data()
      self.assertEqual(list(task_data['id']), ['3:c.wav'])
      self.assertEqual(list(task_data['text']), ['third'])
      self.assertIn(_TEST_COMMIT_SHA, dataset.metadata.description)
      sound = dataset.get_sound({'id': '3:c.wav'})
      self.assertEqual(sound.context.text, 'third')
      mock_info.assert_called_once_with(
          mock.ANY, repo_id='google/fleurs', revision='main', token=None
      )
      mock_snap.assert_called_once_with(
          repo_id='google/fleurs',
          repo_type='dataset',
          revision=_TEST_COMMIT_SHA,
          allow_patterns=[
              'parquet-data/en_us/test-*.parquet',
              'parquet-data/en_us/test.parquet',
          ],
          token=None,
      )

      # Beam worker pins snapshot_download to the HfApi-resolved commit SHA.
      with test_pipeline.TestPipeline() as p:
        pcoll = (
            p
            | dataset.get_task_sounds_beam()
            | 'Extract' >> beam.Map(lambda s: (s.context.id, s.context.text))
        )
        beam_util.assert_that(pcoll, beam_util.equal_to([('3:c.wav', 'third')]))
      self.assertGreaterEqual(mock_snap.call_count, 2)
      self.assertEqual(
          mock_snap.call_args_list[-1].kwargs['revision'], _TEST_COMMIT_SHA
      )
      self.assertIsNone(mock_snap.call_args_list[-1].kwargs['token'])

  def test_streaming_unresolvable_sha_raises_value_error(self):
    with mock.patch.object(
        huggingface_hub.HfApi,
        'dataset_info',
        autospec=True,
        return_value=py_types.SimpleNamespace(sha=None),
    ):
      dataset = fleurs.FleursDataset(
          locale='en_us', split='test', streaming=True
      )
      self.addCleanup(dataset.close)
      with self.assertRaisesRegex(ValueError, 'Could not resolve commit SHA'):
        dataset.get_task_data()

  def test_streaming_with_pinned_sha_skips_dataset_info_rpc(self):
    with (
        mock.patch.object(
            huggingface_hub.HfApi, 'dataset_info', autospec=True
        ) as mock_info,
        mock.patch.object(
            huggingface_hub,
            'snapshot_download',
            autospec=True,
            return_value=self.temp_dir,
        ) as mock_snap,
    ):
      dataset = fleurs.FleursDataset(
          locale='en_us',
          split='test',
          streaming=True,
          revision=_TEST_COMMIT_SHA,
      )
      self.addCleanup(dataset.close)
      self.assertLen(dataset, 2)
      mock_info.assert_not_called()
      mock_snap.assert_called_once_with(
          repo_id='google/fleurs',
          repo_type='dataset',
          revision=_TEST_COMMIT_SHA,
          allow_patterns=[
              'parquet-data/en_us/test-*.parquet',
              'parquet-data/en_us/test.parquet',
          ],
          token=None,
      )

  def test_default_base_path_none_falls_back_to_hf_parquet(self):
    with (
        flagsaver.flagsaver(dataset_basepath=None),
        mock.patch.object(fleurs, 'DEFAULT_BASE_PATH', None),
        mock.patch.object(
            huggingface_hub.HfApi,
            'dataset_info',
            autospec=True,
            return_value=py_types.SimpleNamespace(sha=_TEST_COMMIT_SHA),
        ),
        mock.patch.object(
            huggingface_hub,
            'snapshot_download',
            autospec=True,
            return_value=self.temp_dir,
        ),
    ):
      dataset = fleurs.FleursDataset(locale='en_us', split='test')
      self.addCleanup(dataset.close)
      self.assertTrue(dataset.streaming)
      self.assertIsNone(dataset.base_path)
      self.assertLen(dataset, 2)

  def test_pickle_roundtrip_parquet_local_and_streaming(self):
    dataset = fleurs.FleursDataset(
        locale='en_us', split='test', base_path=self.temp_dir
    )
    self.addCleanup(dataset.close)
    dataset.get_task_data()
    _ = dataset.get_sound({'id': '1:a.wav'})

    restored = pickle.loads(pickle.dumps(dataset))  # pylint: disable=g-unsafe-pickle-load
    self.addCleanup(restored.close)
    sound = restored.get_sound({'id': '2:b.wav'})
    self.assertEqual(sound.context.id, '2:b.wav')
    np.testing.assert_allclose(sound.waveform, self.waveforms[1])

    with (
        mock.patch.object(
            huggingface_hub.HfApi,
            'dataset_info',
            autospec=True,
            return_value=py_types.SimpleNamespace(sha=_TEST_COMMIT_SHA),
        ),
        mock.patch.object(
            huggingface_hub,
            'snapshot_download',
            autospec=True,
            return_value=self.temp_dir,
        ),
    ):
      streaming_ds = fleurs.FleursDataset(
          locale='en_us', split='test', streaming=True, token='hf_test_secret'
      )
      self.addCleanup(streaming_ds.close)
      streaming_ds.get_task_data()
      restored_streaming = pickle.loads(pickle.dumps(streaming_ds))  # pylint: disable=g-unsafe-pickle-load
      self.addCleanup(restored_streaming.close)
      # Driver-local HF cache paths and plaintext tokens are cleared on pickle.
      self.assertIsNone(restored_streaming.token)
      self.assertIsNone(restored_streaming._snapshot_dir)
      self.assertIsNone(restored_streaming._parquet_paths)
      sound_s = restored_streaming.get_sound({'id': '1:a.wav'})
      self.assertEqual(sound_s.context.id, '1:a.wav')

  def test_streaming_beam_rejects_explicit_token(self):
    dataset = fleurs.FleursDataset(
        locale='en_us', split='test', streaming=True, token='hf_test_secret'
    )
    self.addCleanup(dataset.close)
    with self.assertRaisesRegex(ValueError, 'HF_TOKEN'):
      dataset.get_task_sounds_beam()

  @parameterized.named_parameters(
      dict(
          testcase_name='unknown_locale',
          kwargs={'locale': 'xx_yy', 'split': 'test'},
          flag_basepath=None,
          error_regex='Unknown FLEURS locale',
      ),
      dict(
          testcase_name='invalid_split',
          kwargs={'locale': 'en_us', 'split': 'dev'},
          flag_basepath=None,
          error_regex='Split must be one of',
      ),
      dict(
          testcase_name='base_path_and_streaming',
          kwargs={
              'locale': 'en_us',
              'split': 'test',
              'base_path': '/tmp/x',
              'streaming': True,
          },
          flag_basepath=None,
          error_regex='Cannot specify both base_path and streaming=True',
      ),
      dict(
          testcase_name='empty_base_path',
          kwargs={'locale': 'en_us', 'split': 'test', 'base_path': ''},
          flag_basepath=None,
          error_regex='non-empty',
      ),
      dict(
          testcase_name='empty_dataset_basepath_flag',
          kwargs={'locale': 'en_us', 'split': 'test'},
          flag_basepath='',
          error_regex='non-empty',
      ),
  )
  def test_invalid_constructor_args(
      self,
      kwargs: dict[str, Any],
      flag_basepath: str | None,
      error_regex: str,
  ):
    with flagsaver.flagsaver(dataset_basepath=flag_basepath):
      with self.assertRaisesRegex(ValueError, error_regex):
        fleurs.FleursDataset(**kwargs)

  def test_missing_local_parquet_does_not_fall_back_to_hf(self):
    missing_parquet = os.path.join(self.temp_dir, 'missing.parquet')
    with mock.patch.object(
        huggingface_hub, 'snapshot_download', autospec=True
    ) as mock_snap:
      missing_ds = fleurs.FleursDataset(
          locale='en_us', split='test', base_path=missing_parquet
      )
      self.addCleanup(missing_ds.close)
      with self.assertRaises(FileNotFoundError):
        missing_ds.get_task_data()
      mock_snap.assert_not_called()

  def test_empty_hf_snapshot_raises_file_not_found(self):
    empty_snap_dir = os.path.join(self.temp_dir, 'empty_snap')
    os.makedirs(empty_snap_dir)
    with (
        mock.patch.object(
            huggingface_hub.HfApi,
            'dataset_info',
            autospec=True,
            return_value=py_types.SimpleNamespace(sha=_TEST_COMMIT_SHA),
        ),
        mock.patch.object(
            huggingface_hub,
            'snapshot_download',
            autospec=True,
            return_value=empty_snap_dir,
        ),
    ):
      empty_hf_ds = fleurs.FleursDataset(
          locale='en_us', split='test', streaming=True
      )
      self.addCleanup(empty_hf_ds.close)
      with self.assertRaises(FileNotFoundError):
        empty_hf_ds.get_task_data()

  def test_empty_parquet_shard_returns_empty_dataframe(self):
    empty_shard = os.path.join(self.temp_dir, 'empty_rows.parquet')
    fleurs_testutil.write_parquet_shard(empty_shard, [])
    empty_shard_ds = fleurs.FleursDataset(
        locale='en_us', split='test', base_path=empty_shard
    )
    self.addCleanup(empty_shard_ds.close)
    self.assertEmpty(empty_shard_ds)
    self.assertEmpty(empty_shard_ds.get_task_data())

  def test_duplicate_record_id_raises_value_error(self):
    dup_shard = os.path.join(self.temp_dir, 'dup.parquet')
    fleurs_testutil.write_parquet_shard(
        dup_shard,
        [
            fleurs_testutil.make_parquet_row(
                1, 'a.wav', 'first', self.waveforms[0]
            ),
            fleurs_testutil.make_parquet_row(
                1, 'a.wav', 'second', self.waveforms[1]
            ),
        ],
    )
    dup_ds = fleurs.FleursDataset(
        locale='en_us', split='test', base_path=dup_shard
    )
    self.addCleanup(dup_ds.close)
    with self.assertRaisesRegex(ValueError, 'Duplicate record id'):
      dup_ds.get_task_data()

  def test_missing_record_id_raises_value_error(self):
    dataset = fleurs.FleursDataset(
        locale='en_us', split='test', base_path=self.temp_dir
    )
    self.addCleanup(dataset.close)
    with self.assertRaisesRegex(ValueError, 'not found in dataset'):
      dataset.get_sound({'id': 'missing:none.wav'})

  @parameterized.named_parameters(
      dict(
          testcase_name='empty_audio_bytes',
          row_kwargs={'path': 'a.wav', 'raw_audio_bytes': b''},
          trigger_sound=True,
          error_regex='Empty audio bytes',
      ),
      dict(
          testcase_name='none_audio_bytes',
          row_kwargs={'path': 'a.wav', 'omit_audio_bytes': True},
          trigger_sound=True,
          error_regex='embedded audio bytes; got NoneType',
      ),
      dict(
          testcase_name='missing_path',
          row_kwargs={'path': None, 'audio_path': ''},
          trigger_sound=False,
          error_regex='Missing required `path`',
      ),
  )
  def test_invalid_parquet_row_raises_value_error(
      self,
      row_kwargs: dict[str, Any],
      trigger_sound: bool,
      error_regex: str,
  ):
    bad_path = os.path.join(self.temp_dir, 'bad_row.parquet')
    waveform = None if trigger_sound else self.waveforms[0]
    row = fleurs_testutil.make_parquet_row(
        1, text='hi', waveform=waveform, **row_kwargs
    )
    fleurs_testutil.write_parquet_shard(bad_path, [row])
    dataset = fleurs.FleursDataset(
        locale='en_us', split='test', base_path=bad_path
    )
    self.addCleanup(dataset.close)
    with self.assertRaisesRegex(ValueError, error_regex):
      if trigger_sound:
        dataset.get_sound({'id': '1:a.wav'})
      else:
        dataset.get_task_data()


if __name__ == '__main__':
  absltest.main()
