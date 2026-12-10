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

"""Tests for the Doppelganger dataset loader."""

import os
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
from mseb import types
from mseb.datasets import doppelganger
from mseb.datasets.doppelganger_testutil import create_mock_dataset


class DoppelgangerDatasetTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.base_dir = self.create_tempdir().full_path
    create_mock_dataset(self.base_dir)
    self.dataset = doppelganger.DoppelgangerDataset(
        split='test', base_path=self.base_dir
    )

  def test_metadata_loading(self):
    self.assertLen(self.dataset, 3)
    self.assertEqual(
        self.dataset.get_task_data()['pair_id'].tolist(),
        [
            '1',
            '2',
            '3',
        ],
    )

  def test_domain_sounds(self):
    record = self.dataset.get_task_data().iloc[0].to_dict()
    real = self.dataset.get_real_sound(record)
    synthetic = self.dataset.get_synthetic_sound(record)

    self.assertIsInstance(real, types.Sound)
    self.assertEqual(real.context.id, 'real:1')
    self.assertLen(real.waveform, 8000)
    self.assertEqual(synthetic.context.id, 'synthetic:1')
    self.assertLen(synthetic.waveform, 4000)

  def test_get_sound_requires_domain(self):
    record = self.dataset.get_task_data().iloc[0].to_dict()
    with self.assertRaisesRegex(ValueError, 'must include a domain'):
      self.dataset.get_sound(record)

  def test_split_validation(self):
    with self.assertRaisesRegex(ValueError, 'Split must be test'):
      doppelganger.DoppelgangerDataset(split='train', base_path=self.base_dir)

  def test_filter_fn(self):
    filtered = doppelganger.DoppelgangerDataset(
        split='test',
        base_path=self.base_dir,
        filter_fn=lambda pair_id: str(pair_id) in {'1', '3'},
    )
    self.assertEqual(filtered.get_task_data()['pair_id'].tolist(), ['1', '3'])

  def test_default_base_path_resolution(self):
    with flagsaver.flagsaver(dataset_basepath=None):
      with mock.patch.object(
          doppelganger, 'DEFAULT_BASE_PATH', self.base_dir
      ):
        ds = doppelganger.DoppelgangerDataset(split='test')
        self.assertEqual(ds.base_path, self.base_dir)
        self.assertLen(ds, 3)

  def test_default_base_path_missing_files_raises(self):
    empty_dir = self.create_tempdir().full_path
    with flagsaver.flagsaver(dataset_basepath=None):
      with mock.patch.object(doppelganger, 'DEFAULT_BASE_PATH', empty_dir):
        with self.assertRaisesRegex(
            FileNotFoundError, 'Doppelganger metadata not found'
        ):
          doppelganger.DoppelgangerDataset(split='test')

  def test_streaming_bypasses_default_base_path(self):
    empty_dir = self.create_tempdir().full_path
    mock_df = self.dataset.get_task_data().copy()
    metadata_csv = os.path.join(self.base_dir, 'mseb', 'test.csv')
    real_wav = os.path.join(
        self.base_dir, str(mock_df.iloc[0]['real_audio_path'])
    )
    with flagsaver.flagsaver(dataset_basepath=None):
      with (
          mock.patch.object(doppelganger, 'DEFAULT_BASE_PATH', empty_dir),
          mock.patch.object(
              doppelganger,
              'hf_hub_download',
              autospec=True,
              side_effect=[metadata_csv, real_wav],
          ) as mock_hf_download,
      ):
        ds = doppelganger.DoppelgangerDataset(
            split='test',
            streaming=True,
            filter_fn=lambda pair_id: str(pair_id) == '1',
        )
        self.assertIsNone(ds.base_path)
        self.assertLen(ds, 1)
        sound = ds.get_real_sound(ds.get_task_data().iloc[0].to_dict())
        self.assertEqual(sound.context.id, 'real:1')
        self.assertEqual(mock_hf_download.call_count, 2)
        self.assertEqual(
            mock_hf_download.call_args_list[0].kwargs['revision'],
            doppelganger._REVISION,
        )

  def test_streaming_rejects_untrusted_audio_repo_id(self):
    empty_dir = self.create_tempdir().full_path
    metadata_csv = os.path.join(self.base_dir, 'mseb', 'test.csv')
    with flagsaver.flagsaver(dataset_basepath=None):
      with (
          mock.patch.object(doppelganger, 'DEFAULT_BASE_PATH', empty_dir),
          mock.patch.object(
              doppelganger,
              'hf_hub_download',
              autospec=True,
              return_value=metadata_csv,
          ) as mock_hf_download,
      ):
        ds = doppelganger.DoppelgangerDataset(split='test', streaming=True)
        record = ds.get_task_data().iloc[0].to_dict()
        record['real_repo_id'] = 'untrusted/evil_repo'
        with self.assertRaisesRegex(ValueError, 'Unexpected Doppelganger'):
          ds.get_real_sound(record)
        mock_hf_download.assert_called_once()

  def test_streaming_rejects_unpinned_audio_revision(self):
    empty_dir = self.create_tempdir().full_path
    metadata_csv = os.path.join(self.base_dir, 'mseb', 'test.csv')
    bad_revisions: tuple[Any, ...] = (
        'main',
        'mseb-v1',
        'ccf1acaff12f',
        'z' * 40,
        'ccf1acaff12f3f4a4c10052dddafbb6d22152c9b\n',
        '',
        None,
        float('nan'),
    )
    with flagsaver.flagsaver(dataset_basepath=None):
      with (
          mock.patch.object(doppelganger, 'DEFAULT_BASE_PATH', empty_dir),
          mock.patch.object(
              doppelganger,
              'hf_hub_download',
              autospec=True,
              return_value=metadata_csv,
          ) as mock_hf_download,
      ):
        ds = doppelganger.DoppelgangerDataset(split='test', streaming=True)
        base_record = ds.get_task_data().iloc[0].to_dict()
        for bad_revision in bad_revisions:
          with self.subTest(bad_revision=bad_revision):
            record = dict(base_record, real_revision=bad_revision)
            with self.assertRaisesRegex(ValueError, 'Invalid Doppelganger'):
              ds.get_real_sound(record)
        mock_hf_download.assert_called_once()

  def test_rejects_invalid_relative_audio_paths(self):
    bad_paths: tuple[Any, ...] = (
        '',
        '.',
        '..',
        '../secret.wav',
        'sub/../../secret.wav',
        '/etc/passwd',
        r'sub\file.wav',
        'a\x00b.wav',
        'C:foo.wav',
        None,
        float('nan'),
    )
    base_record = self.dataset.get_task_data().iloc[0].to_dict()
    for bad_path in bad_paths:
      with self.subTest(local_bad_path=bad_path):
        record = dict(base_record, real_audio_path=bad_path)
        with self.assertRaisesRegex(ValueError, 'Invalid relative audio path'):
          self.dataset.get_real_sound(record)

    empty_dir = self.create_tempdir().full_path
    metadata_csv = os.path.join(self.base_dir, 'mseb', 'test.csv')
    with flagsaver.flagsaver(dataset_basepath=None):
      with (
          mock.patch.object(doppelganger, 'DEFAULT_BASE_PATH', empty_dir),
          mock.patch.object(
              doppelganger,
              'hf_hub_download',
              autospec=True,
              return_value=metadata_csv,
          ) as mock_hf_download,
      ):
        streaming_ds = doppelganger.DoppelgangerDataset(
            split='test', streaming=True
        )
        for bad_path in (None, float('nan'), '../secret.wav', '/etc/passwd'):
          with self.subTest(streaming_bad_path=bad_path):
            record = dict(base_record, real_audio_path=bad_path)
            with self.assertRaisesRegex(
                ValueError, 'Invalid relative audio path'
            ):
              streaming_ds.get_real_sound(record)
        mock_hf_download.assert_called_once()

  def test_local_audio_rejects_symlink_escape(self):
    outside_dir = self.create_tempdir().full_path
    outside_wav = os.path.join(outside_dir, 'secret.wav')
    with open(outside_wav, 'wb') as f:
      f.write(b'secret')
    symlink_path = os.path.join(self.base_dir, 'audio', 'escape.wav')
    os.symlink(outside_wav, symlink_path)
    record = self.dataset.get_task_data().iloc[0].to_dict()
    record['real_audio_path'] = 'audio/escape.wav'
    with self.assertRaisesRegex(ValueError, 'escapes dataset directory'):
      self.dataset.get_real_sound(record)

  @parameterized.named_parameters(
      dict(
          testcase_name='explicit_base_path',
          use_explicit_arg=True,
          use_flag=False,
      ),
      dict(
          testcase_name='dataset_basepath_flag',
          use_explicit_arg=False,
          use_flag=True,
      ),
  )
  def test_streaming_honors_local_base_path(
      self, use_explicit_arg: bool, use_flag: bool
  ):
    base_path = self.base_dir if use_explicit_arg else None
    flag_basepath = self.base_dir if use_flag else None
    with flagsaver.flagsaver(dataset_basepath=flag_basepath):
      with mock.patch.object(
          doppelganger, 'hf_hub_download', autospec=True
      ) as mock_hf_download:
        ds = doppelganger.DoppelgangerDataset(
            split='test', base_path=base_path, streaming=True
        )
        self.assertEqual(ds.base_path, self.base_dir)
        sound = ds.get_real_sound(ds.get_task_data().iloc[0].to_dict())
        self.assertEqual(sound.context.id, 'real:1')
        mock_hf_download.assert_not_called()

  def test_is_member_of_debug_true(self):
    for pair_id in (
        '168765981935',
        '204643997502',
        '218906114721',
        '224092971726',
        '292264958284',
    ):
      with self.subTest(pair_id=pair_id):
        self.assertTrue(doppelganger.is_member_of_debug(pair_id))
        self.assertTrue(doppelganger.is_member_of_debug(int(pair_id)))

  def test_is_member_of_debug_false(self):
    self.assertFalse(doppelganger.is_member_of_debug('non_existent_id'))
    self.assertFalse(doppelganger.is_member_of_debug(''))


if __name__ == '__main__':
  absltest.main()
