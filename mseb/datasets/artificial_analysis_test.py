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
import os
import pickle
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
from mseb.datasets import artificial_analysis
import numpy as np
from scipy.io import wavfile


class ArtificialAnalysisDatasetTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.name = 'voxpopuli_cleaned_aa'
    self.base_path = self.create_tempdir().full_path
    os.makedirs(os.path.join(self.base_path, 'audio'))
    self.rows: list[dict[str, Any]] = [
        {
            'id': '20140414-0900-PLENARY-19-en_20140414-22:40:11_5',
            'gender': 'female',
            'duration': 1.0,
            'transcript': 'With extremism on the rise.',
            'language': 'en',
            'url': 'audio/a.wav',
            'dataset': 'voxpopuli_en_test',
            'file_name': 'a.wav',
        },
        {
            'id': '20090506-0900-PLENARY-15-en_20090506-22:00:22_10',
            'gender': 'male',
            'duration': 0.5,
            'transcript': 'They know that.',
            'language': 'en',
            'url': 'audio/b.wav',
            'dataset': 'voxpopuli_en_test',
            'file_name': 'b.wav',
        },
    ]
    with open(
        os.path.join(self.base_path, f'{self.name}_v1.jsonl'), 'w'
    ) as f:
      for row in self.rows:
        f.write(json.dumps(row) + '\n')
    for row in self.rows:
      num_samples = int(row['duration'] * 16000)
      wavfile.write(
          os.path.join(self.base_path, 'audio', row['file_name']),
          16000,
          np.random.uniform(-0.5, 0.5, size=num_samples).astype(np.float32),
      )

  def test_default_paths(self):
    dataset = artificial_analysis.ArtificialAnalysisDataset()
    self.assertIsNone(dataset.base_path)
    self.assertIsNone(dataset.manifest_path)
    self.assertIsNone(dataset.parent_manifest_path)
    self.assertTrue(dataset.streaming)
    self.assertEqual(dataset.beam_load_threads, 1)
    self.assertEqual(dataset.metadata.name, 'voxpopuli_cleaned_aa')

  def test_dataset_basepath_flag(self):
    with flagsaver.flagsaver(dataset_basepath=self.base_path):
      dataset = artificial_analysis.ArtificialAnalysisDataset(name=self.name)
    self.assertEqual(dataset.base_path, self.base_path)
    self.assertLen(dataset, 2)

  def test_loading(self):
    dataset = artificial_analysis.ArtificialAnalysisDataset(
        name=self.name, base_path=self.base_path
    )
    self.assertLen(dataset, 2)
    task_data = dataset.get_task_data()
    self.assertEqual(
        list(task_data['id']), [row['id'] for row in self.rows]
    )
    self.assertEqual(
        list(task_data['transcript']),
        [row['transcript'] for row in self.rows],
    )
    self.assertEqual(
        list(task_data['path']),
        [os.path.join(self.base_path, 'audio', 'a.wav'),
         os.path.join(self.base_path, 'audio', 'b.wav')],
    )
    self.assertEqual(list(task_data['split']), ['test', 'test'])

  def test_get_sound(self):
    dataset = artificial_analysis.ArtificialAnalysisDataset(
        name=self.name, base_path=self.base_path
    )
    record = dataset.get_task_data().iloc[1].to_dict()
    sound = dataset.get_sound(record)
    self.assertEqual(sound.context.id, self.rows[1]['id'])
    self.assertEqual(sound.context.sample_rate, 16000)
    self.assertLen(sound.waveform, 8000)
    self.assertEqual(sound.context.length, 8000)
    self.assertEqual(sound.context.text, self.rows[1]['transcript'])
    self.assertEqual(sound.context.language, 'en_us')
    self.assertAlmostEqual(sound.context.waveform_end_second, 0.5)

  def test_get_sound_resampled(self):
    dataset = artificial_analysis.ArtificialAnalysisDataset(
        name=self.name, base_path=self.base_path, target_sample_rate=8000
    )
    record = dataset.get_task_data().iloc[0].to_dict()
    sound = dataset.get_sound(record)
    self.assertEqual(sound.context.sample_rate, 8000)
    self.assertLen(sound.waveform, 8000)

  def test_earnings22_mp3_to_wav_resolution(self):
    base_path = self.create_tempdir().full_path
    os.makedirs(os.path.join(base_path, 'audio'))
    rows = [
        {
            'id': '4483046',
            'duration': 0.5,
            'transcript': 'Good morning and welcome.',
            'language': 'en',
            'url': 'audio/call_1.mp3',
            'dataset': 'earnings_22_full_test',
            'file_name': 'call_1.mp3',
        },
        {
            'id': '4474955',
            'duration': 0.5,
            'transcript': 'Thank you for standing by.',
            'language': 'en',
            'url': 'audio/call_2.mp3',
            'dataset': 'earnings_22_full_test',
            'file_name': 'call_2.mp3',
        },
    ]
    manifest_path = os.path.join(
        base_path, f'{artificial_analysis.EARNINGS22_CLEANED_AA}_v1.jsonl'
    )
    with open(manifest_path, 'w') as f:
      for row in rows:
        f.write(json.dumps(row) + '\n')

    # Write a transcoded .wav sibling only for call_1.mp3.
    wav_path = os.path.join(base_path, 'audio', 'call_1.wav')
    wavfile.write(
        wav_path,
        24000,
        np.random.uniform(-0.5, 0.5, size=12000).astype(np.float32),
    )

    dataset = artificial_analysis.ArtificialAnalysisDataset(
        name=artificial_analysis.EARNINGS22_CLEANED_AA, base_path=base_path
    )
    self.assertEqual(dataset.metadata.name, 'earnings22_cleaned_aa')
    task_data = dataset.get_task_data()
    self.assertEqual(
        list(task_data['path']),
        [wav_path, os.path.join(base_path, 'audio', 'call_2.mp3')],
    )
    sound = dataset.get_sound(task_data.iloc[0].to_dict())
    self.assertEqual(sound.context.id, '4483046')
    self.assertEqual(sound.context.sample_rate, 24000)
    self.assertLen(sound.waveform, 12000)

  def test_earnings22_chunked_and_parent_task_data(self):
    base_path = self.create_tempdir().full_path
    os.makedirs(os.path.join(base_path, 'audio'))
    chunk_rows = [
        {
            'id': '4483046_chunk_0000',
            'parent_id': '4483046',
            'chunk_index': 0,
            'chunk_start_seconds': 0.0,
            'chunk_end_seconds': 0.5,
            'duration': 0.5,
            'language': 'en',
            'file_name': 'chunk_0.wav',
        },
    ]
    parent_rows = [
        {
            'id': '4483046',
            'duration': 0.5,
            'transcript': 'Good morning and welcome.',
            'language': 'en',
            'url': 'audio/call_1.mp3',
            'dataset': 'earnings_22_full_test',
            'file_name': 'call_1.mp3',
        },
    ]
    chunk_manifest = os.path.join(
        base_path,
        f'{artificial_analysis.EARNINGS22_CLEANED_AA_CHUNKED}_v1.jsonl',
    )
    with open(chunk_manifest, 'w') as f:
      for row in chunk_rows:
        f.write(json.dumps(row) + '\n')
    parent_manifest = os.path.join(
        base_path, f'{artificial_analysis.EARNINGS22_CLEANED_AA}_v1.jsonl'
    )
    with open(parent_manifest, 'w') as f:
      for row in parent_rows:
        f.write(json.dumps(row) + '\n')
    wavfile.write(
        os.path.join(base_path, 'audio', 'chunk_0.wav'),
        16000,
        np.random.uniform(-0.5, 0.5, size=8000).astype(np.float32),
    )

    dataset = artificial_analysis.ArtificialAnalysisDataset(
        name=artificial_analysis.EARNINGS22_CLEANED_AA_CHUNKED,
        base_path=base_path,
    )
    self.assertEqual(dataset.metadata.name, 'earnings22_cleaned_aa_chunked')
    self.assertEqual(dataset.parent_manifest_path, parent_manifest)
    task_data = dataset.get_task_data()
    self.assertLen(task_data, 1)
    self.assertEqual(task_data.iloc[0]['id'], '4483046_chunk_0000')
    self.assertEqual(task_data.iloc[0]['parent_id'], '4483046')
    sound = dataset.get_sound(task_data.iloc[0].to_dict())
    self.assertEqual(sound.context.id, '4483046_chunk_0000')
    self.assertIsNone(sound.context.text)

    parent_data = dataset.get_parent_task_data()
    self.assertLen(parent_data, 1)
    self.assertEqual(parent_data.iloc[0]['id'], '4483046')
    self.assertEqual(
        parent_data.iloc[0]['transcript'], 'Good morning and welcome.'
    )

    self.assertIsNone(dataset.__getstate__()['_task_data'])
    self.assertIsNone(dataset.__getstate__()['_parent_task_data'])
    restored = pickle.loads(pickle.dumps(dataset))  # pylint: disable=g-unsafe-pickle-load
    self.assertIsNone(restored._task_data)
    self.assertIsNone(restored._parent_task_data)
    self.assertEqual(restored.beam_load_threads, 16)
    restored_sound = restored.get_sound(task_data.iloc[0].to_dict())
    self.assertEqual(restored_sound.context.id, '4483046_chunk_0000')
    self.assertLen(restored.get_task_data(), 1)
    self.assertLen(restored.get_parent_task_data(), 1)

  def test_streaming_downloads_manifest_and_audio_lazily(self):
    def fake_download(repo_id: str, filename: str, repo_type: str) -> str:
      self.assertEqual(repo_id, 'ArtificialAnalysis/VoxPopuli-Cleaned-AA')
      self.assertEqual(repo_type, 'dataset')
      return os.path.join(self.base_path, filename)

    # Explicit streaming=True must ignore a process-global --dataset_basepath.
    with flagsaver.flagsaver(dataset_basepath='/ignored/flag/path'):
      with mock.patch.object(
          artificial_analysis,
          'hf_hub_download',
          autospec=True,
          side_effect=fake_download,
      ) as mock_download:
        dataset = artificial_analysis.ArtificialAnalysisDataset(
            name=self.name, streaming=True
        )
        self.assertIsNone(dataset.base_path)
        self.assertIsNone(dataset.manifest_path)
        self.assertIsNone(dataset.parent_manifest_path)
        self.assertTrue(dataset.streaming)
        self.assertEqual(dataset.beam_load_threads, 1)
        mock_download.assert_not_called()

        task_data = dataset.get_task_data()
        mock_download.assert_called_once_with(
            repo_id='ArtificialAnalysis/VoxPopuli-Cleaned-AA',
            filename='voxpopuli_cleaned_aa_v1.jsonl',
            repo_type='dataset',
        )
        self.assertEqual(
            list(task_data['path']), ['audio/a.wav', 'audio/b.wav']
        )

        restored = pickle.loads(pickle.dumps(dataset))  # pylint: disable=g-unsafe-pickle-load
        self.assertTrue(restored.streaming)
        self.assertEqual(restored.beam_load_threads, 1)
        sound = restored.get_sound(task_data.iloc[1].to_dict())
        self.assertEqual(sound.context.id, self.rows[1]['id'])
        self.assertLen(sound.waveform, 8000)
        self.assertEqual(mock_download.call_count, 2)
        mock_download.assert_called_with(
            repo_id='ArtificialAnalysis/VoxPopuli-Cleaned-AA',
            filename='audio/b.wav',
            repo_type='dataset',
        )

  def test_oss_default_base_path_none_enables_streaming(self):
    with flagsaver.flagsaver(dataset_basepath=None):
      with mock.patch.object(artificial_analysis, 'DEFAULT_BASE_PATH', None):
        dataset = artificial_analysis.ArtificialAnalysisDataset(name=self.name)
    self.assertIsNone(dataset.base_path)
    self.assertTrue(dataset.streaming)
    self.assertEqual(dataset.beam_load_threads, 1)

  def test_chunked_streaming_fetches_parent_manifest_from_parent_repo(self):
    temp_dir = self.create_tempdir().full_path
    chunk_manifest = os.path.join(
        temp_dir, 'earnings22_cleaned_aa_chunked_v1.jsonl'
    )
    parent_manifest = os.path.join(temp_dir, 'earnings22_cleaned_aa_v1.jsonl')
    with open(chunk_manifest, 'w') as f:
      f.write(
          json.dumps({
              'id': '4483046_chunk_0000',
              'parent_id': '4483046',
              'chunk_index': 0,
              'file_name': 'chunk_0.wav',
          })
          + '\n'
      )
    with open(parent_manifest, 'w') as f:
      f.write(
          json.dumps({
              'id': '4483046',
              'transcript': 'Good morning.',
              'file_name': 'call_1.mp3',
          })
          + '\n'
      )

    def fake_download(repo_id: str, filename: str, repo_type: str) -> str:
      self.assertEqual(repo_type, 'dataset')
      if repo_id == 'ArtificialAnalysis/Earnings22-Cleaned-AA-chunked':
        self.assertEqual(filename, 'earnings22_cleaned_aa_chunked_v1.jsonl')
        return chunk_manifest
      if repo_id == 'ArtificialAnalysis/Earnings22-Cleaned-AA':
        self.assertEqual(filename, 'earnings22_cleaned_aa_v1.jsonl')
        return parent_manifest
      raise AssertionError(f'Unexpected repo_id: {repo_id}')

    with flagsaver.flagsaver(dataset_basepath=None):
      with mock.patch.object(
          artificial_analysis,
          'hf_hub_download',
          autospec=True,
          side_effect=fake_download,
      ) as mock_download:
        dataset = artificial_analysis.ArtificialAnalysisDataset(
            name=artificial_analysis.EARNINGS22_CLEANED_AA_CHUNKED,
            streaming=True,
        )
        self.assertLen(dataset.get_task_data(), 1)
        parent_df = dataset.get_parent_task_data()
        self.assertEqual(list(parent_df['transcript']), ['Good morning.'])
        self.assertEqual(mock_download.call_count, 2)

  def test_base_path_and_streaming_raises(self):
    with self.assertRaisesRegex(
        ValueError, 'Cannot specify both base_path and streaming=True'
    ):
      artificial_analysis.ArtificialAnalysisDataset(
          name=self.name, base_path=self.base_path, streaming=True
      )

  def test_empty_base_path_raises(self):
    with self.assertRaisesRegex(ValueError, 'non-empty path'):
      artificial_analysis.ArtificialAnalysisDataset(
          name=self.name, base_path=''
      )
    with flagsaver.flagsaver(dataset_basepath=''):
      with self.assertRaisesRegex(ValueError, 'non-empty path'):
        artificial_analysis.ArtificialAnalysisDataset(name=self.name)

  def test_missing_local_manifests_raise_without_hf_download(self):
    empty_dir = self.create_tempdir().full_path
    with mock.patch.object(
        artificial_analysis, 'hf_hub_download', autospec=True
    ) as mock_download:
      dataset = artificial_analysis.ArtificialAnalysisDataset(
          name=artificial_analysis.EARNINGS22_CLEANED_AA_CHUNKED,
          base_path=empty_dir,
      )
      with self.assertRaisesRegex(FileNotFoundError, 'Manifest not found'):
        dataset.get_task_data()
      with self.assertRaisesRegex(
          FileNotFoundError, 'ArtificialAnalysis/Earnings22-Cleaned-AA'
      ):
        dataset.get_parent_task_data()
      mock_download.assert_not_called()

  def test_unknown_dataset_name_in_streaming_raises(self):
    dataset = artificial_analysis.ArtificialAnalysisDataset(
        name='unknown_aa_dataset', streaming=True
    )
    with self.assertRaisesRegex(ValueError, 'Unknown Artificial Analysis'):
      dataset.get_task_data()

  def test_audio_filename_validation(self):
    local_ds = artificial_analysis.ArtificialAnalysisDataset(
        name=self.name, base_path=self.base_path
    )
    self.assertEqual(
        local_ds._resolve_audio_path('20140414-22:40:11_5.wav'),
        os.path.join(self.base_path, 'audio', '20140414-22:40:11_5.wav'),
    )
    bad_names: tuple[Any, ...] = (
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
    for bad_name in bad_names:
      with self.subTest(bad_name=bad_name):
        with self.assertRaisesRegex(ValueError, 'Invalid relative audio'):
          local_ds._resolve_audio_path(bad_name)

    streaming_ds = artificial_analysis.ArtificialAnalysisDataset(
        name=self.name, streaming=True
    )
    with mock.patch.object(
        artificial_analysis, 'hf_hub_download', autospec=True
    ) as mock_download:
      for bad_name in (None, float('nan'), '../secret.wav'):
        with self.subTest(streaming_bad_name=bad_name):
          with self.assertRaisesRegex(ValueError, 'Invalid relative audio'):
            streaming_ds.get_sound({'id': 'x', 'file_name': bad_name})
      mock_download.assert_not_called()

    with self.assertRaisesRegex(ValueError, 'Invalid relative audio file_name'):
      local_ds.get_sound({'id': 'bad', 'file_name': '../outside.wav'})

    outside_dir = self.create_tempdir().full_path
    outside_wav = os.path.join(outside_dir, 'secret.wav')
    wavfile.write(outside_wav, 16000, np.zeros(160, dtype=np.float32))
    symlink_direct = os.path.join(self.base_path, 'audio', 'escape.wav')
    os.symlink(outside_wav, symlink_direct)
    with self.assertRaisesRegex(ValueError, 'escapes audio directory'):
      local_ds._resolve_audio_path('escape.wav')

    symlink_sibling = os.path.join(self.base_path, 'audio', 'sibling.wav')
    os.symlink(outside_wav, symlink_sibling)
    with self.assertRaisesRegex(ValueError, 'escapes audio directory'):
      local_ds._resolve_audio_path('sibling.mp3')


if __name__ == '__main__':
  absltest.main()
