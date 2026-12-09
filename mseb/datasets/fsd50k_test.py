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

import os
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
from etils import epath
from mseb import types
from mseb.datasets import fsd50k
import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow import parquet as pq
from scipy.io import wavfile


class FSD50KDatasetTest(absltest.TestCase):
  """Tests for the FSD50KDataset class."""

  def setUp(self):
    """Set up a temporary directory and mock data files."""
    super().setUp()
    self.testdata_dir = self.create_tempdir()

    # Create a mock vocabulary.csv file, which the class needs to load.
    labels_dir = os.path.join(self.testdata_dir.full_path, 'labels')
    os.makedirs(labels_dir)
    vocab_data = {
        'index': [0, 1, 2, 3, 4],
        'display_name': [
            'Electric_guitar',
            'Guitar',
            'Plucked_string_instrument',
            'Musical_instrument',
            'Music',
        ],
        'mid': ['/m/02sgy', '/m/0342h', '/m/0fx80y', '/m/04szw', '/m/04rlf'],
    }
    pd.DataFrame(vocab_data).to_csv(
        os.path.join(labels_dir, 'vocabulary.csv'), header=False, index=False
    )
    eval_data = {
        'fname': [37199, 175151],
        'labels': [
            'Electric_guitar,Guitar,Plucked_string_instrument,Musical_instrument,Music',
            'Electric_guitar,Guitar,Plucked_string_instrument,Musical_instrument,Music',
        ],
        'mids': [
            '/m/02sgy,/m/0342h,/m/0fx80y,/m/04szw,/m/04rlf',
            '/m/02sgy,/m/0342h,/m/0fx80y,/m/04szw,/m/04rlf',
        ],
        'split': ['test', 'test'],
    }
    pd.DataFrame(eval_data).to_csv(
        os.path.join(labels_dir, 'eval.csv'), index=False
    )
    clips_dir = os.path.join(self.testdata_dir.full_path, 'clips', 'eval')
    os.makedirs(clips_dir)
    wavfile.write(
        os.path.join(clips_dir, '37199.wav'),
        16000,
        np.zeros(16000, dtype=np.float32),
    )
    wavfile.write(
        os.path.join(clips_dir, '175151.wav'),
        16000,
        np.zeros(32000, dtype=np.float32),
    )

  @mock.patch('mseb.utils.download_from_hf')
  def test_loading_and_label_methods(
      self,
      mock_download_from_hf,
  ):
    dataset = fsd50k.FSD50KDataset(
        split='test',
        base_path=self.testdata_dir.full_path,
    )

    mock_download_from_hf.assert_called_once()
    self.assertLen(dataset, 2)
    self.assertListEqual(
        dataset.class_labels,
        [
            'Electric_guitar',
            'Guitar',
            'Plucked_string_instrument',
            'Musical_instrument',
            'Music',
        ],
    )
    task_data = dataset.get_task_data()
    self.assertEqual(
        task_data.iloc[0]['labels'],
        (
            'Electric_guitar,'
            'Guitar,'
            'Plucked_string_instrument,'
            'Musical_instrument,'
            'Music'
        ),
    )
    self.assertEqual(
        task_data.iloc[1]['labels'],
        (
            'Electric_guitar,'
            'Guitar,'
            'Plucked_string_instrument,'
            'Musical_instrument,'
            'Music'
        ),
    )
    sound1 = dataset.get_sound(task_data.iloc[0].to_dict())
    self.assertIsInstance(sound1, types.Sound)
    self.assertEqual(sound1.context.id, '37199')
    self.assertLen(sound1.waveform, 16000)

    sound2 = dataset.get_sound(task_data.iloc[1].to_dict())
    self.assertEqual(sound2.context.id, '175151')
    self.assertLen(sound2.waveform, 32000)

  def test_load_class_labels_without_split_metadata(self):
    vocab_only_dir = self.create_tempdir()
    labels_dir = os.path.join(vocab_only_dir.full_path, 'labels')
    os.makedirs(labels_dir)
    pd.DataFrame({
        'index': [0, 1],
        'display_name': ['Alarm', 'Bark'],
        'mid': ['/m/07pp_mv', '/m/05tny_'],
    }).to_csv(
        os.path.join(labels_dir, 'vocabulary.csv'), header=False, index=False
    )
    self.assertEqual(
        fsd50k.FSD50KDataset.load_class_labels(
            base_path=vocab_only_dir.full_path
        ),
        ['Alarm', 'Bark'],
    )

  @mock.patch.object(fsd50k, '_PARQUET_BATCH_SIZE', 1)
  def test_filter_fn_with_parquet_cache(self):
    pd.DataFrame({
        'fname': [37199, 999999, 175151],
        'labels': ['Music', 'Music', 'Guitar'],
        'waveform': [
            np.ones(160, dtype=np.float32),
            np.ones(320, dtype=np.float32),
            np.ones(480, dtype=np.float32),
        ],
        'sample_rate': [16000, 16000, 16000],
    }).to_parquet(os.path.join(self.testdata_dir.full_path, 'test.parquet'))

    dataset = fsd50k.FSD50KDataset(
        split='test',
        base_path=self.testdata_dir.full_path,
        filter_fn=fsd50k.is_member_of_debug,
    )

    task_data = dataset.get_task_data()
    self.assertEqual(list(task_data['fname']), [37199, 175151])
    sound = dataset.get_sound(task_data.iloc[1].to_dict())
    self.assertEqual(sound.context.id, '175151')
    self.assertLen(sound.waveform, 480)
    self.assertLen(
        fsd50k.FSD50KDataset(
            split='test', base_path=self.testdata_dir.full_path
        ),
        3,
    )

  @mock.patch.object(fsd50k, '_PARQUET_BATCH_SIZE', 1)
  def test_filter_fn_stops_reading_after_last_match(self):
    pd.DataFrame({
        'fname': [37199, 175151, 999999],
        'labels': ['Music', 'Guitar', 'Music'],
        'waveform': [np.ones(160, dtype=np.float32)] * 3,
        'sample_rate': [16000] * 3,
    }).to_parquet(os.path.join(self.testdata_dir.full_path, 'test.parquet'))
    iter_batches = pq.ParquetFile.iter_batches
    num_batches = 0

    def counting_iter_batches(*args, **kwargs):
      nonlocal num_batches
      for batch in iter_batches(*args, **kwargs):
        num_batches += 1
        yield batch

    with mock.patch.object(
        pq.ParquetFile, 'iter_batches', counting_iter_batches
    ):
      dataset = fsd50k.FSD50KDataset(
          split='test',
          base_path=self.testdata_dir.full_path,
          filter_fn=fsd50k.is_member_of_debug,
      )

    self.assertEqual(list(dataset.get_task_data()['fname']), [37199, 175151])
    self.assertEqual(num_batches, 2)

  @mock.patch('mseb.utils.download_from_hf')
  def test_filter_fn_without_parquet_cache(self, _):
    dataset = fsd50k.FSD50KDataset(
        split='test',
        base_path=self.testdata_dir.full_path,
        filter_fn=lambda fname: fname == 175151,
    )

    self.assertEqual(list(dataset.get_task_data()['fname']), [175151])
    # The cache that was written contains all examples.
    self.assertLen(
        fsd50k.FSD50KDataset(
            split='test', base_path=self.testdata_dir.full_path
        ),
        2,
    )

  @mock.patch.object(fsd50k, '_PARQUET_BATCH_SIZE', 1)
  def test_filter_fn_without_matches(self):
    pd.DataFrame({
        'fname': [999999, 888888],
        'labels': ['Music', 'Guitar'],
        'waveform': [np.ones(160, dtype=np.float32)] * 2,
        'sample_rate': [16000] * 2,
    }).to_parquet(os.path.join(self.testdata_dir.full_path, 'test.parquet'))

    with self.assertLogs(level='WARNING'):
      dataset = fsd50k.FSD50KDataset(
          split='test',
          base_path=self.testdata_dir.full_path,
          filter_fn=fsd50k.is_member_of_debug,
      )

    task_data = dataset.get_task_data()
    self.assertEmpty(task_data)
    self.assertIn('fname', task_data.columns)

  def test_default_base_path_resolution(self):
    pd.DataFrame({
        'fname': [37199],
        'labels': ['Music'],
        'waveform': [np.ones(160, dtype=np.float32)],
        'sample_rate': [16000],
    }).to_parquet(os.path.join(self.testdata_dir.full_path, 'test.parquet'))
    commercial_dir = self.create_tempdir().full_path
    os.makedirs(os.path.join(commercial_dir, 'labels'))
    with open(
        os.path.join(self.testdata_dir.full_path, 'labels', 'vocabulary.csv')
    ) as src, open(
        os.path.join(commercial_dir, 'labels', 'vocabulary.csv'), 'w'
    ) as dst:
      dst.write(src.read())
    commercial_table = pa.Table.from_pydict(
        {
            'fname': [37199],
            'labels': ['Music'],
            'waveform': [[0.1, 0.2]],
            'sample_rate': [16000],
        },
        schema=pa.schema(
            [
                ('fname', pa.int64()),
                ('labels', pa.string()),
                ('waveform', pa.list_(pa.float32())),
                ('sample_rate', pa.int64()),
            ],
            metadata={
                fsd50k.COMMERCIAL_ONLY_PARQUET_METADATA_KEY: (
                    fsd50k.COMMERCIAL_ONLY_PARQUET_METADATA_VALUE
                )
            },
        ),
    )
    pq.write_table(
        commercial_table, os.path.join(commercial_dir, 'test.parquet')
    )
    with flagsaver.flagsaver(dataset_basepath=None):
      with mock.patch.object(
          fsd50k, 'DEFAULT_COMMERCIAL_BASE_PATH', commercial_dir
      ):
        with mock.patch.object(
            fsd50k.FSD50KCommercialDataset,
            '_DEFAULT_BASE_PATH',
            commercial_dir,
        ):
          dataset = fsd50k.FSD50KCommercialDataset(split='test')
          self.assertEqual(dataset.base_path, commercial_dir)
      with mock.patch.object(
          fsd50k.FSD50KDataset,
          '_DEFAULT_BASE_PATH',
          self.testdata_dir.full_path,
      ):
        dataset = fsd50k.FSD50KDataset(split='test')
        self.assertEqual(dataset.base_path, self.testdata_dir.full_path)

  @mock.patch('mseb.utils.download_from_hf')
  def test_default_base_path_missing_cache_raises_without_download(
      self, mock_download
  ):
    empty_dir = self.create_tempdir().full_path
    with flagsaver.flagsaver(dataset_basepath=None):
      with mock.patch.object(
          fsd50k.FSD50KCommercialDataset, '_DEFAULT_BASE_PATH', empty_dir
      ):
        with self.assertRaises(FileNotFoundError):
          fsd50k.FSD50KCommercialDataset(split='test')
      with mock.patch.object(
          fsd50k.FSD50KDataset, '_DEFAULT_BASE_PATH', empty_dir
      ):
        with self.assertRaises(FileNotFoundError):
          fsd50k.FSD50KDataset(split='test')
      mock_download.assert_not_called()

  @mock.patch.object(fsd50k, '_PARQUET_BATCH_SIZE', 1)
  def test_dataset_and_commercial_dataset_cache_guards(self):
    unfiltered_dir = self.create_tempdir().full_path
    os.makedirs(os.path.join(unfiltered_dir, 'labels'))
    with open(
        os.path.join(self.testdata_dir.full_path, 'labels', 'vocabulary.csv')
    ) as src, open(
        os.path.join(unfiltered_dir, 'labels', 'vocabulary.csv'), 'w'
    ) as dst:
      dst.write(src.read())
    pd.DataFrame({
        'fname': [37199, 253463],
        'labels': ['Music', 'Music'],
        'waveform': [np.ones(160, dtype=np.float32)] * 2,
        'sample_rate': [16000] * 2,
    }).to_parquet(os.path.join(unfiltered_dir, 'test.parquet'))

    full_ds = fsd50k.FSD50KDataset(split='test', base_path=unfiltered_dir)
    self.assertEqual(list(full_ds.get_task_data()['fname']), [37199, 253463])
    self.assertEqual(full_ds.metadata.version, fsd50k.FULL_VERSION)
    self.assertIn(
        'per-clip Creative Commons licenses', full_ds.metadata.license
    )

    with self.assertRaisesRegex(ValueError, 'not marked as commercial-only'):
      fsd50k.FSD50KCommercialDataset(split='test', base_path=unfiltered_dir)

    commercial_table = pa.Table.from_pydict(
        {
            'fname': [37199, 175151],
            'labels': ['Music', 'Guitar'],
            'waveform': [[0.1, 0.2], [0.3, 0.4]],
            'sample_rate': [16000, 16000],
        },
        schema=pa.schema(
            [
                ('fname', pa.int64()),
                ('labels', pa.string()),
                ('waveform', pa.list_(pa.float32())),
                ('sample_rate', pa.int64()),
            ],
            metadata={
                fsd50k.COMMERCIAL_ONLY_PARQUET_METADATA_KEY: (
                    fsd50k.COMMERCIAL_ONLY_PARQUET_METADATA_VALUE
                )
            },
        ),
    )
    pq.write_table(
        commercial_table,
        os.path.join(self.testdata_dir.full_path, 'test.parquet'),
    )

    commercial_ds = fsd50k.FSD50KCommercialDataset(
        split='test', base_path=self.testdata_dir.full_path
    )
    self.assertEqual(
        list(commercial_ds.get_task_data()['fname']), [37199, 175151]
    )
    self.assertEqual(commercial_ds.metadata.version, fsd50k.COMMERCIAL_VERSION)
    self.assertIn(
        'CC0 1.0, CC BY 3.0, and CC BY 4.0', commercial_ds.metadata.license
    )

    with self.assertRaisesRegex(ValueError, 'commercial-licensed clips'):
      fsd50k.FSD50KDataset(split='test', base_path=self.testdata_dir.full_path)

  @mock.patch('mseb.utils.download_from_hf')
  def test_cache_write_uses_epath_open(self, mock_download):
    open_calls = []
    path_cls = type(epath.Path(self.testdata_dir.full_path))
    orig_open = path_cls.open

    def tracking_open(path_self, mode='r', *args, **kwargs):
      if str(path_self).endswith('test.parquet') and 'w' in mode:
        open_calls.append(str(path_self))
      return orig_open(path_self, mode, *args, **kwargs)

    with mock.patch.object(path_cls, 'open', tracking_open):
      fsd50k.FSD50KDataset(split='test', base_path=self.testdata_dir.full_path)

    mock_download.assert_called_once()
    self.assertEqual(
        open_calls,
        [os.path.join(self.testdata_dir.full_path, 'test.parquet')],
    )

  @mock.patch('mseb.utils.download_from_hf')
  def test_commercial_dataset_fails_closed_without_cache_or_streaming(
      self, mock_download
  ):
    with self.assertRaisesRegex(FileNotFoundError, 'pre-filtered commercial'):
      fsd50k.FSD50KCommercialDataset(
          split='test', base_path=self.testdata_dir.full_path
      )
    with self.assertRaisesRegex(ValueError, 'does not support streaming=True'):
      fsd50k.FSD50KCommercialDataset(
          split='test',
          base_path=self.testdata_dir.full_path,
          streaming=True,
      )
    mock_download.assert_not_called()

  def test_load_class_labels_defaults_by_dataset(self):
    commercial_dir = self.create_tempdir().full_path
    os.makedirs(os.path.join(commercial_dir, 'labels'))
    with open(
        os.path.join(commercial_dir, 'labels', 'vocabulary.csv'), 'w'
    ) as f:
      f.write('0,CommercialLabel,/m/c\n')
    with flagsaver.flagsaver(dataset_basepath=None):
      with mock.patch.object(
          fsd50k.FSD50KCommercialDataset, '_DEFAULT_BASE_PATH', commercial_dir
      ):
        self.assertEqual(
            fsd50k.FSD50KCommercialDataset.load_class_labels(),
            ['CommercialLabel'],
        )
      with mock.patch.object(
          fsd50k.FSD50KDataset,
          '_DEFAULT_BASE_PATH',
          self.testdata_dir.full_path,
      ):
        self.assertEqual(
            fsd50k.FSD50KDataset.load_class_labels(),
            [
                'Electric_guitar',
                'Guitar',
                'Plucked_string_instrument',
                'Musical_instrument',
                'Music',
            ],
        )


class DebugIdsTest(absltest.TestCase):

  def test_is_member_of_debug_true(self):
    for debug_id in ('37199', '175151', '329838', '1277'):
      self.assertTrue(fsd50k.is_member_of_debug(debug_id))
      self.assertTrue(fsd50k.is_member_of_debug(int(debug_id)))

  def test_is_member_of_debug_false(self):
    self.assertFalse(fsd50k.is_member_of_debug('253463'))
    self.assertFalse(fsd50k.is_member_of_debug('345111'))
    self.assertFalse(fsd50k.is_member_of_debug('160826'))
    self.assertFalse(fsd50k.is_member_of_debug('420945'))
    self.assertFalse(fsd50k.is_member_of_debug('non_existent_id'))
    self.assertFalse(fsd50k.is_member_of_debug(''))

  def test_is_member_of_multilabel_debug_true(self):
    for debug_id in ('37199', '340355', '417826', '235579', '131199'):
      self.assertTrue(fsd50k.is_member_of_multilabel_debug(debug_id))
      self.assertTrue(fsd50k.is_member_of_multilabel_debug(int(debug_id)))

  def test_is_member_of_multilabel_debug_false(self):
    self.assertFalse(fsd50k.is_member_of_multilabel_debug('175151'))
    self.assertFalse(fsd50k.is_member_of_multilabel_debug('999999'))
    self.assertFalse(fsd50k.is_member_of_multilabel_debug(''))


if __name__ == '__main__':
  absltest.main()
