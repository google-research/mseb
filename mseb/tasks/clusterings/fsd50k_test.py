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
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
from mseb import dataset
from mseb import types
from mseb.datasets import fsd50k as fsd50k_dataset
from mseb.evaluators import clustering_evaluator
from mseb.tasks.clusterings import fsd50k
import numpy as np
import pandas as pd
import pyarrow as pa
from pyarrow import parquet as pq
from scipy.io import wavfile


class FSD50KClusteringTest(absltest.TestCase):
  """Tests for the FSD50KClustering class."""

  def setUp(self):
    """Set up a temporary directory and mock data files."""
    super().setUp()
    self.testdata_dir = self.create_tempdir()

    # Create a mock vocabulary.csv file.
    labels_dir = os.path.join(self.testdata_dir.full_path, 'labels')
    os.makedirs(labels_dir)
    vocab_data = {
        'index': [0, 1, 2, 3, 4, 5],
        'display_name': [
            'Electric_guitar',
            'Guitar',
            'Plucked_string_instrument',
            'Musical_instrument',
            'Music',
            'Bowed_string_instrument',
        ],
        'mid': [
            '/m/02sgy',
            '/m/0342h',
            '/m/0fx80y',
            '/m/04szw',
            '/m/04rlf',
            '/m/0l14_3',
        ],
    }
    pd.DataFrame(vocab_data).to_csv(
        os.path.join(labels_dir, 'vocabulary.csv'), header=False, index=False
    )

    # Mock eval.csv for the 'test' split, including single-leaf clips (with and
    # without propagated ancestors), non-commercial clip 253463, multi-leaf
    # clips, an empty-field NaN clip, and a string clip with zero leaf labels.
    eval_data = {
        'fname': [
            37199,
            253463,
            175151,
            121061,
            240186,
            999999,
            888888,
            777777,
        ],
        'labels': [
            'Electric_guitar,Guitar,Plucked_string_instrument',
            'Guitar',
            'Music',
            'Musical_instrument,Music,Bowed_string_instrument',
            (
                'Bark,Bird_vocalization_and_bird_call_and_bird_song,'
                'Dog,Domestic_animals_and_pets,Animal,Bird,Wild_animals'
            ),
            'Bark,Growling,Dog,Domestic_animals_and_pets,Animal',
            '',
            ',',
        ],
        'split': ['test'] * 8,
    }
    pd.DataFrame(eval_data).to_csv(
        os.path.join(labels_dir, 'eval.csv'), index=False
    )

    metadata_dir = os.path.join(self.testdata_dir.full_path, 'metadata')
    os.makedirs(metadata_dir)
    with open(
        os.path.join(metadata_dir, 'eval_clips_info_FSD50K.json'), 'w'
    ) as f:
      json.dump(
          {
              '37199': {
                  'license': 'http://creativecommons.org/publicdomain/zero/1.0/'
              },
              '253463': {
                  'license': 'http://creativecommons.org/licenses/by-nc/3.0/'
              },
              '175151': {
                  'license': 'http://creativecommons.org/licenses/by/3.0/'
              },
              '121061': {
                  'license': 'http://creativecommons.org/licenses/by/3.0/'
              },
          },
          f,
      )

    # Mock dev.csv for the 'validation' split.
    dev_data = {
        'fname': [1000, 2000, 3000],
        'labels': [
            'Siren,Vehicle',
            'Speech',
            'Music,Song',
        ],
        'split': ['val', 'val', 'train'],  # Only 'val' should be used.
    }
    pd.DataFrame(dev_data).to_csv(
        os.path.join(labels_dir, 'dev.csv'), index=False
    )

    # Create mock wav files.
    clips_eval_dir = os.path.join(self.testdata_dir.full_path, 'clips', 'eval')
    os.makedirs(clips_eval_dir)
    wavfile.write(
        os.path.join(clips_eval_dir, '37199.wav'),
        16000,
        np.zeros(16000, dtype=np.float32),
    )
    wavfile.write(
        os.path.join(clips_eval_dir, '253463.wav'),
        16000,
        np.zeros(24000, dtype=np.float32),
    )
    wavfile.write(
        os.path.join(clips_eval_dir, '175151.wav'),
        16000,
        np.zeros(32000, dtype=np.float32),
    )
    for fname in (121061, 240186, 999999, 888888, 777777):
      wavfile.write(
          os.path.join(clips_eval_dir, f'{fname}.wav'),
          16000,
          np.zeros(16000, dtype=np.float32),
      )

    clips_dev_dir = os.path.join(self.testdata_dir.full_path, 'clips', 'dev')
    os.makedirs(clips_dev_dir)
    wavfile.write(
        os.path.join(clips_dev_dir, '1000.wav'),
        16000,
        np.zeros(16000, dtype=np.float32),
    )
    wavfile.write(
        os.path.join(clips_dev_dir, '2000.wav'),
        16000,
        np.zeros(16000, dtype=np.float32),
    )
    wavfile.write(
        os.path.join(clips_dev_dir, '3000.wav'),
        16000,
        np.zeros(16000, dtype=np.float32),
    )

    self.enter_context(
        flagsaver.flagsaver(
            (dataset._DATASET_BASEPATH, self.testdata_dir.full_path)
        )
    )
    self.enter_context(
        mock.patch('mseb.utils.download_from_hf', return_value=None)
    )

  def test_test_clustering_sub_tasks(self):
    task = fsd50k.FSD50KTestClustering()
    task.setup()
    self.assertEqual(task.sub_tasks, ['sound_event'])

  def test_full_clustering_examples_retains_non_commercial(self):
    task = fsd50k.FSD50KTestClustering()
    task.setup()
    examples = list(task.examples('sound_event'))
    expected_examples = [
        clustering_evaluator.ClusteringExample('37199', 'Electric_guitar'),
        clustering_evaluator.ClusteringExample('253463', 'Guitar'),
        clustering_evaluator.ClusteringExample('175151', 'Music'),
        clustering_evaluator.ClusteringExample(
            '121061', 'Bowed_string_instrument'
        ),
    ]
    self.assertEqual(examples, expected_examples)

  def test_full_clustering_sounds_retains_non_commercial(self):
    task = fsd50k.FSD50KTestClustering()
    task.setup()
    sounds = list(task.multimodal_inputs())
    self.assertLen(sounds, 4)
    self.assertIsInstance(sounds[0], types.Sound)
    self.assertEqual(
        [sound.context.id for sound in sounds],
        ['37199', '253463', '175151', '121061'],
    )

  def test_commercial_clustering_uses_commercial_dataset(self):
    commercial_dir = self.create_tempdir().full_path
    labels_dir = os.path.join(commercial_dir, 'labels')
    os.makedirs(labels_dir)
    with open(os.path.join(labels_dir, 'vocabulary.csv'), 'w') as dst:
      dst.write('0,Electric_guitar,/m/02sgy\n')
    table = pa.Table.from_pydict(
        {
            'fname': [37199, 175151, 121061],
            'labels': [
                'Electric_guitar,Guitar,Plucked_string_instrument',
                'Music',
                'Musical_instrument,Music,Bowed_string_instrument',
            ],
            'waveform': [
                np.zeros(160, dtype=np.float32),
                np.zeros(160, dtype=np.float32),
                np.zeros(160, dtype=np.float32),
            ],
            'sample_rate': [16000, 16000, 16000],
        },
        schema=pa.schema(
            [
                ('fname', pa.int64()),
                ('labels', pa.string()),
                ('waveform', pa.list_(pa.float32())),
                ('sample_rate', pa.int64()),
            ],
            metadata={
                fsd50k_dataset.COMMERCIAL_ONLY_PARQUET_METADATA_KEY: (
                    fsd50k_dataset.COMMERCIAL_ONLY_PARQUET_METADATA_VALUE
                )
            },
        ),
    )
    pq.write_table(table, os.path.join(commercial_dir, 'test.parquet'))
    with flagsaver.flagsaver((dataset._DATASET_BASEPATH, commercial_dir)):
      task = fsd50k.FSD50KTestClusteringCommercial()
      task.setup()
      self.assertIsInstance(
          task._fsd_dataset, fsd50k_dataset.FSD50KCommercialDataset
      )
      examples = list(task.examples('sound_event'))
      self.assertEqual(
          examples,
          [
              clustering_evaluator.ClusteringExample(
                  '37199', 'Electric_guitar'
              ),
              clustering_evaluator.ClusteringExample('175151', 'Music'),
              clustering_evaluator.ClusteringExample(
                  '121061', 'Bowed_string_instrument'
              ),
          ],
      )
      sounds = list(task.multimodal_inputs())
      self.assertEqual(
          [sound.context.id for sound in sounds],
          ['37199', '175151', '121061'],
      )
      self.assertIsInstance(sounds[0], types.Sound)

  def test_multi_label_clustering_examples(self):
    task = fsd50k.FSD50KMultiLabelTestClustering()
    task.setup()
    examples = list(task.examples('sound_event'))
    expected_examples = [
        clustering_evaluator.MultiLabelClusteringExample(
            '37199', ['Electric_guitar']
        ),
        clustering_evaluator.MultiLabelClusteringExample('253463', ['Guitar']),
        clustering_evaluator.MultiLabelClusteringExample('175151', ['Music']),
        clustering_evaluator.MultiLabelClusteringExample(
            '121061', ['Bowed_string_instrument']
        ),
        clustering_evaluator.MultiLabelClusteringExample(
            '240186',
            ['Bark', 'Bird_vocalization_and_bird_call_and_bird_song'],
        ),
        clustering_evaluator.MultiLabelClusteringExample(
            '999999', ['Bark', 'Growling']
        ),
    ]
    self.assertEqual(examples, expected_examples)

  def test_multi_label_clustering_sounds(self):
    task = fsd50k.FSD50KMultiLabelTestClustering()
    task.setup()
    sounds = list(task.multimodal_inputs())
    self.assertEqual(
        [sound.context.id for sound in sounds],
        ['37199', '253463', '175151', '121061', '240186', '999999'],
    )


class GetLeafLabelsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='single_leaf_no_ancestors',
          labels=['Music'],
          expected=['Music'],
      ),
      dict(
          testcase_name='single_leaf_with_propagated_ancestors',
          labels=[
              'Electric_guitar',
              'Guitar',
              'Plucked_string_instrument',
              'Musical_instrument',
              'Music',
          ],
          expected=['Electric_guitar'],
      ),
      dict(
          testcase_name='ancestors_listed_before_leaf',
          labels=['Musical_instrument', 'Music', 'Bowed_string_instrument'],
          expected=['Bowed_string_instrument'],
      ),
      dict(
          testcase_name='multiple_leaves_with_ancestors',
          labels=[
              'Bark',
              'Bird_vocalization_and_bird_call_and_bird_song',
              'Dog',
              'Domestic_animals_and_pets',
              'Animal',
              'Bird',
              'Wild_animals',
          ],
          expected=[
              'Bark',
              'Bird_vocalization_and_bird_call_and_bird_song',
          ],
      ),
      dict(
          testcase_name='sibling_leaves_under_shared_parent',
          labels=[
              'Bark',
              'Growling',
              'Dog',
              'Domestic_animals_and_pets',
              'Animal',
          ],
          expected=['Bark', 'Growling'],
      ),
      dict(
          testcase_name='bridged_out_of_vocab_intermediate_node',
          labels=['Vehicle', 'Bicycle', 'Alarm', 'Bell', 'Bicycle_bell'],
          expected=['Bicycle_bell'],
      ),
      dict(
          testcase_name='empty_and_duplicate_labels',
          labels=['', 'Bark', 'Dog', 'Bark'],
          expected=['Bark'],
      ),
  )
  def test_get_leaf_labels(self, labels: list[str], expected: list[str]):
    self.assertEqual(fsd50k.get_leaf_labels(labels), expected)


class BaseClassTest(absltest.TestCase):
  """Tests for FSD50KClustering base class attributes."""

  def test_base_split_is_none(self):
    self.assertIsNone(fsd50k.FSD50KClustering.split)

  def test_sub_tasks(self):
    # sub_tasks is a property, but we can check via an instance with mocked
    # split.
    task = fsd50k.FSD50KTestClustering()
    self.assertEqual(task.sub_tasks, ['sound_event'])

  def test_split_none_raises(self):
    task = fsd50k.FSD50KClustering()
    with self.assertRaises(ValueError):
      _ = task._fsd_dataset


class FSD50KTestClusteringMetadataTest(absltest.TestCase):
  """Tests for FSD50KTestClustering metadata and class attributes."""

  def test_split(self):
    self.assertEqual(fsd50k.FSD50KTestClustering.split, 'test')

  def test_metadata_name(self):
    self.assertEqual(
        fsd50k.FSD50KTestClustering.metadata.name, 'FSD50KTestClustering'
    )

  def test_metadata_type(self):
    self.assertEqual(fsd50k.FSD50KTestClustering.metadata.type, 'Clustering')

  def test_metadata_main_score(self):
    self.assertEqual(
        fsd50k.FSD50KTestClustering.metadata.main_score, 'VMeasure'
    )

  def test_metadata_category(self):
    self.assertEqual(fsd50k.FSD50KTestClustering.metadata.category, 'audio')

  def test_inherits_from_base(self):
    self.assertTrue(
        issubclass(fsd50k.FSD50KTestClustering, fsd50k.FSD50KClustering)
    )

  def test_revisions(self):
    self.assertIs(
        fsd50k.FSD50KTestClustering.dataset_cls, fsd50k_dataset.FSD50KDataset
    )
    self.assertEqual(fsd50k.FSD50KTestClustering.metadata.revision, '2.0.0')
    self.assertEqual(
        fsd50k.FSD50KTestClustering.metadata.dataset.revision,
        fsd50k_dataset.FULL_VERSION,
    )

    self.assertIs(
        fsd50k.FSD50KTestClusteringCommercial.dataset_cls,
        fsd50k_dataset.FSD50KCommercialDataset,
    )
    self.assertEqual(
        fsd50k.FSD50KTestClusteringCommercial.metadata.name,
        'FSD50KTestClusteringCommercial',
    )
    self.assertEqual(
        fsd50k.FSD50KTestClusteringCommercial.metadata.revision, '2.0.0'
    )
    self.assertEqual(
        fsd50k.FSD50KTestClusteringCommercial.metadata.dataset.revision,
        fsd50k_dataset.COMMERCIAL_VERSION,
    )

    self.assertIs(
        fsd50k.FSD50KTestClusteringDebug.dataset_cls,
        fsd50k_dataset.FSD50KDataset,
    )
    self.assertEqual(
        fsd50k.FSD50KTestClusteringDebug.metadata.revision, '2.0.0'
    )

  def test_multilabel_debug_includes_single_and_multi_label_examples(self):
    debug_dir = self.create_tempdir().full_path
    labels_dir = os.path.join(debug_dir, 'labels')
    os.makedirs(labels_dir)
    with open(os.path.join(labels_dir, 'vocabulary.csv'), 'w') as dst:
      dst.write('0,Electric_guitar,/m/02sgy\n')
    pd.DataFrame({
        'fname': [37199, 340355, 417826, 235579, 131199, 999999],
        'labels': [
            'Electric_guitar,Guitar,Plucked_string_instrument,Musical_instrument,Music',
            'Applause,Human_group_actions',
            'Laughter,Human_voice',
            'Electric_guitar,Strum,Guitar,Plucked_string_instrument,Musical_instrument,Music',
            'Male_speech_and_man_speaking,Bark,Speech,Human_voice,Dog,Domestic_animals_and_pets,Animal',
            'Siren,Alarm',
        ],
        'waveform': [np.zeros(160, dtype=np.float32)] * 6,
        'sample_rate': [16000] * 6,
    }).to_parquet(os.path.join(debug_dir, 'test.parquet'))

    with flagsaver.flagsaver((dataset._DATASET_BASEPATH, debug_dir)):
      task = fsd50k.FSD50KMultiLabelTestClusteringDebug()
      task.setup()
      examples = list(task.examples('sound_event'))

    self.assertEqual(
        examples,
        [
            clustering_evaluator.MultiLabelClusteringExample(
                '37199', ['Electric_guitar']
            ),
            clustering_evaluator.MultiLabelClusteringExample(
                '340355', ['Applause']
            ),
            clustering_evaluator.MultiLabelClusteringExample(
                '417826', ['Laughter']
            ),
            clustering_evaluator.MultiLabelClusteringExample(
                '235579', ['Electric_guitar', 'Strum']
            ),
            clustering_evaluator.MultiLabelClusteringExample(
                '131199', ['Male_speech_and_man_speaking', 'Bark']
            ),
        ],
    )


class FSD50KMultiLabelTestClusteringMetadataTest(absltest.TestCase):
  """Tests for FSD50K multi-label clustering metadata and debug task."""

  def test_multi_label_metadata(self):
    metadata = fsd50k.FSD50KMultiLabelTestClustering.metadata
    self.assertEqual(metadata.name, 'FSD50KMultiLabelTestClustering')
    self.assertEqual(metadata.type, 'Clustering')
    self.assertEqual(metadata.main_score, 'SoftVMeasure')
    self.assertEqual(
        [score.metric for score in metadata.scores],
        ['SoftVMeasure', 'ExtendedBCubedF1', 'ONMI'],
    )
    self.assertTrue(
        issubclass(
            fsd50k.FSD50KMultiLabelTestClustering,
            fsd50k.FSD50KMultiLabelClustering,
        )
    )

  def test_debug_task_metadata_and_attributes(self):
    task_cls = fsd50k.FSD50KMultiLabelTestClusteringDebug
    self.assertEqual(task_cls.split, 'test')
    self.assertEqual(task_cls.size, 'multilabel_debug')
    self.assertEqual(
        task_cls.metadata.name, 'FSD50KMultiLabelTestClusteringDebug'
    )
    self.assertEqual(task_cls.metadata.main_score, 'SoftVMeasure')
    self.assertIn('debug', task_cls.metadata.description)
    self.assertTrue(issubclass(task_cls, fsd50k.FSD50KMultiLabelClustering))


if __name__ == '__main__':
  absltest.main()
