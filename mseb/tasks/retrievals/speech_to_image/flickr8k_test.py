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

"""Tests for the Flickr8k image retrieval task."""

import os

from absl.testing import absltest
from absl.testing import flagsaver
from mseb import task as task_lib
from mseb import types
from mseb.datasets import flickr8k
import numpy as np
from PIL import Image as PILImage
import pytest
from scipy.io import wavfile

retrieval_evaluator = pytest.importorskip('mseb.evaluators.retrieval_evaluator')

flickr8k_task = pytest.importorskip(
    'mseb.tasks.retrievals.speech_to_image.flickr8k'
)


def _create_mock_dataset(base_dir: str, num_images: int = 2) -> None:
  """Creates a minimal Flickr8k file structure in base_dir.

  The first image has two spoken captions, every other image has one.

  Args:
    base_dir: Directory in which to create the dataset files.
    num_images: Number of distinct images (and test split entries) to create.
  """
  images = [f'img_{i:03d}.jpg' for i in range(1, num_images + 1)]
  # (wav filename, image filename, caption index, speaker).
  records = []
  for i, image in enumerate(images):
    stem = image.removesuffix('.jpg')
    records.append((f'{stem}_0.wav', image, 0, 'speaker_A'))
    if i == 0:
      records.append((f'{stem}_1.wav', image, 1, 'speaker_B'))

  # Create images.
  image_dir = os.path.join(base_dir, 'Images')
  os.makedirs(image_dir)
  for image in images:
    img = PILImage.fromarray(np.zeros((16, 24, 3), dtype=np.uint8))
    img.save(os.path.join(image_dir, image))

  # Create WAV files.
  wav_dir = os.path.join(base_dir, 'flickr_audio', 'wavs')
  os.makedirs(wav_dir)
  sample_rate = 16000
  for wav, _, _, _ in records:
    waveform = np.zeros(sample_rate // 2, dtype=np.float32)
    wavfile.write(os.path.join(wav_dir, wav), sample_rate, waveform)

  # Create wav2capt.txt
  with open(os.path.join(base_dir, 'flickr_audio', 'wav2capt.txt'), 'w') as f:
    for wav, image, caption_idx, _ in records:
      f.write(f'{wav} {image} #{caption_idx}\n')

  # Create wav2spk.txt
  with open(os.path.join(base_dir, 'flickr_audio', 'wav2spk.txt'), 'w') as f:
    for wav, _, _, speaker in records:
      f.write(f'{wav} {speaker}\n')

  # Create captions.txt
  with open(os.path.join(base_dir, 'captions.txt'), 'w') as f:
    f.write('image,caption\n')
    for wav, image, caption_idx, _ in records:
      f.write(f'{image},A caption {caption_idx} for {wav}\n')

  # Create test split file.
  with open(os.path.join(base_dir, 'Flickr_8k.testImages.txt'), 'w') as f:
    for image in images:
      f.write(f'{image}\n')


def _make_task_with_mock_data(
    testdata_dir: str,
) -> flickr8k_task.Flickr8kEnImageRetrieval:
  """Creates a task instance backed by mock data."""
  task = flickr8k_task.Flickr8kEnImageRetrieval()
  task._dataset = flickr8k.Flickr8kDataset(base_path=testdata_dir, split='test')
  return task


@pytest.mark.scann
@pytest.mark.optional
class Flickr8kImageRetrievalTest(absltest.TestCase):
  """Tests for the Flickr8kImageRetrieval task class."""

  def setUp(self):
    super().setUp()
    self.testdata_dir = self.create_tempdir().full_path
    _create_mock_dataset(self.testdata_dir)
    self.task = _make_task_with_mock_data(self.testdata_dir)

  def test_metadata(self):
    meta = self.task.metadata
    self.assertEqual(meta.name, 'Flickr8kEnImageRetrieval')
    self.assertEqual(meta.type, 'ImageRetrieval')
    self.assertEqual(meta.category, 'speech')
    self.assertEqual(meta.main_score, 'MRR')
    self.assertIn('en', meta.eval_langs)
    self.assertIn('test', meta.eval_splits)

  def test_both_tasks_are_registered(self):
    name_to_task = task_lib.get_name_to_task()
    self.assertIs(
        name_to_task['Flickr8kEnImageRetrieval'],
        flickr8k_task.Flickr8kEnImageRetrieval,
    )
    self.assertIs(
        name_to_task['Flickr8kEnImageRetrievalDebug'],
        flickr8k_task.Flickr8kEnImageRetrievalDebug,
    )

  def test_index_dir(self):
    with flagsaver.flagsaver((task_lib.TASK_CACHE_BASEPATH, '/cache')):
      self.assertEqual(
          flickr8k_task.Flickr8kEnImageRetrieval().index_dir,
          '/cache/retrievals/flickr8k_image_retrieval',
      )
      self.assertEqual(
          flickr8k_task.Flickr8kEnImageRetrievalDebug().index_dir,
          '/cache/retrievals/flickr8k_image_retrieval_debug_5',
      )

  def test_sub_tasks(self):
    self.assertEqual(self.task.sub_tasks, ['image_retrieval'])

  def test_multimodal_inputs(self):
    sounds = list(self.task.multimodal_inputs())
    self.assertLen(sounds, 3)
    for s in sounds:
      self.assertIsInstance(s, types.Sound)
    sound_ids = {s.context.id for s in sounds}
    self.assertEqual(sound_ids, {'img_001_0', 'img_001_1', 'img_002_0'})

  def test_documents(self):
    documents = list(self.task.documents())
    self.assertLen(documents, 2)
    for doc in documents:
      self.assertIsInstance(doc, types.Image)
    doc_ids = {doc.context.id for doc in documents}
    self.assertEqual(doc_ids, {'Images/img_001.jpg', 'Images/img_002.jpg'})

  def test_examples(self):
    examples = list(self.task.examples('image_retrieval'))
    self.assertLen(examples, 3)
    for e in examples:
      self.assertIsInstance(e, retrieval_evaluator.RetrievalReferenceId)

  def test_multiple_captions_reference_same_image(self):
    """Verify that multiple captions from the same image share reference_id."""
    examples = list(self.task.examples('image_retrieval'))
    ref_by_sound = {e.sound_id: e.reference_id for e in examples}
    self.assertEqual(ref_by_sound['img_001_0'], ref_by_sound['img_001_1'])
    self.assertNotEqual(ref_by_sound['img_001_0'], ref_by_sound['img_002_0'])

  def test_multimodal_inputs_and_examples_have_matching_ids(self):
    """sound IDs from multimodal_inputs() should match sound_ids in examples()."""
    sound_ids = {s.context.id for s in self.task.multimodal_inputs()}
    example_sound_ids = {
        e.sound_id for e in self.task.examples('image_retrieval')
    }
    self.assertEqual(sound_ids, example_sound_ids)

  def test_documents_and_examples_have_matching_ids(self):
    """document IDs should cover all reference_ids in examples()."""
    doc_ids = {doc.context.id for doc in self.task.documents()}
    reference_ids = {
        e.reference_id for e in self.task.examples('image_retrieval')
    }
    self.assertTrue(
        reference_ids.issubset(doc_ids),
        f'Missing document IDs: {reference_ids - doc_ids}',
    )

  def test_debug_variant_keeps_first_caption_of_first_max_examples_images(
      self,
  ):
    # 7 unique images with 8 captions, so max_examples=5 truncates both the
    # queries and the documents.
    testdata_dir = self.create_tempdir().full_path
    _create_mock_dataset(testdata_dir, num_images=7)
    debug_task = flickr8k_task.Flickr8kEnImageRetrievalDebug()
    debug_task._dataset = flickr8k.Flickr8kDataset(
        base_path=testdata_dir, split='test'
    )
    self.assertEqual(debug_task.metadata.name, 'Flickr8kEnImageRetrievalDebug')
    self.assertEqual(debug_task.max_examples, 5)

    expected_sound_ids = [f'img_{i:03d}_0' for i in range(1, 6)]
    expected_images = [f'Images/img_{i:03d}.jpg' for i in range(1, 6)]

    sounds = list(debug_task.multimodal_inputs())
    self.assertEqual([s.context.id for s in sounds], expected_sound_ids)

    docs = list(debug_task.documents())
    self.assertCountEqual([doc.context.id for doc in docs], expected_images)

    examples = list(debug_task.examples('image_retrieval'))
    self.assertEqual([e.sound_id for e in examples], expected_sound_ids)
    self.assertEqual([e.reference_id for e in examples], expected_images)

  def test_debug_variant_with_fewer_images_than_max_examples(self):
    debug_task = flickr8k_task.Flickr8kEnImageRetrievalDebug()
    debug_task._dataset = flickr8k.Flickr8kDataset(
        base_path=self.testdata_dir, split='test'
    )
    # Only the first caption of each image is kept (img_001_1 is dropped).
    self.assertEqual(
        [s.context.id for s in debug_task.multimodal_inputs()],
        ['img_001_0', 'img_002_0'],
    )
    self.assertCountEqual(
        [doc.context.id for doc in debug_task.documents()],
        ['Images/img_001.jpg', 'Images/img_002.jpg'],
    )


if __name__ == '__main__':
  absltest.main()
