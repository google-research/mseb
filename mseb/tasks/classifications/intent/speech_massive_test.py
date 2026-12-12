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

"""Tests for Speech Massive intent classification tasks."""

import os
import pathlib
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
from mseb import dataset
from mseb.datasets import speech_massive as speech_massive_dataset
from mseb.tasks.classifications.intent import speech_massive as speech_massive_intent

FLAGS = flags.FLAGS


def _setup_testdata(test_case):
  """Sets up testdata path for Speech Massive."""
  testdata_path = os.path.join(
      pathlib.Path(os.path.abspath(__file__)).parent.parent.parent.parent,
      'testdata',
  )
  test_case.enter_context(
      flagsaver.flagsaver((
          dataset._DATASET_BASEPATH,
          os.path.join(testdata_path, 'speech_massive'),
      ))
  )


class SpeechMassiveDeDeIntentClassificationTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    _setup_testdata(self)

  @mock.patch('mseb.utils.download_from_hf')
  def test_speech_massive_intent_classification_sounds(self, _):
    task = speech_massive_intent.SpeechMassiveDeDeIntentClassification()
    sounds = list(task.multimodal_inputs())
    self.assertLen(sounds, 2)
    sound = sounds[0]
    self.assertEqual(
        sound.context.id, 'test/c15b5445ba46918a8d678e7b59b80aa6.wav'
    )
    self.assertEqual(sound.context.speaker_id, '5f32d5f107d49607c3f6cf7a')
    self.assertEqual(sound.context.speaker_age, 40)
    self.assertEqual(sound.context.language, 'de_de')
    self.assertLen(sound.waveform, 120960)

  @mock.patch('mseb.utils.download_from_hf')
  def test_speech_massive_intent_classification_examples(self, _):
    task = speech_massive_intent.SpeechMassiveDeDeIntentClassification()
    examples = list(task.examples('intent_classification'))
    self.assertLen(examples, 2)
    example = examples[0]
    self.assertEqual(
        example.example_id, 'test/c15b5445ba46918a8d678e7b59b80aa6.wav'
    )
    self.assertEqual(example.label_id, 'audio_volume_mute')
    example = examples[1]
    self.assertEqual(
        example.example_id, 'test/ef13f68d170a7d5064690bbea059061c.wav'
    )
    self.assertEqual(example.label_id, 'takeaway_query')

  @mock.patch('mseb.utils.download_from_hf')
  def test_speech_massive_intent_classification_class_labels(self, _):
    task = speech_massive_intent.SpeechMassiveDeDeIntentClassification()
    self.assertEqual(task.sub_tasks, ['intent_classification'])
    class_labels = list(task.class_labels())
    self.assertLen(class_labels, 60)


class DynamicClassGenerationTest(absltest.TestCase):
  """Tests for the factory-generated locale-specific task classes."""

  def test_all_locale_classes_exist(self):
    for locale, (
        suffix,
        _,
    ) in speech_massive_intent._SPEECH_MASSIVE_LOCALES.items():
      class_name = f'SpeechMassive{suffix}IntentClassification'
      self.assertTrue(
          hasattr(speech_massive_intent, class_name),
          f'Missing class {class_name} for locale {locale}',
      )

  def test_locale_class_has_correct_locale(self):
    task_cls = getattr(
        speech_massive_intent, 'SpeechMassiveDeDeIntentClassification'
    )
    self.assertEqual(task_cls.locale, 'de_de')

  def test_locale_class_has_correct_metadata_name(self):
    task_cls = getattr(
        speech_massive_intent, 'SpeechMassiveArSaIntentClassification'
    )
    self.assertEqual(
        task_cls.metadata.name, 'SpeechMassiveArSaIntentClassification'
    )

  def test_locale_class_has_correct_eval_langs(self):
    task_cls = getattr(
        speech_massive_intent, 'SpeechMassiveKoKrIntentClassification'
    )
    self.assertEqual(task_cls.metadata.eval_langs, ['ko-KR'])

  def test_locale_class_inherits_from_base(self):
    task_cls = getattr(
        speech_massive_intent, 'SpeechMassiveFrFrIntentClassification'
    )
    self.assertTrue(
        issubclass(
            task_cls,
            speech_massive_intent.SpeechMassiveIntentClassification,
        )
    )

  def test_locale_class_default_size_is_none(self):
    task_cls = getattr(
        speech_massive_intent, 'SpeechMassiveRuRuIntentClassification'
    )
    self.assertIsNone(task_cls.size)

  def test_debug_classes_exist(self):
    for suffix in ('DeDe', 'FrFr'):
      class_name = f'SpeechMassive{suffix}IntentClassificationDebug'
      self.assertTrue(
          hasattr(speech_massive_intent, class_name),
          f'Missing debug class {class_name}',
      )

  def test_debug_class_has_correct_size(self):
    task_cls = getattr(
        speech_massive_intent,
        'SpeechMassiveDeDeIntentClassificationDebug',
    )
    self.assertEqual(task_cls.size, 'debug')

  def test_debug_only_de_de_and_fr_fr(self):
    """Debug classes should only exist for de-DE and fr-FR."""
    for locale, (
        suffix,
        _,
    ) in speech_massive_intent._SPEECH_MASSIVE_LOCALES.items():
      class_name = f'SpeechMassive{suffix}IntentClassificationDebug'
      if locale in ('de_de', 'fr_fr'):
        self.assertTrue(hasattr(speech_massive_intent, class_name))
      else:
        self.assertFalse(
            hasattr(speech_massive_intent, class_name),
            f'Unexpected debug class {class_name}',
        )

  def test_metadata_type_is_intent_classification(self):
    task_cls = getattr(
        speech_massive_intent, 'SpeechMassiveViVnIntentClassification'
    )
    self.assertEqual(task_cls.metadata.type, 'IntentClassification')

  def test_metadata_main_score_is_accuracy(self):
    task_cls = getattr(
        speech_massive_intent, 'SpeechMassiveTrTrIntentClassification'
    )
    self.assertEqual(task_cls.metadata.main_score, 'Accuracy')

  def test_total_class_count(self):
    """12 locales (default) = 12 generated classes."""
    num_locales = len(speech_massive_intent._SPEECH_MASSIVE_LOCALES)
    generated = [
        name
        for name in dir(speech_massive_intent)
        if name.startswith('SpeechMassive')
        and name not in ('SpeechMassiveIntentClassification',)
        and isinstance(getattr(speech_massive_intent, name), type)
        and issubclass(
            getattr(speech_massive_intent, name),
            speech_massive_intent.SpeechMassiveIntentClassification,
        )
    ]
    self.assertLen(
        generated, num_locales * 2 + 2
    )  # 12 default + 12 compact + 2 debug


class BaseClassTest(absltest.TestCase):
  """Tests for SpeechMassiveIntentClassification base class attributes."""

  def test_base_locale_is_none(self):
    self.assertIsNone(
        speech_massive_intent.SpeechMassiveIntentClassification.locale
    )

  def test_base_size_is_none(self):
    self.assertIsNone(
        speech_massive_intent.SpeechMassiveIntentClassification.size
    )

  def test_base_filename_is_none(self):
    self.assertIsNone(
        speech_massive_intent.SpeechMassiveIntentClassification.filename
    )

  def test_sub_tasks(self):
    task = speech_massive_intent.SpeechMassiveIntentClassification()
    self.assertEqual(task.sub_tasks, ['intent_classification'])

  def test_task_type(self):
    task = speech_massive_intent.SpeechMassiveIntentClassification()
    self.assertEqual(task.task_type, 'multi_class')


class DebugClassesTest(parameterized.TestCase):
  """Tests for Debug variants."""

  def test_debug_dede_has_correct_locale(self):
    task_cls = getattr(
        speech_massive_intent, 'SpeechMassiveDeDeIntentClassificationDebug'
    )
    self.assertEqual(task_cls.locale, 'de_de')

  def test_debug_dede_has_debug_size(self):
    task_cls = getattr(
        speech_massive_intent, 'SpeechMassiveDeDeIntentClassificationDebug'
    )
    self.assertEqual(task_cls.size, 'debug')

  def test_debug_frfr_has_debug_size(self):
    task_cls = getattr(
        speech_massive_intent, 'SpeechMassiveFrFrIntentClassificationDebug'
    )
    self.assertEqual(task_cls.size, 'debug')

  @mock.patch('mseb.utils.download_from_hf')
  def test_debug_dede_filters_examples(self, _):
    """Debug IDs filter reduces the examples from testdata."""
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent.parent.parent,
        'testdata',
    )
    with flagsaver.flagsaver((
        dataset._DATASET_BASEPATH,
        os.path.join(testdata_path, 'speech_massive'),
    )):
      task = speech_massive_intent.SpeechMassiveDeDeIntentClassificationDebug()
      # Debug IDs are unlikely to match testdata IDs, so expect fewer results.
      examples = list(task.examples('intent_classification'))
      self.assertLessEqual(len(examples), 2)

  def test_multimodal_inputs_beam_passes_locale_and_size(self):
    _setup_testdata(self)
    task = speech_massive_intent.SpeechMassiveDeDeIntentClassificationDebug()
    with mock.patch.object(
        task.speech_massive_dataset, 'get_task_sounds_beam', autospec=True
    ) as mock_beam:
      task.multimodal_inputs_beam()
      mock_beam.assert_called_once_with(locale='de_de', size='debug')

  @parameterized.named_parameters(
      (
          'de_de',
          speech_massive_intent.SpeechMassiveDeDeIntentClassificationDebug,
      ),
      (
          'fr_fr',
          speech_massive_intent.SpeechMassiveFrFrIntentClassificationDebug,
      ),
  )
  def test_debug_tasks_enable_dataset_streaming(self, task_cls):
    empty_dir = self.create_tempdir().full_path
    with (
        flagsaver.flagsaver(dataset_basepath=None),
        mock.patch.object(
            speech_massive_dataset, 'DEFAULT_BASE_PATH', empty_dir
        ),
    ):
      ds = task_cls().speech_massive_dataset
      self.assertTrue(ds.streaming)
      self.assertIsNone(ds.base_path)

  @parameterized.named_parameters(
      (
          'default_de_de',
          speech_massive_intent.SpeechMassiveDeDeIntentClassification,
      ),
      (
          'compact_de_de',
          speech_massive_intent.SpeechMassiveDeDeIntentClassificationCompact,
      ),
  )
  def test_non_debug_tasks_disable_dataset_streaming(self, task_cls):
    empty_dir = self.create_tempdir().full_path
    with (
        flagsaver.flagsaver(dataset_basepath=None),
        mock.patch.object(
            speech_massive_dataset, 'DEFAULT_BASE_PATH', empty_dir
        ),
    ):
      ds = task_cls().speech_massive_dataset
      self.assertFalse(ds.streaming)
      self.assertEqual(ds.base_path, empty_dir)


if __name__ == '__main__':
  absltest.main()
