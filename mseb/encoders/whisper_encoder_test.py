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
import pathlib
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from mseb import types
from mseb.encoders import whisper_encoder
import numpy as np
import numpy.testing as npt
import pyarrow.parquet as pq
import pytest
import torch
import whisper

MODEL_PATH = str(epath.resource_path('mseb') / 'testdata' / 'tiny.en.pt')

_devices = ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']
_device_dicts = [dict(device=d) for d in _devices]


def whisper_cache_context(name: str):
  # Use a unique cache directory for each test to avoid collisions when
  # running tests in parallel via pytest.
  original_xdg_cache_home = os.path.join(os.path.expanduser('~'), '.cache')
  new_xdg_cache_home = os.path.join(original_xdg_cache_home, f'{name}_whisper')
  return mock.patch.dict(os.environ, {'XDG_CACHE_HOME': new_xdg_cache_home})


@pytest.mark.whisper
@pytest.mark.optional
@parameterized.parameters(_device_dicts)
class SpeechToTextEncoderTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(whisper_cache_context(self.__class__.__name__))
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, 'testdata'
    )
    self.svq_samples = pq.ParquetFile(
        os.path.join(testdata_path, 'en_us.parquet')
    )

  def test_encode_sentence_level(self, device):
    whisper_encoder_instance = whisper_encoder.SpeechToTextEncoder(
        model_path=MODEL_PATH, device=device
    )
    whisper_encoder_instance.setup()
    svq_example = self.svq_samples.read_row_group(0)
    waveform = svq_example['waveform'].to_numpy()[0]
    waveform = waveform.astype(np.float32) / 32767.0
    sample_rate = 48000
    params = types.SoundContextParams(
        sample_rate=sample_rate,
        length=waveform.shape[0],
        language='en',
        id='test',
    )
    sound = types.Sound(waveform=waveform, context=params)
    results = whisper_encoder_instance.encode([sound])
    self.assertLen(results, 1)
    result = results[0]
    self.assertIsInstance(result, types.SoundEmbedding)
    npt.assert_equal(result.timestamps.shape, [1, 2])
    npt.assert_equal(result.timestamps[0, 0] >= 0.0, True)
    npt.assert_equal(
        result.timestamps[0, 1] <= waveform.shape[0] / sample_rate, True
    )
    npt.assert_equal(
        result.embedding,
        [' How many members does the National Labor Relations Board have?'],
    )

  def test_encode_word_level(self, device):
    whisper_encoder_instance = whisper_encoder.SpeechToTextEncoder(
        model_path=MODEL_PATH, device=device, word_timestamps=True
    )
    whisper_encoder_instance.setup()
    svq_example = self.svq_samples.read_row_group(0)
    waveform = svq_example['waveform'].to_numpy()[0]
    waveform = waveform.astype(np.float32) / 32767.0
    params = types.SoundContextParams(
        sample_rate=48000,
        length=waveform.shape[0],
        language='en',
        id='test',
    )
    sound = types.Sound(waveform=waveform, context=params)
    results = whisper_encoder_instance.encode([sound])
    self.assertLen(results, 1)
    result = results[0]
    self.assertIsInstance(result, types.SoundEmbedding)
    npt.assert_equal(result.timestamps.shape[0], result.embedding.shape[0])

  def test_encode_unsupported_language_falls_back(self, device):
    whisper_encoder_instance = whisper_encoder.SpeechToTextEncoder(
        model_path=MODEL_PATH, device=device
    )
    whisper_encoder_instance.setup()
    svq_example = self.svq_samples.read_row_group(0)
    waveform = svq_example['waveform'].to_numpy()[0]
    waveform = waveform.astype(np.float32) / 32767.0
    params = types.SoundContextParams(
        sample_rate=48000,
        length=waveform.shape[0],
        language='lg_ug',
        id='test_unsupported_lang',
    )
    sound = types.Sound(waveform=waveform, context=params)
    results = whisper_encoder_instance.encode([sound])
    self.assertLen(results, 1)
    result = results[0]
    self.assertIsInstance(result, types.SoundEmbedding)
    npt.assert_equal(result.timestamps.shape, [1, 2])
    npt.assert_equal(
        result.embedding,
        [' How many members does the National Labor Relations Board have?'],
    )


@pytest.mark.whisper
@pytest.mark.optional
class SpeechToTextEncoderLanguageHintTest(parameterized.TestCase):

  def _make_encoder_with_mock_model(
      self,
      *,
      use_language_hint: bool = True,
      num_languages: int = 100,
      is_multilingual: bool = True,
  ):
    enc = whisper_encoder.SpeechToTextEncoder(
        model_path=MODEL_PATH, use_language_hint=use_language_hint
    )
    mock_model = mock.create_autospec(whisper.Whisper, instance=True)
    mock_model.num_languages = num_languages
    mock_model.is_multilingual = is_multilingual
    mock_model.transcribe.return_value = {
        'segments': [{'start': 0.0, 'end': 1.0, 'text': ' hello'}]
    }
    enc.model = mock_model
    return enc, mock_model

  def _make_sound(self, language: str | None) -> types.Sound:
    waveform = np.zeros(16000, dtype=np.float32)
    params = types.SoundContextParams(
        sample_rate=16000,
        length=waveform.shape[0],
        language=language,
        id='test',
    )
    return types.Sound(
        waveform=waveform,  # pyrefly: ignore[bad-argument-type]
        context=params,
    )

  @parameterized.named_parameters(
      ('en_us', 'en_us', 99, 'en'),
      ('ln_cd', 'ln_cd', 99, 'ln'),
      ('en_hyphen_us', 'en-US', 99, 'en'),
      ('alias_mandarin', 'mandarin', 99, 'zh'),
      ('cmn_hans_cn', 'cmn_hans_cn', 99, 'zh'),
      ('cmn_hant_tw', 'cmn_hant_tw', 99, 'zh'),
      ('fil_ph', 'fil_ph', 99, 'tl'),
      ('jv_id', 'jv_id', 99, 'jw'),
      ('nb_no', 'nb_no', 99, 'no'),
      ('yue_100_langs', 'yue_hant_hk', 100, 'yue'),
  )
  def test_supported_language_passes_hint(
      self, language, num_languages, expected_code
  ):
    enc, mock_model = self._make_encoder_with_mock_model(
        use_language_hint=True, num_languages=num_languages
    )
    with self.assertNoLogs(level='WARNING'):
      enc.encode([self._make_sound(language)])
    mock_model.transcribe.assert_called_once()
    self.assertEqual(
        mock_model.transcribe.call_args.kwargs['language'], expected_code
    )

  @parameterized.named_parameters(
      ('lg_ug', 'lg_ug', 'lg_ug', 100, 'lg'),
      ('om_et', 'om_et', 'om_et', 100, 'om'),
      ('yue_99_langs', 'yue_hant_hk', 'cantonese', 99, 'yue'),
  )
  def test_unsupported_language_falls_back_to_none_and_warns_once(
      self, first_language, second_language, num_languages, expected_resolved
  ):
    enc, mock_model = self._make_encoder_with_mock_model(
        use_language_hint=True, num_languages=num_languages
    )
    with self.assertLogs(level='WARNING') as logs:
      enc.encode([
          self._make_sound(first_language),
          self._make_sound(second_language),
      ])
    self.assertEqual(mock_model.transcribe.call_count, 2)
    for call in mock_model.transcribe.call_args_list:
      self.assertIsNone(call.kwargs['language'])
    self.assertLen(logs.output, 1)
    self.assertIn(repr(expected_resolved), logs.output[0])

  def test_english_only_model_allows_en_and_falls_back_for_other_languages(
      self,
  ):
    enc, mock_model = self._make_encoder_with_mock_model(
        use_language_hint=True, num_languages=99, is_multilingual=False
    )
    with self.assertLogs(level='WARNING') as logs:
      enc.encode([self._make_sound('en_us'), self._make_sound('fr_fr')])
    self.assertEqual(mock_model.transcribe.call_count, 2)
    self.assertEqual(
        mock_model.transcribe.call_args_list[0].kwargs['language'], 'en'
    )
    self.assertIsNone(
        mock_model.transcribe.call_args_list[1].kwargs['language']
    )
    self.assertLen(logs.output, 1)
    self.assertIn("'fr'", logs.output[0])

  @parameterized.named_parameters(
      ('supported_ln_cd', 'ln_cd'),
      ('unsupported_lg_ug', 'lg_ug'),
  )
  def test_use_language_hint_false_passes_none_without_warning(self, language):
    enc, mock_model = self._make_encoder_with_mock_model(
        use_language_hint=False, num_languages=100
    )
    with self.assertNoLogs(level='WARNING'):
      enc.encode([self._make_sound(language)])
    mock_model.transcribe.assert_called_once()
    self.assertIsNone(mock_model.transcribe.call_args.kwargs['language'])

  @parameterized.named_parameters(
      ('none', None),
      ('empty', ''),
      ('whitespace', '   '),
      ('unknown', 'unknown'),
      ('und', 'und'),
  )
  def test_missing_or_blank_language_passes_none_without_warning(
      self, language
  ):
    enc, mock_model = self._make_encoder_with_mock_model(
        use_language_hint=True, num_languages=100
    )
    with self.assertNoLogs(level='WARNING'):
      enc.encode([self._make_sound(language)])
    mock_model.transcribe.assert_called_once()
    self.assertIsNone(mock_model.transcribe.call_args.kwargs['language'])


@pytest.mark.whisper
@pytest.mark.optional
@parameterized.parameters(_device_dicts)
class ForcedAlignmentEncoder2Test(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(whisper_cache_context(self.__class__.__name__))
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, 'testdata'
    )
    self.svq_samples = pq.ParquetFile(
        os.path.join(testdata_path, 'en_us.parquet')
    )

  def test_encode_speech_transcript_truth(self, device):
    whisper_encoder_instance = whisper_encoder.ForcedAlignmentEncoder(
        model_path=MODEL_PATH, device=device, language='en'
    )
    whisper_encoder_instance.setup()
    svq_example = self.svq_samples.read_row_group(0)
    waveform = svq_example['waveform'].to_numpy()[0]
    waveform = waveform.astype(np.float32) / 32767.0
    params = types.SoundContextParams(
        sample_rate=48000,
        length=waveform.shape[0],
        language='en',
        text=svq_example['text'].to_numpy()[0],
        id='test',
    )
    sound = types.Sound(waveform=waveform, context=params)
    results = whisper_encoder_instance.encode([sound])
    self.assertLen(results, 1)
    result = results[0]
    self.assertIsInstance(result, types.SoundEmbedding)
    npt.assert_equal(result.timestamps.shape[0], result.embedding.shape[0])


@pytest.mark.whisper
@pytest.mark.optional
@parameterized.parameters(_device_dicts)
class PooledAudioEncoderTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(whisper_cache_context(self.__class__.__name__))
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, 'testdata'
    )
    svq_samples = pq.ParquetFile(os.path.join(testdata_path, 'en_us.parquet'))
    svq_example = svq_samples.read_row_group(0)
    waveform = svq_example['waveform'].to_numpy()[0]
    self.waveform = waveform.astype(np.float32) / 32767.0
    self.params = types.SoundContextParams(
        sample_rate=48000,
        length=waveform.shape[0],
        id='test',
    )
    self.sound = types.Sound(waveform=self.waveform, context=self.params)
    self.model_path = MODEL_PATH

  def test_pool_fn(self, device):
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    enc = whisper_encoder.PooledAudioEncoder(self.model_path, device=device)
    npt.assert_equal(enc.pool_fn(x), [[1.0, 2.0], [3.0, 4.0]])
    enc = whisper_encoder.PooledAudioEncoder(
        self.model_path, pooling='last', device=device
    )
    npt.assert_equal(enc.pool_fn(x), [[3.0, 4.0]])
    enc = whisper_encoder.PooledAudioEncoder(
        self.model_path, pooling='mean', device=device
    )
    npt.assert_equal(enc.pool_fn(x), [[2.0, 3.0]])
    enc = whisper_encoder.PooledAudioEncoder(
        self.model_path, pooling='max', device=device
    )
    npt.assert_equal(enc.pool_fn(x), [[3.0, 4.0]])

  def test_encode_no_pooling(self, device):
    enc = whisper_encoder.PooledAudioEncoder(self.model_path, device=device)
    enc.setup()
    results = enc.encode([self.sound])
    self.assertLen(results, 1)
    result = results[0]
    self.assertIsInstance(result, types.SoundEmbedding)
    npt.assert_equal(result.timestamps.shape, [375, 2])
    npt.assert_equal(result.embedding.shape, [375, 384])
    assert enc.get_encode_flops(self.sound) is not None
    assert result.encoding_stats is not None
    assert result.encoding_stats.flops is not None

  def test_encode_long_audio_no_pooling(self, device):
    enc = whisper_encoder.PooledAudioEncoder(self.model_path, device=device)
    enc.setup()
    short_result = enc.encode([self.sound])[0]
    self.assertIsInstance(short_result, types.SoundEmbedding)
    long_waveform = np.tile(self.waveform, 5)
    long_sound = types.Sound(
        waveform=long_waveform,  # pyrefly: ignore[bad-argument-type]
        context=types.SoundContextParams(
            sample_rate=48000,
            length=long_waveform.shape[0],
            id='test_long',
        ),
    )
    results = enc.encode([long_sound])
    self.assertLen(results, 1)
    result = results[0]
    self.assertIsInstance(result, types.SoundEmbedding)
    npt.assert_equal(result.timestamps.shape, [1875, 2])
    npt.assert_equal(result.embedding.shape, [1875, 384])
    npt.assert_allclose(result.timestamps[-1], [37.48, 37.50], atol=1e-4)
    # The 5th tile (30.0s–37.5s) is at the start of the second 30s chunk, so
    # its embeddings should closely match the single-tile (0.0s–7.5s)
    # embeddings (small differences arise from log-mel dynamic range clamping
    # across the full waveform).
    npt.assert_allclose(
        result.embedding[1500:1875], short_result.embedding, atol=0.2
    )
    assert short_result.encoding_stats is not None
    assert short_result.encoding_stats.flops is not None
    assert result.encoding_stats is not None
    self.assertEqual(
        result.encoding_stats.flops, 2 * short_result.encoding_stats.flops
    )

  def test_encode_last_pooling(self, device):
    enc = whisper_encoder.PooledAudioEncoder(
        self.model_path, pooling='last', device=device
    )
    enc.setup()
    results = enc.encode([self.sound])
    self.assertLen(results, 1)
    result = results[0]
    self.assertIsInstance(result, types.SoundEmbedding)
    npt.assert_equal(result.timestamps, [[0, 7.5]])
    npt.assert_equal(result.embedding.shape, [1, 384])

  def test_encode_mean_pooling(self, device):
    enc = whisper_encoder.PooledAudioEncoder(
        self.model_path, pooling='mean', device=device
    )
    enc.setup()
    results = enc.encode([self.sound])
    self.assertLen(results, 1)
    result = results[0]
    self.assertIsInstance(result, types.SoundEmbedding)
    npt.assert_equal(result.timestamps, [[0, 7.5]])
    npt.assert_equal(result.embedding.shape, [1, 384])

  def test_encode_max_pooling(self, device):
    enc = whisper_encoder.PooledAudioEncoder(
        self.model_path, pooling='max', device=device
    )
    enc.setup()
    results = enc.encode([self.sound])
    self.assertLen(results, 1)
    result = results[0]
    self.assertIsInstance(result, types.SoundEmbedding)
    npt.assert_equal(result.timestamps, [[0, 7.5]])
    npt.assert_equal(result.embedding.shape, [1, 384])


@pytest.mark.whisper
@pytest.mark.optional
@parameterized.parameters(_device_dicts)
class WhisperJointEncoderTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(whisper_cache_context(self.__class__.__name__))
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, 'testdata'
    )
    self.svq_samples = pq.ParquetFile(
        os.path.join(testdata_path, 'en_us.parquet')
    )

  def test_encode_joint_representations(self, device):
    enc = whisper_encoder.WhisperJointEncoder(
        model_path=MODEL_PATH, device=device
    )
    enc.setup()

    # Prepare Input (Resampling from 48kHz to Whisper's 16kHz internally)
    svq_example = self.svq_samples.read_row_group(0)
    waveform = svq_example['waveform'].to_numpy()[0]
    waveform = waveform.astype(np.float32) / 32767.0
    sample_rate = 48000
    duration = waveform.shape[0] / sample_rate

    params = types.SoundContextParams(
        sample_rate=sample_rate,
        length=waveform.shape[0],
        language='en',
        id='test_joint',
    )
    sound = types.Sound(waveform=waveform, context=params)

    results = enc.encode([sound])

    # Collection Verification
    self.assertLen(results, 1)
    result = results[0]
    self.assertIsInstance(result, types.SoundEmbeddingCollection)
    self.assertIn('encoder_hiddens', result.embeddings)
    self.assertIn('transcripts', result.embeddings)

    # Acoustic Layer Verification (20ms step hiddens)
    acoustic = result.embeddings['encoder_hiddens']
    self.assertIsInstance(acoustic, types.SoundEmbedding)
    # Ensure hidden states are 2D (Time x Dimension)
    self.assertLen(acoustic.embedding.shape, 2)
    # Verify temporal alignment (1-to-1 mapping of steps to timestamps)
    npt.assert_equal(acoustic.timestamps.shape[0], acoustic.embedding.shape[0])
    # Ensure the last frame falls within the audio duration (with small epsilon)
    self.assertLessEqual(acoustic.timestamps[-1, 1], duration + 0.05)

    # Semantic Layer Verification (Word tokens)
    semantic = result.embeddings['transcripts']
    self.assertIsInstance(semantic, types.SoundEmbedding)
    # Ensure transcripts are 1D arrays of strings/objects
    self.assertLen(semantic.embedding.shape, 1)
    self.assertEqual(semantic.embedding.dtype, object)
    # Verify word-level timestamps match word count
    npt.assert_equal(semantic.timestamps.shape[0], semantic.embedding.shape[0])

    # Content Integrity
    # The sample "How many members..." should be transcribed correctly
    words_found = ' '.join(semantic.embedding.tolist())
    self.assertIn('National', words_found)
    self.assertIn('Board', words_found)


if __name__ == '__main__':
  absltest.main()
