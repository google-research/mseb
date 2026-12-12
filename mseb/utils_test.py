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

import email.message
import io
import os
from unittest import mock
import urllib.error
import urllib.request
import urllib.response

from absl.testing import absltest
from absl.testing import parameterized
from mseb import types
from mseb import utils
import numpy as np
from scipy.io import wavfile
import soundfile


class _FakeUrlResponse(urllib.response.addinfourl):

  def __init__(
      self, body: bytes, hdrs: email.message.Message, url: str, code: int
  ):
    super().__init__(io.BytesIO(body), hdrs, url, code=code)
    self.msg = 'OK'


class UtilsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.test_dir = self.create_tempdir().full_path
    # Create a mock 16-bit PCM WAV file
    self.sample_rate = 16000
    self.duration_s = 2
    self.num_samples = self.sample_rate * self.duration_s
    self.mock_audio_path = os.path.join(self.test_dir, 'mock_audio.wav')
    t = np.linspace(0., self.duration_s, self.num_samples, endpoint=False)
    amplitude = np.iinfo(np.int16).max * 0.5
    self.data = (amplitude * np.sin(2. * np.pi * 440. * t)).astype(np.int16)
    soundfile.write(self.mock_audio_path, self.data, self.sample_rate)

  def test_read_audio_loads_correctly(self):
    waveform, sr = utils.read_audio(self.mock_audio_path)
    self.assertEqual(sr, self.sample_rate)
    self.assertEqual(waveform.shape[0], self.num_samples)
    self.assertIsInstance(waveform, np.ndarray)
    self.assertEqual(waveform.dtype, np.float32)
    # Check that normalization happened (values are between -1.0 and 1.0)
    self.assertLessEqual(np.max(np.abs(waveform)), 1.0)

  def test_read_audio_resamples_correctly(self):
    target_sr = 8000
    waveform, sr = utils.read_audio(self.mock_audio_path, target_sr=target_sr)
    self.assertEqual(sr, target_sr)
    # The number of samples should be proportionally smaller
    expected_samples = self.num_samples * (target_sr / self.sample_rate)
    self.assertEqual(waveform.shape[0], expected_samples)

  def test_read_audio_handles_no_resampling_if_sr_matches(self):
    waveform, sr = utils.read_audio(
        self.mock_audio_path, target_sr=self.sample_rate
    )
    self.assertEqual(sr, self.sample_rate)
    self.assertEqual(waveform.shape[0], self.num_samples)

  def test_wav_bytes_to_waveform_loads_correctly(self):
    with open(self.mock_audio_path, 'rb') as f:
      wav_bytes = f.read()
    waveform, sr = utils.wav_bytes_to_waveform(wav_bytes)
    self.assertEqual(sr, self.sample_rate)
    self.assertEqual(waveform.shape[0], self.num_samples)
    self.assertIsInstance(waveform, np.ndarray)
    self.assertEqual(waveform.dtype, np.float32)
    # Check that normalization happened (values are between -1.0 and 1.0)
    self.assertLessEqual(np.max(np.abs(waveform)), 1.0)

  def test_list_hf_files_filters_path_and_forwards_token(self):
    repo_files = [
        'utt_index.jsonl',
        'utts_en_us_clean.parquet',
        'de-DE/test-00000.parquet',
        'de-DE_extra/other.parquet',
    ]
    with mock.patch.object(
        utils.huggingface_hub, 'HfApi', autospec=True
    ) as mock_api:
      mock_api.return_value.list_repo_files.return_value = repo_files
      self.assertEqual(
          utils.list_hf_files('google/mseb_svq', path='.'), repo_files
      )
      self.assertEqual(
          utils.list_hf_files(
              'FBK-MT/Speech-MASSIVE-test', path='de-DE', token='tok'
          ),
          ['de-DE/test-00000.parquet'],
      )
    mock_api.assert_any_call(token='tok')

  def test_open_hf_file_passes_url_and_token(self):
    with mock.patch.object(utils.fsspec, 'open', autospec=True) as mock_open:
      with (
          mock.patch.dict(os.environ, {}, clear=True),
          mock.patch.object(
              utils.huggingface_hub.constants,
              'HF_HUB_DISABLE_IMPLICIT_TOKEN',
              True,
          ),
      ):
        utils.open_hf_file('google/mseb_svq', 'utts_en_us_clean.parquet')
      with (
          mock.patch.dict(os.environ, {'HF_TOKEN': 'env_tok'}, clear=True),
          mock.patch.object(
              utils.huggingface_hub.constants,
              'HF_HUB_DISABLE_IMPLICIT_TOKEN',
              False,
          ),
      ):
        utils.open_hf_file('google/mseb_svq', 'utts_en_us_clean.parquet')
      utils.open_hf_file(
          'google/mseb_svq', 'utts_en_us_clean.parquet', token='tok'
      )
    url = (
        'https://huggingface.co/datasets/google/mseb_svq/resolve/main/'
        'utts_en_us_clean.parquet'
    )
    self.assertEqual(
        mock_open.call_args_list,
        [
            mock.call(url, 'rb'),
            mock.call(url, 'rb', headers={'Authorization': 'Bearer env_tok'}),
            mock.call(url, 'rb', headers={'Authorization': 'Bearer tok'}),
        ],
    )

  def test_read_hf_parquet_delegates_to_open_hf_file(self):
    expected = mock.MagicMock()
    with (
        mock.patch.object(utils, 'open_hf_file', autospec=True) as mock_open,
        mock.patch.object(
            utils.pd, 'read_parquet', return_value=expected, autospec=True
        ) as mock_read,
    ):
      result = utils.read_hf_parquet(
          'google/mseb_svq', 'utts_en_us_clean.parquet', token='tok'
      )
    self.assertIs(result, expected)
    mock_open.assert_called_once_with(
        'google/mseb_svq', 'utts_en_us_clean.parquet', token='tok'
    )
    mock_read.assert_called_once_with(
        mock_open.return_value.__enter__.return_value
    )


class TestSoundUtils(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.sample_rate = 16000
    self.num_samples = self.sample_rate * 1
    t = np.linspace(0., 1., self.num_samples, endpoint=False)
    amplitude = np.iinfo(np.int16).max * 0.5
    self.reference_data_int16 = (
        (amplitude * np.sin(2. * np.pi * 440. * t)).astype(np.int16)
    )
    self.mock_context = types.SoundContextParams(
        id='sound',
        sample_rate=self.sample_rate,
        length=self.num_samples
    )

  def test_sound_to_wav_bytes_from_float32(self):
    float_waveform = (
        self.reference_data_int16.astype(np.float32) / np.iinfo(np.int16).max
    )
    sound_object = types.Sound(
        waveform=float_waveform,
        context=self.mock_context
    )
    wav_bytes = utils.sound_to_wav_bytes(sound_object)
    reread_rate, reread_data = wavfile.read(io.BytesIO(wav_bytes))
    self.assertEqual(reread_rate, self.sample_rate)
    self.assertLen(reread_data, self.num_samples)
    self.assertEqual(reread_data.dtype, np.int16)
    np.testing.assert_allclose(
        reread_data,
        self.reference_data_int16,
        atol=1
    )

  def test_sound_to_wav_bytes_from_int16(self):
    int16_waveform = self.reference_data_int16
    sound_object = types.Sound(
        waveform=int16_waveform,
        context=self.mock_context
    )
    wav_bytes = utils.sound_to_wav_bytes(sound_object)
    reread_rate, reread_data = wavfile.read(io.BytesIO(wav_bytes))
    self.assertEqual(reread_rate, self.sample_rate)
    self.assertLen(reread_data, self.num_samples)
    np.testing.assert_allclose(
        reread_data,
        int16_waveform,
        atol=1
    )


class SpecAugmentTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.sample_rate = 16000
    self.duration = 1.0
    self.num_samples = int(self.sample_rate * self.duration)
    # Generate a white noise signal for augmentation testing
    self.rng = np.random.default_rng(42)
    self.waveform = self.rng.standard_normal(
        self.num_samples).astype(np.float32)
    self.config = utils.SpecAugmentConfig()

  def test_get_deterministic_seed_is_consistent(self):
    seed1 = utils.get_deterministic_seed('utt_1', 0)
    seed2 = utils.get_deterministic_seed('utt_1', 0)
    seed3 = utils.get_deterministic_seed('utt_1', 1)

    self.assertEqual(seed1, seed2)
    self.assertNotEqual(seed1, seed3)

  def test_apply_specaugment_is_deterministic_with_rng(self):
    rng1 = np.random.default_rng(123)
    aug1 = utils.apply_specaugment_to_waveform(self.waveform, self.config, rng1)

    rng2 = np.random.default_rng(123)
    aug2 = utils.apply_specaugment_to_waveform(self.waveform, self.config, rng2)

    np.testing.assert_array_almost_equal(aug1, aug2)
    # Verify it actually changed the original signal
    self.assertFalse(np.array_equal(aug1, self.waveform))

  def test_apply_specaugment_preserves_length(self):
    rng = np.random.default_rng(42)
    aug = utils.apply_specaugment_to_waveform(self.waveform, self.config, rng)
    self.assertEqual(len(aug), len(self.waveform))

  def test_apply_specaugment_handles_short_audio(self):
    short_waveform = self.waveform[:512]
    rng = np.random.default_rng(42)
    aug = utils.apply_specaugment_to_waveform(short_waveform, self.config, rng)
    self.assertLen(aug, 512)


class ListHfFilesTest(parameterized.TestCase):

  def test_get_hf_token_resolution(self):
    with (
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch.object(
            utils.huggingface_hub.constants,
            'HF_HUB_DISABLE_IMPLICIT_TOKEN',
            True,
        ),
    ):
      self.assertEqual(utils.get_hf_token(' explicit_tok \n'), 'explicit_tok')
      self.assertIsNone(utils.get_hf_token(None))

    with (
        mock.patch.dict(os.environ, {'HF_TOKEN': ' env_tok\n'}, clear=True),
        mock.patch.object(
            utils.huggingface_hub.constants,
            'HF_HUB_DISABLE_IMPLICIT_TOKEN',
            False,
        ),
    ):
      self.assertEqual(utils.get_hf_token(None), 'env_tok')

  def test_safe_redirect_handler_strips_sensitive_headers_and_blocks_schemes(
      self,
  ):
    opener = utils.build_safe_url_opener()
    handler = next(
        h for h in opener.handlers if isinstance(h, utils.SafeRedirectHandler)
    )
    req = urllib.request.Request(
        'https://huggingface.co/datasets/org/repo/resolve/main/file.parquet',
        headers={
            'Authorization': 'Bearer tok',
            'Cookie': 'session=secret',
            'Proxy-Authorization': 'Basic secret',
            'Range': 'bytes=0-10',
        },
    )
    req.add_unredirected_header('Authorization', 'Bearer tok')
    resp = _FakeUrlResponse(
        b'', email.message.Message(), req.full_url, code=302
    )

    same_origin = handler.redirect_request(
        req,
        resp,
        302,
        'Found',
        email.message.Message(),
        'https://huggingface.co/other/file.parquet',
    )
    self.assertIsNotNone(same_origin)
    self.assertEqual(same_origin.get_header('Authorization'), 'Bearer tok')

    cross_origin = handler.redirect_request(
        req,
        resp,
        302,
        'Found',
        email.message.Message(),
        'https://cdn.example.com/file.parquet',
    )
    self.assertIsNotNone(cross_origin)
    self.assertFalse(cross_origin.has_header('Authorization'))
    self.assertFalse(cross_origin.has_header('Cookie'))
    self.assertFalse(cross_origin.has_header('Proxy-authorization'))
    self.assertEqual(cross_origin.get_header('Range'), 'bytes=0-10')

    with self.assertRaises(urllib.error.URLError):
      handler.redirect_request(
          req,
          resp,
          302,
          'Found',
          email.message.Message(),
          'http://cdn.example.com/file.parquet',
      )

    http_req = urllib.request.Request('http://example.com/file')
    with self.assertRaises(urllib.error.URLError):
      handler.redirect_request(
          http_req,
          resp,
          302,
          'Found',
          email.message.Message(),
          'ftp://example.com/file',
      )

    with self.assertRaises(urllib.error.URLError):
      opener.open('file:///etc/passwd')

  def test_build_hf_dataset_url_validates_and_quotes(self):
    self.assertEqual(
        utils.build_hf_dataset_url('org/repo', 'dir/file name#1.parquet'),
        'https://huggingface.co/datasets/org/repo/resolve/main/'
        'dir/file%20name%231.parquet',
    )
    with self.assertRaises(ValueError):
      utils.build_hf_dataset_url('org/repo', '../secret')
    with self.assertRaises(ValueError):
      utils.build_hf_dataset_url('org/repo', '/abs/path')

  @parameterized.parameters(401, 403)
  def test_list_hf_files_raises_permission_error_on_auth_failure(
      self, status_code: int
  ):
    fake_response = mock.Mock(status_code=status_code)
    http_err = utils.huggingface_hub.errors.HfHubHTTPError(
        'Forbidden', response=fake_response
    )
    with (
        mock.patch.object(
            utils, 'get_hf_token', autospec=True, return_value=None
        ),
        mock.patch.object(
            utils.huggingface_hub, 'HfApi', autospec=True
        ) as mock_api,
    ):
      mock_api.return_value.list_repo_files.side_effect = http_err
      with self.assertRaisesRegex(PermissionError, 'HF_TOKEN'):
        utils.list_hf_files('org/repo', path='de-DE', token=None)

  def test_read_hf_parquet_uses_resolved_token(self):
    fake_file = io.BytesIO(b'parquet')
    with (
        mock.patch.object(
            utils, 'get_hf_token', autospec=True, return_value='resolved_tok'
        ),
        mock.patch.object(
            utils.fsspec, 'open', autospec=True, return_value=fake_file
        ) as mock_open,
        mock.patch.object(
            utils.pd, 'read_parquet', autospec=True
        ) as mock_read_parquet,
    ):
      result = utils.read_hf_parquet('org/repo', 'test.parquet')
      mock_open.assert_called_once_with(
          'https://huggingface.co/datasets/org/repo/resolve/main/test.parquet',
          'rb',
          headers={'Authorization': 'Bearer resolved_tok'},
      )
      mock_read_parquet.assert_called_once_with(fake_file)
      self.assertEqual(result, mock_read_parquet.return_value)


if __name__ == '__main__':
  absltest.main()
