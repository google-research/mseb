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

"""Tests for GraniteSpeechCTCEncoder."""

import types as py_types
from unittest import mock

from absl.testing import absltest
from mseb import types
from mseb.encoders import granite_speech_encoder
import numpy as np
import numpy.testing as npt
import torch


class _FakeProcessor:
  """Minimal fake HuggingFace processor for unit testing."""

  def __init__(self, sampling_rate: int = 16000):
    self.feature_extractor = py_types.SimpleNamespace(
        sampling_rate=sampling_rate
    )
    self.last_waveforms = None

  def __call__(
      self,
      waveforms,
      sampling_rate: int,
      return_tensors: str = 'pt',
      padding: bool = True,
  ):
    del sampling_rate, return_tensors, padding
    self.last_waveforms = waveforms
    max_len = max(len(w) for w in waveforms)
    batch_size = len(waveforms)
    return {
        'input_features': torch.zeros((batch_size, max_len), dtype=torch.float32),
        'attention_mask': torch.ones((batch_size, max_len), dtype=torch.long),
    }

  def batch_decode(self, predicted_ids, skip_special_tokens: bool = True):
    del skip_special_tokens
    return [f' transcript {i} ' for i in range(len(predicted_ids))]


class _FakeCTCModelWithGenerate:
  """Fake CTC model implementing generate()."""

  def __init__(self):
    self.dtype = torch.float32
    self.device = torch.device('cpu')
    self.eval_called = False

  def eval(self):
    self.eval_called = True
    return self

  def to(self, device):
    self.device = device
    return self

  def generate(self, **inputs):
    batch_size = inputs['input_features'].shape[0]
    return torch.arange(batch_size * 3).reshape(batch_size, 3)


class _FakeCTCModelLogitsOnly:
  """Fake CTC model returning logits without generate()."""

  def __init__(self):
    self.dtype = torch.float32
    self.device = torch.device('cpu')

  def eval(self):
    return self

  def to(self, device):
    self.device = device
    return self

  def __call__(self, **inputs):
    batch_size = inputs['input_features'].shape[0]
    logits = torch.zeros((batch_size, 4, 10), dtype=torch.float32)
    return py_types.SimpleNamespace(logits=logits)


class GraniteSpeechCTCEncoderTest(absltest.TestCase):

  def _make_sound(self, sound_id: str, sample_rate: int, duration_s: float):
    length = int(sample_rate * duration_s)
    waveform = np.zeros(length, dtype=np.float32)
    params = types.SoundContextParams(
        id=sound_id,
        sample_rate=sample_rate,
        length=length,
        language='en_us',
    )
    return types.Sound(waveform=waveform, context=params)

  def test_encode_batch_with_generate_and_resampling(self):
    fake_processor = _FakeProcessor(sampling_rate=16000)
    fake_model = _FakeCTCModelWithGenerate()

    with (
        mock.patch.object(
            granite_speech_encoder.transformers.AutoProcessor,
            'from_pretrained',
            return_value=fake_processor,
        ),
        mock.patch.object(
            granite_speech_encoder.transformers.AutoModelForCTC,
            'from_pretrained',
            return_value=fake_model,
        ),
    ):
      enc = granite_speech_encoder.GraniteSpeechCTCEncoder(
          model_path='dummy-granite', device='cpu'
      )
      enc.setup()
      self.assertTrue(fake_model.eval_called)

      sounds = [
          self._make_sound('utt1', sample_rate=16000, duration_s=1.0),
          self._make_sound('utt2', sample_rate=48000, duration_s=2.0),
      ]
      outputs = enc.encode(sounds)

    self.assertLen(outputs, 2)
    self.assertEqual(outputs[0].embedding[0], 'transcript 0')
    self.assertEqual(outputs[1].embedding[0], 'transcript 1')
    npt.assert_allclose(outputs[0].timestamps, [[0.0, 1.0]])
    npt.assert_allclose(outputs[1].timestamps, [[0.0, 2.0]])
    self.assertEqual(outputs[1].context.sample_rate, 16000)
    self.assertLen(fake_processor.last_waveforms[1], 32000)

  def test_encode_fallback_without_generate(self):
    fake_processor = _FakeProcessor(sampling_rate=16000)
    fake_model = _FakeCTCModelLogitsOnly()

    with (
        mock.patch.object(
            granite_speech_encoder.transformers.AutoProcessor,
            'from_pretrained',
            return_value=fake_processor,
        ),
        mock.patch.object(
            granite_speech_encoder.transformers.AutoModelForCTC,
            'from_pretrained',
            return_value=fake_model,
        ),
    ):
      enc = granite_speech_encoder.GraniteSpeechCTCEncoder(
          model_path='dummy-granite', device='cpu'
      )
      enc.setup()
      outputs = enc.encode([self._make_sound('utt1', 16000, 1.5)])

    self.assertLen(outputs, 1)
    self.assertEqual(outputs[0].embedding[0], 'transcript 0')

  def test_check_input_types_rejects_text(self):
    enc = granite_speech_encoder.GraniteSpeechCTCEncoder(
        model_path='dummy-granite', device='cpu'
    )
    text_obj = types.Text(
        text='hello', context=types.TextContextParams(id='t1')
    )
    with self.assertRaises(ValueError):
      enc.encode([text_obj])


if __name__ == '__main__':
  absltest.main()
