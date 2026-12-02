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

"""Tests for the IBM Granite Speech encoder and registrations."""

import importlib
import json
import os
import sys
import types as py_types
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
from mseb import types
from mseb.encoders import encoder_registry
from mseb.encoders import granite_speech_encoder

from mseb.encoders.registration import granite_speech as granite_speech_reg
import numpy as np
import numpy.testing as npt
from safetensors import torch as safetensors_torch
import torch
import transformers
from transformers import audio_utils
from transformers.utils import hub as transformers_hub

_ = granite_speech_reg  # Ensure registrations are executed.


def _make_sound(
    duration_seconds: float = 1.0,
    sample_rate: int = 16000,
    start_second: float = 0.0,
) -> types.Sound:
  waveform = np.zeros(int(duration_seconds * sample_rate), dtype=np.float32)
  params = types.SoundContextParams(
      sample_rate=sample_rate,
      length=waveform.shape[0],
      language='en',
      id='test',
      waveform_start_second=start_second,
      waveform_end_second=start_second + duration_seconds,
  )
  # Sound.waveform is annotated with jaxtyping.Array rather than np.ndarray.
  return types.Sound(
      waveform=waveform,  # pyrefly: ignore[bad-argument-type]
      context=params,
  )


class _FakeBatchInputs(dict):
  """Minimal dict supporting `.to(device)` like `transformers.BatchFeature`."""

  def to(self, device):
    del device
    return self


class _ToyLoRAModel(torch.nn.Module):
  """Minimal module for verifying inference-only LoRA wrapping."""

  def __init__(self, has_lora_adapter: bool = True):
    super().__init__()
    self.config = py_types.SimpleNamespace(has_lora_adapter=has_lora_adapter)
    self._hf_peft_config_loaded = False
    self.model = torch.nn.Module()
    self.model.q_proj = torch.nn.Linear(4, 3, bias=False)
    torch.nn.init.zeros_(self.model.q_proj.weight)

  def forward(self, x):
    return self.model.q_proj(x)


class GraniteSpeechEncoderTest(absltest.TestCase):

  def _snapshot_torchaudio_state(self):
    saved_applied = granite_speech_encoder._torchaudio_shim_applied
    torchaudio_mods = (
        'torchaudio',
        'torchaudio.transforms',
        'torchaudio.functional',
    )
    saved_modules = {
        mod_name: sys.modules[mod_name]
        for mod_name in torchaudio_mods
        if mod_name in sys.modules
    }

    def _restore():
      granite_speech_encoder._torchaudio_shim_applied = saved_applied
      for mod_name in torchaudio_mods:
        if mod_name in saved_modules:
          # Restoring may write a `None` negative-cache entry into sys.modules.
          sys.modules[mod_name] = (  # pyrefly: ignore[unsupported-operation]
              saved_modules[mod_name]
          )
        else:
          sys.modules.pop(mod_name, None)

    self.addCleanup(_restore)

  def test_output_type(self):
    enc = granite_speech_encoder.GraniteSpeechEncoder(model_path='/tmp/fake')
    self.assertIs(enc.output_type(), types.SoundEmbedding)

  def test_mel_spectrogram_and_compute_deltas(self):
    melspec = granite_speech_encoder._MelSpectrogram(
        sample_rate=16000, n_fft=512, win_length=400, hop_length=160, n_mels=80
    )
    t = torch.arange(16000, dtype=torch.float32) / 16000.0
    waveform = torch.stack([torch.sin(2.0 * np.pi * 440.0 * t), t * 0.1])
    spec = melspec(waveform)
    self.assertEqual(spec.shape, (2, 80, 101))
    self.assertTrue(torch.isfinite(spec).all())

    # Verify filterbank uses Hz-space HTK triangularization matching torchaudio.
    expected_fb = audio_utils.mel_filter_bank(
        num_frequency_bins=257,
        num_mel_filters=80,
        min_frequency=0.0,
        max_frequency=8000.0,
        sampling_rate=16000,
        norm=None,
        mel_scale='htk',
        triangularize_in_mel_space=False,
    )
    npt.assert_allclose(melspec.fb.numpy(), expected_fb, atol=1e-6)

    # Linear ramp has exact analytical slope = 1.0 in the interior.
    ramp = torch.arange(10, dtype=torch.float32).reshape(1, 1, 10)
    deltas = granite_speech_encoder._compute_deltas(ramp, win_length=5)
    self.assertEqual(deltas.shape, ramp.shape)
    npt.assert_allclose(deltas[0, 0, 2:-2].numpy(), np.ones(6), atol=1e-5)

    with self.assertRaises(ValueError):
      granite_speech_encoder._compute_deltas(spec, win_length=1)

  def test_torchaudio_shim_leaves_real_torchaudio_untouched(self):
    self._snapshot_torchaudio_state()
    granite_speech_encoder._torchaudio_shim_applied = False
    real_stub = py_types.ModuleType('torchaudio')
    sys.modules['torchaudio'] = real_stub
    granite_speech_encoder._ensure_torchaudio_shim()
    self.assertIs(sys.modules['torchaudio'], real_stub)
    self.assertFalse(granite_speech_encoder._torchaudio_shim_applied)

  def test_feature_extractors_with_torchaudio_shim(self):
    self._snapshot_torchaudio_state()
    granite_speech_encoder._torchaudio_shim_applied = False
    # Simulate absent torchaudio (including negative cache `None`) so this runs
    # even when real torchaudio is installed in the test environment.
    sys.modules['torchaudio'] = None  # pyrefly: ignore[unsupported-operation]
    sys.modules.pop('torchaudio.transforms', None)
    sys.modules.pop('torchaudio.functional', None)

    granite_speech_encoder._ensure_torchaudio_shim()
    self.assertTrue(getattr(sys.modules['torchaudio'], '_mseb_shim', False))
    live_transformers = importlib.import_module('transformers')
    waveform = np.zeros(16000, dtype=np.float32)
    fe_v4 = live_transformers.GraniteSpeechFeatureExtractor()
    out_v4 = fe_v4([waveform])
    self.assertEqual(out_v4['input_features'].shape, (1, 50, 160))

    if hasattr(live_transformers, 'GraniteSpeech5FeatureExtractor'):
      fe_v5 = live_transformers.GraniteSpeech5FeatureExtractor()
      out_v5 = fe_v5([waveform], sampling_rate=16000, return_tensors='pt')
      self.assertEqual(out_v5['input_features'].shape, (1, 50, 320))
      self.assertEqual(out_v5['attention_mask'].shape, (1, 50))

  def test_clear_granite_missing_backends(self):
    fake_mod_name = 'transformers._test_granite_missing_backends'
    fake_mod = py_types.ModuleType(fake_mod_name)
    dummy_granite = py_types.SimpleNamespace(is_dummy=True)
    dummy_other = py_types.SimpleNamespace(is_dummy=True)
    fake_mod.__dict__['_object_missing_backend'] = {
        'GraniteSpeechModel': ['torchaudio', 'speech'],
        'GraniteSpeechExtra': ['torchaudio', 'accelerate'],
        'OtherModel': ['torchaudio'],
    }
    fake_mod.__dict__['GraniteSpeechModel'] = dummy_granite
    fake_mod.__dict__['OtherModel'] = dummy_other
    fake_mod.__dict__['_objects'] = {
        'GraniteSpeechModel': dummy_granite,
        'OtherModel': dummy_other,
    }
    sys.modules[fake_mod_name] = fake_mod
    self.addCleanup(sys.modules.pop, fake_mod_name, None)

    granite_speech_encoder._clear_granite_missing_backends()

    missing_map = fake_mod.__dict__['_object_missing_backend']
    self.assertNotIn('GraniteSpeechModel', missing_map)
    self.assertNotIn('GraniteSpeechModel', fake_mod.__dict__)
    self.assertNotIn('GraniteSpeechModel', fake_mod.__dict__['_objects'])
    self.assertEqual(missing_map['GraniteSpeechExtra'], ['accelerate'])
    self.assertEqual(missing_map['OtherModel'], ['torchaudio'])
    self.assertIs(fake_mod.__dict__['OtherModel'], dummy_other)
    self.assertIs(fake_mod.__dict__['_objects']['OtherModel'], dummy_other)

  def _write_toy_adapter(self, directory: str) -> tuple[str, str]:
    config_path = os.path.join(directory, 'adapter_config.json')
    weights_path = os.path.join(directory, 'adapter_model.safetensors')
    with open(config_path, 'w') as f:
      json.dump({'r': 2, 'lora_alpha': 4}, f)
    weight_a = torch.ones(2, 4, dtype=torch.float32)
    weight_b = torch.ones(3, 2, dtype=torch.float32)
    safetensors_torch.save_file(
        {
            'base_model.model.model.q_proj.lora_A.weight': weight_a,
            'base_model.model.model.q_proj.lora_B.weight': weight_b,
            'base_model.model.model.k_proj.lora_A.weight': weight_a.clone(),
        },
        weights_path,
    )
    return config_path, weights_path

  def test_apply_lora_adapter_in_place_local_dir(self):
    temp_dir = self.create_tempdir().full_path
    self._write_toy_adapter(temp_dir)

    toy = _ToyLoRAModel(has_lora_adapter=True)
    granite_speech_encoder._apply_lora_adapter_in_place(toy, temp_dir)
    self.assertIsInstance(toy.model.q_proj, granite_speech_encoder._LoRALinear)
    x = torch.ones(1, 4, dtype=torch.float32)
    # base_layer is 0; lora_B(lora_A(x)) * (4 / 2) = (1*4)*2 * 2 = 16 per output
    npt.assert_allclose(toy(x).detach().numpy(), np.full((1, 3), 16.0))

  def test_apply_lora_adapter_in_place_hub_repo_and_missing_required(self):
    temp_dir = self.create_tempdir().full_path
    config_path, weights_path = self._write_toy_adapter(temp_dir)
    toy = _ToyLoRAModel(has_lora_adapter=True)
    with mock.patch.object(
        transformers_hub,
        'cached_file',
        side_effect=[config_path, weights_path],
        autospec=True,
    ) as mock_cached:
      granite_speech_encoder._apply_lora_adapter_in_place(
          toy, 'ibm-granite/granite-speech-3.3-2b', revision='rev123'
      )
    self.assertEqual(mock_cached.call_count, 2)
    mock_cached.assert_any_call(
        'ibm-granite/granite-speech-3.3-2b',
        'adapter_config.json',
        _raise_exceptions_for_missing_entries=False,
        _raise_exceptions_for_connection_errors=True,
        revision='rev123',
    )
    mock_cached.assert_any_call(
        'ibm-granite/granite-speech-3.3-2b',
        'adapter_model.safetensors',
        _raise_exceptions_for_missing_entries=False,
        _raise_exceptions_for_connection_errors=True,
        revision='rev123',
    )
    self.assertIsInstance(toy.model.q_proj, granite_speech_encoder._LoRALinear)

    toy_missing = _ToyLoRAModel(has_lora_adapter=True)
    with mock.patch.object(
        transformers_hub, 'cached_file', return_value=None, autospec=True
    ):
      with self.assertRaisesRegex(RuntimeError, 'has_lora_adapter'):
        granite_speech_encoder._apply_lora_adapter_in_place(
            toy_missing, 'ibm-granite/missing-adapter'
        )

    toy_partial = _ToyLoRAModel(has_lora_adapter=False)
    with mock.patch.object(
        transformers_hub,
        'cached_file',
        side_effect=[config_path, None],
        autospec=True,
    ):
      with self.assertRaisesRegex(RuntimeError, 'adapter_model.safetensors'):
        granite_speech_encoder._apply_lora_adapter_in_place(
            toy_partial, 'ibm-granite/partial-adapter'
        )

    invalid_rank_dir = self.create_tempdir().full_path
    self._write_toy_adapter(invalid_rank_dir)
    with open(os.path.join(invalid_rank_dir, 'adapter_config.json'), 'w') as f:
      json.dump({'r': 0, 'lora_alpha': 4}, f)
    with self.assertRaisesRegex(ValueError, 'Invalid LoRA rank'):
      granite_speech_encoder._apply_lora_adapter_in_place(
          _ToyLoRAModel(has_lora_adapter=True), invalid_rank_dir
      )

  def test_rejects_non_sound_inputs(self):
    enc = granite_speech_encoder.GraniteSpeechEncoder(model_path='/tmp/fake')
    enc._is_setup = True
    text = types.Text(text='hi', context=types.TextContextParams(id='t'))
    with self.assertRaises(ValueError):
      enc.encode([text])

  def test_encode_before_setup_raises_runtime_error(self):
    enc = granite_speech_encoder.GraniteSpeechEncoder(model_path='/tmp/fake')
    with self.assertRaisesRegex(RuntimeError, 'setup'):
      enc.encode([_make_sound()])

  def test_encode_ctc_mode_and_resampling(self):
    enc = granite_speech_encoder.GraniteSpeechEncoder(model_path='/tmp/fake')
    enc._is_ctc = True
    enc._processor = mock.MagicMock()
    enc._processor.return_value = _FakeBatchInputs(
        input_features=torch.zeros(1, 50, 320)
    )
    enc._processor.batch_decode.return_value = ['  hello ctc world  ']
    enc._model = mock.MagicMock()
    enc._model.device = torch.device('cpu')
    enc._model.generate.return_value = torch.tensor([[1, 2, 3]])
    enc._is_setup = True

    sound = _make_sound(duration_seconds=0.02, sample_rate=48000)
    results = enc.encode([sound])
    self.assertLen(results, 1)
    result = results[0]
    self.assertIsInstance(result, types.SoundEmbedding)
    npt.assert_equal(
        result.embedding, np.array(['hello ctc world'], dtype=object)
    )
    npt.assert_allclose(result.timestamps, [[0.0, 0.02]])

    (audio_list,), kwargs = enc._processor.call_args
    self.assertLen(audio_list, 1)
    self.assertEqual(audio_list[0].shape[0], 1600)
    self.assertEqual(kwargs['sampling_rate'], 16000)

  def test_encode_speech_llm_strips_prompt_tokens(self):
    enc = granite_speech_encoder.GraniteSpeechEncoder(
        model_path='/tmp/fake', max_new_tokens=128
    )
    enc._processor = mock.MagicMock()
    enc._processor.tokenizer.apply_chat_template.return_value = (
        '<|user|><|audio|>transcribe<|assistant|>'
    )
    enc._processor.return_value = _FakeBatchInputs(
        input_ids=torch.tensor([[10, 11, 12, 13]]),
        input_features=torch.zeros(1, 50, 160),
    )
    enc._processor.tokenizer.batch_decode.return_value = ['  hello llm  ']
    enc._model = mock.MagicMock()
    enc._model.device = torch.device('cpu')
    enc._model.generate.return_value = torch.tensor([[10, 11, 12, 13, 99, 100]])
    enc._is_setup = True

    results = enc.encode([_make_sound(duration_seconds=1.0)])
    self.assertLen(results, 1)
    result = results[0]
    self.assertIsInstance(result, types.SoundEmbedding)
    npt.assert_equal(result.embedding, np.array(['hello llm'], dtype=object))
    (prompt_arg, audio_list), _ = enc._processor.call_args
    self.assertEqual(prompt_arg, '<|user|><|audio|>transcribe<|assistant|>')
    self.assertLen(audio_list, 1)
    (decoded_ids,), _ = enc._processor.tokenizer.batch_decode.call_args
    self.assertTrue(torch.equal(decoded_ids, torch.tensor([[99, 100]])))

  def test_encode_long_form_chunks_audio(self):
    enc = granite_speech_encoder.GraniteSpeechEncoder(
        model_path='/tmp/fake',
        long_form_threshold_seconds=2.0,
        chunk_length_seconds=1.0,
    )
    enc._processor = mock.MagicMock()
    enc._processor.tokenizer.apply_chat_template.return_value = (
        '<|user|><|audio|>transcribe<|assistant|>'
    )
    enc._processor.return_value = _FakeBatchInputs(
        input_ids=torch.tensor([[10, 11]]),
        input_features=torch.zeros(1, 50, 160),
    )
    enc._processor.tokenizer.batch_decode.side_effect = [
        ['chunk one'],
        [''],
        ['chunk three'],
    ]
    enc._model = mock.MagicMock()
    enc._model.device = torch.device('cpu')
    enc._model.generate.return_value = torch.tensor([[10, 11, 99]])
    enc._is_setup = True

    results = enc.encode([_make_sound(duration_seconds=2.5)])
    self.assertEqual(enc._model.generate.call_count, 3)
    result = results[0]
    self.assertIsInstance(result, types.SoundEmbedding)
    npt.assert_equal(
        result.embedding, np.array(['chunk one chunk three'], dtype=object)
    )

  def test_encode_ctc_batch_with_long_form_chunking(self):
    enc = granite_speech_encoder.GraniteSpeechEncoder(
        model_path='/tmp/fake',
        long_form_threshold_seconds=1.0,
        chunk_length_seconds=1.0,
        chunk_batch_size=2,
    )
    enc._is_ctc = True
    enc._processor = mock.MagicMock()
    enc._processor.side_effect = [
        _FakeBatchInputs(input_features=torch.zeros(2, 50, 320)),
        _FakeBatchInputs(input_features=torch.zeros(1, 50, 320)),
    ]
    enc._processor.batch_decode.side_effect = [
        ['first short', 'long part 1'],
        ['long part 2'],
    ]
    enc._model = mock.MagicMock()
    enc._model.device = torch.device('cpu')
    enc._model.generate.side_effect = [
        torch.tensor([[1], [2]]),
        torch.tensor([[3]]),
    ]
    enc._is_setup = True

    results = enc.encode([
        _make_sound(duration_seconds=0.5),
        _make_sound(duration_seconds=1.5),
    ])
    self.assertLen(results, 2)
    res0, res1 = results[0], results[1]
    self.assertIsInstance(res0, types.SoundEmbedding)
    self.assertIsInstance(res1, types.SoundEmbedding)
    npt.assert_equal(res0.embedding, np.array(['first short'], dtype=object))
    npt.assert_equal(
        res1.embedding,
        np.array(['long part 1 long part 2'], dtype=object),
    )
    self.assertEqual(enc._model.generate.call_count, 2)

  @mock.patch.object(
      transformers.AutoModelForCTC, 'from_pretrained', autospec=True
  )
  @mock.patch.object(
      transformers.AutoProcessor, 'from_pretrained', autospec=True
  )
  @mock.patch.object(transformers.AutoConfig, 'from_pretrained', autospec=True)
  def test_setup_ctc_with_model_path(self, mock_config, mock_proc, mock_ctc):
    self._snapshot_torchaudio_state()
    mock_config.return_value = py_types.SimpleNamespace(
        model_type='granite_speech5_ctc'
    )
    model = mock.create_autospec(transformers.PreTrainedModel, instance=True)
    mock_ctc.return_value = model

    enc = granite_speech_encoder.GraniteSpeechEncoder(
        model_path='ibm-granite/granite-speech-5.0-470m-turboctc'
    )
    enc.setup()
    mock_config.assert_called_once_with(
        'ibm-granite/granite-speech-5.0-470m-turboctc',
        trust_remote_code=False,
    )
    mock_proc.assert_called_once_with(
        'ibm-granite/granite-speech-5.0-470m-turboctc',
        trust_remote_code=False,
    )
    mock_ctc.assert_called_once_with(
        'ibm-granite/granite-speech-5.0-470m-turboctc',
        device_map='auto',
        dtype='auto',
        trust_remote_code=False,
        use_safetensors=True,
    )
    model.eval.assert_called_once()

  @mock.patch.object(
      transformers.AutoModelForCTC, 'from_pretrained', autospec=True
  )
  @mock.patch.object(
      transformers.AutoProcessor, 'from_pretrained', autospec=True
  )
  @mock.patch.object(transformers.AutoConfig, 'from_pretrained', autospec=True)
  def test_setup_ctc_threads_revision(self, mock_config, mock_proc, mock_ctc):
    self._snapshot_torchaudio_state()
    mock_config.return_value = py_types.SimpleNamespace(
        model_type='granite_speech5_ctc'
    )
    model = mock.create_autospec(transformers.PreTrainedModel, instance=True)
    mock_ctc.return_value = model

    enc = granite_speech_encoder.GraniteSpeechEncoder(
        model_path='ibm-granite/granite-speech-5.0-470m-turboctc',
        revision='rev123',
    )
    enc.setup()
    mock_config.assert_called_once_with(
        'ibm-granite/granite-speech-5.0-470m-turboctc',
        trust_remote_code=False,
        revision='rev123',
    )
    mock_proc.assert_called_once_with(
        'ibm-granite/granite-speech-5.0-470m-turboctc',
        trust_remote_code=False,
        revision='rev123',
    )
    mock_ctc.assert_called_once_with(
        'ibm-granite/granite-speech-5.0-470m-turboctc',
        device_map='auto',
        dtype='auto',
        trust_remote_code=False,
        use_safetensors=True,
        revision='rev123',
    )
    model.eval.assert_called_once()

  @mock.patch.object(
      transformers.AutoModelForSpeechSeq2Seq, 'from_pretrained', autospec=True
  )
  @mock.patch.object(
      transformers.AutoProcessor, 'from_pretrained', autospec=True
  )
  @mock.patch.object(transformers.AutoConfig, 'from_pretrained', autospec=True)
  def test_setup_speech_llm_with_local_path(
      self, mock_config, mock_proc, mock_seq2seq
  ):
    self._snapshot_torchaudio_state()
    mock_config.return_value = py_types.SimpleNamespace(
        model_type='granite_speech'
    )
    model = mock.create_autospec(transformers.PreTrainedModel, instance=True)
    model._hf_peft_config_loaded = False
    model.config = py_types.SimpleNamespace(has_lora_adapter=False)
    mock_seq2seq.return_value = model

    local_dir = self.create_tempdir().full_path
    enc = granite_speech_encoder.GraniteSpeechEncoder(model_path=local_dir)
    enc.setup()
    mock_config.assert_called_once_with(local_dir, trust_remote_code=False)
    mock_proc.assert_called_once_with(local_dir, trust_remote_code=False)
    mock_seq2seq.assert_called_once_with(
        local_dir,
        device_map='auto',
        dtype='auto',
        trust_remote_code=False,
        use_safetensors=True,
    )
    model.eval.assert_called_once()

  def test_registered_granite_speech_flag_override(self):
    prefix = 'ibm-granite/'
    for name, slug in (
        (
            'granite_speech_5.0_470m_turboctc',
            'granite-speech-5.0-470m-turboctc',
        ),
        ('granite_4.0_1b_speech', 'granite-4.0-1b-speech'),
        ('granite_speech_5.0_2b', 'granite-speech-5.0-2b'),
    ):
      meta = encoder_registry.get_encoder_metadata(name)
      self.assertEqual(meta.url, f'https://huggingface.co/ibm-granite/{slug}')
      enc = meta.load()
      self.assertIsInstance(enc, granite_speech_encoder.GraniteSpeechEncoder)
      self.assertEqual(enc._model_path, f'{prefix}{slug}')

    with flagsaver.flagsaver(granite_speech_model_path='/tmp/custom_granite'):
      meta = encoder_registry.get_encoder_metadata('granite_4.0_1b_speech')
      enc = meta.load()
      self.assertIsInstance(enc, granite_speech_encoder.GraniteSpeechEncoder)
      self.assertEqual(enc._model_path, '/tmp/custom_granite')


if __name__ == '__main__':
  absltest.main()
