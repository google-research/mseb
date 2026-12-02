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

"""Tests for the Qwen3-ASR encoder and registrations."""

import json
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
from mseb import types
from mseb.encoders import encoder_registry
from mseb.encoders import qwen3_asr_encoder
from mseb.encoders.registration import qwen3_asr as qwen3_asr_reg
import numpy as np
import numpy.testing as npt
from safetensors import torch as safetensors_torch
import torch
import transformers

_ = qwen3_asr_reg  # Ensure registrations are executed.


def _make_sound(
    duration_seconds: float = 1.0,
    sample_rate: int = 16000,
    start_second: float = 0.0,
    language: str | None = 'en_us',
) -> types.Sound:
  waveform = np.zeros(int(duration_seconds * sample_rate), dtype=np.float32)
  params = types.SoundContextParams(
      sample_rate=sample_rate,
      length=waveform.shape[0],
      language=language,
      id='test',
      waveform_start_second=start_second,
      waveform_end_second=start_second + duration_seconds,
  )
  # Sound.waveform is annotated with jaxtyping.Array rather than np.ndarray.
  return types.Sound(
      waveform=waveform,  # pyrefly: ignore[bad-argument-type]
      context=params,
  )


class Qwen3AsrEncoderTest(absltest.TestCase):

  def test_output_type(self):
    enc = qwen3_asr_encoder.Qwen3AsrEncoder(model_path='/tmp/fake')
    self.assertIs(enc.output_type(), types.SoundEmbedding)

  def test_resolve_language(self):
    self.assertEqual(qwen3_asr_encoder._resolve_language('en_us'), 'English')
    self.assertEqual(qwen3_asr_encoder._resolve_language('en-IN'), 'English')
    self.assertEqual(qwen3_asr_encoder._resolve_language('English'), 'English')
    self.assertEqual(
        qwen3_asr_encoder._resolve_language('cmn_hans_cn'), 'Chinese'
    )
    self.assertEqual(qwen3_asr_encoder._resolve_language('fil_ph'), 'Filipino')
    self.assertIsNone(qwen3_asr_encoder._resolve_language('auto'))
    self.assertIsNone(qwen3_asr_encoder._resolve_language(None))
    self.assertIsNone(qwen3_asr_encoder._resolve_language('sw_ke'))

  def test_resolve_language_skips_lazy_import_for_empty_or_auto(self):
    with mock.patch.object(
        qwen3_asr_encoder, '_language_maps', autospec=True
    ) as mock_language_maps:
      self.assertIsNone(qwen3_asr_encoder._resolve_language(None))
      self.assertIsNone(qwen3_asr_encoder._resolve_language(''))
      self.assertIsNone(qwen3_asr_encoder._resolve_language('   '))
      self.assertIsNone(qwen3_asr_encoder._resolve_language('auto'))
      self.assertIsNone(qwen3_asr_encoder._resolve_language('AUTO'))
    mock_language_maps.assert_not_called()

  def test_build_prompt(self):
    self.assertEqual(
        qwen3_asr_encoder._build_prompt(language='English'),
        '<|im_start|>system\n<|im_end|>\n'
        '<|im_start|>user\n'
        '<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n'
        '<|im_start|>assistant\nlanguage English<asr_text>',
    )
    self.assertEqual(
        qwen3_asr_encoder._build_prompt(language=None, system_prompt='medical'),
        '<|im_start|>system\nmedical<|im_end|>\n'
        '<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n'
        '<|im_start|>assistant\n',
    )

  def test_load_qwen3_asr_config_and_thinker_checkpoint_conversion(self):
    temp_dir = self.create_tempdir().full_path
    thinker_config_json = {
        'model_type': 'qwen3_asr',
        'thinker_config': {
            'model_type': 'qwen3_asr_thinker',
            'audio_token_id': 151676,
            'audio_start_token_id': 151669,
            'audio_end_token_id': 151670,
            'audio_config': {
                'model_type': 'qwen3_asr_audio_encoder',
                'd_model': 16,
                'downsample_hidden_size': 8,
                'encoder_attention_heads': 2,
                'encoder_ffn_dim': 32,
                'encoder_layers': 1,
                'max_source_positions': 1500,
                'conv_chunksize': 500,
                'n_window': 50,
                'n_window_infer': 800,
                'num_mel_bins': 128,
                'output_dim': 32,
            },
            'text_config': {
                'model_type': 'qwen3_asr_text',
                'hidden_size': 32,
                'intermediate_size': 64,
                'num_hidden_layers': 1,
                'num_attention_heads': 2,
                'num_key_value_heads': 1,
                'head_dim': 16,
                'vocab_size': 128,
                'tie_word_embeddings': True,
                'rope_scaling': {
                    'interleaved': True,
                    'mrope_interleaved': True,
                    'mrope_section': [4, 2, 2],
                    'rope_theta': 1000000,
                    'rope_type': 'default',
                    'type': 'default',
                },
            },
        },
    }
    with open(os.path.join(temp_dir, 'config.json'), 'w') as f:
      json.dump(thinker_config_json, f)

    cfg = qwen3_asr_encoder._load_qwen3_asr_config(temp_dir)
    self.assertIsInstance(cfg.audio_config, transformers.Qwen3ASREncoderConfig)
    self.assertIsInstance(cfg.text_config, transformers.Qwen3Config)
    self.assertEqual(cfg.audio_config.d_model, 16)
    self.assertEqual(cfg.audio_config.output_dim, 32)
    self.assertEqual(cfg.text_config.hidden_size, 32)
    self.assertEqual(
        cfg.text_config.rope_scaling,
        {'rope_theta': 1000000, 'rope_type': 'default'},
    )

    ref_model = transformers.Qwen3ASRForConditionalGeneration(cfg)
    thinker_state_dict = {}
    for k, v in ref_model.state_dict().items():
      if k.startswith('model.multi_modal_projector.linear_1.'):
        new_k = k.replace(
            'model.multi_modal_projector.linear_1.',
            'thinker.audio_tower.proj1.',
            1,
        )
      elif k.startswith('model.multi_modal_projector.linear_2.'):
        new_k = k.replace(
            'model.multi_modal_projector.linear_2.',
            'thinker.audio_tower.proj2.',
            1,
        )
      elif k.startswith('model.audio_tower.'):
        new_k = k.replace('model.audio_tower.', 'thinker.audio_tower.', 1)
      elif k.startswith('model.language_model.'):
        new_k = k.replace('model.language_model.', 'thinker.model.', 1)
      elif k.startswith('lm_head.'):
        new_k = k.replace('lm_head.', 'thinker.lm_head.', 1)
      else:
        new_k = k
      thinker_state_dict[new_k] = v.clone()

    safetensors_torch.save_file(
        thinker_state_dict, os.path.join(temp_dir, 'model.safetensors')
    )
    loaded_model = (
        transformers.Qwen3ASRForConditionalGeneration.from_pretrained(
            temp_dir,
            config=cfg,
            key_mapping=qwen3_asr_encoder._THINKER_KEY_MAPPING,
            use_safetensors=True,
        )
    )
    for k, ref_tensor in ref_model.state_dict().items():
      npt.assert_allclose(
          loaded_model.state_dict()[k].detach().numpy(),
          ref_tensor.detach().numpy(),
          err_msg=f'Mismatch on key {k}',
      )

  def test_rejects_non_sound_inputs(self):
    enc = qwen3_asr_encoder.Qwen3AsrEncoder(model_path='/tmp/fake')
    enc._is_setup = True
    text = types.Text(text='hi', context=types.TextContextParams(id='t'))
    with self.assertRaises(ValueError):
      enc.encode([text])

  def test_encode_short_and_resampling(self):
    enc = qwen3_asr_encoder.Qwen3AsrEncoder(
        model_path='/tmp/fake', max_new_tokens=64
    )
    enc._processor = mock.MagicMock()
    enc._processor.return_value = {
        'input_ids': torch.tensor([[10, 11, 12]]),
        'input_features': torch.zeros(1, 128, 100, dtype=torch.float32),
        'input_features_mask': torch.ones(1, 100, dtype=torch.int32),
    }
    enc._processor.batch_decode.return_value = [
        'language English<asr_text>  hello qwen world  '
    ]
    enc._processor.extract_transcription.side_effect = (
        transformers.Qwen3ASRProcessor.extract_transcription.__get__(
            enc._processor, transformers.Qwen3ASRProcessor
        )
    )
    enc._model = mock.MagicMock()
    enc._model.device = torch.device('cpu')
    enc._model.dtype = torch.bfloat16
    enc._model.generate.return_value = torch.tensor([[10, 11, 12, 99, 100]])
    enc._is_setup = True

    sound = _make_sound(
        duration_seconds=0.02, sample_rate=48000, language='en_in'
    )
    results = enc.encode([sound])
    self.assertLen(results, 1)
    result = results[0]
    self.assertIsInstance(result, types.SoundEmbedding)
    npt.assert_equal(
        result.embedding, np.array(['hello qwen world'], dtype=object)
    )
    npt.assert_allclose(result.timestamps, [[0.0, 0.02]])

    _, proc_kwargs = enc._processor.call_args
    self.assertLen(proc_kwargs['audio'], 1)
    self.assertEqual(proc_kwargs['audio'][0].shape[0], 1600)
    self.assertEndsWith(proc_kwargs['text'][0], 'language English<asr_text>')
    _, gen_kwargs = enc._model.generate.call_args
    self.assertEqual(gen_kwargs['input_features'].dtype, torch.bfloat16)
    (decoded_ids,), _ = enc._processor.batch_decode.call_args
    self.assertTrue(torch.equal(decoded_ids, torch.tensor([[99, 100]])))

  def test_prepare_waveform_normalizes_int16_pcm(self):
    int16_waveform = np.array([-32768, 0, 16384], dtype=np.int16)
    params = types.SoundContextParams(
        sample_rate=16000,
        length=int16_waveform.shape[0],
        language=None,
        id='int16_test',
    )
    # Sound.waveform is annotated with jaxtyping.Array rather than np.ndarray.
    sound = types.Sound(
        waveform=int16_waveform,  # pyrefly: ignore[bad-argument-type]
        context=params,
    )
    waveform = qwen3_asr_encoder.Qwen3AsrEncoder._prepare_waveform(sound)
    self.assertEqual(waveform.dtype, np.float32)
    self.assertEqual(waveform.shape[0], 1600)
    npt.assert_allclose(waveform[:3], [-1.0, 0.0, 0.5], rtol=1e-4, atol=1e-4)

  def test_encode_long_form_windowing_and_batching(self):
    enc = qwen3_asr_encoder.Qwen3AsrEncoder(
        model_path='/tmp/fake',
        long_form_threshold_seconds=1.0,
        chunk_length_seconds=1.0,
        chunk_batch_size=2,
    )
    enc._processor = mock.MagicMock()
    enc._processor.side_effect = [
        {
            'input_ids': torch.tensor([[1, 2], [1, 2]]),
            'input_features': torch.zeros(2, 128, 100),
            'input_features_mask': torch.ones(2, 100, dtype=torch.int32),
        },
        {
            'input_ids': torch.tensor([[1, 2]]),
            'input_features': torch.zeros(1, 128, 100),
            'input_features_mask': torch.ones(1, 100, dtype=torch.int32),
        },
    ]
    enc._processor.batch_decode.side_effect = [
        ['short clip', 'language English<asr_text>long part 1'],
        ['language English<asr_text>long part 2'],
    ]
    enc._processor.extract_transcription.side_effect = (
        transformers.Qwen3ASRProcessor.extract_transcription.__get__(
            enc._processor, transformers.Qwen3ASRProcessor
        )
    )
    enc._model = mock.MagicMock()
    enc._model.device = torch.device('cpu')
    enc._model.dtype = torch.float32
    enc._model.generate.side_effect = [
        torch.tensor([[1, 2, 10], [1, 2, 11]]),
        torch.tensor([[1, 2, 12]]),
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
    npt.assert_equal(res0.embedding, np.array(['short clip'], dtype=object))
    npt.assert_equal(
        res1.embedding,
        np.array(['long part 1 long part 2'], dtype=object),
    )
    self.assertEqual(enc._model.generate.call_count, 2)

  def _assert_setup_loads_from(
      self,
      model_path: str,
      expected_local_path: str,
      revision: str | None = None,
  ):
    fake_cfg = transformers.Qwen3ASRConfig(audio_config={'n_window': 50})
    model = mock.create_autospec(
        transformers.Qwen3ASRForConditionalGeneration, instance=True
    )
    expected_hub_kwargs = {'revision': revision} if revision is not None else {}
    # Patch `qwen3_asr_encoder.transformers` directly because transformers 5.x
    # submodule imports can rebind `sys.modules['transformers']`.
    with (
        mock.patch.object(
            qwen3_asr_encoder,
            '_load_qwen3_asr_config',
            return_value=fake_cfg,
            autospec=True,
        ) as mock_load_cfg,
        mock.patch.object(
            qwen3_asr_encoder.transformers,
            'Qwen3ASRFeatureExtractor',
            autospec=True,
        ) as mock_fe,
        mock.patch.object(
            transformers.AutoTokenizer,
            'from_pretrained',
            autospec=True,
        ) as mock_tok,
        mock.patch.object(
            qwen3_asr_encoder.transformers,
            'Qwen3ASRProcessor',
            autospec=True,
        ) as mock_proc,
        mock.patch.object(
            transformers.Qwen3ASRForConditionalGeneration,
            'from_pretrained',
            return_value=model,
            autospec=True,
        ) as mock_model_from_pretrained,
    ):
      enc = qwen3_asr_encoder.Qwen3AsrEncoder(
          model_path=model_path, revision=revision
      )
      enc.setup()
      mock_load_cfg.assert_called_once_with(
          expected_local_path, revision=revision
      )
      mock_fe.assert_called_once_with(n_window=50)
      mock_tok.assert_called_once_with(
          expected_local_path,
          fix_mistral_regex=True,
          trust_remote_code=False,
          **expected_hub_kwargs,
      )
      mock_proc.assert_called_once()
      mock_model_from_pretrained.assert_called_once_with(
          expected_local_path,
          config=fake_cfg,
          device_map='auto',
          dtype='auto',
          key_mapping=qwen3_asr_encoder._THINKER_KEY_MAPPING,
          use_safetensors=True,
          **expected_hub_kwargs,
      )
      model.eval.assert_called_once()

  def test_setup_with_model_path(self):
    self._assert_setup_loads_from(
        'Qwen/Qwen3-ASR-1.7B-hf', 'Qwen/Qwen3-ASR-1.7B-hf'
    )

  def test_setup_threads_revision(self):
    self._assert_setup_loads_from(
        'Qwen/Qwen3-ASR-1.7B-hf', 'Qwen/Qwen3-ASR-1.7B-hf', revision='rev123'
    )

  def test_load_qwen3_asr_config_remote_thinker_and_hf_dict(self):
    remote_thinker = {
        'model_type': 'qwen3_asr',
        'thinker_config': {
            'audio_token_id': 151676,
            'audio_config': {'d_model': 16, 'output_dim': 32},
            'text_config': {'hidden_size': 32, 'vocab_size': 128},
        },
    }
    with mock.patch.object(
        transformers.Qwen3ASRConfig,
        'get_config_dict',
        return_value=(remote_thinker, {}),
        autospec=True,
    ) as mock_get_cfg:
      cfg = qwen3_asr_encoder._load_qwen3_asr_config(
          'Qwen/Qwen3-ASR-1.7B', revision='rev123'
      )
    mock_get_cfg.assert_called_once_with(
        'Qwen/Qwen3-ASR-1.7B', revision='rev123'
    )
    self.assertIsInstance(cfg.audio_config, transformers.Qwen3ASREncoderConfig)
    self.assertIsInstance(cfg.text_config, transformers.Qwen3Config)
    self.assertEqual(cfg.audio_config.output_dim, 32)
    self.assertEqual(cfg.text_config.hidden_size, 32)

    native_hf = {
        'model_type': 'qwen3_asr',
        'audio_config': {'d_model': 24, 'output_dim': 48},
        'text_config': {'hidden_size': 48, 'vocab_size': 128},
    }
    with mock.patch.object(
        transformers.Qwen3ASRConfig,
        'get_config_dict',
        return_value=(native_hf, {}),
        autospec=True,
    ) as mock_get_hf_cfg:
      hf_cfg = qwen3_asr_encoder._load_qwen3_asr_config(
          'Qwen/Qwen3-ASR-1.7B-hf'
      )
    mock_get_hf_cfg.assert_called_once_with('Qwen/Qwen3-ASR-1.7B-hf')
    self.assertIsInstance(
        hf_cfg.audio_config, transformers.Qwen3ASREncoderConfig
    )
    self.assertIsInstance(hf_cfg.text_config, transformers.Qwen3Config)
    self.assertEqual(hf_cfg.audio_config.output_dim, 48)
    self.assertEqual(hf_cfg.text_config.hidden_size, 48)

  def test_encode_before_setup_raises_runtime_error(self):
    enc = qwen3_asr_encoder.Qwen3AsrEncoder(model_path='/tmp/fake')
    with self.assertRaisesRegex(RuntimeError, 'setup'):
      enc.encode([_make_sound()])

  def test_registered_qwen3_asr_encoders(self):
    expected = [
        (
            'qwen3_asr_1.7b',
            'Qwen/Qwen3-ASR-1.7B-hf',
            'https://huggingface.co/Qwen/Qwen3-ASR-1.7B',
            'Qwen3-ASR-1.7B',
        ),
        (
            'qwen3_asr_0.6b',
            'Qwen/Qwen3-ASR-0.6B-hf',
            'https://huggingface.co/Qwen/Qwen3-ASR-0.6B',
            'Qwen3-ASR-0.6B',
        ),
    ]
    for name, path, url, base_model in expected:
      meta = encoder_registry.get_encoder_metadata(name)
      self.assertEqual(meta.url, url)
      self.assertEqual(meta.base_model, base_model)
      enc = meta.load()
      self.assertIsInstance(enc, qwen3_asr_encoder.Qwen3AsrEncoder)
      self.assertEqual(enc._model_path, path)

    with flagsaver.flagsaver(qwen3_asr_model_path='/tmp/custom_qwen3_asr'):
      for name in ('qwen3_asr_1.7b', 'qwen3_asr_0.6b'):
        meta = encoder_registry.get_encoder_metadata(name)
        enc = meta.load()
        self.assertIsInstance(enc, qwen3_asr_encoder.Qwen3AsrEncoder)
        self.assertEqual(enc._model_path, '/tmp/custom_qwen3_asr')


if __name__ == '__main__':
  absltest.main()
