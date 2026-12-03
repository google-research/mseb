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

"""Tests for the Parakeet (NeMo) speech-to-text encoder."""

import builtins
import dataclasses
import os
import sys
import types as py_types
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
from mseb import types
from mseb.encoders import encoder_registry
from mseb.encoders import parakeet_encoder
from mseb.encoders.registration import parakeet as parakeet_reg
import numpy as np
import numpy.testing as npt
import pytest

_ = parakeet_reg  # Ensure registrations are executed.


class _PreV3ConformerEncoder:
  """Minimal pre-v3.0.0 ConformerEncoder signature without streaming kwargs."""

  def __init__(
      self,
      feat_in,
      n_layers,
      d_model,
      att_context_size=None,
      att_context_style='regular',
      conv_context_size=None,
  ):
    del feat_in, n_layers, d_model, att_context_size, att_context_style
    del conv_context_size


class _V3ConformerEncoder:
  """Minimal NeMo >= 3.0.0 ConformerEncoder signature with streaming kwargs."""

  def __init__(
      self,
      feat_in,
      n_layers,
      d_model,
      att_context_size=None,
      att_chunk_context_size=None,
      att_context_style='regular',
      conv_context_size=None,
      conv_context_style='regular',
  ):
    del feat_in, n_layers, d_model, att_context_size, att_chunk_context_size
    del att_context_style, conv_context_size, conv_context_style


@dataclasses.dataclass
class _FakeHypothesis:
  text: str
  timestamp: Any


def _make_sound(duration_seconds: float = 2.0, sample_rate: int = 16000):
  waveform = np.zeros(int(duration_seconds * sample_rate), dtype=np.float32)
  params = types.SoundContextParams(
      sample_rate=sample_rate,
      length=waveform.shape[0],
      language='en',
      id='test',
  )
  # Sound.waveform is annotated with jaxtyping.Array rather than np.ndarray.
  return types.Sound(
      waveform=waveform,  # pyrefly: ignore[bad-argument-type]
      context=params,
  )


def _fake_hypothesis() -> _FakeHypothesis:
  return _FakeHypothesis(
      text='hello world',
      timestamp={
          'timestep': [],
          'word': [
              {'word': 'hello', 'start': 0.08, 'end': 0.4},
              {'word': 'world', 'start': 0.48, 'end': 0.96},
          ],
          'segment': [
              {'segment': 'hello world', 'start': 0.08, 'end': 0.96},
          ],
      },
  )


def _unified_conformer_cfg() -> dict[str, Any]:
  return {
      'encoder': {
          '_target_': 'nemo.collections.asr.modules.ConformerEncoder',
          'feat_in': 128,
          'n_layers': 24,
          'd_model': 1024,
          'att_context_size': [-1, -1],
          'att_chunk_context_size': [[70], [1, 2, 7, 13]],
          'att_context_style': 'chunked_limited_with_rc',
          'conv_context_size': None,
          'conv_context_style': 'dcc',
      },
  }


def _standard_conformer_cfg() -> dict[str, Any]:
  return {
      'encoder': {
          '_target_': 'nemo.collections.asr.modules.ConformerEncoder',
          'feat_in': 128,
          'n_layers': 24,
          'd_model': 1024,
          'att_context_size': [-1, -1],
          'att_context_style': 'regular',
          'conv_context_size': None,
      },
  }


@pytest.mark.nemo
class ParakeetSpeechToTextEncoderTest(parameterized.TestCase):

  def _make_encoder(self, **kwargs):
    enc = parakeet_encoder.ParakeetSpeechToTextEncoder(
        model_path='unused.nemo', device='cpu', **kwargs
    )
    enc._model = mock.MagicMock()
    enc._model.transcribe.return_value = [_fake_hypothesis()]
    enc._is_setup = True
    return enc

  def test_output_type(self):
    enc = parakeet_encoder.ParakeetSpeechToTextEncoder(model_path='unused.nemo')
    self.assertIs(enc.output_type(), types.SoundEmbedding)

  def test_rejects_non_sound_inputs(self):
    enc = self._make_encoder()
    text = types.Text(text='hi', context=types.TextContextParams(id='t'))
    with self.assertRaises(ValueError):
      enc.encode([text])

  def test_encode_before_setup_raises_runtime_error(self):
    enc = parakeet_encoder.ParakeetSpeechToTextEncoder(model_path='unused.nemo')
    with self.assertRaisesRegex(RuntimeError, 'setup'):
      enc.encode([_make_sound()])

  def test_encode_empty_batch_returns_empty_list(self):
    enc = self._make_encoder()
    self.assertEmpty(enc.encode([]))
    enc._model.transcribe.assert_not_called()

  def test_encode_utterance_level(self):
    enc = self._make_encoder()
    sound = _make_sound()
    results = enc.encode([sound])
    self.assertLen(results, 1)
    result = results[0]
    self.assertIsInstance(result, types.SoundEmbedding)
    npt.assert_equal(result.embedding, np.array(['hello world'], dtype=object))
    npt.assert_allclose(result.timestamps, [[0.0, 2.0]])
    (waveforms,), kwargs = enc._model.transcribe.call_args
    self.assertLen(waveforms, 1)
    self.assertEqual(waveforms[0].dtype, np.float32)
    self.assertEqual(waveforms[0].shape[0], 2 * 16000)
    self.assertFalse(kwargs['timestamps'])
    self.assertTrue(kwargs['return_hypotheses'])

  def test_encode_resamples_to_16khz(self):
    enc = self._make_encoder()
    enc.encode([_make_sound(duration_seconds=2.0, sample_rate=48000)])
    (waveforms,), _ = enc._model.transcribe.call_args
    self.assertEqual(waveforms[0].dtype, np.float32)
    self.assertEqual(waveforms[0].shape[0], 2 * 16000)

  def test_encode_word_level(self):
    enc = self._make_encoder(word_timestamps=True)
    results = enc.encode([_make_sound()])
    result = results[0]
    npt.assert_equal(
        result.embedding, np.array(['hello', 'world'], dtype=object)
    )
    npt.assert_allclose(result.timestamps, [[0.08, 0.4], [0.48, 0.96]])
    _, kwargs = enc._model.transcribe.call_args
    self.assertTrue(kwargs['timestamps'])

  def test_encode_utterance_level_ignores_missing_timestamps(self):
    enc = self._make_encoder()
    enc._model.transcribe.return_value = [
        _FakeHypothesis(text='hello world', timestamp=[])
    ]
    result = enc.encode([_make_sound(duration_seconds=2.0)])[0]
    npt.assert_equal(result.embedding, np.array(['hello world'], dtype=object))
    npt.assert_allclose(result.timestamps, [[0.0, 2.0]])

  def test_encode_handles_tuple_output(self):
    enc = self._make_encoder()
    enc._model.transcribe.return_value = ([_fake_hypothesis()], [[]])
    result = enc.encode([_make_sound()])[0]
    npt.assert_equal(result.embedding, np.array(['hello world'], dtype=object))

  def test_encode_batch(self):
    enc = self._make_encoder()
    enc._model.transcribe.return_value = [
        _fake_hypothesis(),
        _FakeHypothesis(text='second', timestamp={'segment': []}),
    ]
    results = enc.encode([_make_sound(), _make_sound(duration_seconds=1.0)])
    self.assertLen(results, 2)
    npt.assert_equal(results[1].embedding, np.array(['second'], dtype=object))
    npt.assert_allclose(results[1].timestamps, [[0.0, 1.0]])

  def _patch_nemo(self, conformer_encoder_cls: Any = _PreV3ConformerEncoder):
    fake_asr_model_cls = mock.MagicMock()
    fake_asr_model_module = py_types.SimpleNamespace(
        ASRModel=fake_asr_model_cls
    )
    conformer_encoder_module = py_types.SimpleNamespace(
        ConformerEncoder=conformer_encoder_cls
    )
    self.enter_context(
        mock.patch.object(
            parakeet_encoder,
            '_import_nemo',
            return_value=(fake_asr_model_module, conformer_encoder_module),
            autospec=True,
        )
    )
    return fake_asr_model_cls

  def test_setup_default_keeps_full_attention(self):
    mock_asr_model = self._patch_nemo()
    model = mock.MagicMock()
    mock_asr_model.restore_from.return_value = model
    enc = parakeet_encoder.ParakeetSpeechToTextEncoder(
        model_path='unused.nemo', device='cpu'
    )
    enc.setup()
    mock_asr_model.restore_from.assert_called_once_with(
        'unused.nemo', map_location='cpu'
    )
    model.change_attention_model.assert_not_called()
    model.eval.assert_called_once()

  def test_setup_from_pretrained_standard_config_on_prev3(self):
    mock_asr_model = self._patch_nemo(_PreV3ConformerEncoder)
    model = mock.MagicMock()
    mock_asr_model.from_pretrained.side_effect = [
        _standard_conformer_cfg(),
        model,
    ]
    enc = parakeet_encoder.ParakeetSpeechToTextEncoder(
        model_path='nvidia/parakeet-tdt-0.6b-v3', device='cpu'
    )
    enc.setup()
    self.assertEqual(
        mock_asr_model.from_pretrained.call_args_list,
        [
            mock.call('nvidia/parakeet-tdt-0.6b-v3', return_config=True),
            mock.call('nvidia/parakeet-tdt-0.6b-v3', map_location='cpu'),
        ],
    )
    model.eval.assert_called_once()

  def test_setup_from_pretrained_sanitizes_unified_conformer_on_prev3(self):
    mock_asr_model = self._patch_nemo(_PreV3ConformerEncoder)
    raw_cfg = _unified_conformer_cfg()
    model = mock.MagicMock()
    mock_asr_model.from_pretrained.side_effect = [raw_cfg, model]
    enc = parakeet_encoder.ParakeetSpeechToTextEncoder(
        model_path='nvidia/parakeet-unified-en-0.6b', device='cpu'
    )
    enc.setup()
    self.assertNotIn('att_chunk_context_size', raw_cfg['encoder'])
    self.assertNotIn('conv_context_style', raw_cfg['encoder'])
    self.assertEqual(raw_cfg['encoder']['att_context_style'], 'regular')
    self.assertEqual(
        mock_asr_model.from_pretrained.call_args_list,
        [
            mock.call('nvidia/parakeet-unified-en-0.6b', return_config=True),
            mock.call(
                'nvidia/parakeet-unified-en-0.6b',
                override_config_path=raw_cfg,
                map_location='cpu',
            ),
        ],
    )
    model.eval.assert_called_once()

  def test_setup_v3_conformer_skips_sanitization(self):
    mock_asr_model = self._patch_nemo(_V3ConformerEncoder)
    checkpoint = self.create_tempfile('unified_v3.nemo').full_path
    model_local = mock.MagicMock()
    model_hf = mock.MagicMock()
    mock_asr_model.restore_from.return_value = model_local
    mock_asr_model.from_pretrained.return_value = model_hf

    # Direct sanitizer check: must leave v3 config untouched.
    cfg = _unified_conformer_cfg()
    self.assertFalse(
        parakeet_encoder._sanitize_nemo_config_for_offline(
            cfg, _V3ConformerEncoder
        )
    )
    self.assertEqual(
        cfg['encoder']['att_context_style'], 'chunked_limited_with_rc'
    )
    self.assertIn('att_chunk_context_size', cfg['encoder'])

    parakeet_encoder.ParakeetSpeechToTextEncoder(
        model_path=checkpoint, device='cpu'
    ).setup()
    mock_asr_model.restore_from.assert_called_once_with(
        checkpoint, map_location='cpu'
    )

    parakeet_encoder.ParakeetSpeechToTextEncoder(
        model_path='nvidia/parakeet-unified-en-0.6b', device='cpu'
    ).setup()
    mock_asr_model.from_pretrained.assert_called_once_with(
        'nvidia/parakeet-unified-en-0.6b', map_location='cpu'
    )

  def test_setup_raises_helpful_error_when_nemo_missing(self):
    real_import = builtins.__import__

    def _missing_nemo(name, *args, **kwargs):
      if name == 'nemo' or name.startswith('nemo.'):
        raise ImportError('No module named nemo')
      return real_import(name, *args, **kwargs)

    enc = parakeet_encoder.ParakeetSpeechToTextEncoder(
        model_path='nvidia/parakeet-tdt-0.6b-v3', device='cpu'
    )
    with (
        mock.patch.dict(sys.modules, {}, clear=False),
        mock.patch.dict(os.environ, {}, clear=False),
        mock.patch.object(builtins, '__import__', side_effect=_missing_nemo),
    ):
      sys.modules.pop('megatron', None)
      os.environ.pop('TORCHDYNAMO_DISABLE', None)
      with self.assertRaisesRegex(ImportError, r'mseb\[nemo\]'):
        enc.setup()

  def test_import_nemo_returns_stub_modules_and_sets_guards(self):
    fake_nemo = py_types.ModuleType('nemo')
    fake_collections = py_types.ModuleType('nemo.collections')
    fake_asr = py_types.ModuleType('nemo.collections.asr')
    fake_models = py_types.ModuleType('nemo.collections.asr.models')
    fake_asr_model = py_types.ModuleType(
        'nemo.collections.asr.models.asr_model'
    )
    fake_modules = py_types.ModuleType('nemo.collections.asr.modules')
    fake_conformer_encoder = py_types.ModuleType(
        'nemo.collections.asr.modules.conformer_encoder'
    )
    setattr(fake_nemo, 'collections', fake_collections)
    setattr(fake_collections, 'asr', fake_asr)
    setattr(fake_asr, 'models', fake_models)
    setattr(fake_asr, 'modules', fake_modules)
    setattr(fake_models, 'asr_model', fake_asr_model)
    setattr(fake_modules, 'conformer_encoder', fake_conformer_encoder)
    stub_modules = {
        'nemo': fake_nemo,
        'nemo.collections': fake_collections,
        'nemo.collections.asr': fake_asr,
        'nemo.collections.asr.models': fake_models,
        'nemo.collections.asr.models.asr_model': fake_asr_model,
        'nemo.collections.asr.modules': fake_modules,
        'nemo.collections.asr.modules.conformer_encoder': (
            fake_conformer_encoder
        ),
    }

    with (
        mock.patch.dict(sys.modules, stub_modules, clear=False),
        mock.patch.dict(os.environ, {}, clear=False),
    ):
      sys.modules.pop('megatron', None)
      os.environ.pop('TORCHDYNAMO_DISABLE', None)
      asr_model, conformer_encoder = parakeet_encoder._import_nemo()
      self.assertIs(asr_model, fake_asr_model)
      self.assertIs(conformer_encoder, fake_conformer_encoder)

  def test_setup_long_form_switches_to_local_attention(self):
    mock_asr_model = self._patch_nemo()
    model = mock.MagicMock()
    mock_asr_model.restore_from.return_value = model
    enc = parakeet_encoder.ParakeetSpeechToTextEncoder(
        model_path='unused.nemo',
        device='cpu',
        long_form_attention=True,
        att_context_size=(64, 32),
    )
    enc.setup()
    model.change_attention_model.assert_called_once_with(
        self_attention_model='rel_pos_local_attn', att_context_size=[64, 32]
    )
    model.change_subsampling_conv_chunking_factor.assert_not_called()
    model.eval.assert_called_once()

  def test_setup_sanitizes_unified_conformer_config(self):
    mock_asr_model = self._patch_nemo(_PreV3ConformerEncoder)
    checkpoint = self.create_tempfile('unified.nemo').full_path
    raw_cfg = _unified_conformer_cfg()
    model = mock.MagicMock()
    mock_asr_model.restore_from.side_effect = [raw_cfg, model]

    enc = parakeet_encoder.ParakeetSpeechToTextEncoder(
        model_path=checkpoint, device='cpu'
    )
    enc.setup()

    self.assertNotIn('att_chunk_context_size', raw_cfg['encoder'])
    self.assertNotIn('conv_context_style', raw_cfg['encoder'])
    self.assertEqual(raw_cfg['encoder']['att_context_style'], 'regular')
    self.assertEqual(
        mock_asr_model.restore_from.call_args_list,
        [
            mock.call(checkpoint, return_config=True),
            mock.call(
                checkpoint, override_config_path=raw_cfg, map_location='cpu'
            ),
        ],
    )
    model.eval.assert_called_once()

  def test_setup_skips_override_when_config_supported(self):
    mock_asr_model = self._patch_nemo(_PreV3ConformerEncoder)
    checkpoint = self.create_tempfile('standard.nemo').full_path
    model = mock.MagicMock()
    mock_asr_model.restore_from.side_effect = [_standard_conformer_cfg(), model]

    enc = parakeet_encoder.ParakeetSpeechToTextEncoder(
        model_path=checkpoint, device='cpu'
    )
    enc.setup()

    self.assertEqual(
        mock_asr_model.restore_from.call_args_list,
        [
            mock.call(checkpoint, return_config=True),
            mock.call(checkpoint, map_location='cpu'),
        ],
    )
    model.eval.assert_called_once()

  def test_resolve_checkpoint_local_dirs_and_tilde(self):
    temp_dir = self.create_tempdir()
    temp_path = temp_dir.full_path
    # Empty directory raises ValueError.
    with self.assertRaisesRegex(ValueError, 'Expected exactly one'):
      parakeet_encoder.ParakeetSpeechToTextEncoder(
          model_path=temp_path
      )._resolve_checkpoint()

    # Single .nemo file in absolute or relative directory resolves to that file.
    nemo_file = temp_dir.create_file('model.nemo').full_path
    self.assertEqual(
        parakeet_encoder.ParakeetSpeechToTextEncoder(
            model_path=temp_path
        )._resolve_checkpoint(),
        nemo_file,
    )
    rel_dir = os.path.relpath(temp_path, os.getcwd())
    self.assertEqual(
        os.path.abspath(
            parakeet_encoder.ParakeetSpeechToTextEncoder(
                model_path=rel_dir
            )._resolve_checkpoint()
            or ''
        ),
        nemo_file,
    )

    # Tilde-prefixed .nemo file expands `~`.
    with mock.patch.dict(os.environ, {'HOME': temp_path}):
      self.assertEqual(
          parakeet_encoder.ParakeetSpeechToTextEncoder(
              model_path='~/model.nemo'
          )._resolve_checkpoint(),
          nemo_file,
      )

    # Multiple .nemo files raise ValueError.
    temp_dir.create_file('second.nemo')
    with self.assertRaisesRegex(ValueError, 'Expected exactly one'):
      parakeet_encoder.ParakeetSpeechToTextEncoder(
          model_path=temp_path
      )._resolve_checkpoint()

    # Nonexistent absolute and explicitly relative local paths fail fast instead
    # of falling through to Hugging Face `from_pretrained`.
    for missing_path in (
        '/nonexistent/parakeet_dir',
        './nonexistent_parakeet_dir',
        '../nonexistent_parakeet_dir',
        'nonexistent_parakeet_dir/',
    ):
      with self.assertRaises(FileNotFoundError):
        parakeet_encoder.ParakeetSpeechToTextEncoder(
            model_path=missing_path
        )._resolve_checkpoint()

    # HF repo ID resolves to None (delegates to from_pretrained).
    self.assertIsNone(
        parakeet_encoder.ParakeetSpeechToTextEncoder(
            model_path='nvidia/parakeet-tdt-0.6b-v3'
        )._resolve_checkpoint()
    )

  @parameterized.named_parameters(
      (
          'tdt_v3',
          'parakeet_tdt_0.6b_v3',
          'nvidia/parakeet-tdt-0.6b-v3',
          'https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3',
      ),
      (
          'tdt_v2',
          'parakeet_tdt_0.6b_v2',
          'nvidia/parakeet-tdt-0.6b-v2',
          'https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2',
      ),
      (
          'unified_en',
          'parakeet_unified_en_0.6b',
          'nvidia/parakeet-unified-en-0.6b',
          'https://huggingface.co/nvidia/parakeet-unified-en-0.6b',
      ),
  )
  def test_registered_parakeet_encoders(
      self, base_name: str, expected_path: str, expected_url: str
  ):
    meta = encoder_registry.get_encoder_metadata(base_name)
    self.assertEqual(meta.url, expected_url)
    enc = meta.load()
    self.assertIsInstance(enc, parakeet_encoder.ParakeetSpeechToTextEncoder)
    self.assertEqual(enc._model_path, expected_path)
    self.assertFalse(enc._word_timestamps)
    self.assertFalse(enc._long_form_attention)

    enc_words = encoder_registry.get_encoder_metadata(
        f'{base_name}_word_timestamps'
    ).load()
    self.assertIsInstance(
        enc_words, parakeet_encoder.ParakeetSpeechToTextEncoder
    )
    self.assertEqual(enc_words._model_path, expected_path)
    self.assertTrue(enc_words._word_timestamps)
    self.assertFalse(enc_words._long_form_attention)

    enc_longform = encoder_registry.get_encoder_metadata(
        f'{base_name}_longform'
    ).load()
    self.assertIsInstance(
        enc_longform, parakeet_encoder.ParakeetSpeechToTextEncoder
    )
    self.assertEqual(enc_longform._model_path, expected_path)
    self.assertFalse(enc_longform._word_timestamps)
    self.assertTrue(enc_longform._long_form_attention)
    self.assertEqual(enc_longform._batch_size, 1)

    with flagsaver.flagsaver(parakeet_model_path='/tmp/custom_parakeet.nemo'):
      overridden = meta.load()
      self.assertIsInstance(
          overridden, parakeet_encoder.ParakeetSpeechToTextEncoder
      )
      self.assertEqual(overridden._model_path, '/tmp/custom_parakeet.nemo')


@pytest.mark.nemo
@pytest.mark.optional
class ParakeetNemoIntegrationTest(absltest.TestCase):

  def test_import_nemo_and_conformer_config_compatibility(self):
    asr_model, conformer_encoder = parakeet_encoder._import_nemo()
    self.assertTrue(hasattr(asr_model, 'ASRModel'))
    conformer_cls = conformer_encoder.ConformerEncoder
    init_params = parakeet_encoder._conformer_encoder_init_params(conformer_cls)
    self.assertIn('feat_in', init_params)
    self.assertIn('n_layers', init_params)
    self.assertIn('d_model', init_params)

    cfg = _unified_conformer_cfg()
    modified = parakeet_encoder._sanitize_nemo_config_for_offline(
        cfg, conformer_cls
    )
    self.assertEqual(
        modified,
        parakeet_encoder._needs_nemo_config_sanitization(conformer_cls),
    )
    for key in cfg['encoder']:
      if key != '_target_':
        self.assertIn(key, init_params)


if __name__ == '__main__':
  absltest.main()
