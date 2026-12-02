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

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import json
import os
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
from mseb import encoder
from mseb import types
from mseb.encoders import encoder_registry
from mseb.encoders import qwen_omni_embedding_encoder
from mseb.encoders.registration import qwen_omni_embedding as _  # pylint: disable=unused-import
import numpy as np
import pytest
from safetensors import torch as safetensors_torch
import torch
import transformers
from transformers.models.qwen2_5_omni import configuration_qwen2_5_omni
from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni


_SAMPLE_RATE = 16000
_NUM_MEL_BINS = 20
_HIDDEN_SIZE = 32
_VOCAB_SIZE = 128
_PAD_TOKEN_ID = 0
_AUDIO_TOKEN_ID = 1
_AUDIO_START_TOKEN_ID = 4
_AUDIO_END_TOKEN_ID = 5


def _make_tiny_thinker_config() -> (
    configuration_qwen2_5_omni.Qwen2_5OmniThinkerConfig
):
  """Builds a fast, deterministic tiny `Qwen2_5OmniThinkerConfig`."""
  return configuration_qwen2_5_omni.Qwen2_5OmniThinkerConfig(
      vision_config={
          'depth': 2,
          'embed_dim': 32,
          'hidden_act': 'silu',
          'hidden_size': 32,
          'out_hidden_size': _HIDDEN_SIZE,
          'intermediate_size': 24,
          'num_heads': 4,
          'patch_size': 14,
          'spatial_merge_size': 1,
          'temporal_patch_size': 2,
          'fullatt_block_indexes': [0],
          'initializer_range': 0.02,
      },
      audio_config={
          'd_model': 32,
          'encoder_attention_heads': 4,
          'encoder_ffn_dim': 32,
          'encoder_layers': 2,
          'num_mel_bins': _NUM_MEL_BINS,
          'max_source_positions': 1500,
          'initializer_range': 0.02,
          'n_window': 100,
          'output_dim': _HIDDEN_SIZE,
      },
      text_config={
          'rope_parameters': {
              'mrope_section': [1, 1, 2],
              'rope_type': 'default',
              'type': 'default',
          },
          'vocab_size': _VOCAB_SIZE,
          'hidden_size': _HIDDEN_SIZE,
          'intermediate_size': 37,
          'num_hidden_layers': 2,
          'num_attention_heads': 4,
          'num_key_value_heads': 2,
          'hidden_act': 'silu',
          'max_position_embeddings': 1024,
          'rms_norm_eps': 1e-6,
          'use_cache': True,
          'tie_word_embeddings': False,
          'rope_theta': 1000000.0,
          'use_sliding_window': False,
          'sliding_window': 50,
          'max_window_layers': 3,
          'attention_dropout': 0.0,
          'pad_token_id': _PAD_TOKEN_ID,
          'initializer_range': 0.02,
      },
      audio_token_index=_AUDIO_TOKEN_ID,
      image_token_index=2,
      video_token_index=3,
      position_id_per_seconds=25,
      seconds_per_chunk=2,
      audio_start_token_id=_AUDIO_START_TOKEN_ID,
      audio_end_token_id=_AUDIO_END_TOKEN_ID,
      user_token_id=6,
      initializer_range=0.02,
      **cast(Any, {'vision_start_token_id': 7, 'vision_end_token_id': 8}),
  )


class _FakeWhitespaceTokenizer:
  """Deterministic whitespace tokenizer supporting token-cap tests."""

  def __init__(self):
    self.padding_side = 'left'

  def __call__(
      self, text: str, add_special_tokens: bool = False
  ) -> dict[str, list[int]]:
    del add_special_tokens
    words = text.split(' ')
    ids = [10 + (abs(hash(word)) % 80) for word in words if word]
    self._last_words = [word for word in words if word]
    return {'input_ids': ids}

  def decode(
      self,
      token_ids: Sequence[int],
      skip_special_tokens: bool = True,
      clean_up_tokenization_spaces: bool = False,
  ) -> str:
    del skip_special_tokens, clean_up_tokenization_spaces
    return ' '.join(self._last_words[: len(token_ids)])


class _TinyQwenOmniProcessor:
  """In-memory Qwen2.5-Omni processor driving real `WhisperFeatureExtractor`."""

  def __init__(self, chunk_length: int = 10):
    self.feature_extractor = transformers.WhisperFeatureExtractor(
        feature_size=_NUM_MEL_BINS,
        sampling_rate=_SAMPLE_RATE,
        chunk_length=chunk_length,
        return_attention_mask=True,
    )
    self.tokenizer = _FakeWhitespaceTokenizer()
    self.rendered_prompts: list[str] = []
    self.received_images: list[Any] = []

  def apply_chat_template(
      self,
      messages: Sequence[dict[str, Any]],
      tokenize: bool = False,
      add_generation_prompt: bool = True,
  ) -> str:
    del tokenize
    chunks: list[str] = []
    for msg in messages:
      chunks.append(f"<|im_start|>{msg['role']}\n")
      for part in msg['content']:
        if part.get('type') == 'audio':
          chunks.append('<|audio_bos|><|AUDIO|><|audio_eos|>')
        elif part.get('type') == 'image':
          chunks.append('<|vision_bos|><|IMAGE|><|vision_eos|>')
        elif 'text' in part:
          chunks.append(part['text'])
      chunks.append('<|im_end|>\n')
    if add_generation_prompt:
      chunks.append('<|im_start|>assistant\n')
    return ''.join(chunks)

  def __call__(
      self,
      text: Sequence[str],
      audio: Sequence[np.ndarray] | None = None,
      images: Sequence[Any] | None = None,
      sampling_rate: int = _SAMPLE_RATE,
      padding: bool = True,
      return_tensors: str = 'pt',
      audio_kwargs: dict[str, Any] | None = None,
  ) -> dict[str, torch.Tensor]:
    del padding, return_tensors
    self.rendered_prompts = list(text)
    batch_outputs: dict[str, torch.Tensor] = {}

    if images is not None:
      self.received_images = list(images)
      num_images = len(self.received_images)
      batch_outputs['pixel_values'] = torch.zeros(
          (num_images, 3 * 2 * 14 * 14), dtype=torch.float32
      )
      batch_outputs['image_grid_thw'] = torch.tensor(
          [[1, 1, 1]] * num_images, dtype=torch.long
      )

    audio_token_counts: list[int] = []
    if audio is not None:
      fe_kwargs = dict(audio_kwargs or {})
      fe_out = self.feature_extractor(
          list(audio),
          sampling_rate=sampling_rate,
          padding='max_length',
          return_attention_mask=True,
          return_tensors='pt',
          **fe_kwargs,
      )
      batch_outputs['input_features'] = fe_out['input_features']
      batch_outputs['feature_attention_mask'] = fe_out['attention_mask']
      mel_lens = fe_out['attention_mask'].sum(-1)
      after_cnn = (mel_lens - 1) // 2 + 1
      audio_token_counts = ((after_cnn - 2) // 2 + 1).tolist()

    sequences: list[list[int]] = []
    for i, prompt in enumerate(text):
      seq = [10 + (ord(ch) % 80) for ch in prompt[:8]]
      if audio is not None:
        num_audio_tokens = int(audio_token_counts[i])
        seq = (
            [11, _AUDIO_START_TOKEN_ID]
            + [_AUDIO_TOKEN_ID] * num_audio_tokens
            + [_AUDIO_END_TOKEN_ID]
            + [12 + (sum(ord(c) for c in prompt) % 50)]
        )
      elif images is not None:
        seq = [11, 7, 2, 8] + [12 + (sum(ord(c) for c in prompt) % 50)]
      else:
        seq.append(12 + (sum(ord(c) for c in prompt) % 50))
      sequences.append(seq)

    max_len = max(len(s) for s in sequences)
    padded_ids = []
    attn_masks = []
    for seq in sequences:
      pad_count = max_len - len(seq)
      padded_ids.append([_PAD_TOKEN_ID] * pad_count + seq)
      attn_masks.append([0] * pad_count + [1] * len(seq))

    batch_outputs['input_ids'] = torch.tensor(padded_ids, dtype=torch.long)
    batch_outputs['attention_mask'] = torch.tensor(attn_masks, dtype=torch.long)
    return batch_outputs


@pytest.mark.optional
class QwenOmniEmbeddingEncoderTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    torch.manual_seed(0)
    cls.thinker_config = _make_tiny_thinker_config()
    cls.tiny_model = (
        modeling_qwen2_5_omni.Qwen2_5OmniThinkerForConditionalGeneration(
            cls.thinker_config
        )
    )
    cls.tiny_model.eval()

  def _make_loader(
      self, chunk_length: int = 10
  ) -> tuple[
      qwen_omni_embedding_encoder._QwenOmniModelLoader, _TinyQwenOmniProcessor
  ]:
    processor = _TinyQwenOmniProcessor(chunk_length=chunk_length)
    loader = qwen_omni_embedding_encoder._QwenOmniModelLoader(
        model_path='unused', device='cpu', torch_dtype=torch.float32
    )
    loader._loaded = (self.tiny_model, processor)
    return loader, processor

  def test_sound_encoder_encodes_real_thinker_with_exact_lco_prompt(self):
    loader, processor = self._make_loader()
    sound_encoder = qwen_omni_embedding_encoder.QwenOmniSoundEncoder(
        loader=loader
    )
    sound_encoder.setup()

    rng = np.random.default_rng(42)
    sounds = [
        types.Sound(
            waveform=cast(Any, rng.standard_normal(48000, dtype=np.float32)),
            context=types.SoundContextParams(
                id='clip_48k', sample_rate=48000, length=48000
            ),
        ),
        types.Sound(
            waveform=cast(Any, rng.standard_normal(800, dtype=np.float32)),
            context=types.SoundContextParams(
                id='short_clip', sample_rate=16000, length=800
            ),
        ),
    ]

    embeddings = sound_encoder.encode(sounds)

    expected_prompt = (
        '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n'
        '<|im_start|>user\n<|audio_bos|><|AUDIO|><|audio_eos|>'
        '\nSummarize the above audio in one word:<|im_end|>\n'
        '<|im_start|>assistant\n'
    )
    self.assertEqual(processor.rendered_prompts, [expected_prompt] * 2)
    self.assertLen(embeddings, 2)

    first = cast(types.SoundEmbedding, embeddings[0])
    self.assertEqual(first.embedding.shape, (1, _HIDDEN_SIZE))
    self.assertEqual(first.embedding.dtype, np.float32)
    np.testing.assert_allclose(
        np.linalg.norm(first.embedding), 1.0, rtol=1e-5
    )
    np.testing.assert_allclose(first.timestamps, [[0.0, 1.0]])

    second = cast(types.SoundEmbedding, embeddings[1])
    self.assertEqual(second.embedding.shape, (1, _HIDDEN_SIZE))
    np.testing.assert_allclose(
        np.linalg.norm(second.embedding), 1.0, rtol=1e-5
    )
    np.testing.assert_allclose(second.timestamps, [[0.0, 0.05]])

  def test_text_encoder_resolves_svq_title_and_truncates_tokens(self):
    loader, processor = self._make_loader()
    cfg = dataclasses.replace(
        qwen_omni_embedding_encoder.LCO_OMNI_CONFIG,
        max_text_tokens=4,
    )
    text_encoder = qwen_omni_embedding_encoder.QwenOmniTextEncoder(
        config=cfg,
        prompt_template='title: {title} | text: {text}',
        loader=loader,
    )
    text_encoder.setup()

    batch = [
        types.Text(
            text='one two three four five six',
            context=types.TextContextParams(id='doc1', title='Everest'),
        ),
    ]
    embeddings = text_encoder.encode(batch)

    expected_prompt = (
        '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n'
        '<|im_start|>user\ntitle: Everest | text:'
        '\nSummarize the above text in one word:<|im_end|>\n'
        '<|im_start|>assistant\n'
    )
    self.assertEqual(processor.rendered_prompts, [expected_prompt])
    self.assertLen(embeddings, 1)
    text_emb = cast(types.TextEmbedding, embeddings[0])
    self.assertEqual(text_emb.embedding.shape, (1, _HIDDEN_SIZE))
    np.testing.assert_allclose(
        np.linalg.norm(text_emb.embedding), 1.0, rtol=1e-5
    )
    np.testing.assert_array_equal(
        text_emb.spans, [[0, len('one two three four five six')]]
    )

  def test_long_audio_chunks_and_duration_weighted_pools(self):
    loader, _ = self._make_loader(chunk_length=4)
    cfg = dataclasses.replace(
        qwen_omni_embedding_encoder.LCO_OMNI_CONFIG,
        max_audio_seconds=2.0,
        chunk_batch_size=2,
    )
    sound_encoder = qwen_omni_embedding_encoder.QwenOmniSoundEncoder(
        config=cfg, loader=loader
    )
    sound_encoder.setup()

    rng = np.random.default_rng(7)
    # 5.0 seconds -> split into [2.0s, 2.0s, 1.0s] with weights [2, 2, 1].
    waveform = rng.standard_normal(5 * _SAMPLE_RATE, dtype=np.float32)
    long_sound = types.Sound(
        waveform=cast(Any, waveform),
        context=types.SoundContextParams(
            id='long_5s', sample_rate=_SAMPLE_RATE, length=5 * _SAMPLE_RATE
        ),
    )

    chunk0 = types.Sound(
        waveform=cast(Any, waveform[: 2 * _SAMPLE_RATE]),
        context=types.SoundContextParams(
            id='c0', sample_rate=_SAMPLE_RATE, length=2 * _SAMPLE_RATE
        ),
    )
    chunk1 = types.Sound(
        waveform=cast(Any, waveform[2 * _SAMPLE_RATE : 4 * _SAMPLE_RATE]),
        context=types.SoundContextParams(
            id='c1', sample_rate=_SAMPLE_RATE, length=2 * _SAMPLE_RATE
        ),
    )
    chunk2 = types.Sound(
        waveform=cast(Any, waveform[4 * _SAMPLE_RATE :]),
        context=types.SoundContextParams(
            id='c2', sample_rate=_SAMPLE_RATE, length=_SAMPLE_RATE
        ),
    )

    pooled_out = cast(
        types.SoundEmbedding, sound_encoder.encode([long_sound])[0]
    )
    individual = [
        cast(types.SoundEmbedding, emb).embedding[0]
        for emb in sound_encoder.encode([chunk0, chunk1, chunk2])
    ]
    expected_weighted = (
        2.0 * individual[0] + 2.0 * individual[1] + 1.0 * individual[2]
    ) / 5.0
    expected_weighted /= np.linalg.norm(expected_weighted)

    self.assertEqual(pooled_out.embedding.shape, (1, _HIDDEN_SIZE))
    np.testing.assert_allclose(
        pooled_out.embedding[0], expected_weighted, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(pooled_out.timestamps, [[0.0, 5.0]])

  def test_audio_tokens_pooling_emits_25hz_frame_embeddings(self):
    loader, _ = self._make_loader(chunk_length=4)
    cfg = dataclasses.replace(
        qwen_omni_embedding_encoder.LCO_OMNI_CONFIG,
        pooling='audio_tokens',
        max_audio_seconds=1.0,
    )
    sound_encoder = qwen_omni_embedding_encoder.QwenOmniSoundEncoder(
        config=cfg, loader=loader
    )
    sound_encoder.setup()

    waveform = np.zeros(2 * _SAMPLE_RATE, dtype=np.float32)
    sound = types.Sound(
        waveform=cast(Any, waveform),
        context=types.SoundContextParams(
            id='story', sample_rate=_SAMPLE_RATE, length=2 * _SAMPLE_RATE
        ),
    )
    emb = cast(types.SoundEmbedding, sound_encoder.encode([sound])[0])

    # 2.0s at 25 Hz -> 50 audio tokens with 0.04s intervals.
    self.assertEqual(emb.embedding.shape, (50, _HIDDEN_SIZE))
    self.assertEqual(emb.timestamps.shape, (50, 2))
    np.testing.assert_allclose(emb.timestamps[0], [0.0, 0.04], atol=1e-6)
    np.testing.assert_allclose(emb.timestamps[-1], [1.96, 2.0], atol=1e-6)

  def test_collection_encoder_shares_single_loader_and_supports_ovis(self):
    modeling_mod = qwen_omni_embedding_encoder.modeling_qwen2_5_omni
    thinker_cls = modeling_mod.Qwen2_5OmniThinkerModel
    processing_mod = qwen_omni_embedding_encoder.processing_qwen2_5_omni
    processor_cls = processing_mod.Qwen2_5OmniProcessor
    with (
        mock.patch.object(
            thinker_cls,
            'from_pretrained',
            autospec=True,
            return_value=(self.tiny_model.model, {'missing_keys': []}),
        ) as mock_model_load,
        mock.patch.object(
            processor_cls,
            'from_pretrained',
            autospec=True,
            return_value=_TinyQwenOmniProcessor(),
        ) as mock_proc_load,
        mock.patch.object(
            qwen_omni_embedding_encoder,
            '_load_thinker_config',
            autospec=True,
            return_value=(self.thinker_config, False),
        ),
    ):
      paired = qwen_omni_embedding_encoder.QwenOmniEmbeddingEncoder(
          model_path='ATH-MaaS/Ovis-Omni-Embedding-3B',
          device='cpu',
          config=qwen_omni_embedding_encoder.OVIS_OMNI_CONFIG,
      )
      paired.setup()

      self.assertIsInstance(paired, encoder.CollectionEncoder)
      mock_model_load.assert_called_once()
      mock_proc_load.assert_called_once()

      sound_with_ctx = types.SoundWithTitleAndContext(
          waveform=cast(Any, np.zeros(_SAMPLE_RATE, dtype=np.float32)),
          context=types.SoundContextParams(
              id='q1', sample_rate=_SAMPLE_RATE, length=_SAMPLE_RATE
          ),
      )
      sound_out = paired.encode([sound_with_ctx])
      self.assertLen(sound_out, 1)
      self.assertIsInstance(sound_out[0], types.SoundEmbedding)

      text_out = paired.encode(
          [types.Text(text='hello', context=types.TextContextParams(id='d1'))]
      )
      self.assertLen(text_out, 1)
      self.assertIsInstance(text_out[0], types.TextEmbedding)
      proc = cast(_TinyQwenOmniProcessor, mock_proc_load.return_value)
      self.assertEqual(
          proc.rendered_prompts[0],
          "<|im_start|>system\nRepresent the user's input.<|im_end|>\n"
          '<|im_start|>user\nhello<|im_end|>\n'
          '<|im_start|>assistant\n<|endoftext|>',
      )

      img_arr = np.zeros((28, 28, 3), dtype=np.uint8)
      image_out = paired.encode([
          types.Image(
              image=cast(Any, img_arr),
              context=types.ImageContextParams(
                  id='img1', height=28, width=28, channels=3
              ),
          )
      ])
      self.assertLen(image_out, 1)
      img_emb = cast(types.ImageEmbedding, image_out[0])
      self.assertEqual(img_emb.embedding.shape, (1, _HIDDEN_SIZE))
      np.testing.assert_array_equal(img_emb.patch_indices, [[0, 28, 0, 28]])
      self.assertLen(proc.received_images, 1)
      self.assertEqual(proc.received_images[0].mode, 'RGB')
      self.assertEqual(proc.received_images[0].size, (28, 28))

  def test_load_thinker_config_handles_thinker_and_composite_configs(self):
    thinker_dir = self.create_tempdir('thinker_ckpt').full_path
    with open(
        os.path.join(thinker_dir, 'config.json'), 'w', encoding='utf-8'
    ) as f:
      json.dump(self.thinker_config.to_dict(), f)

    cfg_a, is_composite_a = qwen_omni_embedding_encoder._load_thinker_config(
        thinker_dir
    )
    self.assertFalse(is_composite_a)
    self.assertEqual(cast(Any, cfg_a.text_config).hidden_size, _HIDDEN_SIZE)

    composite_dir = self.create_tempdir('composite_ckpt').full_path
    omni_cfg = configuration_qwen2_5_omni.Qwen2_5OmniConfig(
        thinker_config=self.thinker_config.to_dict()
    )
    with open(
        os.path.join(composite_dir, 'config.json'), 'w', encoding='utf-8'
    ) as f:
      json.dump(omni_cfg.to_dict(), f)

    cfg_b, is_composite_b = qwen_omni_embedding_encoder._load_thinker_config(
        composite_dir
    )
    self.assertTrue(is_composite_b)
    self.assertEqual(cast(Any, cfg_b.text_config).hidden_size, _HIDDEN_SIZE)

  def test_output_types_resolve_with_future_annotations(self):
    loader, _ = self._make_loader()
    sound_enc = qwen_omni_embedding_encoder.QwenOmniSoundEncoder(loader=loader)
    text_enc = qwen_omni_embedding_encoder.QwenOmniTextEncoder(loader=loader)
    image_enc = qwen_omni_embedding_encoder.QwenOmniImageEncoder(loader=loader)
    self.assertIs(sound_enc.output_type(), types.SoundEmbedding)
    self.assertIs(text_enc.output_type(), types.TextEmbedding)
    self.assertIs(image_enc.output_type(), types.ImageEmbedding)

  def test_empty_text_under_ovis_config_encodes_cleanly(self):
    loader, proc = self._make_loader()
    text_enc = qwen_omni_embedding_encoder.QwenOmniTextEncoder(
        loader=loader,
        config=qwen_omni_embedding_encoder.OVIS_OMNI_CONFIG,
    )
    text_enc.setup()
    out = text_enc.encode(
        [types.Text(text='', context=types.TextContextParams(id='empty'))]
    )
    self.assertLen(out, 1)
    text_emb = cast(types.TextEmbedding, out[0])
    self.assertEqual(text_emb.embedding.shape, (1, _HIDDEN_SIZE))
    self.assertLen(proc.rendered_prompts, 1)

  def test_config_and_model_kwargs_validation(self):
    with self.assertRaises(ValueError):
      qwen_omni_embedding_encoder.QwenOmniEmbeddingConfig(
          max_audio_seconds=float('nan')
      )
    with self.assertRaises(ValueError):
      qwen_omni_embedding_encoder.QwenOmniEmbeddingConfig(
          chunk_length_seconds=float('inf')
      )
    with self.assertRaises(ValueError):
      qwen_omni_embedding_encoder.QwenOmniEmbeddingConfig(max_text_tokens=0)
    with self.assertRaises(ValueError):
      qwen_omni_embedding_encoder.QwenOmniSoundEncoder(
          model_kwargs={'weights_only': False}
      )

  def test_mean_pooling_unnormalized_stereo_and_single_channel_image(self):
    cfg = qwen_omni_embedding_encoder.QwenOmniEmbeddingConfig(
        pooling='mean', normalize_embeddings=False
    )
    loader, _ = self._make_loader()
    sound_enc = qwen_omni_embedding_encoder.QwenOmniSoundEncoder(
        loader=loader, config=cfg
    )
    sound_enc.setup()
    stereo = np.ones((_SAMPLE_RATE, 2), dtype=np.float32) * 0.25
    sound = types.Sound(
        waveform=cast(Any, stereo),
        context=types.SoundContextParams(
            id='stereo', sample_rate=_SAMPLE_RATE, length=_SAMPLE_RATE
        ),
    )
    sound_out = cast(types.SoundEmbedding, sound_enc.encode([sound])[0])
    self.assertEqual(sound_out.embedding.shape, (1, _HIDDEN_SIZE))
    self.assertFalse(
        np.isclose(np.linalg.norm(sound_out.embedding[0]), 1.0, atol=1e-4)
    )

    text_enc = qwen_omni_embedding_encoder.QwenOmniTextEncoder(
        loader=loader,
        config=cfg,
        normalizer=str.lower,
        prompt_template='title: {title} | ctx: {context} | text: {text}',
    )
    text_enc.setup()
    item = types.TextWithTitleAndContext(
        text='HELLO',
        title_text='TITLE',
        context_text='CTX',
        context=types.TextContextParams(id='doc1'),
    )
    self.assertEqual(
        text_enc._format_item_text(item),
        'title: title | ctx: ctx | text: hello',
    )

    gray = np.full((4, 4, 1), 0.5, dtype=np.float32)
    pil_img = qwen_omni_embedding_encoder._to_pil_image(
        types.Image(
            image=cast(Any, gray),
            context=types.ImageContextParams(
                id='gray', height=4, width=4, channels=1
            ),
        )
    )
    self.assertEqual(pil_img.mode, 'RGB')
    self.assertEqual(pil_img.size, (4, 4))

  def test_registered_encoders_respect_prompt_flags(self):
    default_paired = encoder_registry.get_encoder_metadata(
        'lco_omni_3b_2605'
    ).load()
    self.assertIsInstance(default_paired, encoder.CollectionEncoder)
    default_paired = cast(encoder.CollectionEncoder, default_paired)
    default_sound = cast(
        qwen_omni_embedding_encoder.QwenOmniSoundEncoder,
        default_paired._encoder_by_input_type[types.Sound],
    )
    default_text = cast(
        qwen_omni_embedding_encoder.QwenOmniTextEncoder,
        default_paired._encoder_by_input_type[types.Text],
    )
    self.assertIsNone(default_sound.prompt_text)
    self.assertEqual(
        default_sound.prompt_suffix,
        qwen_omni_embedding_encoder.LCO_OMNI_CONFIG.audio_prompt_suffix,
    )
    self.assertEqual(
        default_sound.config.max_audio_seconds,
        qwen_omni_embedding_encoder.LCO_OMNI_CONFIG.max_audio_seconds,
    )
    self.assertEqual(
        default_text.prompt_suffix,
        qwen_omni_embedding_encoder.LCO_OMNI_CONFIG.text_prompt_suffix,
    )

    with flagsaver.flagsaver(
        lco_omni_3b_2605_model_path='/tmp/custom-lco',
        lco_omni_3b_2605_revision='custom-rev',
        qwen_omni_query_prompt_text='Find passage:',
        qwen_omni_query_prompt_suffix='',
        qwen_omni_document_prompt_template='title: {title} | text: {text}',
        qwen_omni_document_prompt_suffix='',
        qwen_omni_max_audio_seconds=0.0,
    ):
      paired = encoder_registry.get_encoder_metadata('lco_omni_3b_2605').load()
      self.assertIsInstance(paired, encoder.CollectionEncoder)
      paired = cast(encoder.CollectionEncoder, paired)
      sound_tower = cast(
          qwen_omni_embedding_encoder.QwenOmniSoundEncoder,
          paired._encoder_by_input_type[types.Sound],
      )
      text_tower = cast(
          qwen_omni_embedding_encoder.QwenOmniTextEncoder,
          paired._encoder_by_input_type[types.Text],
      )
      self.assertEqual(sound_tower.model_path, '/tmp/custom-lco')
      self.assertEqual(sound_tower._loader.revision, 'custom-rev')
      self.assertEqual(sound_tower.prompt_text, 'Find passage:')
      self.assertEqual(sound_tower.prompt_suffix, '')
      self.assertIsNone(sound_tower.config.max_audio_seconds)
      self.assertEqual(
          text_tower.prompt_template, 'title: {title} | text: {text}'
      )
      self.assertEqual(text_tower.prompt_suffix, '')

      frames = encoder_registry.get_encoder_metadata(
          'lco_omni_3b_2605_frames'
      ).load()
      frames = cast(qwen_omni_embedding_encoder.QwenOmniSoundEncoder, frames)
      self.assertEqual(frames.config.pooling, 'audio_tokens')
      self.assertIsNone(frames.prompt_text)
      self.assertEqual(frames.prompt_suffix, '')

    with flagsaver.flagsaver(qwen_omni_max_audio_seconds=-1.0):
      with self.assertRaises(ValueError):
        encoder_registry.get_encoder_metadata('lco_omni_3b_2605').load()

  def test_tight_mel_padding_matches_full_300s_padding(self):
    loader_tight, proc_tight = self._make_loader(chunk_length=300)
    enc_tight = qwen_omni_embedding_encoder.QwenOmniSoundEncoder(
        loader=loader_tight
    )
    enc_tight.setup()

    rng = np.random.default_rng(123)
    wav = rng.standard_normal(2 * _SAMPLE_RATE, dtype=np.float32)
    sound = types.Sound(
        waveform=cast(Any, wav),
        context=types.SoundContextParams(
            id='clip_2s', sample_rate=_SAMPLE_RATE, length=2 * _SAMPLE_RATE
        ),
    )

    emb_tight = cast(types.SoundEmbedding, enc_tight.encode([sound])[0])
    # Verify tight padding was used instead of 4,800,000 samples.
    proc_300s = _TinyQwenOmniProcessor(chunk_length=300)
    raw_300s = proc_300s(
        text=proc_tight.rendered_prompts,
        audio=[wav],
        sampling_rate=_SAMPLE_RATE,
        audio_kwargs={'max_length': 4_800_000},
    )
    with torch.inference_mode():
      out_300s = self.tiny_model(
          **raw_300s, output_hidden_states=True, return_dict=True
      )
      pooled_300s = qwen_omni_embedding_encoder._pool_hidden_states(
          out_300s.hidden_states[-1],
          raw_300s['attention_mask'],
          pooling='last_token',
          normalize_embeddings=True,
      ).numpy()

    np.testing.assert_allclose(
        emb_tight.embedding, pooled_300s, rtol=1e-5, atol=1e-5
    )

  def test_48khz_stereo_waveform_downmixes_before_resampling(self):
    loader, _ = self._make_loader()
    sound_enc = qwen_omni_embedding_encoder.QwenOmniSoundEncoder(loader=loader)
    sound_enc.setup()

    sr = 48000
    t = np.linspace(0.0, 0.5, sr // 2, endpoint=False, dtype=np.float32)
    mono_f32 = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo_f32 = np.stack([mono_f32, mono_f32], axis=-1)
    stereo_i16 = (stereo_f32 * 32768.0).astype(np.int16)

    mono_out = cast(
        types.SoundEmbedding,
        sound_enc.encode([
            types.Sound(
                waveform=cast(Any, mono_f32),
                context=types.SoundContextParams(
                    id='m48', sample_rate=sr, length=len(mono_f32)
                ),
            )
        ])[0],
    )
    stereo_f32_out = cast(
        types.SoundEmbedding,
        sound_enc.encode([
            types.Sound(
                waveform=cast(Any, stereo_f32),
                context=types.SoundContextParams(
                    id='sf48', sample_rate=sr, length=len(mono_f32)
                ),
            )
        ])[0],
    )
    stereo_i16_out = cast(
        types.SoundEmbedding,
        sound_enc.encode([
            types.Sound(
                waveform=cast(Any, stereo_i16),
                context=types.SoundContextParams(
                    id='si48', sample_rate=sr, length=len(mono_f32)
                ),
            )
        ])[0],
    )
    np.testing.assert_allclose(
        stereo_f32_out.embedding, mono_out.embedding, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        stereo_i16_out.embedding, mono_out.embedding, rtol=1e-4, atol=1e-4
    )

  def test_load_thinker_config_handles_composite_hub_repo(self):
    omni_cfg = configuration_qwen2_5_omni.Qwen2_5OmniConfig(
        thinker_config=self.thinker_config.to_dict()
    )
    with mock.patch.object(
        configuration_qwen2_5_omni.Qwen2_5OmniThinkerConfig,
        'get_config_dict',
        autospec=True,
        return_value=(omni_cfg.to_dict(), {}),
    ):
      cfg, is_composite = qwen_omni_embedding_encoder._load_thinker_config(
          'Qwen/Qwen2.5-Omni-3B'
      )
    self.assertTrue(is_composite)
    self.assertEqual(cast(Any, cfg.text_config).hidden_size, _HIDDEN_SIZE)

  def test_loader_rejects_conflicting_args_and_respects_hf_device_map(self):
    loader, _ = self._make_loader()
    with self.assertRaises(ValueError):
      qwen_omni_embedding_encoder.QwenOmniSoundEncoder(
          model_path='other/model', loader=loader
      )

    mock_model = mock.MagicMock()
    mock_model.hf_device_map = {'': 0}
    modeling_mod = qwen_omni_embedding_encoder.modeling_qwen2_5_omni
    processing_mod = qwen_omni_embedding_encoder.processing_qwen2_5_omni
    with (
        mock.patch.object(
            qwen_omni_embedding_encoder,
            '_load_thinker_config',
            autospec=True,
            return_value=(self.thinker_config, False),
        ),
        mock.patch.object(
            modeling_mod.Qwen2_5OmniThinkerModel,
            'from_pretrained',
            autospec=True,
            return_value=(mock_model, {'missing_keys': []}),
        ),
        mock.patch.object(
            processing_mod.Qwen2_5OmniProcessor,
            'from_pretrained',
            autospec=True,
            return_value=_TinyQwenOmniProcessor(),
        ),
    ):
      dm_loader = qwen_omni_embedding_encoder._QwenOmniModelLoader(
          model_path='local/model',
          device='cpu',
          model_kwargs={'device_map': 'auto'},
      )
      dm_loader.load()
    mock_model.to.assert_not_called()

  def test_load_from_saved_composite_v4_and_v5_safetensors(self):
    base_state = {
        k: v.detach().cpu().contiguous()
        for k, v in self.tiny_model.model.state_dict().items()
    }
    omni_cfg = configuration_qwen2_5_omni.Qwen2_5OmniConfig(
        thinker_config=self.thinker_config.to_dict()
    )
    v4_state = {
        (
            f'thinker.model.{k.removeprefix("language_model.")}'
            if k.startswith('language_model.')
            else f'thinker.{k}'
        ): v
        for k, v in base_state.items()
    }
    v5_state = {f'thinker.model.{k}': v for k, v in base_state.items()}
    processing_mod = qwen_omni_embedding_encoder.processing_qwen2_5_omni

    for tag, state in (('v4', v4_state), ('v5', v5_state)):
      ckpt_dir = self.create_tempdir(f'composite_{tag}').full_path
      with open(
          os.path.join(ckpt_dir, 'config.json'), 'w', encoding='utf-8'
      ) as f:
        json.dump(omni_cfg.to_dict(), f)
      safetensors_torch.save_file(
          state, os.path.join(ckpt_dir, 'model.safetensors')
      )
      with mock.patch.object(
          processing_mod.Qwen2_5OmniProcessor,
          'from_pretrained',
          autospec=True,
          return_value=_TinyQwenOmniProcessor(),
      ):
        loaded_model, _ = qwen_omni_embedding_encoder._QwenOmniModelLoader(
            model_path=ckpt_dir,
            device='cpu',
            torch_dtype=torch.float32,
        ).load()
      loaded_state = loaded_model.state_dict()
      torch.testing.assert_close(
          loaded_state['language_model.embed_tokens.weight'],
          base_state['language_model.embed_tokens.weight'],
      )
      torch.testing.assert_close(
          loaded_state['audio_tower.conv1.weight'],
          base_state['audio_tower.conv1.weight'],
      )


if __name__ == '__main__':
  absltest.main()
