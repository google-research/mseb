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

"""Qwen3-ASR speech-to-text encoder for MSEB.

Supports `Qwen/Qwen3-ASR-1.7B` and `Qwen/Qwen3-ASR-0.6B` (both upstream
`thinker_config` checkpoints and Hugging Face `-hf` checkpoints) via Hugging
Face `transformers`, with batched inference and long-form windowing for
multi-minute audio.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import functools
import types as py_types
from typing import Any, override

from absl import logging
from mseb import encoder
from mseb import types
import numpy as np
import torch
import transformers


_TARGET_SAMPLE_RATE = 16000
# Minimum 0.1s at 16 kHz so the mel spectrogram and 3x stride-2 Conv2d stack
# always produce at least one valid audio token.
_MIN_AUDIO_SAMPLES = 1600

# Maps upstream `Qwen/Qwen3-ASR-{0.6B,1.7B}` (`thinker.*`) safetensors weight
# keys onto `transformers.Qwen3ASRForConditionalGeneration` (`model.*`,
# `lm_head.*`). Checkpoints already in `-hf` format are unaffected.
_THINKER_KEY_MAPPING: Mapping[str, str] = py_types.MappingProxyType({
    r'^thinker\.audio_tower\.proj1\.': 'model.multi_modal_projector.linear_1.',
    r'^thinker\.audio_tower\.proj2\.': 'model.multi_modal_projector.linear_2.',
    r'^thinker\.audio_tower\.': 'model.audio_tower.',
    r'^thinker\.model\.': 'model.language_model.',
    r'^thinker\.lm_head\.': 'lm_head.',
})


@functools.lru_cache(maxsize=1)
def _language_maps() -> tuple[Mapping[str, str], Mapping[str, str]]:
  """Lazily builds language lookup tables from transformers' Qwen3-ASR module."""
  from transformers.models.qwen3_asr import processing_qwen3_asr  # pylint: disable=g-import-not-at-top

  supported_by_lower = {
      lang.lower(): lang
      for lang in processing_qwen3_asr.LANGUAGE_CODE_TO_NAME.values()
  }
  iso_to_qwen = {
      **processing_qwen3_asr.LANGUAGE_CODE_TO_NAME,
      'cmn': 'Chinese',
      'tl': 'Filipino',
  }
  return (
      py_types.MappingProxyType(supported_by_lower),
      py_types.MappingProxyType(iso_to_qwen),
  )


def _resolve_language(language: str | None) -> str | None:
  """Resolves an MSEB language tag or name to a canonical Qwen3-ASR language.

  Args:
    language: BCP-47/MSEB locale tag (for example `'en_us'`), canonical language
      name (for example `'English'`), `'auto'`, or `None`.

  Returns:
    The canonical Qwen3-ASR language name, or `None` when `language` is `None`,
    empty/whitespace, `'auto'`, or not mapped to a supported language.
  """
  if not language:
    return None
  cleaned = language.strip()
  if not cleaned or cleaned.lower() == 'auto':
    return None
  supported_by_lower, iso_to_qwen = _language_maps()
  lower = cleaned.lower()
  if lower in supported_by_lower:
    return supported_by_lower[lower]
  primary = lower.replace('-', '_').split('_', 1)[0]
  return iso_to_qwen.get(primary)


def _build_prompt(
    language: str | None = None,
    system_prompt: str = '',
) -> str:
  """Builds the Qwen3-ASR ChatML prompt string before audio token expansion."""
  prompt = (
      f'<|im_start|>system\n{system_prompt}<|im_end|>\n'
      '<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n'
      '<|im_start|>assistant\n'
  )
  if language:
    prompt += f'language {language}<asr_text>'
  return prompt


def _load_qwen3_asr_config(
    local_path: str, revision: str | None = None
) -> transformers.Qwen3ASRConfig:
  """Loads `Qwen3ASRConfig` from either `thinker_config` or `-hf` checkpoints.

  Args:
    local_path: Local checkpoint directory or Hugging Face repo ID.
    revision: Optional Hugging Face Hub revision (branch, tag, or commit SHA).
      If `None`, uses the Hugging Face default revision.

  Returns:
    A `transformers.Qwen3ASRConfig` instance normalized for Qwen3-ASR loading.
  """
  config_kwargs: dict[str, Any] = (
      {'revision': revision} if revision is not None else {}
  )
  raw_cfg, _ = transformers.Qwen3ASRConfig.get_config_dict(
      local_path, **config_kwargs
  )
  if 'thinker_config' in raw_cfg:
    thinker_cfg = raw_cfg['thinker_config']
    audio_cfg = dict(thinker_cfg.get('audio_config', {}))
    for legacy_key in (
        'conv_chunksize',
        'max_source_positions',
        'model_type',
        'transformers_version',
    ):
      audio_cfg.pop(legacy_key, None)
    text_cfg = dict(thinker_cfg.get('text_config', {}))
    text_cfg.pop('model_type', None)
    text_cfg.pop('transformers_version', None)
    rope_scaling = text_cfg.get('rope_scaling')
    if (
        isinstance(rope_scaling, dict)
        and rope_scaling.get('rope_type') == 'default'
    ):
      # 3D interleaved MRoPE on identical 1D audio+text positions is
      # mathematically identical to standard 1D RoPE with the same rope_theta.
      if 'rope_theta' in rope_scaling and 'rope_theta' not in text_cfg:
        text_cfg['rope_theta'] = rope_scaling['rope_theta']
      text_cfg['rope_scaling'] = None
    return transformers.Qwen3ASRConfig(
        audio_config=audio_cfg,
        text_config=text_cfg,
        audio_token_id=thinker_cfg.get('audio_token_id', 151676),
        tie_word_embeddings=text_cfg.get('tie_word_embeddings', True),
    )
  return transformers.Qwen3ASRConfig.from_dict(raw_cfg)


class Qwen3AsrEncoder(encoder.MultiModalEncoder):
  """Transcribes speech with `Qwen/Qwen3-ASR-1.7B` or `Qwen/Qwen3-ASR-0.6B`."""

  DEFAULT_MODEL_PATH = 'Qwen/Qwen3-ASR-1.7B-hf'

  def __init__(
      self,
      model_path: str = DEFAULT_MODEL_PATH,
      device: str | None = None,
      torch_dtype: str | torch.dtype = 'auto',
      max_new_tokens: int = 1024,
      language: str | None = None,
      system_prompt: str = '',
      long_form_threshold_seconds: float | None = 120.0,
      chunk_length_seconds: float = 120.0,
      chunk_batch_size: int = 8,
      revision: str | None = None,
  ):
    """Initializes the Qwen3-ASR encoder.

    Args:
      model_path: Hugging Face repo ID or local directory containing a Qwen3-ASR
        checkpoint (`thinker_config` or `-hf` format).
      device: Device or `device_map` target passed to `from_pretrained`. If
        `None`, passes `device_map='auto'`.
      torch_dtype: Model weight dtype (`'auto'` or a `torch.dtype`).
      max_new_tokens: Maximum number of tokens generated per audio chunk.
      language: Optional forced language tag or canonical name applied to all
        inputs (for example `'en_us'` or `'English'`). If `None`, resolves the
        language hint from each sound's `context.language` (falling back to
        automatic language detection when unset or unsupported).
      system_prompt: Optional system prompt text inserted into the ChatML
        prompt.
      long_form_threshold_seconds: Audio duration threshold in seconds above
        which waveforms are split into `chunk_length_seconds` windows. If
        `None`, long-form chunking is disabled and the full waveform is encoded
        in one pass.
      chunk_length_seconds: Window duration in seconds used when splitting
        waveforms longer than `long_form_threshold_seconds`.
      chunk_batch_size: Maximum number of audio chunks transcribed per forward
        pass (clamped to at least 1).
      revision: Optional Hugging Face Hub revision (branch, tag, or commit SHA)
        threaded through config, tokenizer, and model loading. If `None`, uses
        the Hugging Face default revision.
    """
    super().__init__()
    self._model_path = model_path
    self._device = device
    self._torch_dtype = torch_dtype
    self._max_new_tokens = max_new_tokens
    self._language = language
    self._system_prompt = system_prompt
    self._long_form_threshold_seconds = long_form_threshold_seconds
    self._chunk_length_seconds = chunk_length_seconds
    self._chunk_batch_size = max(1, chunk_batch_size)
    self._revision = revision
    self._processor: Any = None
    self._model: Any = None

  @override
  def output_type(self) -> type[types.SoundEmbedding]:
    return types.SoundEmbedding

  @override
  def _check_input_types(self, batch: Sequence[types.MultiModalObject]) -> None:
    if not all(isinstance(x, types.Sound) for x in batch):
      raise ValueError('Qwen3AsrEncoder only supports Sound inputs.')

  @override
  def _setup(self) -> None:
    local_path = self._model_path
    logging.info('Loading Qwen3-ASR model from %s', local_path)

    hub_kwargs: dict[str, Any] = (
        {'revision': self._revision} if self._revision is not None else {}
    )
    config = _load_qwen3_asr_config(local_path, revision=self._revision)
    n_window = int(getattr(config.audio_config, 'n_window', 50))
    feature_extractor = transformers.Qwen3ASRFeatureExtractor(n_window=n_window)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        local_path,
        fix_mistral_regex=True,
        trust_remote_code=False,
        **hub_kwargs,
    )
    self._processor = transformers.Qwen3ASRProcessor(
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
    )

    device_map = self._device if self._device is not None else 'auto'
    self._model = transformers.Qwen3ASRForConditionalGeneration.from_pretrained(
        local_path,
        config=config,
        device_map=device_map,
        dtype=self._torch_dtype,
        key_mapping=_THINKER_KEY_MAPPING,
        use_safetensors=True,
        **hub_kwargs,
    )
    self._model.eval()

  @staticmethod
  def _prepare_waveform(sound: types.Sound) -> np.ndarray:
    resampled = encoder.resample_sound(
        sound, _TARGET_SAMPLE_RATE, target_dtype=np.float32
    )
    waveform = np.asarray(resampled.waveform, dtype=np.float32)
    if waveform.ndim > 1:
      waveform = waveform.mean(axis=-1)
    if waveform.shape[0] < _MIN_AUDIO_SAMPLES:
      waveform = np.pad(waveform, (0, _MIN_AUDIO_SAMPLES - waveform.shape[0]))
    return waveform

  def _split_waveform(self, waveform: np.ndarray) -> list[np.ndarray]:
    if self._long_form_threshold_seconds is None:
      return [waveform]
    threshold_samples = int(
        self._long_form_threshold_seconds * _TARGET_SAMPLE_RATE
    )
    if waveform.shape[0] <= threshold_samples:
      return [waveform]
    chunk_samples = max(
        _MIN_AUDIO_SAMPLES,
        int(self._chunk_length_seconds * _TARGET_SAMPLE_RATE),
    )
    chunks: list[np.ndarray] = []
    for start in range(0, waveform.shape[0], chunk_samples):
      chunk = waveform[start : start + chunk_samples]
      if chunk.shape[0] < _MIN_AUDIO_SAMPLES:
        if chunks:
          break
        chunk = np.pad(chunk, (0, _MIN_AUDIO_SAMPLES - chunk.shape[0]))
      chunks.append(chunk)
    return chunks

  def _resolve_sound_language(self, sound: types.Sound) -> str | None:
    if self._language is not None:
      return _resolve_language(self._language)
    return _resolve_language(getattr(sound.context, 'language', None))

  def _transcribe_chunks(
      self,
      chunks: Sequence[np.ndarray],
      prompts: Sequence[str],
  ) -> list[str]:
    if not chunks:
      return []
    inputs = self._processor(
        text=list(prompts),
        audio=list(chunks),
        return_tensors='pt',
        padding=True,
    )
    device = self._model.device
    model_dtype = getattr(self._model, 'dtype', None)
    model_inputs: dict[str, Any] = {}
    for k, v in inputs.items():
      if isinstance(v, torch.Tensor):
        if (
            v.is_floating_point()
            and model_dtype is not None
            and model_dtype != torch.float32
        ):
          model_inputs[k] = v.to(device=device, dtype=model_dtype)
        else:
          model_inputs[k] = v.to(device=device)
      else:
        model_inputs[k] = v

    prompt_len = model_inputs['input_ids'].shape[1]
    with torch.inference_mode():
      generated_ids = self._model.generate(
          **model_inputs,
          max_new_tokens=self._max_new_tokens,
          do_sample=False,
      )
    generated_ids = generated_ids[:, prompt_len:]
    raw_texts = self._processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    extracted = self._processor.extract_transcription(raw_texts)
    if isinstance(extracted, str):
      extracted = [extracted]
    return [t.strip() for t in extracted]

  @override
  def _encode(
      self, batch: Sequence[types.MultiModalObject]
  ) -> Sequence[types.SoundEmbedding]:
    if self._model is None or self._processor is None:
      raise RuntimeError('Encoder is not set up. Please call .setup() first.')
    sounds: list[types.Sound] = []
    flat_chunks: list[np.ndarray] = []
    flat_prompts: list[str] = []
    chunk_spans: list[tuple[int, int]] = []

    for example in batch:
      assert isinstance(example, types.Sound)
      sounds.append(example)
      waveform = self._prepare_waveform(example)
      chunks = self._split_waveform(waveform)
      lang = self._resolve_sound_language(example)
      prompt = _build_prompt(language=lang, system_prompt=self._system_prompt)
      start_idx = len(flat_chunks)
      flat_chunks.extend(chunks)
      flat_prompts.extend([prompt] * len(chunks))
      chunk_spans.append((start_idx, len(flat_chunks)))

    flat_texts: list[str] = []
    for i in range(0, len(flat_chunks), self._chunk_batch_size):
      flat_texts.extend(
          self._transcribe_chunks(
              flat_chunks[i : i + self._chunk_batch_size],
              flat_prompts[i : i + self._chunk_batch_size],
          )
      )

    outputs: list[types.SoundEmbedding] = []
    for sound, (start_idx, end_idx) in zip(sounds, chunk_spans, strict=True):
      transcript = ' '.join(
          part for part in flat_texts[start_idx:end_idx] if part
      ).strip()
      timestamps = np.asarray(
          [[
              sound.context.waveform_start_second,
              sound.context.waveform_end_second,
          ]],
          dtype=np.float32,
      )
      outputs.append(
          types.SoundEmbedding(
              embedding=np.asarray([transcript], dtype=object),
              timestamps=timestamps,
              context=sound.context,
          )
      )
    return outputs
