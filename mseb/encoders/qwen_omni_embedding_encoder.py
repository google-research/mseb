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

"""Shared Qwen2.5-Omni thinker embedding encoder for MSEB.

Supports Qwen2.5-Omni-based multimodal embedding models such as
`LCO-Embedding/LCO-Embedding-Omni-3B-2605`, `LCO-Embedding-Omni-3B`,
`LCO-Embedding-Omni-7B`, `Ovis-Omni-Embedding-3B`, `e5-omni`, and the base
`Qwen/Qwen2.5-Omni` thinker checkpoints using plain `transformers`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import math
from typing import Any, cast, override

from absl import logging
from mseb import encoder
from mseb import types
import numpy as np
from PIL import Image as PILImage
import torch
from transformers.models.qwen2_5_omni import configuration_qwen2_5_omni
from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni
from transformers.models.qwen2_5_omni import processing_qwen2_5_omni


DEFAULT_MODEL_PATH = 'LCO-Embedding/LCO-Embedding-Omni-3B-2605'
DEFAULT_SAMPLE_RATE = 16000
# Minimum 0.1s at 16 kHz so Whisper mel extraction + 2x stride-2 downsampling
# always yields at least 3 valid audio tokens.
_MIN_AUDIO_SAMPLES = 1600
# Qwen2.5-Omni thinker emits 25 audio tokens per second (40ms per token).
_AUDIO_TOKEN_DURATION_SECONDS = 0.04


@dataclasses.dataclass(frozen=True)
class QwenOmniEmbeddingConfig:
  """Per-model prompt, pooling, and length configuration for Qwen-Omni family.

  Attributes:
    system_prompt: System message passed to the Qwen2.5-Omni chat template.
    audio_prompt_suffix: Modality suffix appended to user audio turns.
    text_prompt_suffix: Modality suffix appended to user text turns.
    image_prompt_suffix: Modality suffix appended to user image turns.
    append_eos_token: Optional token string appended after the generation prompt
      (for example `'<|endoftext|>'` for Ovis-Omni-Embedding).
    pooling: Hidden-state pooling mode: `'last_token'`, `'mean'`, or
      `'audio_tokens'` (25 Hz frame-aligned audio token hidden states).
    normalize_embeddings: Whether to L2-normalize pooled embeddings.
    max_audio_seconds: Maximum audio duration per forward pass in seconds before
      chunking and pooling. If `None`, audio is not chunked.
    chunk_length_seconds: Chunk duration in seconds when splitting audio longer
      than `max_audio_seconds`. If `None`, defaults to `max_audio_seconds`.
    max_text_tokens: Optional cap on input text tokens before the prompt suffix
      is appended. If `None`, text is not pre-truncated by token count.
    chunk_batch_size: Maximum number of audio chunks encoded per forward pass.
  """

  system_prompt: str = 'You are a helpful assistant.'
  audio_prompt_suffix: str = '\nSummarize the above audio in one word:'
  text_prompt_suffix: str = '\nSummarize the above text in one word:'
  image_prompt_suffix: str = '\nSummarize the above image in one word:'
  append_eos_token: str = ''
  pooling: str = 'last_token'
  normalize_embeddings: bool = True
  max_audio_seconds: float | None = 300.0
  chunk_length_seconds: float | None = None
  max_text_tokens: int | None = 300
  chunk_batch_size: int = 8

  def __post_init__(self) -> None:
    valid_poolings = ('last_token', 'mean', 'audio_tokens')
    if self.pooling not in valid_poolings:
      raise ValueError(
          f'Unsupported pooling={self.pooling!r}; expected one of'
          f' {valid_poolings}.'
      )
    if self.max_audio_seconds is not None and (
        not math.isfinite(self.max_audio_seconds)
        or self.max_audio_seconds <= 0
    ):
      raise ValueError(
          f'max_audio_seconds must be positive, got {self.max_audio_seconds}.'
      )
    if self.chunk_length_seconds is not None and (
        not math.isfinite(self.chunk_length_seconds)
        or self.chunk_length_seconds <= 0
    ):
      raise ValueError(
          'chunk_length_seconds must be positive, got'
          f' {self.chunk_length_seconds}.'
      )
    if self.max_text_tokens is not None and self.max_text_tokens <= 0:
      raise ValueError(
          f'max_text_tokens must be positive, got {self.max_text_tokens}.'
      )
    if self.chunk_batch_size <= 0:
      raise ValueError(
          f'chunk_batch_size must be positive, got {self.chunk_batch_size}.'
      )


LCO_OMNI_CONFIG = QwenOmniEmbeddingConfig()

OVIS_OMNI_CONFIG = QwenOmniEmbeddingConfig(
    system_prompt="Represent the user's input.",
    audio_prompt_suffix='',
    text_prompt_suffix='',
    image_prompt_suffix='',
    append_eos_token='<|endoftext|>',
    max_text_tokens=None,
)


def _resolve_device(device: str | None) -> torch.device:
  """Resolves an optional device specification to a `torch.device`."""
  if device is not None:
    if device.startswith('cuda') and not torch.cuda.is_available():
      raise RuntimeError(
          f'CUDA device {device!r} requested, but CUDA is not available.'
      )
    return torch.device(device)
  if torch.cuda.is_available():
    return torch.device('cuda')
  if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    return torch.device('mps')
  return torch.device('cpu')


def _resolve_dtype(
    torch_dtype: str | torch.dtype | None, device: torch.device
) -> torch.dtype:
  """Resolves the target model dtype for the selected device."""
  if isinstance(torch_dtype, torch.dtype):
    return torch_dtype
  if isinstance(torch_dtype, str) and torch_dtype != 'auto':
    dtype_map = {
        'bfloat16': torch.bfloat16,
        'bf16': torch.bfloat16,
        'float32': torch.float32,
        'fp32': torch.float32,
        'float16': torch.float16,
        'fp16': torch.float16,
    }
    if torch_dtype not in dtype_map:
      raise ValueError(f'Unsupported torch_dtype={torch_dtype!r}.')
    return dtype_map[torch_dtype]
  return torch.float32 if device.type == 'cpu' else torch.bfloat16


def _load_thinker_config(
    model_path: str, revision: str | None = None
) -> tuple[configuration_qwen2_5_omni.Qwen2_5OmniThinkerConfig, bool]:
  """Loads `Qwen2_5OmniThinkerConfig` from thinker or full-Omni checkpoints."""
  resolved_revision = revision or 'main'
  config_dict, _ = (
      configuration_qwen2_5_omni.Qwen2_5OmniThinkerConfig.get_config_dict(
          model_path, revision=resolved_revision
      )
  )
  is_composite = (
      config_dict.get('model_type') == 'qwen2_5_omni'
      or 'thinker_config' in config_dict
  )
  if is_composite:
    omni_config = configuration_qwen2_5_omni.Qwen2_5OmniConfig.from_dict(
        config_dict
    )
    return (
        cast(
            configuration_qwen2_5_omni.Qwen2_5OmniThinkerConfig,
            omni_config.thinker_config,
        ),
        True,
    )
  thinker_config = (
      configuration_qwen2_5_omni.Qwen2_5OmniThinkerConfig.from_dict(
          config_dict
      )
  )
  return thinker_config, False


def _prepare_model_inputs(
    raw_inputs: Mapping[str, Any],
    device: torch.device,
    model_dtype: torch.dtype,
) -> dict[str, Any]:
  """Moves processor tensors onto `device` and casts floating inputs."""
  prepared: dict[str, Any] = {}
  for key, tensor_or_val in raw_inputs.items():
    if isinstance(tensor_or_val, torch.Tensor):
      if tensor_or_val.is_floating_point():
        prepared[key] = tensor_or_val.to(device=device, dtype=model_dtype)
      else:
        prepared[key] = tensor_or_val.to(device=device)
    else:
      prepared[key] = tensor_or_val
  return prepared


def _pool_hidden_states(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    pooling: str,
    normalize_embeddings: bool,
) -> torch.Tensor:
  """Pools sequence hidden states of shape `(B, S, D)` into `(B, D)`."""
  if pooling == 'last_token':
    if attention_mask is not None:
      positions = torch.arange(
          hidden_states.shape[1], device=hidden_states.device
      )
      last_indices = (attention_mask.bool() * positions).argmax(dim=-1)
      batch_indices = torch.arange(
          hidden_states.shape[0], device=hidden_states.device
      )
      pooled = hidden_states[batch_indices, last_indices]
    else:
      pooled = hidden_states[:, -1, :]
  elif pooling == 'mean':
    if attention_mask is not None:
      mask = attention_mask.unsqueeze(-1).float()
      denom = mask.sum(dim=1).clamp(min=1.0)
      pooled = (hidden_states.float() * mask).sum(dim=1) / denom
    else:
      pooled = hidden_states.float().mean(dim=1)
  else:
    raise ValueError(f'Unsupported sequence pooling mode: {pooling!r}.')

  pooled = pooled.float()
  if normalize_embeddings:
    pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
  return pooled


def _format_chat_prompt(
    processor: Any,
    *,
    system_prompt: str,
    has_audio: bool = False,
    has_image: bool = False,
    body_text: str | None = None,
    prompt_suffix: str,
    append_eos_token: str,
) -> str:
  """Renders one multimodal chat prompt with `Qwen2_5OmniProcessor`."""
  user_content: list[dict[str, str]] = []
  if has_audio:
    user_content.append({'type': 'audio', 'audio': 'placeholder'})
  if has_image:
    user_content.append({'type': 'image', 'image': 'placeholder'})
  if body_text or (
      body_text is not None
      and not has_audio
      and not has_image
      and not prompt_suffix
  ):
    user_content.append({'type': 'text', 'text': body_text})
  if prompt_suffix:
    user_content.append({'type': 'text', 'text': prompt_suffix})
  if not user_content:
    raise ValueError(
        'Prompt has neither audio, image, body_text, nor prompt_suffix.'
    )

  messages = [
      {
          'role': 'system',
          'content': [{'type': 'text', 'text': system_prompt}],
      },
      {
          'role': 'user',
          'content': user_content,
      },
  ]
  rendered = processor.apply_chat_template(
      messages,
      tokenize=False,
      add_generation_prompt=True,
  )
  return f'{rendered}{append_eos_token}'


def _truncate_text_tokens(
    tokenizer: Any, text: str, max_text_tokens: int | None
) -> str:
  """Truncates `text` to at most `max_text_tokens` tokens when configured."""
  if max_text_tokens is None or not text:
    return text
  encoded = tokenizer(text, add_special_tokens=False)
  token_ids = encoded['input_ids']
  if len(token_ids) <= max_text_tokens:
    return text
  return tokenizer.decode(
      token_ids[:max_text_tokens],
      skip_special_tokens=True,
      clean_up_tokenization_spaces=False,
  )


_DISALLOWED_MODEL_KWARGS = frozenset({
    'allow_all_kernels',
    'trust_remote_code',
    'use_kernels',
    'use_safetensors',
    'weights_only',
})


def _extract_last_hidden_state(
    model: Any, model_inputs: Mapping[str, Any]
) -> torch.Tensor:
  """Runs the thinker backbone without `lm_head` or KV cache."""
  backbone = getattr(model, 'model', None)
  target = backbone if (backbone is not None and callable(backbone)) else model
  outputs = target(**model_inputs, use_cache=False, return_dict=True)
  last_hidden = getattr(outputs, 'last_hidden_state', None)
  if last_hidden is not None:
    return last_hidden
  return outputs.hidden_states[-1]


class _QwenOmniModelLoader:
  """Loads and caches a shared Qwen2.5-Omni thinker model and processor."""

  def __init__(
      self,
      model_path: str = DEFAULT_MODEL_PATH,
      revision: str | None = None,
      device: str | None = None,
      torch_dtype: str | torch.dtype | None = None,
      model_kwargs: Mapping[str, Any] | None = None,
  ):
    """Initializes the lazy Qwen2.5-Omni thinker loader."""
    self.model_path = model_path
    self.revision = revision
    self.device = _resolve_device(device)
    self.torch_dtype = _resolve_dtype(torch_dtype, self.device)
    self.model_kwargs = dict(model_kwargs) if model_kwargs is not None else {}
    disallowed = _DISALLOWED_MODEL_KWARGS.intersection(self.model_kwargs)
    if disallowed:
      raise ValueError(
          f'Disallowed security-sensitive model_kwargs: {sorted(disallowed)}'
      )
    self._loaded: tuple[Any, Any] | None = None

  def load(self) -> tuple[Any, Any]:
    """Loads `(model, processor)` on first call and returns the cached pair."""
    if self._loaded is None:
      local_path = self.model_path
      logging.info(
          'Loading Qwen2.5-Omni thinker from %s on %s (%s)',
          local_path,
          self.device,
          self.torch_dtype,
      )
      thinker_config, is_composite = _load_thinker_config(
          local_path, revision=self.revision
      )
      load_kwargs = dict(self.model_kwargs)
      load_kwargs['use_safetensors'] = True
      if self.revision is not None:
        load_kwargs['revision'] = self.revision
      if is_composite and 'key_mapping' not in load_kwargs:
        load_kwargs['key_mapping'] = {
            r'^thinker\.model\.audio_tower\.': 'audio_tower.',
            r'^thinker\.model\.visual\.': 'visual.',
            r'^thinker\.model\.language_model\.': 'language_model.',
            r'^thinker\.': '',
        }

      thinker_cls = modeling_qwen2_5_omni.Qwen2_5OmniThinkerModel
      loaded_result = thinker_cls.from_pretrained(
          local_path,
          config=thinker_config,
          dtype=self.torch_dtype,
          output_loading_info=True,
          **load_kwargs,
      )
      if isinstance(loaded_result, tuple):
        model, loading_info = loaded_result
        missing_keys = loading_info.get('missing_keys', [])
        if missing_keys:
          raise ValueError(
              f'Missing thinker weights in {local_path}: {missing_keys}'
          )
      else:
        model = loaded_result

      if not getattr(model, 'hf_device_map', None):
        model.to(self.device)
      model.eval()

      processor: Any = (
          processing_qwen2_5_omni.Qwen2_5OmniProcessor.from_pretrained(
              local_path, revision=self.revision or 'main'
          )
      )
      if hasattr(processor, 'tokenizer') and processor.tokenizer is not None:
        processor.tokenizer.padding_side = 'left'
      self._loaded = (model, processor)
    return self._loaded


class _BaseQwenOmniEncoder(encoder.MultiModalEncoder):
  """Shared base class for Qwen2.5-Omni modality encoders."""

  def __init__(
      self,
      *,
      model_path: str = DEFAULT_MODEL_PATH,
      revision: str | None = None,
      device: str | None = None,
      torch_dtype: str | torch.dtype | None = None,
      config: QwenOmniEmbeddingConfig = LCO_OMNI_CONFIG,
      prompt_suffix: str | None = None,
      default_prompt_suffix: str = '',
      model_kwargs: Mapping[str, Any] | None = None,
      loader: _QwenOmniModelLoader | None = None,
  ):
    super().__init__()
    if loader is not None and (
        model_path != DEFAULT_MODEL_PATH
        or revision is not None
        or device is not None
        or torch_dtype is not None
        or model_kwargs is not None
    ):
      raise ValueError(
          'Cannot pass model_path, revision, device, torch_dtype, or'
          ' model_kwargs when loader is provided.'
      )
    self._loader = loader or _QwenOmniModelLoader(
        model_path=model_path,
        revision=revision,
        device=device,
        torch_dtype=torch_dtype,
        model_kwargs=model_kwargs,
    )
    self.model_path = self._loader.model_path
    self.config = config
    self.prompt_suffix = (
        default_prompt_suffix if prompt_suffix is None else prompt_suffix
    )
    self.model: Any = None
    self.processor: Any = None

  @override
  def _setup(self) -> None:
    self.model, self.processor = self._loader.load()

  def _pool_model_outputs(self, raw_inputs: Mapping[str, Any]) -> np.ndarray:
    """Runs backbone forward pass and sequence pooling on `raw_inputs`."""
    device = getattr(self.model, 'device', self._loader.device)
    model_dtype = getattr(self.model, 'dtype', self._loader.torch_dtype)
    model_inputs = _prepare_model_inputs(raw_inputs, device, model_dtype)
    with torch.inference_mode():
      final_hidden = _extract_last_hidden_state(self.model, model_inputs)
      pooled = _pool_hidden_states(
          final_hidden,
          model_inputs.get('attention_mask'),
          pooling=self.config.pooling,
          normalize_embeddings=self.config.normalize_embeddings,
      )
      return pooled.cpu().numpy().astype(np.float32)

  def _encode_non_empty(
      self, batch: Sequence[types.MultiModalObject]
  ) -> Sequence[Any]:
    raise NotImplementedError

  @override
  def _encode(
      self, batch: Sequence[types.MultiModalObject]
  ) -> Sequence[Any]:
    if self.model is None or self.processor is None:
      raise RuntimeError('Encoder is not set up. Call .setup() before encode.')
    if not batch:
      return []
    return self._encode_non_empty(batch)


class QwenOmniSoundEncoder(_BaseQwenOmniEncoder):
  """Encodes `types.Sound` inputs with a Qwen2.5-Omni thinker model."""

  def __init__(
      self,
      model_path: str = DEFAULT_MODEL_PATH,
      *,
      revision: str | None = None,
      device: str | None = None,
      torch_dtype: str | torch.dtype | None = None,
      config: QwenOmniEmbeddingConfig = LCO_OMNI_CONFIG,
      prompt_text: str | None = None,
      prompt_suffix: str | None = None,
      model_kwargs: Mapping[str, Any] | None = None,
      loader: _QwenOmniModelLoader | None = None,
  ):
    """Initializes the Qwen2.5-Omni sound encoder.

    Args:
      model_path: Hugging Face model ID or local checkpoint directory.
      revision: Optional Hugging Face Git revision hash to pin when downloading.
        When `None`, defaults to `'main'`.
      device: Target device string (`'cuda'`, `'cpu'`, or `None` for auto).
      torch_dtype: Target dtype (`torch.bfloat16`, `'float32'`, or `None` for
        bfloat16 on accelerators and float32 on CPU).
      config: Per-model prompt, pooling, and audio length settings.
      prompt_text: Optional user instruction text included alongside the audio.
        When `None`, only the audio placeholder and `prompt_suffix` are sent.
      prompt_suffix: Optional override for `config.audio_prompt_suffix`. When
        `None`, `config.audio_prompt_suffix` is used.
      model_kwargs: Extra keyword arguments forwarded to `from_pretrained`.
        When `None`, no extra keyword arguments are forwarded.
      loader: Shared `_QwenOmniModelLoader` instance when pairing sound and text
        encoders. When `None`, a new loader is created.
    """
    super().__init__(
        model_path=model_path,
        revision=revision,
        device=device,
        torch_dtype=torch_dtype,
        config=config,
        prompt_suffix=prompt_suffix,
        default_prompt_suffix=config.audio_prompt_suffix,
        model_kwargs=model_kwargs,
        loader=loader,
    )
    self.prompt_text = prompt_text
    self._target_sr: int = DEFAULT_SAMPLE_RATE

  @override
  def _setup(self) -> None:
    super()._setup()
    feature_extractor = getattr(self.processor, 'feature_extractor', None)
    self._target_sr = int(
        getattr(feature_extractor, 'sampling_rate', DEFAULT_SAMPLE_RATE)
    )

  @override
  def output_type(self) -> type[types.SoundEmbedding]:
    return types.SoundEmbedding

  @override
  def _check_input_types(self, batch: Sequence[types.MultiModalObject]) -> None:
    if not all(isinstance(item, types.Sound) for item in batch):
      raise ValueError(
          'QwenOmniSoundEncoder only supports a batch of Sound inputs.'
      )

  def _prepare_waveform(self, sound: types.Sound) -> np.ndarray:
    """Downmixes `sound` to mono and resamples to float32 at `_target_sr`."""
    raw_waveform = np.asarray(sound.waveform)
    if raw_waveform.ndim > 1:
      if np.issubdtype(raw_waveform.dtype, np.signedinteger):
        info = np.iinfo(raw_waveform.dtype)
        denom = -info.min
        mono_waveform = raw_waveform.astype(np.float32).mean(axis=-1) / denom
      elif np.issubdtype(raw_waveform.dtype, np.floating):
        mono_waveform = np.asarray(raw_waveform, dtype=np.float32).mean(axis=-1)
      else:
        raise ValueError(
            f'Unsupported input waveform dtype: {raw_waveform.dtype}'
        )
      sound = dataclasses.replace(sound, waveform=cast(Any, mono_waveform))
    resampled = encoder.resample_sound(
        sound, self._target_sr, target_dtype=np.float32
    )
    waveform = np.asarray(resampled.waveform, dtype=np.float32)
    if waveform.shape[0] < _MIN_AUDIO_SAMPLES:
      waveform = np.pad(waveform, (0, _MIN_AUDIO_SAMPLES - waveform.shape[0]))
    return waveform

  def _split_waveform(self, waveform: np.ndarray) -> list[np.ndarray]:
    """Splits waveforms exceeding `max_audio_seconds` into chunks."""
    if self.config.max_audio_seconds is None:
      return [waveform]
    max_samples = int(round(self.config.max_audio_seconds * self._target_sr))
    if waveform.shape[0] <= max_samples:
      return [waveform]
    chunk_seconds = (
        self.config.chunk_length_seconds or self.config.max_audio_seconds
    )
    chunk_samples = max(
        _MIN_AUDIO_SAMPLES, int(round(chunk_seconds * self._target_sr))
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

  def _encode_audio_chunks(
      self, chunks: Sequence[np.ndarray]
  ) -> list[np.ndarray]:
    """Runs batched thinker forward passes on audio chunks."""
    prompt = _format_chat_prompt(
        self.processor,
        system_prompt=self.config.system_prompt,
        has_audio=True,
        body_text=self.prompt_text,
        prompt_suffix=self.prompt_suffix,
        append_eos_token=self.config.append_eos_token,
    )
    prompts = [prompt] * len(chunks)

    processor_kwargs: dict[str, Any] = {
        'text': prompts,
        'audio': list(chunks),
        'sampling_rate': self._target_sr,
        'padding': True,
        'return_tensors': 'pt',
    }
    device = getattr(self.model, 'device', self._loader.device)
    model_dtype = getattr(self.model, 'dtype', self._loader.torch_dtype)
    feature_extractor = getattr(self.processor, 'feature_extractor', None)
    hop_length = int(getattr(feature_extractor, 'hop_length', 160))
    n_fft = int(getattr(feature_extractor, 'n_fft', 400))
    longest_chunk = max(chunk.shape[0] for chunk in chunks)
    # Pad to the batch's longest chunk + n_fft aligned to hop_length so STFT
    # boundary windows and rescaled attention masks match full-300s padding
    # without running STFT over minutes of trailing silence.
    padded_samples = (
        (longest_chunk + n_fft + hop_length - 1) // hop_length
    ) * hop_length
    audio_kwargs: dict[str, Any] = {'max_length': padded_samples}
    if device.type == 'cuda':
      audio_kwargs['device'] = str(device)
    processor_kwargs['audio_kwargs'] = audio_kwargs

    raw_inputs = self.processor(**processor_kwargs)
    model_inputs = _prepare_model_inputs(raw_inputs, device, model_dtype)

    with torch.inference_mode():
      final_hidden = _extract_last_hidden_state(self.model, model_inputs)

      if self.config.pooling == 'audio_tokens':
        audio_token_id = int(
            getattr(self.model.config, 'audio_token_index', 151646)
        )
        input_ids = model_inputs['input_ids']
        frame_results: list[np.ndarray] = []
        for row_idx in range(final_hidden.shape[0]):
          audio_mask = input_ids[row_idx] == audio_token_id
          token_states = final_hidden[row_idx][audio_mask].float()
          if self.config.normalize_embeddings:
            token_states = torch.nn.functional.normalize(
                token_states, p=2, dim=-1
            )
          frame_results.append(token_states.cpu().numpy())
        return frame_results

      pooled = _pool_hidden_states(
          final_hidden,
          model_inputs.get('attention_mask'),
          pooling=self.config.pooling,
          normalize_embeddings=self.config.normalize_embeddings,
      )
      pooled_np = pooled.cpu().numpy().astype(np.float32)
    return [pooled_np[i] for i in range(pooled_np.shape[0])]

  @override
  def _encode_non_empty(
      self, batch: Sequence[types.MultiModalObject]
  ) -> Sequence[types.SoundEmbedding]:
    sound_batch = cast(Sequence[types.Sound], batch)
    flat_chunks: list[np.ndarray] = []
    chunk_spans: list[tuple[int, int]] = []
    chunk_weights: list[list[float]] = []

    for sound_item in sound_batch:
      waveform = self._prepare_waveform(sound_item)
      chunks = self._split_waveform(waveform)
      start_idx = len(flat_chunks)
      flat_chunks.extend(chunks)
      chunk_spans.append((start_idx, len(flat_chunks)))
      chunk_weights.append([float(chunk.shape[0]) for chunk in chunks])

    encoded_chunks: list[np.ndarray] = []
    step = self.config.chunk_batch_size
    for offset in range(0, len(flat_chunks), step):
      encoded_chunks.extend(
          self._encode_audio_chunks(flat_chunks[offset : offset + step])
      )

    results: list[types.SoundEmbedding] = []
    for sound_item, (start_idx, end_idx), weights in zip(
        sound_batch, chunk_spans, chunk_weights, strict=True
    ):
      item_chunks = encoded_chunks[start_idx:end_idx]
      if self.config.pooling == 'audio_tokens':
        frame_matrix = np.concatenate(item_chunks, axis=0).astype(np.float32)
        num_frames = frame_matrix.shape[0]
        starts = (
            np.arange(num_frames, dtype=np.float32)
            * _AUDIO_TOKEN_DURATION_SECONDS
        )
        timestamps = np.stack(
            [starts, starts + _AUDIO_TOKEN_DURATION_SECONDS], axis=1
        )
        results.append(
            types.SoundEmbedding(
                embedding=cast(Any, frame_matrix),
                timestamps=cast(Any, timestamps),
                context=sound_item.context,
            )
        )
        continue

      if len(item_chunks) == 1:
        pooled_vec = item_chunks[0][np.newaxis, :]
      else:
        stacked = np.stack(item_chunks, axis=0)
        weight_arr = np.asarray(weights, dtype=np.float32)[:, np.newaxis]
        weighted_mean = (stacked * weight_arr).sum(axis=0, keepdims=True) / (
            weight_arr.sum()
        )
        if self.config.normalize_embeddings:
          norm = np.linalg.norm(weighted_mean, axis=-1, keepdims=True)
          weighted_mean = weighted_mean / np.maximum(norm, 1e-12)
        pooled_vec = weighted_mean.astype(np.float32)

      duration_sec = (
          sound_item.context.length / sound_item.context.sample_rate
          if sound_item.context.sample_rate > 0
          else 0.0
      )
      timestamps = np.asarray([[0.0, duration_sec]], dtype=np.float32)
      results.append(
          types.SoundEmbedding(
              embedding=cast(Any, pooled_vec),
              timestamps=cast(Any, timestamps),
              context=sound_item.context,
          )
      )
    return results


class QwenOmniTextEncoder(_BaseQwenOmniEncoder):
  """Encodes `types.Text` inputs with a Qwen2.5-Omni thinker model."""

  def __init__(
      self,
      model_path: str = DEFAULT_MODEL_PATH,
      *,
      revision: str | None = None,
      device: str | None = None,
      torch_dtype: str | torch.dtype | None = None,
      config: QwenOmniEmbeddingConfig = LCO_OMNI_CONFIG,
      normalizer: Callable[[str], str] | None = None,
      prompt_template: str | None = None,
      prompt_suffix: str | None = None,
      model_kwargs: Mapping[str, Any] | None = None,
      loader: _QwenOmniModelLoader | None = None,
  ):
    """Initializes the Qwen2.5-Omni text encoder.

    Args:
      model_path: Hugging Face model ID or local checkpoint directory.
      revision: Optional Hugging Face Git revision hash to pin when downloading.
        When `None`, defaults to `'main'`.
      device: Target device string (`'cuda'`, `'cpu'`, or `None` for auto).
      torch_dtype: Target dtype (`torch.bfloat16`, `'float32'`, or `None` for
        bfloat16 on accelerators and float32 on CPU).
      config: Per-model prompt, pooling, and token cap settings.
      normalizer: Optional callable normalizing text/title/context strings.
        When `None`, input strings are left unchanged.
      prompt_template: Optional Python format string accepting `{text}`,
        `{title}`, and `{context}` (for example `'title: {title} | text:'
        ' {text}'`). When `None`, raw `item.text` is encoded directly.
      prompt_suffix: Optional override for `config.text_prompt_suffix`. When
        `None`, `config.text_prompt_suffix` is used.
      model_kwargs: Extra keyword arguments forwarded to `from_pretrained`.
        When `None`, no extra keyword arguments are forwarded.
      loader: Shared `_QwenOmniModelLoader` instance when pairing sound and text
        encoders. When `None`, a new loader is created.
    """
    if config.pooling == 'audio_tokens':
      raise ValueError(
          'QwenOmniTextEncoder does not support pooling="audio_tokens".'
      )
    super().__init__(
        model_path=model_path,
        revision=revision,
        device=device,
        torch_dtype=torch_dtype,
        config=config,
        prompt_suffix=prompt_suffix,
        default_prompt_suffix=config.text_prompt_suffix,
        model_kwargs=model_kwargs,
        loader=loader,
    )
    self.normalizer = normalizer
    self.prompt_template = prompt_template

  @override
  def output_type(self) -> type[types.TextEmbedding]:
    return types.TextEmbedding

  @override
  def _check_input_types(self, batch: Sequence[types.MultiModalObject]) -> None:
    if not all(isinstance(item, types.Text) for item in batch):
      raise ValueError(
          'QwenOmniTextEncoder only supports a batch of Text inputs.'
      )

  def _format_item_text(self, item: types.Text) -> str:
    """Formats and normalizes a `types.Text` item prior to chat templating."""
    raw_text = self.normalizer(item.text) if self.normalizer else item.text
    if self.prompt_template is None:
      return raw_text

    title = item.context.title
    if (
        isinstance(item, types.TextWithTitleAndContext)
        and item.title_text is not None
    ):
      title = item.title_text
    context = item.context.context
    if (
        isinstance(item, types.TextWithTitleAndContext)
        and item.context_text is not None
    ):
      context = item.context_text
    if title is not None and self.normalizer is not None:
      title = self.normalizer(title)
    if context is not None and self.normalizer is not None:
      context = self.normalizer(context)

    return self.prompt_template.format(
        text=raw_text,
        title=title if title is not None else 'none',
        context=context if context is not None else 'none',
    )

  @override
  def _encode_non_empty(
      self, batch: Sequence[types.MultiModalObject]
  ) -> Sequence[types.TextEmbedding]:
    text_batch = cast(Sequence[types.Text], batch)
    prompts: list[str] = []
    for text_item in text_batch:
      formatted = self._format_item_text(text_item)
      truncated = _truncate_text_tokens(
          self.processor.tokenizer,
          formatted,
          self.config.max_text_tokens,
      )
      prompts.append(
          _format_chat_prompt(
              self.processor,
              system_prompt=self.config.system_prompt,
              has_audio=False,
              body_text=truncated,
              prompt_suffix=self.prompt_suffix,
              append_eos_token=self.config.append_eos_token,
          )
      )

    raw_inputs = self.processor(
        text=prompts,
        padding=True,
        return_tensors='pt',
    )
    embeddings_np = self._pool_model_outputs(raw_inputs)

    return [
        types.TextEmbedding(
            embedding=cast(Any, embeddings_np[i][np.newaxis, :]),
            spans=cast(
                Any, np.asarray([[0, len(text_item.text)]], dtype=np.int64)
            ),
            context=text_item.context,
        )
        for i, text_item in enumerate(text_batch)
    ]


def _to_pil_image(image_item: types.Image) -> PILImage.Image:
  """Converts a `types.Image` array `(H, W, C)` into an RGB `PIL.Image`."""
  arr = np.asarray(image_item.image)
  if arr.ndim == 3 and arr.shape[2] == 1:
    arr = arr[:, :, 0]
  if np.issubdtype(arr.dtype, np.floating):
    scale = 255.0 if arr.max(initial=0.0) <= 1.0 else 1.0
    arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
  elif arr.dtype != np.uint8:
    arr = np.clip(arr, 0, 255).astype(np.uint8)
  return PILImage.fromarray(arr).convert('RGB')


class QwenOmniImageEncoder(_BaseQwenOmniEncoder):
  """Encodes `types.Image` inputs with a Qwen2.5-Omni thinker model."""

  def __init__(
      self,
      model_path: str = DEFAULT_MODEL_PATH,
      *,
      revision: str | None = None,
      device: str | None = None,
      torch_dtype: str | torch.dtype | None = None,
      config: QwenOmniEmbeddingConfig = LCO_OMNI_CONFIG,
      prompt_text: str | None = None,
      prompt_suffix: str | None = None,
      model_kwargs: Mapping[str, Any] | None = None,
      loader: _QwenOmniModelLoader | None = None,
  ):
    """Initializes the Qwen2.5-Omni image encoder.

    Args:
      model_path: Hugging Face model ID or local checkpoint directory.
      revision: Optional Hugging Face Git revision hash to pin when downloading.
        When `None`, defaults to `'main'`.
      device: Target device string (`'cuda'`, `'cpu'`, or `None` for automatic
        device selection).
      torch_dtype: Target dtype (`torch.bfloat16`, `'float32'`, or `None` for
        bfloat16 on accelerators and float32 on CPU).
      config: Per-model prompt, pooling, and normalization settings.
      prompt_text: Optional user instruction text included alongside the image.
        When `None`, only the image placeholder and `prompt_suffix` are sent.
      prompt_suffix: Optional override for `config.image_prompt_suffix`. When
        `None`, `config.image_prompt_suffix` is used.
      model_kwargs: Extra keyword arguments forwarded to `from_pretrained`.
        When `None`, no extra keyword arguments are forwarded.
      loader: Shared `_QwenOmniModelLoader` instance when pairing modalities.
        When `None`, a new loader is created.
    """
    if config.pooling == 'audio_tokens':
      raise ValueError(
          'QwenOmniImageEncoder does not support pooling="audio_tokens".'
      )
    super().__init__(
        model_path=model_path,
        revision=revision,
        device=device,
        torch_dtype=torch_dtype,
        config=config,
        prompt_suffix=prompt_suffix,
        default_prompt_suffix=config.image_prompt_suffix,
        model_kwargs=model_kwargs,
        loader=loader,
    )
    self.prompt_text = prompt_text

  @override
  def output_type(self) -> type[types.ImageEmbedding]:
    return types.ImageEmbedding

  @override
  def _check_input_types(self, batch: Sequence[types.MultiModalObject]) -> None:
    if not all(isinstance(item, types.Image) for item in batch):
      raise ValueError(
          'QwenOmniImageEncoder only supports a batch of Image inputs.'
      )

  @override
  def _encode_non_empty(
      self, batch: Sequence[types.MultiModalObject]
  ) -> Sequence[types.ImageEmbedding]:
    image_batch = cast(Sequence[types.Image], batch)
    pil_images = [_to_pil_image(item) for item in image_batch]
    prompt = _format_chat_prompt(
        self.processor,
        system_prompt=self.config.system_prompt,
        has_image=True,
        body_text=self.prompt_text,
        prompt_suffix=self.prompt_suffix,
        append_eos_token=self.config.append_eos_token,
    )
    raw_inputs = self.processor(
        text=[prompt] * len(pil_images),
        images=pil_images,
        padding=True,
        return_tensors='pt',
    )
    embeddings_np = self._pool_model_outputs(raw_inputs)

    return [
        types.ImageEmbedding(
            embedding=cast(Any, embeddings_np[i][np.newaxis, :]),
            patch_indices=cast(
                Any,
                np.asarray(
                    [[0, img.context.height, 0, img.context.width]],
                    dtype=np.int64,
                ),
            ),
            context=img.context,
        )
        for i, img in enumerate(image_batch)
    ]


def QwenOmniEmbeddingEncoder(  # pylint: disable=invalid-name
    model_path: str = DEFAULT_MODEL_PATH,
    *,
    revision: str | None = None,
    device: str | None = None,
    torch_dtype: str | torch.dtype | None = None,
    config: QwenOmniEmbeddingConfig = LCO_OMNI_CONFIG,
    query_prompt_text: str | None = None,
    query_prompt_suffix: str | None = None,
    document_normalizer: Callable[[str], str] | None = None,
    document_prompt_template: str | None = None,
    document_prompt_suffix: str | None = None,
    image_prompt_text: str | None = None,
    image_prompt_suffix: str | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
) -> encoder.CollectionEncoder:
  """Creates a paired Sound+Text+Image Qwen2.5-Omni encoder sharing one model.

  Args:
    model_path: Hugging Face model ID or local checkpoint directory.
    revision: Optional Hugging Face Git revision hash to pin when downloading.
      When `None`, defaults to `'main'`.
    device: Target device string (`'cuda'`, `'cpu'`, or `None` for auto).
    torch_dtype: Target dtype (`torch.bfloat16`, `'float32'`, or `None` for
      bfloat16 on accelerators and float32 on CPU).
    config: Shared per-model prompt, pooling, and length settings.
    query_prompt_text: Optional user instruction text added to `Sound` queries.
      When `None`, only the audio placeholder and `query_prompt_suffix` are
      sent.
    query_prompt_suffix: Optional override for `config.audio_prompt_suffix`.
      When `None`, `config.audio_prompt_suffix` is used.
    document_normalizer: Optional callable normalizing `Text` documents.
      When `None`, document strings are left unchanged.
    document_prompt_template: Optional template formatting `Text` documents
      (`{text}`, `{title}`, `{context}`). When `None`, raw text is encoded.
    document_prompt_suffix: Optional override for `config.text_prompt_suffix`.
      When `None`, `config.text_prompt_suffix` is used.
    image_prompt_text: Optional user instruction text added to `Image` inputs.
      When `None`, only the image placeholder and `image_prompt_suffix` are
      sent.
    image_prompt_suffix: Optional override for `config.image_prompt_suffix`.
      When `None`, `config.image_prompt_suffix` is used.
    model_kwargs: Extra keyword arguments forwarded to `from_pretrained`.
      When `None`, no extra keyword arguments are forwarded.

  Returns:
    An `encoder.CollectionEncoder` dispatching `types.Sound`, `types.Text`, and
    `types.Image` to encoders backed by one shared thinker model instance.
  """
  shared_loader = _QwenOmniModelLoader(
      model_path=model_path,
      revision=revision,
      device=device,
      torch_dtype=torch_dtype,
      model_kwargs=model_kwargs,
  )
  sound_encoder = QwenOmniSoundEncoder(
      config=config,
      prompt_text=query_prompt_text,
      prompt_suffix=query_prompt_suffix,
      loader=shared_loader,
  )
  text_encoder = QwenOmniTextEncoder(
      config=config,
      normalizer=document_normalizer,
      prompt_template=document_prompt_template,
      prompt_suffix=document_prompt_suffix,
      loader=shared_loader,
  )
  image_encoder = QwenOmniImageEncoder(
      config=config,
      prompt_text=image_prompt_text,
      prompt_suffix=image_prompt_suffix,
      loader=shared_loader,
  )
  return encoder.CollectionEncoder({
      types.Sound: sound_encoder,
      types.Text: text_encoder,
      types.Image: image_encoder,
  })
