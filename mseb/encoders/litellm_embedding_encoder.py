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

"""Encoder using the LiteLLM Embedding API."""

import base64
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import io
import os
import threading
import time
from typing import Any

from absl import flags
from absl import logging
import litellm
from mseb import encoder
from mseb import tasks
from mseb import types
from mseb.encoders import converter
from mseb.encoders import prompt as prompt_lib
from mseb.encoders import text_encoder_with_prompt as prompt_encoder
import numpy as np
from scipy.io import wavfile

LITELLM_EMBEDDING_API_KEY = flags.DEFINE_string(
    'litellm_embedding_api_key',
    '',
    'API key for LiteLLM Embedding API (for Bedrock, defaults to'
    ' AWS_BEARER_TOKEN_BEDROCK when unset).',
)

LITELLM_EMBEDDING_MODEL_NAME = flags.DEFINE_string(
    'litellm_embedding_model_name',
    'bedrock/amazon.nova-2-multimodal-embeddings-v1:0',
    'Name of the LiteLLM Embedding API model.',
)

LITELLM_EMBEDDING_DIM = flags.DEFINE_integer(
    'litellm_embedding_dim',
    None,
    'Optional output embedding dimension override (e.g. 1024 or 3072).',
)

LITELLM_EMBEDDING_PURPOSE = flags.DEFINE_string(
    'litellm_embedding_purpose',
    None,
    'Optional embeddingPurpose override (e.g. GENERIC_RETRIEVAL,'
    ' GENERIC_INDEX, CLASSIFICATION, CLUSTERING).',
)

LITELLM_DOCUMENT_EMBEDDING_PURPOSE = flags.DEFINE_string(
    'litellm_document_embedding_purpose',
    None,
    'Optional embeddingPurpose override for document/text encoder in paired'
    ' encoders (defaults to GENERIC_INDEX for Nova pairs).',
)

LITELLM_AWS_REGION_NAME = flags.DEFINE_string(
    'litellm_aws_region_name',
    None,
    'Optional AWS region override for Bedrock embedding models.',
)

LITELLM_MAX_AUDIO_LENGTH_SEC = flags.DEFINE_float(
    'litellm_max_audio_length_sec',
    None,
    'Maximum audio length in seconds per API call before chunking and pooling.',
)

LITELLM_FAIL_ON_ERROR = flags.DEFINE_bool(
    'litellm_fail_on_error',
    False,
    'If true, raise RuntimeError when an embedding call fails after retries'
    ' instead of returning an all-zero vector.',
)


_RESERVED_EXTRA_PARAM_KEYS = frozenset({
    'model',
    'input',
    'api_key',
})


def _validate_extra_params(extra_params: Mapping[str, Any] | None) -> None:
  """Rejects reserved keys in `extra_params` before calling LiteLLM."""
  if not extra_params:
    return
  reserved = sorted(_RESERVED_EXTRA_PARAM_KEYS.intersection(extra_params))
  if reserved:
    raise ValueError(
        f'extra_params cannot override reserved key(s): {", ".join(reserved)}.'
    )


def _is_bedrock_model(
    model_name: str, extra_params: Mapping[str, Any] | None = None
) -> bool:
  """Returns whether LiteLLM routes `model_name` through Amazon Bedrock."""
  custom_provider = (
      extra_params.get('custom_llm_provider') if extra_params else None
  )
  if isinstance(custom_provider, str) and custom_provider:
    return custom_provider == 'bedrock'
  return (
      model_name.startswith('bedrock/')
      or model_name in getattr(litellm, 'bedrock_embedding_models', ())
      or model_name in getattr(litellm, 'bedrock_models', ())
  )


def is_aws_model(
    model_name: str, extra_params: Mapping[str, Any] | None = None
) -> bool:
  """Returns whether LiteLLM routes `model_name` through Bedrock/SageMaker."""
  custom_provider = (
      extra_params.get('custom_llm_provider') if extra_params else None
  )
  if isinstance(custom_provider, str) and custom_provider:
    return custom_provider in ('bedrock', 'sagemaker')
  return _is_bedrock_model(model_name, extra_params) or model_name.startswith(
      'sagemaker/'
  )


@dataclasses.dataclass(frozen=True)
class CallStats:
  """Aggregated call statistics for LiteLLM embedding requests.

  Attributes:
    total_calls: Total number of `litellm.embedding` request groups attempted.
    retried_calls: Total number of retry attempts scheduled after failures.
    failed_calls: Number of calls that exhausted all retries without success.
    failed_items: Number of input items that failed embedding generation.
    chunked_items: Number of audio items split into multiple chunks.
  """

  total_calls: int = 0
  retried_calls: int = 0
  failed_calls: int = 0
  failed_items: int = 0
  chunked_items: int = 0


class _CallStatsTracker:
  """Thread-safe tracker for LiteLLM embedding call counts and failures."""

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self._total_calls = 0
    self._retried_calls = 0
    self._failed_calls = 0
    self._failed_items = 0
    self._chunked_items = 0

  def __getstate__(self) -> dict[str, Any]:
    with self._lock:
      state = self.__dict__.copy()
    state['_lock'] = None
    return state

  def __setstate__(self, state: dict[str, Any]) -> None:
    self.__dict__.update(state)
    self._lock = threading.Lock()

  def record_call(self) -> None:
    with self._lock:
      self._total_calls += 1

  def record_retry(self) -> None:
    with self._lock:
      self._retried_calls += 1

  def record_failed_call(self) -> CallStats:
    with self._lock:
      self._failed_calls += 1
      return self._snapshot_unlocked()

  def record_failed_item(self) -> CallStats:
    with self._lock:
      self._failed_items += 1
      return self._snapshot_unlocked()

  def record_chunked_item(self) -> None:
    with self._lock:
      self._chunked_items += 1

  def _snapshot_unlocked(self) -> CallStats:
    return CallStats(
        total_calls=self._total_calls,
        retried_calls=self._retried_calls,
        failed_calls=self._failed_calls,
        failed_items=self._failed_items,
        chunked_items=self._chunked_items,
    )

  def snapshot(self) -> CallStats:
    with self._lock:
      return self._snapshot_unlocked()

  def reset(self) -> None:
    with self._lock:
      self._total_calls = 0
      self._retried_calls = 0
      self._failed_calls = 0
      self._failed_items = 0
      self._chunked_items = 0


def _collect_call_stats(
    enc: encoder.MultiModalEncoder, seen_ids: set[int]
) -> CallStats:
  """Recursively aggregates `CallStats`, counting each encoder instance once."""
  enc_id = id(enc)
  if enc_id in seen_ids:
    return CallStats()
  seen_ids.add(enc_id)
  if isinstance(enc, LiteLLMEmbeddingEncoder):
    return enc.stats
  sub_encoders: Sequence[encoder.MultiModalEncoder] = ()
  if isinstance(enc, (encoder.CascadeEncoder, encoder.CollectionEncoder)):
    sub_encoders = enc.sub_encoders
  totals = [_collect_call_stats(sub, seen_ids) for sub in sub_encoders]
  return CallStats(
      total_calls=sum(stat.total_calls for stat in totals),
      retried_calls=sum(stat.retried_calls for stat in totals),
      failed_calls=sum(stat.failed_calls for stat in totals),
      failed_items=sum(stat.failed_items for stat in totals),
      chunked_items=sum(stat.chunked_items for stat in totals),
  )


def get_call_stats(enc: encoder.MultiModalEncoder) -> CallStats:
  """Aggregates `CallStats` across single, cascade, or collection encoders."""
  return _collect_call_stats(enc, set())


def _encode_wav_array(sample_rate: int, data: np.ndarray) -> bytes:
  with io.BytesIO() as out_f:
    wavfile.write(out_f, sample_rate, data)
    return out_f.getvalue()


def _pad_samples_with_silence(
    data: np.ndarray, target_samples: int
) -> np.ndarray:
  pad_length = target_samples - data.shape[0]
  if pad_length <= 0:
    return data
  # For 8-bit PCM, silence is 128. For 16-bit/32-bit/float, it is 0.
  silence_val = 128 if data.dtype == np.uint8 else 0
  pad_shape = (pad_length,) + data.shape[1:]
  padding = np.full(pad_shape, silence_val, dtype=data.dtype)
  return np.concatenate([data, padding], axis=0)


def _split_and_pad_wav_bytes(
    wav_bytes: bytes,
    min_length_sec: float | None = None,
    max_length_sec: float | None = None,
) -> tuple[list[bytes], list[float]]:
  """Splits WAV bytes over `max_length_sec` and pads under `min_length_sec`.

  Args:
    wav_bytes: Input WAV bytes.
    min_length_sec: Optional minimum chunk duration in seconds (silence-padded).
    max_length_sec: Optional maximum chunk duration in seconds before splitting.

  Returns:
    A tuple `(chunk_wav_bytes, chunk_weights)` where `chunk_weights` holds each
    chunk's unpadded sample count for duration-weighted pooling.
  """
  if min_length_sec is None and max_length_sec is None:
    return [wav_bytes], [1.0]
  if min_length_sec is not None and min_length_sec < 0:
    raise ValueError(
        f'min_audio_length_sec must be non-negative, got {min_length_sec}.'
    )
  if max_length_sec is not None and max_length_sec <= 0:
    raise ValueError(
        f'max_audio_length_sec must be positive, got {max_length_sec}.'
    )
  if (
      min_length_sec is not None
      and max_length_sec is not None
      and min_length_sec > max_length_sec
  ):
    raise ValueError(
        f'min_audio_length_sec ({min_length_sec}) cannot exceed'
        f' max_audio_length_sec ({max_length_sec}).'
    )

  sample_rate, data = wavfile.read(io.BytesIO(wav_bytes))
  num_samples = data.shape[0]
  min_samples = (
      max(1, int(min_length_sec * sample_rate))
      if min_length_sec is not None and min_length_sec > 0
      else 0
  )
  max_samples = (
      int(max_length_sec * sample_rate)
      if max_length_sec is not None
      else None
  )
  if max_samples is not None and max_samples <= 0:
    raise ValueError(
        f'max_audio_length_sec ({max_length_sec}) produced 0 samples at'
        f' sample_rate={sample_rate}.'
    )

  # Fast path: single chunk that needs neither splitting nor padding.
  if (max_samples is None or num_samples <= max_samples) and (
      num_samples >= min_samples and num_samples > 0
  ):
    return [wav_bytes], [float(num_samples)]

  if num_samples == 0:
    padded = _pad_samples_with_silence(data, max(1, min_samples))
    return [_encode_wav_array(sample_rate, padded)], [1.0]

  raw_chunks: list[np.ndarray] = []
  if max_samples is None or num_samples <= max_samples:
    raw_chunks.append(data)
  else:
    for start in range(0, num_samples, max_samples):
      raw_chunks.append(data[start : start + max_samples])

  chunk_bytes_list: list[bytes] = []
  weights: list[float] = []
  for chunk in raw_chunks:
    weights.append(float(max(chunk.shape[0], 1)))
    if chunk.shape[0] < min_samples:
      chunk = _pad_samples_with_silence(chunk, min_samples)
    chunk_bytes_list.append(_encode_wav_array(sample_rate, chunk))
  return chunk_bytes_list, weights


def _call_litellm_single_embedding(
    input_item: str,
    *,
    model_name: str,
    api_key: str | None,
    max_try: int,
    wait_time: float,
    dimensions: int | None,
    aws_region_name: str | None,
    embedding_purpose: str | None,
    extra_params: Mapping[str, Any] | None,
    stats_tracker: _CallStatsTracker | None,
) -> np.ndarray | None:
  """Calls `litellm.embedding` for a single input item with retries."""
  _validate_extra_params(extra_params)
  call_kwargs: dict[str, Any] = {}
  if extra_params:
    call_kwargs.update(extra_params)
  if dimensions is not None:
    call_kwargs['dimensions'] = dimensions
  if aws_region_name:
    call_kwargs['aws_region_name'] = aws_region_name
  if embedding_purpose:
    call_kwargs['embeddingPurpose'] = embedding_purpose

  if stats_tracker is not None:
    stats_tracker.record_call()

  embedding_vec: np.ndarray | None = None
  for n_try in range(max_try):
    try:
      response = litellm.embedding(
          model=model_name,
          input=[input_item],
          api_key=api_key or None,
          **call_kwargs,
      )
      if response is None or not response.data:
        raise ValueError('Empty embedding response from LiteLLM.')
      first_item = response.data[0]
      raw_vec = (
          first_item['embedding']
          if isinstance(first_item, Mapping)
          else first_item.embedding
      )
      if raw_vec is None:
        raise ValueError('Missing embedding vector in LiteLLM response.')
      vec = np.asarray(raw_vec, dtype=np.float32)
      if vec.ndim != 1 or vec.size == 0:
        raise ValueError(
            f'Expected non-empty 1D embedding vector, got shape {vec.shape}.'
        )
      embedding_vec = vec
      break
    # Retry transient provider, HTTP, and SDK errors from litellm.embedding.
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.warning(
          'Failed to get embedding on attempt %d/%d: %s',
          n_try + 1,
          max_try,
          e,
      )
      if n_try + 1 < max_try:
        if stats_tracker is not None:
          stats_tracker.record_retry()
        if wait_time > 0:
          time.sleep(wait_time * (1.5 ** (n_try + 1)))

  if embedding_vec is None:
    if stats_tracker is not None:
      snap = stats_tracker.record_failed_call()
      logging.error(
          'Failed to get embedding after %d attempts (failed_calls=%d,'
          ' total_calls=%d).',
          max_try,
          snap.failed_calls,
          snap.total_calls,
      )
    else:
      logging.error('Failed to get embedding after %d attempts.', max_try)
    return None

  return embedding_vec


class LiteLLMEmbeddingEncoder(prompt_encoder.TextEncoderWithPrompt):
  """Encode texts and sounds using the LiteLLM Embedding API."""

  def __init__(
      self,
      model_name: str,
      api_key: str = '',
      normalizer: Callable[[str], str] | None = None,
      prompt: prompt_lib.Prompt = prompt_lib.DefaultPrompt(),
      max_num_retry: int = 1,
      wait_time: float = 1.0,
      min_audio_length_sec: float | None = None,
      max_audio_length_sec: float | None = None,
      embedding_dim: int | None = None,
      dimensions: int | None = None,
      aws_region_name: str | None = None,
      embedding_purpose: str | None = None,
      task_embedding_purposes: Mapping[str, str] | None = None,
      default_embedding_purpose: str | None = None,
      extra_params: Mapping[str, Any] | None = None,
      normalize_pooled_audio: bool = True,
      fail_on_error: bool = False,
  ):
    """Initializes the LiteLLM Embedding encoder.

    Args:
      model_name: Name of the LiteLLM Embedding model.
      api_key: API key for the LiteLLM Embedding server. For `bedrock/` models,
        falls back to `AWS_BEARER_TOKEN_BEDROCK` in `_setup()` when unset.
      normalizer: Optional text normalization function applied before encoding.
      prompt: Prompt object defining the text prompt format. Ignored when
        encoding audio so audio is always sent alone as a single modality.
      max_num_retry: Maximum number of attempts per API call.
      wait_time: Base wait time in seconds between retry attempts.
      min_audio_length_sec: Minimum audio length in seconds (silence-padded).
      max_audio_length_sec: Maximum audio length in seconds per API call before
        splitting into chunks and duration-weighted mean pooling.
      embedding_dim: Local output embedding dimension (used to size fallback
        zero vectors when `litellm.get_model_info` lacks
        `output_vector_size`). Defaults to `dimensions` if set, otherwise
        inferred via `litellm.get_model_info`.
      dimensions: Optional explicit `dimensions` parameter forwarded to
        `litellm.embedding` (for models that support output dimension
        overrides).
      aws_region_name: Optional AWS region for Bedrock models (falls back to
        `AWS_REGION_NAME` or `AWS_REGION` env vars).
      embedding_purpose: Optional fixed `embeddingPurpose` forwarded to the API
        (overrides `task_embedding_purposes` when set).
      task_embedding_purposes: Optional mapping from MSEB task subtype, class
        name, or task name to `embeddingPurpose`.
      default_embedding_purpose: Fallback `embeddingPurpose` when
        `embedding_purpose` is unset and no task match is found.
      extra_params: Additional keyword arguments forwarded to
        `litellm.embedding`.
      normalize_pooled_audio: Whether to L2-normalize pooled multi-chunk audio
        embeddings so dot-product search remains scale-consistent.
      fail_on_error: If `True`, raise `RuntimeError` when an item fails after
        all retries instead of returning an all-zero vector.
    """
    super().__init__(normalizer, prompt=prompt)
    if max_num_retry <= 0:
      raise ValueError(f'max_num_retry must be positive, got {max_num_retry}.')
    _validate_extra_params(extra_params)
    self._api_key = api_key or None
    self._model_name = model_name
    self._max_try = max_num_retry
    self._wait_time = wait_time
    self._min_audio_length_sec = min_audio_length_sec
    self._max_audio_length_sec = max_audio_length_sec
    self._explicit_dimensions = dimensions
    self._aws_region_name = aws_region_name
    self._embedding_purpose = embedding_purpose or None
    self._task_embedding_purposes = (
        dict(task_embedding_purposes) if task_embedding_purposes else None
    )
    self._default_embedding_purpose = default_embedding_purpose or None
    self._extra_params = dict(extra_params) if extra_params else None
    self._normalize_pooled_audio = normalize_pooled_audio
    self._fail_on_error = fail_on_error
    self._stats_tracker = _CallStatsTracker()
    self._thread_local = threading.local()
    self._resolved_api_key: str | None = None
    self._resolved_region: str | None = None

    if (
        embedding_dim is not None
        and dimensions is not None
        and embedding_dim != dimensions
    ):
      raise ValueError(
          f'embedding_dim ({embedding_dim}) must match dimensions'
          f' ({dimensions}) when both are set.'
      )
    resolved_dim = embedding_dim if embedding_dim is not None else dimensions
    if resolved_dim is not None:
      if resolved_dim <= 0:
        raise ValueError(
            f'embedding_dim/dimensions must be positive, got {resolved_dim}.'
        )
      self.embedding_dim: int = resolved_dim
    else:
      model_info = litellm.get_model_info(model=self._model_name)
      output_vector_size = model_info.get('output_vector_size')
      if output_vector_size is not None:
        self.embedding_dim = int(output_vector_size)
      else:
        raise ValueError(
            f'Model {model_name} does not have output_vector_size.'
        )

  def __getstate__(self) -> dict[str, Any]:
    state = self.__dict__.copy()
    state['_thread_local'] = None
    state['_resolved_api_key'] = None
    state['_resolved_region'] = None
    state['prompt_encode_fn'] = None
    state['_is_setup'] = False
    return state

  def __setstate__(self, state: dict[str, Any]) -> None:
    self.__dict__.update(state)
    self._thread_local = threading.local()

  def _resolve_prompt(
      self, task_name: str | None = None
  ) -> prompt_lib.Prompt:
    batch_task_names = getattr(self._thread_local, 'batch_task_names', None)
    if batch_task_names is None:
      batch_task_names = []
      self._thread_local.batch_task_names = batch_task_names
    batch_task_names.append(task_name)
    return super()._resolve_prompt(task_name)

  @property
  def stats(self) -> CallStats:
    """Returns thread-safe call and failure counts for this encoder."""
    return self._stats_tracker.snapshot()

  def reset_stats(self) -> None:
    """Resets recorded call and failure counters."""
    self._stats_tracker.reset()

  def _resolve_credentials_and_region(self) -> tuple[str | None, str | None]:
    resolved_api_key = self._api_key
    if resolved_api_key is None and _is_bedrock_model(
        self._model_name, self._extra_params
    ):
      resolved_api_key = os.environ.get('AWS_BEARER_TOKEN_BEDROCK') or None

    resolved_region = self._aws_region_name or None
    if resolved_region is None and is_aws_model(
        self._model_name, self._extra_params
    ):
      resolved_region = (
          os.environ.get('AWS_REGION_NAME')
          or os.environ.get('AWS_REGION')
          or None
      )
    return resolved_api_key, resolved_region

  @staticmethod
  def _lookup_task_cls_and_metadata(
      task_name: str,
  ) -> tuple[type[Any] | None, Any]:
    try:
      task_cls = tasks.get_task_by_name(task_name)
      return task_cls, getattr(task_cls, 'metadata', None)
    except ValueError:
      logging.warning(
          'Unknown task %r when resolving embeddingPurpose; falling back to'
          ' default.',
          task_name,
      )
      return None, None

  def _resolve_embedding_purpose(
      self, task_name: str | None = None
  ) -> str | None:
    """Resolves `embeddingPurpose` from explicit config, active task, or default."""
    if self._embedding_purpose:
      return self._embedding_purpose
    if not self._task_embedding_purposes:
      return self._default_embedding_purpose

    task_cls = None
    metadata = None
    if task_name:
      if (
          self._current_task is not None
          and getattr(
              getattr(self._current_task, 'metadata', None), 'name', None
          )
          == task_name
      ):
        task_cls = type(self._current_task)
        metadata = getattr(self._current_task, 'metadata', None)
      else:
        task_cls, metadata = self._lookup_task_cls_and_metadata(task_name)
    elif self._current_task is not None:
      task_cls = type(self._current_task)
      metadata = getattr(self._current_task, 'metadata', None)
    elif flags.FLAGS.is_parsed() and 'task' in flags.FLAGS:
      flag_task_value = flags.FLAGS['task'].value
      flag_task_name: str | None = None
      if isinstance(flag_task_value, str):
        flag_task_name = flag_task_value or None
      elif (
          isinstance(flag_task_value, Sequence)
          and len(flag_task_value) == 1
          and isinstance(flag_task_value[0], str)
      ):
        flag_task_name = flag_task_value[0] or None
      if flag_task_name:
        task_cls, metadata = self._lookup_task_cls_and_metadata(flag_task_name)

    candidate_keys: list[str] = []
    if task_name:
      candidate_keys.append(task_name)
    if metadata is not None:
      if isinstance(getattr(metadata, 'name', None), str):
        candidate_keys.append(metadata.name)
      if isinstance(getattr(metadata, 'type', None), str):
        candidate_keys.append(metadata.type)
    if task_cls is not None:
      candidate_keys.extend(cls.__name__ for cls in task_cls.__mro__)
    if metadata is not None:
      subtypes = getattr(metadata, 'task_subtypes', None)
      if isinstance(subtypes, Sequence) and not isinstance(subtypes, str):
        candidate_keys.extend(s for s in subtypes if isinstance(s, str))
      if isinstance(getattr(metadata, 'category', None), str):
        candidate_keys.append(metadata.category)

    for key in candidate_keys:
      if key in self._task_embedding_purposes:
        return self._task_embedding_purposes[key]
    return self._default_embedding_purpose

  def _encode_prompts(
      self, prompts: Sequence[tuple[str, bytes | None]]
  ) -> np.ndarray:
    recorded = getattr(self._thread_local, 'batch_task_names', None)
    if prompts and recorded and len(recorded) >= len(prompts):
      task_names = list(recorded[-len(prompts) :])
    else:
      task_names = [None] * len(prompts)
    if recorded is not None:
      recorded.clear()

    if not prompts:
      return np.empty((0, self.embedding_dim), dtype=np.float32)

    return np.array(
        [
            LiteLLMEmbeddingEncoder.get_embedding(
                prompt,
                model_name=self._model_name,
                api_key=self._resolved_api_key or '',
                embedding_dim=self.embedding_dim,
                dimensions=self._explicit_dimensions,
                max_try=self._max_try,
                wait_time=self._wait_time,
                min_audio_length_sec=self._min_audio_length_sec,
                max_audio_length_sec=self._max_audio_length_sec,
                aws_region_name=self._resolved_region,
                embedding_purpose=self._resolve_embedding_purpose(task_name),
                extra_params=self._extra_params,
                normalize_pooled_audio=self._normalize_pooled_audio,
                fail_on_error=self._fail_on_error,
                stats_tracker=self._stats_tracker,
            )
            for prompt, task_name in zip(prompts, task_names, strict=True)
        ],
        dtype=np.float32,
    )

  def _setup(self):
    self._resolved_api_key, self._resolved_region = (
        self._resolve_credentials_and_region()
    )
    self.prompt_encode_fn = self._encode_prompts

  @staticmethod
  def get_embedding(
      request_prompt: tuple[str, bytes | None],
      *,
      model_name: str,
      api_key: str,
      embedding_dim: int,
      max_try: int,
      wait_time: float,
      min_audio_length_sec: float | None,
      max_audio_length_sec: float | None = None,
      dimensions: int | None = None,
      aws_region_name: str | None = None,
      embedding_purpose: str | None = None,
      extra_params: Mapping[str, Any] | None = None,
      normalize_pooled_audio: bool = True,
      fail_on_error: bool = False,
      stats_tracker: _CallStatsTracker | None = None,
  ) -> np.ndarray:
    """Returns the embedding vector for a single text or audio prompt."""
    if request_prompt[1] is not None:
      # Send audio alone: LiteLLM's embedding `input` list is a batch of
      # separate items, so prepending `request_prompt[0]` would issue a separate
      # text embedding request and return the prompt's vector in `data[0]`.
      chunk_wavs, weights = _split_and_pad_wav_bytes(
          request_prompt[1],
          min_length_sec=min_audio_length_sec,
          max_length_sec=max_audio_length_sec,
      )
      if len(chunk_wavs) > 1 and stats_tracker is not None:
        stats_tracker.record_chunked_item()

      valid_embeddings: list[np.ndarray] = []
      valid_weights: list[float] = []
      for chunk_bytes, weight in zip(chunk_wavs, weights, strict=True):
        audio_b64 = base64.b64encode(chunk_bytes).decode('utf-8')
        audio_uri = f'data:audio/wav;base64,{audio_b64}'
        vec = _call_litellm_single_embedding(
            audio_uri,
            model_name=model_name,
            api_key=api_key or None,
            max_try=max_try,
            wait_time=wait_time,
            dimensions=dimensions,
            aws_region_name=aws_region_name,
            embedding_purpose=embedding_purpose,
            extra_params=extra_params,
            stats_tracker=stats_tracker,
        )
        if vec is None:
          if fail_on_error:
            if stats_tracker is not None:
              snap = stats_tracker.record_failed_item()
              logging.error(
                  'Audio chunk failed for item (failed_items=%d).',
                  snap.failed_items,
              )
            raise RuntimeError(
                f'Failed to get audio embedding from {model_name} after'
                f' {max_try} retries.'
            )
        else:
          valid_embeddings.append(vec)
          valid_weights.append(weight)

      if not valid_embeddings:
        if stats_tracker is not None:
          snap = stats_tracker.record_failed_item()
          logging.error(
              'All %d audio chunk(s) failed for item (failed_items=%d).',
              len(chunk_wavs),
              snap.failed_items,
          )
        return np.zeros(embedding_dim, dtype=np.float32)

      if len(valid_embeddings) == 1:
        return valid_embeddings[0]

      stacked = np.stack(valid_embeddings, axis=0)
      pooled = np.average(stacked, axis=0, weights=valid_weights).astype(
          np.float32
      )
      if normalize_pooled_audio:
        norm = float(np.linalg.norm(pooled))
        if norm > 0.0:
          pooled = (pooled / norm).astype(np.float32)
      return pooled

    # Text-only request.
    text_input = request_prompt[0] if request_prompt[0] else ' '
    text_extra_params = extra_params
    if (
        _is_bedrock_model(model_name, extra_params)
        and 'nova' in model_name.lower()
        and (not extra_params or 'text' not in extra_params)
    ):
      # Explicitly mark literal text so Nova does not interpret s3:// or data:
      # prefixes as S3 object fetches or inline media URLs.
      text_extra_params = dict(extra_params) if extra_params else {}
      text_extra_params['text'] = {
          'value': text_input,
          'truncationMode': 'END',
      }
    vec = _call_litellm_single_embedding(
        text_input,
        model_name=model_name,
        api_key=api_key or None,
        max_try=max_try,
        wait_time=wait_time,
        dimensions=dimensions,
        aws_region_name=aws_region_name,
        embedding_purpose=embedding_purpose,
        extra_params=text_extra_params,
        stats_tracker=stats_tracker,
    )
    if vec is None:
      if stats_tracker is not None:
        snap = stats_tracker.record_failed_item()
        logging.error(
            'Text embedding failed for item (failed_items=%d).',
            snap.failed_items,
        )
      if fail_on_error:
        raise RuntimeError(
            f'Failed to get text embedding from {model_name} after'
            f' {max_try} retries.'
        )
      return np.zeros(embedding_dim, dtype=np.float32)
    return vec


def LiteLLMEmbeddingOrLiteLLMEmbeddingEncoder(  # pylint: disable=invalid-name
    model_name: str,
    api_key: str = '',
    normalizer_for_sound: Callable[[str], str] | None = None,
    prompt_for_sound: prompt_lib.Prompt = prompt_lib.DefaultPrompt(''),
    normalizer_for_text: Callable[[str], str] | None = None,
    prompt_for_text: prompt_lib.Prompt = prompt_lib.DefaultPrompt(),
    min_audio_length_sec: float | None = None,
    max_audio_length_sec: float | None = None,
    embedding_dim: int | None = None,
    dimensions: int | None = None,
    aws_region_name: str | None = None,
    sound_embedding_purpose: str | None = None,
    text_embedding_purpose: str | None = None,
    extra_params: Mapping[str, Any] | None = None,
    max_num_retry: int = 1,
    wait_time: float = 1.0,
    normalize_pooled_audio: bool = True,
    fail_on_error: bool = False,
) -> encoder.CollectionEncoder:
  """Pair Sound and Text encoder as for sound to text retrieval."""
  sound_encoder = LiteLLMEmbeddingEncoder(
      model_name=model_name,
      api_key=api_key,
      normalizer=normalizer_for_sound,
      prompt=prompt_for_sound,
      max_num_retry=max_num_retry,
      wait_time=wait_time,
      min_audio_length_sec=min_audio_length_sec,
      max_audio_length_sec=max_audio_length_sec,
      embedding_dim=embedding_dim,
      dimensions=dimensions,
      aws_region_name=aws_region_name,
      embedding_purpose=sound_embedding_purpose,
      extra_params=extra_params,
      normalize_pooled_audio=normalize_pooled_audio,
      fail_on_error=fail_on_error,
  )
  text_encoder = LiteLLMEmbeddingEncoder(
      model_name=model_name,
      api_key=api_key,
      normalizer=normalizer_for_text,
      prompt=prompt_for_text,
      max_num_retry=max_num_retry,
      wait_time=wait_time,
      embedding_dim=embedding_dim,
      dimensions=dimensions,
      aws_region_name=aws_region_name,
      embedding_purpose=text_embedding_purpose,
      extra_params=extra_params,
      fail_on_error=fail_on_error,
  )
  return encoder.CollectionEncoder(
      encoder_by_input_type={
          types.Sound: sound_encoder,
          types.Text: text_encoder,
      }
  )


def LiteLLMEmbeddingTranscriptTruthEncoder(  # pylint: disable=invalid-name
    model_name: str,
    api_key: str = '',
    normalizer: Callable[[str], str] | None = None,
    prompt: prompt_lib.Prompt = prompt_lib.DefaultPrompt(),
    embedding_dim: int | None = None,
    dimensions: int | None = None,
    aws_region_name: str | None = None,
    embedding_purpose: str | None = None,
    extra_params: Mapping[str, Any] | None = None,
    max_num_retry: int = 1,
    wait_time: float = 1.0,
    fail_on_error: bool = False,
) -> encoder.CascadeEncoder:
  """Cascaded transcript truth and LiteLLM API encoder.

  Args:
    model_name: Name of the LiteLLM Embedding model.
    api_key: API key for the LiteLLM Embedding server.
    normalizer: Optional text normalization function applied before encoding.
    prompt: Prompt object defining the text prompt format.
    embedding_dim: Optional local output/fallback embedding dimension.
    dimensions: Optional explicit API `dimensions` override forwarded to
      `litellm.embedding`.
    aws_region_name: Optional AWS region for Bedrock models.
    embedding_purpose: Optional fixed `embeddingPurpose` forwarded to the API.
    extra_params: Additional keyword arguments forwarded to `litellm.embedding`.
    max_num_retry: Maximum number of attempts per API call.
    wait_time: Base wait time in seconds between retry attempts.
    fail_on_error: If `True`, raise `RuntimeError` when an item fails after
      all retries instead of returning an all-zero vector.

  Returns:
    A cascaded transcript truth and LiteLLM embedding encoder.
  """
  return encoder.CascadeEncoder(
      encoders=[
          converter.SoundToTextWithTitleAndContextConverter(),
          LiteLLMEmbeddingEncoder(
              model_name=model_name,
              api_key=api_key,
              normalizer=normalizer,
              prompt=prompt,
              max_num_retry=max_num_retry,
              wait_time=wait_time,
              embedding_dim=embedding_dim,
              dimensions=dimensions,
              aws_region_name=aws_region_name,
              embedding_purpose=embedding_purpose,
              extra_params=extra_params,
              fail_on_error=fail_on_error,
          ),
      ]
  )


def LiteLLMEmbeddingTranscriptTruthOrLiteLLMEmbeddingEncoder(  # pylint: disable=invalid-name
    model_name: str,
    api_key: str = '',
    normalizer_for_sound: Callable[[str], str] | None = None,
    prompt_for_sound: prompt_lib.Prompt = prompt_lib.DefaultPrompt(),
    normalizer_for_text: Callable[[str], str] | None = None,
    prompt_for_text: prompt_lib.Prompt = prompt_lib.DefaultPrompt(),
    embedding_dim: int | None = None,
    dimensions: int | None = None,
    aws_region_name: str | None = None,
    sound_embedding_purpose: str | None = None,
    text_embedding_purpose: str | None = None,
    extra_params: Mapping[str, Any] | None = None,
    max_num_retry: int = 1,
    wait_time: float = 1.0,
    fail_on_error: bool = False,
) -> encoder.CollectionEncoder:
  """Pair Sound and Text encoder as for sound to text retrieval."""
  sound_encoder = LiteLLMEmbeddingTranscriptTruthEncoder(
      model_name=model_name,
      api_key=api_key,
      normalizer=normalizer_for_sound,
      prompt=prompt_for_sound,
      embedding_dim=embedding_dim,
      dimensions=dimensions,
      aws_region_name=aws_region_name,
      embedding_purpose=sound_embedding_purpose,
      extra_params=extra_params,
      max_num_retry=max_num_retry,
      wait_time=wait_time,
      fail_on_error=fail_on_error,
  )
  text_encoder = LiteLLMEmbeddingEncoder(
      model_name=model_name,
      api_key=api_key,
      normalizer=normalizer_for_text,
      prompt=prompt_for_text,
      embedding_dim=embedding_dim,
      dimensions=dimensions,
      aws_region_name=aws_region_name,
      embedding_purpose=text_embedding_purpose,
      extra_params=extra_params,
      max_num_retry=max_num_retry,
      wait_time=wait_time,
      fail_on_error=fail_on_error,
  )
  return encoder.CollectionEncoder(
      encoder_by_input_type={
          types.Sound: sound_encoder,
          types.Text: text_encoder,
      }
  )
