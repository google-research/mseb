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

"""Parakeet speech-to-text encoder backed by the NVIDIA NeMo toolkit."""

from collections.abc import Sequence
import functools
import inspect
import os
from typing import Any, override

from absl import logging
from mseb import encoder
from mseb import types
import numpy as np
import torch

_SAMPLE_RATE = 16000


def _import_nemo() -> tuple[Any, Any]:
  """Lazily imports NeMo ASR model and conformer encoder modules."""
  try:
    from nemo.collections.asr.models import asr_model  # pylint: disable=g-import-not-at-top
    from nemo.collections.asr.modules import conformer_encoder  # pylint: disable=g-import-not-at-top
  except ImportError as e:
    raise ImportError(
        'ParakeetSpeechToTextEncoder requires nemo_toolkit. Install it with'
        ' `pip install "mseb[nemo]"` or `pip install "nemo_toolkit[asr]"`.'
    ) from e
  return asr_model, conformer_encoder


# Compatibility shim for `nemo-toolkit` < 3.0.0 (such as v2.7.3).
#
# NVIDIA landed Unified FastConformer support (`parakeet-unified-en-0.6b`)
# after the 2.7.x branch forked; `nemo-toolkit` >= 3.0.0 natively supports its
# streaming encoder config fields (`att_chunk_context_size`,
# `conv_context_style='dcc'`, `att_context_style='chunked_limited_with_rc'`).
# On NeMo >= 3.0.0 this shim is a no-op.
_CONFORMER_ENCODER_TARGET = 'nemo.collections.asr.modules.ConformerEncoder'
_SUPPORTED_CONFORMER_ATT_CONTEXT_STYLES = frozenset(
    {'regular', 'chunked_limited'}
)


@functools.lru_cache(maxsize=4)
def _conformer_encoder_init_params(
    conformer_encoder_cls: Any,
) -> frozenset[str]:
  return frozenset(
      inspect.signature(conformer_encoder_cls.__init__).parameters
  ) - {'self'}


def _needs_nemo_config_sanitization(conformer_encoder_cls: Any) -> bool:
  """Returns True when installed NeMo lacks Unified FastConformer kwargs."""
  return 'att_chunk_context_size' not in _conformer_encoder_init_params(
      conformer_encoder_cls
  )


def _sanitize_nemo_config_for_offline(
    cfg: Any, conformer_encoder_cls: Any
) -> bool:
  """Strips post-2.7.3 streaming encoder fields unsupported by installed NeMo.

  Checkpoints such as `parakeet-unified-en-0.6b` include Unified FastConformer
  streaming parameters (`att_chunk_context_size`, `conv_context_style='dcc'`,
  `att_context_style='chunked_limited_with_rc'`) added after NeMo 2.7.3. In
  offline mode (`att_context_size: [-1, -1]`, `conv_context_size: None`), the
  architecture and weights match a standard full-context `ConformerEncoder` with
  `att_context_style='regular'`.

  Args:
    cfg: Unlocked model config returned by `ASRModel.restore_from(...,
      return_config=True)` or `ASRModel.from_pretrained(...,
      return_config=True)`.
    conformer_encoder_cls: The installed NeMo `ConformerEncoder` class.

  Returns:
    True if `cfg` was modified, False otherwise.
  """
  encoder_cfg = cfg.get('encoder') if hasattr(cfg, 'get') else None
  if encoder_cfg is None or not hasattr(encoder_cfg, 'get'):
    return False
  if encoder_cfg.get('_target_') != _CONFORMER_ENCODER_TARGET:
    return False
  if not _needs_nemo_config_sanitization(conformer_encoder_cls):
    return False

  init_params = _conformer_encoder_init_params(conformer_encoder_cls)
  modified = False
  unsupported_keys = [
      key
      for key in list(encoder_cfg.keys())
      if key != '_target_' and key not in init_params
  ]
  for key in unsupported_keys:
    logging.info(
        'Dropping unsupported ConformerEncoder config key %r for offline'
        ' inference.',
        key,
    )
    del encoder_cfg[key]
    modified = True

  att_style = encoder_cfg.get('att_context_style')
  if (
      att_style is not None
      and att_style not in _SUPPORTED_CONFORMER_ATT_CONTEXT_STYLES
  ):
    logging.info(
        'Replacing unsupported ConformerEncoder att_context_style=%r with'
        " 'regular' for offline inference.",
        att_style,
    )
    encoder_cfg['att_context_style'] = 'regular'
    modified = True

  return modified


def _restore_from_checkpoint(
    checkpoint: str,
    map_location: str,
    *,
    asr_model_cls: Any,
    conformer_encoder_cls: Any,
) -> Any:
  """Restores an `ASRModel` from a local `.nemo` archive."""
  if os.path.isfile(checkpoint) and _needs_nemo_config_sanitization(
      conformer_encoder_cls
  ):
    cfg = asr_model_cls.restore_from(checkpoint, return_config=True)
    if _sanitize_nemo_config_for_offline(cfg, conformer_encoder_cls):
      return asr_model_cls.restore_from(
          checkpoint, override_config_path=cfg, map_location=map_location
      )
  return asr_model_cls.restore_from(checkpoint, map_location=map_location)


def _load_from_pretrained(
    model_name: str,
    map_location: str,
    *,
    asr_model_cls: Any,
    conformer_encoder_cls: Any,
) -> Any:
  """Loads an `ASRModel` via `from_pretrained`, sanitizing on NeMo < 3.0.0."""
  if _needs_nemo_config_sanitization(conformer_encoder_cls):
    cfg = asr_model_cls.from_pretrained(model_name, return_config=True)
    if _sanitize_nemo_config_for_offline(cfg, conformer_encoder_cls):
      return asr_model_cls.from_pretrained(
          model_name, override_config_path=cfg, map_location=map_location
      )
  return asr_model_cls.from_pretrained(model_name, map_location=map_location)


class ParakeetSpeechToTextEncoder(encoder.MultiModalEncoder):
  """Represents speech by its transcription derived by a Parakeet model.

  The model is loaded through NeMo's `ASRModel`, so any Parakeet variant
  (TDT, CTC, RNNT) is supported. Word timestamps, when requested, are produced
  by NeMo's decoding (`transcribe(..., timestamps=True)`).
  """

  DEFAULT_MODEL_PATH = 'nvidia/parakeet-tdt-0.6b-v3'

  def __init__(
      self,
      model_path: str = DEFAULT_MODEL_PATH,
      device: str | None = None,
      word_timestamps: bool = False,
      batch_size: int = 8,
      long_form_attention: bool = False,
      att_context_size: Sequence[int] = (256, 256),
  ):
    """Initializes the Parakeet encoder.

    Args:
      model_path: One of (a) a local directory containing a single `.nemo`
        checkpoint, loaded with `restore_from`; (b) a local `.nemo` file; or (c)
        a pretrained model name such as `nvidia/parakeet-tdt-0.6b-v3` (loaded
        with `from_pretrained`, which requires network access).
      device: Device to run inference on, e.g. 'cuda' or 'cpu'. Defaults to
        'cuda' if available, otherwise 'cpu'.
      word_timestamps: If True, the output contains one embedding per word with
        its [start, end] timestamps in seconds. Otherwise a single
        utterance-level transcript is returned.
      batch_size: Batch size passed to NeMo's `transcribe`.
      long_form_attention: If True, switch the FastConformer encoder from full
        self-attention to local (Longformer-style) attention with
        `att_context_size` after loading, as recommended in the
        parakeet-tdt-0.6b-v3 model card for long-form audio: memory becomes
        linear in the input length and the encoder stays within the positional
        range seen in training. Weights are unchanged.
      att_context_size: [left, right] attention context in encoder frames (12.5
        frames/s for Parakeet) used when `long_form_attention` is set. The
        default +/-256 frames (about +/-20 seconds) follows the model card.
    """
    super().__init__()
    self._model_path = model_path
    self._device = device
    self._word_timestamps = word_timestamps
    self._batch_size = batch_size
    self._long_form_attention = long_form_attention
    self._att_context_size = list(att_context_size)
    self._model: Any = None

  def _find_single_nemo_file(self, local_dir: str) -> str:
    nemo_files = [f for f in os.listdir(local_dir) if f.endswith('.nemo')]
    if len(nemo_files) != 1:
      raise ValueError(
          f'Expected exactly one .nemo file in {self._model_path}, found'
          f' {nemo_files}.'
      )
    return os.path.join(local_dir, nemo_files[0])

  def _resolve_checkpoint(self) -> str | None:
    """Returns a local `.nemo` path, or None to use `from_pretrained`."""
    expanded = os.path.expanduser(self._model_path)
    if expanded.endswith('.nemo'):
      return expanded
    is_explicit_local_path = (
        os.path.isabs(expanded)
        or self._model_path in ('.', '..')
        or self._model_path.startswith(('./', '../', '~'))
        or self._model_path.endswith('/')
    )
    if not os.path.isdir(expanded) and not is_explicit_local_path:
      return None
    return self._find_single_nemo_file(expanded)

  @override
  def _setup(self):
    """Loads the NeMo ASR model."""
    asr_model, conformer_encoder = _import_nemo()
    device = self._device or ('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = self._resolve_checkpoint()
    logging.info(
        'Loading Parakeet model from %s on device %s',
        checkpoint or self._model_path,
        device,
    )
    if checkpoint is not None:
      self._model = _restore_from_checkpoint(
          checkpoint,
          map_location=device,
          asr_model_cls=asr_model.ASRModel,
          conformer_encoder_cls=conformer_encoder.ConformerEncoder,
      )
    else:
      self._model = _load_from_pretrained(
          self._model_path,
          map_location=device,
          asr_model_cls=asr_model.ASRModel,
          conformer_encoder_cls=conformer_encoder.ConformerEncoder,
      )
    if self._long_form_attention:
      logging.info(
          'Switching Parakeet encoder to local attention with context %s',
          self._att_context_size,
      )
      # See ASRModuleMixin.change_attention_model: swaps the encoder's
      # positional encoding and attention modules for their local-attention
      # counterparts (on the model's device) and copies the existing weights.
      self._model.change_attention_model(
          self_attention_model='rel_pos_local_attn',
          att_context_size=self._att_context_size,
      )
    self._model.eval()

  @override
  def _check_input_types(self, batch: Sequence[types.MultiModalObject]) -> None:
    if not all(isinstance(x, types.Sound) for x in batch):
      raise ValueError(
          'ParakeetSpeechToTextEncoder only supports a batch of all Sound'
          ' inputs.'
      )

  def _transcribe(self, waveforms: Sequence[np.ndarray]) -> list[Any]:
    """Runs NeMo transcription and returns one Hypothesis per waveform."""
    if self._model is None:
      raise RuntimeError('Encoder is not set up. Please call .setup() first.')
    with torch.inference_mode():
      hypotheses = self._model.transcribe(
          list(waveforms),
          batch_size=self._batch_size,
          return_hypotheses=True,
          # Timestamps switch NeMo to an alignment-preserving decode; only pay
          # for that when word-level output is requested.
          timestamps=self._word_timestamps,
          verbose=False,
      )
    # Some decoders return a (best, n_best) tuple.
    if isinstance(hypotheses, tuple):
      hypotheses = hypotheses[0]
    return list(hypotheses)

  @override
  def _encode(
      self,
      batch: Sequence[types.MultiModalObject],
  ) -> Sequence[types.SoundEmbedding]:
    """Encodes a batch of sounds into transcripts.

    Args:
      batch: A sequence of types.Sound objects to encode.

    Returns:
      One SoundEmbedding per input. With `word_timestamps=False`, `embedding`
      has shape [1] (the transcript) and `timestamps` is [[0, duration]]. With
      `word_timestamps=True`, `embedding` has shape [n_words] and `timestamps`
      has shape [n_words, 2], in seconds.

    Raises:
      RuntimeError: If `setup()` has not been called.
    """
    if self._model is None:
      raise RuntimeError('Encoder is not set up. Please call .setup() first.')
    if not batch:
      return []
    sounds: list[types.Sound] = []
    for example in batch:
      assert isinstance(example, types.Sound)
      sounds.append(
          encoder.resample_sound(
              example, target_sr=_SAMPLE_RATE, target_dtype=np.float32
          )
      )
    hypotheses = self._transcribe(
        [np.asarray(s.waveform, dtype=np.float32) for s in sounds]
    )

    outputs = []
    for sound, hypothesis in zip(sounds, hypotheses, strict=True):
      params = sound.context
      if self._word_timestamps:
        timestamp_info = hypothesis.timestamp
        if not isinstance(timestamp_info, dict):
          timestamp_info = {}
        words = timestamp_info.get('word', [])
        embeddings = np.array([w['word'] for w in words], dtype=object)
        timestamps = np.array(
            [[w['start'], w['end']] for w in words], dtype=float
        ).reshape(-1, 2)
      else:
        # Utterance-level: the transcript spans the whole input.
        embeddings = np.array([hypothesis.text or ''], dtype=object)
        timestamps = np.array(
            [[0.0, len(sound.waveform) / _SAMPLE_RATE]], dtype=float
        )
      outputs.append(
          types.SoundEmbedding(
              embedding=embeddings, timestamps=timestamps, context=params  # pyrefly: ignore[bad-argument-type]
          )
      )
    return outputs
