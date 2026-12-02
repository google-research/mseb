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

"""IBM Granite Speech encoder backed by Hugging Face Transformers."""

import collections
from collections.abc import Mapping, Sequence
import importlib
import importlib.machinery
import importlib.util
import itertools
import json
import math
import os
import re
import sys
import threading
import types as py_types
from typing import Any, override

from absl import logging
from mseb import encoder
from mseb import types
import numpy as np
import torch
import transformers
from transformers import audio_utils
from transformers.utils import hub as transformers_hub
from transformers.utils import import_utils

_SAMPLE_RATE = 16000
_MIN_AUDIO_SAMPLES = 1600  # 0.1s at 16 kHz for STFT + Conformer subsampling.
_CTC_MODEL_TYPE = 'granite_speech5_ctc'
# Matches PEFT LoRA weight keys, e.g.
# `base_model.model.<module>.lora_A.default.weight` or `<module>.lora_B.weight`.
_LORA_KEY_RE = re.compile(
    r'(?:base_model\.model\.)?(?P<module>.+)\.lora_(?P<ab>[AB])'
    r'(?:\.default)?\.weight'
)
# Backends provided by the pure-PyTorch shim below.
_SHIMMED_BACKENDS = frozenset({'torchaudio', 'speech'})
_GRANITE_FEATURE_EXTRACTION_MODULES = (
    'transformers.models.granite_speech.feature_extraction_granite_speech',
    'transformers.models.granite_speech5.feature_extraction_granite_speech5',
)
_TORCHAUDIO_SHIM_LOCK = threading.Lock()
_torchaudio_shim_applied = False


class _MelSpectrogram(torch.nn.Module):
  """Pure-PyTorch drop-in for `torchaudio.transforms.MelSpectrogram`.

  Only the arguments passed by the Granite Speech feature extractors are
  supported; everything else uses the torchaudio defaults (Hann window,
  centered reflect-padded STFT, power spectrum, HTK mel scale in Hz space, no
  filterbank normalization).
  """

  def __init__(
      self,
      sample_rate: int = _SAMPLE_RATE,
      n_fft: int = 400,
      win_length: int | None = None,
      hop_length: int | None = None,
      n_mels: int = 128,
  ):
    super().__init__()
    self.n_fft = n_fft
    self.win_length = n_fft if win_length is None else win_length
    self.hop_length = self.win_length // 2 if hop_length is None else hop_length
    self.register_buffer('window', torch.hann_window(self.win_length))
    fb = audio_utils.mel_filter_bank(
        num_frequency_bins=n_fft // 2 + 1,
        num_mel_filters=n_mels,
        min_frequency=0.0,
        max_frequency=float(sample_rate // 2),
        sampling_rate=sample_rate,
        norm=None,
        mel_scale='htk',
        triangularize_in_mel_space=False,
    )
    self.register_buffer('fb', torch.from_numpy(fb).to(torch.float32))

  def forward(self, waveform: torch.Tensor) -> torch.Tensor:
    shape = waveform.shape
    spec = torch.stft(
        waveform.reshape(-1, shape[-1]),
        n_fft=self.n_fft,
        hop_length=self.hop_length,
        win_length=self.win_length,
        window=self.window.to(device=waveform.device, dtype=waveform.dtype),
        center=True,
        pad_mode='reflect',
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    power_spec = spec.reshape(shape[:-1] + spec.shape[-2:]).abs().pow(2.0)
    fb = self.fb.to(dtype=power_spec.dtype, device=power_spec.device)
    return torch.matmul(power_spec.transpose(-1, -2), fb).transpose(-1, -2)


def _compute_deltas(
    specgram: torch.Tensor, win_length: int = 5
) -> torch.Tensor:
  """Pure-PyTorch drop-in for `torchaudio.functional.compute_deltas`."""
  if win_length < 3:
    raise ValueError(f'Expected win_length >= 3, got {win_length}.')
  shape = specgram.shape
  specgram = specgram.reshape(1, -1, shape[-1])
  n = (win_length - 1) // 2
  denom = n * (n + 1) * (2 * n + 1) / 3.0
  specgram = torch.nn.functional.pad(specgram, (n, n), mode='replicate')
  kernel = torch.arange(
      -n, n + 1, device=specgram.device, dtype=specgram.dtype
  ).repeat(specgram.shape[1], 1, 1)
  output = (
      torch.nn.functional.conv1d(specgram, kernel, groups=specgram.shape[1])
      / denom
  )
  return output.reshape(shape)


def _register_module(name: str, **attrs: Any) -> py_types.ModuleType:
  """Creates a module with `attrs` and registers it in `sys.modules`."""
  module = py_types.ModuleType(name)
  module.__spec__ = importlib.machinery.ModuleSpec(name, None)
  module.__dict__.update(attrs)
  sys.modules[name] = module
  return module


def _has_real_torchaudio() -> bool:
  """Returns True when real (non-shim) `torchaudio` is importable."""
  existing = sys.modules.get('torchaudio')
  if existing is not None:
    return not getattr(existing, '_mseb_shim', False)
  if 'torchaudio' in sys.modules:
    # Negative cache (`sys.modules['torchaudio'] = None`): treat as absent.
    return False
  return importlib.util.find_spec('torchaudio') is not None


def _clear_granite_missing_backends() -> None:
  """Clears missing-backend markers for Granite Speech objects only."""
  transformers_mods = [
      mod
      for mod_name, mod in list(sys.modules.items())
      if mod is not None and mod_name.startswith('transformers')
  ]
  if transformers not in transformers_mods:
    transformers_mods.append(transformers)
  for mod in transformers_mods:
    missing_map = mod.__dict__.get('_object_missing_backend')
    if not isinstance(missing_map, dict):
      continue
    objects_cache = mod.__dict__.get('_objects')
    for obj_name, backends in list(missing_map.items()):
      if 'GraniteSpeech' not in obj_name:
        continue
      remaining = [b for b in backends if b not in _SHIMMED_BACKENDS]
      if remaining:
        missing_map[obj_name] = remaining
        continue
      missing_map.pop(obj_name, None)
      if getattr(mod.__dict__.get(obj_name), 'is_dummy', False):
        mod.__dict__.pop(obj_name, None)
      if isinstance(objects_cache, dict) and getattr(
          objects_cache.get(obj_name), 'is_dummy', False
      ):
        objects_cache.pop(obj_name, None)


def _ensure_torchaudio_shim() -> None:
  """Registers a minimal pure-PyTorch `torchaudio` shim if absent.

  Leaves real `torchaudio` untouched when importable. Synchronized so concurrent
  `setup()` calls never observe a half-initialized shim.
  """
  global _torchaudio_shim_applied
  with _TORCHAUDIO_SHIM_LOCK:
    if _torchaudio_shim_applied or _has_real_torchaudio():
      return

    if sys.modules.get('torchaudio') is None:
      _register_module(
          'torchaudio',
          __version__='2.5.0',
          __file__=__file__,
          _mseb_shim=True,
          transforms=_register_module(
              'torchaudio.transforms', MelSpectrogram=_MelSpectrogram
          ),
          functional=_register_module(
              'torchaudio.functional', compute_deltas=_compute_deltas
          ),
      )

    if hasattr(import_utils, '_torchaudio_available'):
      setattr(import_utils, '_torchaudio_available', True)
    for fn_name in ('is_torchaudio_available', 'is_speech_available'):
      fn = getattr(import_utils, fn_name, None)
      if hasattr(fn, 'cache_clear'):
        fn.cache_clear()

    _clear_granite_missing_backends()

    for feat_mod_name in _GRANITE_FEATURE_EXTRACTION_MODULES:
      try:
        feat_mod = importlib.import_module(feat_mod_name)
      except ModuleNotFoundError:
        continue
      setattr(feat_mod, 'torchaudio', sys.modules['torchaudio'])
      parent_name, _, child_name = feat_mod_name.rpartition('.')
      if parent_name in sys.modules:
        setattr(sys.modules[parent_name], child_name, feat_mod)

    _torchaudio_shim_applied = True


class _LoRALinear(torch.nn.Module):
  """Inference-only LoRA wrapper matching `peft.tuners.lora.Linear` in eval."""

  def __init__(
      self,
      base_layer: torch.nn.Module,
      weight_a: torch.Tensor,
      weight_b: torch.Tensor,
      scaling: float,
  ):
    super().__init__()
    self.base_layer = base_layer
    device = base_layer.weight.device
    dtype = base_layer.weight.dtype
    self.register_buffer('weight_a', weight_a.to(device=device, dtype=dtype))
    self.register_buffer('weight_b', weight_b.to(device=device, dtype=dtype))
    self.scaling = scaling

  def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    result = self.base_layer(x, *args, **kwargs)
    lora_hidden = torch.nn.functional.linear(
        x.to(self.weight_a.dtype), self.weight_a
    )
    lora_out = torch.nn.functional.linear(lora_hidden, self.weight_b)
    return (result + lora_out * self.scaling).to(result.dtype)


def _resolve_lora_target(model: torch.nn.Module, module_path: str) -> str:
  """Returns the path of `module_path` in `model`, allowing a `model.` prefix."""
  candidates = [module_path]
  if not module_path.startswith('model.'):
    candidates.append(f'model.{module_path}')
  for candidate in candidates:
    try:
      model.get_submodule(candidate)
      return candidate
    except AttributeError:
      continue
  raise ValueError(
      f'Could not resolve LoRA target module {module_path!r} in model.'
  )


def _resolve_adapter_files(
    model_path: str,
    revision: str | None = None,
) -> tuple[str, str] | None:
  """Resolves local or Hub-cached LoRA adapter config and weights paths.

  Args:
    model_path: Local checkpoint directory or Hugging Face repo ID.
    revision: Optional Hugging Face Hub revision (branch, tag, or commit SHA).
      If `None`, uses the Hugging Face default revision.

  Returns:
    A `(config_path, weights_path)` tuple when both `adapter_config.json` and
    `adapter_model.safetensors` are present, or `None` when the checkpoint does
    not include a LoRA adapter (`adapter_config.json` is absent).

  Raises:
    RuntimeError: If `adapter_config.json` exists without a matching
      `adapter_model.safetensors` file.
  """
  if os.path.isdir(model_path):
    config_path = os.path.join(model_path, 'adapter_config.json')
    weights_path = os.path.join(model_path, 'adapter_model.safetensors')
    if not os.path.isfile(config_path):
      return None
    if not os.path.isfile(weights_path):
      raise RuntimeError(
          f'Found adapter_config.json in {model_path!r}, but'
          ' adapter_model.safetensors is missing.'
      )
    return config_path, weights_path

  hub_kwargs: dict[str, Any] = (
      {'revision': revision} if revision is not None else {}
  )
  config_path = transformers_hub.cached_file(
      model_path,
      'adapter_config.json',
      _raise_exceptions_for_missing_entries=False,
      _raise_exceptions_for_connection_errors=True,
      **hub_kwargs,
  )
  if not config_path:
    return None
  weights_path = transformers_hub.cached_file(
      model_path,
      'adapter_model.safetensors',
      _raise_exceptions_for_missing_entries=False,
      _raise_exceptions_for_connection_errors=True,
      **hub_kwargs,
  )
  if not weights_path:
    raise RuntimeError(
        f'Found adapter_config.json in {model_path!r}, but'
        ' adapter_model.safetensors is missing.'
    )
  return str(config_path), str(weights_path)


def _load_lora_weights(
    weights_path: str,
) -> Mapping[str, Mapping[str, torch.Tensor]]:
  """Loads safetensors LoRA weights grouped by target module path."""
  # Lazy import so safetensors stays optional when no LoRA adapter is attached.
  # pylint: disable=g-import-not-at-top
  from safetensors import torch as safetensors_torch
  # pylint: enable=g-import-not-at-top

  lora_weights: dict[str, dict[str, torch.Tensor]] = collections.defaultdict(
      dict
  )
  state_dict = safetensors_torch.load_file(weights_path, device='cpu')
  for key, tensor in state_dict.items():
    if match := _LORA_KEY_RE.fullmatch(key):
      lora_weights[match['module']][match['ab']] = tensor
  return lora_weights


def _apply_lora_adapter_in_place(
    model: torch.nn.Module,
    model_path: str,
    revision: str | None = None,
) -> None:
  """Attaches embedded LoRA weights from `model_path` if not loaded by PEFT."""
  if getattr(model, '_hf_peft_config_loaded', False):
    return
  requires_lora = bool(
      getattr(getattr(model, 'config', None), 'has_lora_adapter', False)
  )
  adapter_files = _resolve_adapter_files(model_path, revision=revision)
  if adapter_files is None:
    if requires_lora:
      raise RuntimeError(
          f'Checkpoint {model_path!r} sets has_lora_adapter=True, but neither'
          ' PEFT nor adapter_config.json / adapter_model.safetensors were'
          ' loaded.'
      )
    return

  config_path, weights_path = adapter_files
  with open(config_path, 'r', encoding='utf-8') as f:
    adapter_cfg = json.load(f)
  r = int(adapter_cfg['r'])
  if r <= 0:
    raise ValueError(
        f'Invalid LoRA rank r={r} in {config_path!r}; expected r > 0.'
    )
  lora_alpha = float(adapter_cfg.get('lora_alpha', r))
  rank_norm = math.sqrt(r) if adapter_cfg.get('use_rslora', False) else r
  scaling = lora_alpha / rank_norm

  wrapped_count = 0
  for module_path, weights in _load_lora_weights(weights_path).items():
    if 'A' not in weights or 'B' not in weights:
      logging.warning(
          'Skipping incomplete LoRA adapter weights for %s (found: %s).',
          module_path,
          sorted(weights.keys()),
      )
      continue
    target_path = _resolve_lora_target(model, module_path)
    parent_path, _, attr_name = target_path.rpartition('.')
    parent = model.get_submodule(parent_path)
    base_layer = getattr(parent, attr_name)
    setattr(
        parent,
        attr_name,
        _LoRALinear(base_layer, weights['A'], weights['B'], scaling=scaling),
    )
    wrapped_count += 1

  if requires_lora and wrapped_count == 0:
    raise RuntimeError(
        f'Checkpoint {model_path!r} sets has_lora_adapter=True, but 0 LoRA'
        ' layers were attached.'
    )
  logging.info(
      'Attached %d LoRA linear layers from %s (r=%d, alpha=%g).',
      wrapped_count,
      weights_path,
      r,
      lora_alpha,
  )


def _pad_to_min_length(waveform: np.ndarray) -> np.ndarray:
  """Right-pads `waveform` with zeros to at least `_MIN_AUDIO_SAMPLES`."""
  if waveform.shape[0] >= _MIN_AUDIO_SAMPLES:
    return waveform
  return np.pad(waveform, (0, _MIN_AUDIO_SAMPLES - waveform.shape[0]))


class GraniteSpeechEncoder(encoder.MultiModalEncoder):
  """Speech-to-text encoder for IBM Granite Speech CTC and Speech-LLM models.

  The architecture is chosen from the checkpoint's `config.model_type`:
  `granite_speech5_ctc` checkpoints are decoded with batched greedy CTC; all
  other checkpoints are treated as Speech-LLMs and decoded one chunk at a time
  with a chat prompt.
  """

  DEFAULT_MODEL_PATH = 'ibm-granite/granite-speech-5.0-470m-turboctc'

  DEFAULT_USER_PROMPT = (
      '<|audio|>can you transcribe the speech into a written format?'
  )

  def __init__(
      self,
      model_path: str = DEFAULT_MODEL_PATH,
      device_map: str | Mapping[str, int | str | torch.device] | None = 'auto',
      dtype: str | torch.dtype | None = 'auto',
      user_prompt: str = DEFAULT_USER_PROMPT,
      max_new_tokens: int = 512,
      long_form_threshold_seconds: float | None = 30.0,
      chunk_length_seconds: float = 30.0,
      chunk_batch_size: int = 8,
      revision: str | None = None,
  ):
    """Initializes the Granite Speech encoder.

    Args:
      model_path: Local directory or Hugging Face model id holding a Granite
        Speech checkpoint.
      device_map: Passed to `from_pretrained`.
      dtype: Passed to `from_pretrained`.
      user_prompt: Speech-LLM chat prompt; must contain `<|audio|>`. Unused for
        CTC checkpoints.
      max_new_tokens: Speech-LLM generation budget per chunk. Unused for CTC
        checkpoints.
      long_form_threshold_seconds: Inputs longer than this are split into
        `chunk_length_seconds` chunks whose transcripts are joined with spaces.
        None disables chunking.
      chunk_length_seconds: Chunk length used for long-form inputs.
      chunk_batch_size: Number of chunks per CTC forward pass. Speech-LLM
        checkpoints always decode one chunk at a time.
      revision: Optional Hugging Face Hub revision (branch, tag, or commit SHA)
        threaded through config, processor, model, and LoRA adapter loading. If
        `None`, uses the Hugging Face default revision.
    """
    super().__init__()
    self._model_path = model_path
    self._device_map = device_map
    self._dtype = dtype
    self._user_prompt = user_prompt
    self._max_new_tokens = max_new_tokens
    self._long_form_threshold_samples = (
        math.inf
        if long_form_threshold_seconds is None
        else int(long_form_threshold_seconds * _SAMPLE_RATE)
    )
    self._chunk_samples = max(
        int(chunk_length_seconds * _SAMPLE_RATE), _MIN_AUDIO_SAMPLES
    )
    self._chunk_batch_size = max(1, chunk_batch_size)
    self._revision = revision
    self._is_ctc = False
    # Loaded dynamically via transformers AutoProcessor / AutoModel*.
    self._processor: Any = None
    self._model: Any = None

  def _resolve_model_path(self) -> str:
    return self._model_path

  @override
  def _setup(self):
    """Loads the Granite Speech processor and model."""
    _ensure_torchaudio_shim()
    resolved_model_path = self._resolve_model_path()
    logging.info('Loading Granite Speech model at: %s', resolved_model_path)
    hub_kwargs: dict[str, Any] = (
        {'revision': self._revision} if self._revision is not None else {}
    )
    config = transformers.AutoConfig.from_pretrained(
        resolved_model_path,
        trust_remote_code=False,
        **hub_kwargs,
    )
    self._is_ctc = config.model_type == _CTC_MODEL_TYPE
    model_cls = (
        transformers.AutoModelForCTC
        if self._is_ctc
        else transformers.AutoModelForSpeechSeq2Seq
    )
    self._processor = transformers.AutoProcessor.from_pretrained(
        resolved_model_path,
        trust_remote_code=False,
        **hub_kwargs,
    )
    self._model = model_cls.from_pretrained(
        resolved_model_path,
        device_map=self._device_map,
        dtype=self._dtype,
        trust_remote_code=False,
        use_safetensors=True,
        **hub_kwargs,
    )
    if not self._is_ctc:
      _apply_lora_adapter_in_place(
          self._model, resolved_model_path, revision=self._revision
      )
    self._model.eval()

  @override
  def _check_input_types(self, batch: Sequence[types.MultiModalObject]) -> None:
    if not all(isinstance(x, types.Sound) for x in batch):
      raise ValueError(
          'GraniteSpeechEncoder only supports a batch of all Sound inputs.'
      )

  def _split_into_chunks(self, waveform: np.ndarray) -> list[np.ndarray]:
    """Splits long-form audio into fixed-length chunks."""
    if waveform.shape[0] <= self._long_form_threshold_samples:
      return [waveform]
    return [
        waveform[start : start + self._chunk_samples]
        for start in range(0, waveform.shape[0], self._chunk_samples)
    ]

  def _transcribe_ctc(self, waveforms: Sequence[np.ndarray]) -> list[str]:
    """Greedy-decodes waveforms in batches of `chunk_batch_size`."""
    texts: list[str] = []
    for i in range(0, len(waveforms), self._chunk_batch_size):
      inputs = self._processor(
          waveforms[i : i + self._chunk_batch_size],
          sampling_rate=_SAMPLE_RATE,
          return_tensors='pt',
      ).to(self._model.device)
      token_ids = self._model.generate(**inputs)
      decoded = self._processor.batch_decode(
          token_ids, skip_special_tokens=True
      )
      texts.extend(text.strip() for text in decoded)
    return texts

  def _transcribe_speech_llm(self, waveform: np.ndarray) -> str:
    """Transcribes a single waveform with the Speech-LLM chat prompt."""
    chat = [{'role': 'user', 'content': self._user_prompt}]
    prompt = self._processor.tokenizer.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True
    )
    inputs = self._processor(prompt, [waveform], return_tensors='pt').to(
        self._model.device
    )
    outputs = self._model.generate(
        **inputs,
        max_new_tokens=self._max_new_tokens,
        do_sample=False,
        num_beams=1,
    )
    generated_ids = outputs[:, inputs['input_ids'].shape[-1] :]
    return self._processor.tokenizer.batch_decode(
        generated_ids,
        skip_special_tokens=True,
    )[0].strip()

  def _transcribe(self, waveforms: Sequence[np.ndarray]) -> list[str]:
    """Transcribes 16 kHz mono float32 waveforms, one transcript per input."""
    if self._model is None or self._processor is None:
      raise RuntimeError('Encoder is not set up. Please call .setup() first.')
    padded = [_pad_to_min_length(w) for w in waveforms]
    with torch.inference_mode():
      if self._is_ctc:
        return self._transcribe_ctc(padded)
      return [self._transcribe_speech_llm(w) for w in padded]

  @override
  def _encode(
      self,
      batch: Sequence[types.MultiModalObject],
  ) -> Sequence[types.SoundEmbedding]:
    """Encodes a batch of sounds into utterance-level transcripts.

    All chunks from all sounds are transcribed together (so CTC batches across
    sounds) and then regrouped per sound.

    Args:
      batch: A sequence of types.Sound objects to encode.

    Returns:
      One SoundEmbedding per input with a single transcript embedding spanning
      the input's [waveform_start_second, waveform_end_second].
    """
    sounds: list[types.Sound] = []
    for example in batch:
      assert isinstance(example, types.Sound)
      sounds.append(
          encoder.resample_sound(
              example, target_sr=_SAMPLE_RATE, target_dtype=np.float32
          )
      )
    chunks_per_sound = [
        self._split_into_chunks(np.asarray(s.waveform, dtype=np.float32))
        for s in sounds
    ]
    texts = iter(self._transcribe(list(itertools.chain(*chunks_per_sound))))

    outputs = []
    for sound, chunks in zip(sounds, chunks_per_sound, strict=True):
      pieces = itertools.islice(texts, len(chunks))
      transcript = ' '.join(piece for piece in pieces if piece)
      timestamps = np.array(
          [[
              sound.context.waveform_start_second,
              sound.context.waveform_end_second,
          ]],
          dtype=float,
      )
      outputs.append(
          types.SoundEmbedding(
              embedding=np.array([transcript], dtype=object),
              timestamps=timestamps,
              context=sound.context,  # pyrefly: ignore[bad-argument-type]
          )
      )
    return outputs
