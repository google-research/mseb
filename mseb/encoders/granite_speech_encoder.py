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

"""Granite Speech CTC Encoder."""

from typing import Any, Sequence

from absl import logging
from mseb import encoder
from mseb import types
import numpy as np
import torch
import transformers


def _resolve_device(device: str | None) -> torch.device:
  if device:
    return torch.device(device)
  if torch.cuda.is_available():
    return torch.device('cuda')
  if torch.backends.mps.is_available():
    return torch.device('mps')
  return torch.device('cpu')


class GraniteSpeechCTCEncoder(encoder.MultiModalEncoder):
  """Speech-to-text encoder using HuggingFace AutoModelForCTC."""

  def __init__(
      self,
      model_path: str = 'ibm-granite/granite-speech-5.0-470m-turboctc',
      device: str | None = None,
      torch_dtype: Any = 'auto',
  ):
    super().__init__()
    self.model_path = model_path
    self.device = _resolve_device(device)
    self.torch_dtype = torch_dtype
    self.processor: Any = None
    self.model: Any = None

  def _setup(self):
    """Loads the Granite Speech CTC processor and model."""
    logging.info(
        'Loading Granite Speech CTC model from %s on device %s',
        self.model_path,
        self.device,
    )
    self.processor = transformers.AutoProcessor.from_pretrained(self.model_path)
    load_dtype = (
        torch.float32
        if self.torch_dtype == 'auto' and self.device.type == 'cpu'
        else self.torch_dtype
    )
    self.model = transformers.AutoModelForCTC.from_pretrained(
        self.model_path,
        dtype=load_dtype,
    )
    self.model.eval()
    self.model.to(self.device)

  def _check_input_types(
      self, batch: Sequence[types.MultiModalObject]
  ) -> None:
    if not all(isinstance(x, types.Sound) for x in batch):
      raise ValueError(
          'GraniteSpeechCTCEncoder only supports a batch of all Sound inputs.'
      )

  def _encode(
      self,
      batch: Sequence[types.MultiModalObject],
  ) -> Sequence[types.SoundEmbedding]:
    assert self.processor is not None
    assert self.model is not None

    target_sr = self.processor.feature_extractor.sampling_rate
    resampled_sounds: list[types.Sound] = []
    waveforms: list[np.ndarray] = []
    for example in batch:
      assert isinstance(example, types.Sound)
      sound = encoder.resample_sound(example, target_sr)
      resampled_sounds.append(sound)
      waveforms.append(np.asarray(sound.waveform, dtype=np.float32))

    inputs = self.processor(
        waveforms,
        sampling_rate=target_sr,
        return_tensors='pt',
        padding=True,
    )
    inputs = {
        k: (
            v.to(self.device, dtype=self.model.dtype)
            if torch.is_floating_point(v)
            else v.to(self.device)
        )
        for k, v in inputs.items()
    }

    with torch.no_grad():
      if hasattr(self.model, 'generate'):
        predicted_ids = self.model.generate(**inputs)
      else:
        logits = self.model(**inputs).logits
        predicted_ids = torch.argmax(logits, dim=-1)

    transcriptions = self.processor.batch_decode(
        predicted_ids, skip_special_tokens=True
    )

    outputs: list[types.SoundEmbedding] = []
    for sound, text in zip(resampled_sounds, transcriptions):
      params = sound.context
      duration = (
          params.length / params.sample_rate if params.sample_rate > 0 else 0.0
      )
      outputs.append(
          types.SoundEmbedding(
              embedding=np.array([text.strip()], dtype=object),
              timestamps=np.array([[0.0, duration]], dtype=float),
              context=params,
          )
      )
    return outputs
