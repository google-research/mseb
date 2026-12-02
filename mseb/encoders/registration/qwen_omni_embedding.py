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

"""Registration for Qwen2.5-Omni Embedding Encoders.

"""

import dataclasses

from absl import flags
from mseb.encoders import encoder_registry
from mseb.encoders import qwen_omni_embedding_encoder

DEFAULT_LCO_OMNI_3B_2605_REVISION = (
    "5f6b5329da5141367da30e06a9826d1322d6c9b2"
)

_LCO_OMNI_3B_2605_MODEL_PATH = flags.DEFINE_string(
    "lco_omni_3b_2605_model_path",
    qwen_omni_embedding_encoder.DEFAULT_MODEL_PATH,
    "Path or Hugging Face ID for LCO-Embedding-Omni-3B-2605.",
)

_LCO_OMNI_3B_2605_REVISION = flags.DEFINE_string(
    "lco_omni_3b_2605_revision",
    DEFAULT_LCO_OMNI_3B_2605_REVISION,
    "Pinned Hugging Face commit hash for LCO-Embedding-Omni-3B-2605.",
)

_QWEN_OMNI_QUERY_PROMPT_TEXT = flags.DEFINE_string(
    "qwen_omni_query_prompt_text",
    "",
    "Optional user instruction text appended to audio queries.",
)

_QWEN_OMNI_QUERY_PROMPT_SUFFIX = flags.DEFINE_string(
    "qwen_omni_query_prompt_suffix",
    None,
    "Optional override for the audio prompt suffix.",
)

_QWEN_OMNI_DOCUMENT_PROMPT_TEMPLATE = flags.DEFINE_string(
    "qwen_omni_document_prompt_template",
    "",
    "Optional format template ({text}, {title}, {context}) for text documents.",
)

_QWEN_OMNI_DOCUMENT_PROMPT_SUFFIX = flags.DEFINE_string(
    "qwen_omni_document_prompt_suffix",
    None,
    "Optional override for the text document prompt suffix.",
)

_QWEN_OMNI_MAX_AUDIO_SECONDS = flags.DEFINE_float(
    "qwen_omni_max_audio_seconds",
    qwen_omni_embedding_encoder.LCO_OMNI_CONFIG.max_audio_seconds,
    (
        "Maximum audio duration in seconds per chunk before chunk-and-pool"
        " (0 disables chunking)."
    ),
)

_LCO_OMNI_3B_2605_URL = (
    "https://huggingface.co/LCO-Embedding/LCO-Embedding-Omni-3B-2605"
)
_LCO_OMNI_3B_2605_BASE_MODEL = "LCO-Embedding-Omni-3B-2605"


def _lco_config(
    pooling: str = "last_token",
) -> qwen_omni_embedding_encoder.QwenOmniEmbeddingConfig:
  """Builds the LCO-Embedding config reflecting runtime flag overrides."""
  max_audio = _QWEN_OMNI_MAX_AUDIO_SECONDS.value
  return dataclasses.replace(
      qwen_omni_embedding_encoder.LCO_OMNI_CONFIG,
      pooling=pooling,
      max_audio_seconds=None if max_audio == 0 else max_audio,
  )


encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="lco_omni_3b_2605",
        encoder=qwen_omni_embedding_encoder.QwenOmniEmbeddingEncoder,
        params=lambda: dict(
            model_path=_LCO_OMNI_3B_2605_MODEL_PATH.value,
            revision=_LCO_OMNI_3B_2605_REVISION.value or None,
            config=_lco_config(pooling="last_token"),
            query_prompt_text=_QWEN_OMNI_QUERY_PROMPT_TEXT.value or None,
            query_prompt_suffix=_QWEN_OMNI_QUERY_PROMPT_SUFFIX.value,
            document_prompt_template=(
                _QWEN_OMNI_DOCUMENT_PROMPT_TEMPLATE.value or None
            ),
            document_prompt_suffix=_QWEN_OMNI_DOCUMENT_PROMPT_SUFFIX.value,
        ),
        url=_LCO_OMNI_3B_2605_URL,
        base_model=_LCO_OMNI_3B_2605_BASE_MODEL,
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="lco_omni_3b_2605_frames",
        encoder=qwen_omni_embedding_encoder.QwenOmniSoundEncoder,
        params=lambda: dict(
            model_path=_LCO_OMNI_3B_2605_MODEL_PATH.value,
            revision=_LCO_OMNI_3B_2605_REVISION.value or None,
            config=_lco_config(pooling="audio_tokens"),
            prompt_text=None,
            prompt_suffix="",
        ),
        url=_LCO_OMNI_3B_2605_URL,
        base_model=_LCO_OMNI_3B_2605_BASE_MODEL,
    )
)
