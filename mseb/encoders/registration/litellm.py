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

"""Registration for LiteLLM Encoders."""

from collections.abc import Mapping
import os
import re
import types as py_types
from typing import Any

from absl import flags
from mseb.encoders import encoder_registry
from mseb.encoders import litellm_embedding_encoder
from mseb.encoders import litellm_encoder
from mseb.encoders import litellm_s2t_encoder
from mseb.encoders import prompt as prompt_lib
from mseb.encoders import prompt_registry

_LITELLM_S2T_API_KEY = flags.DEFINE_string(
    "litellm_s2t_api_key",
    "",
    "API key for LiteLLM Transcriptions API.",
)

_LITELLM_S2T_MODEL_NAME = flags.DEFINE_string(
    "litellm_s2t_model_name",
    "elevenlabs/scribe_v2",
    "Name of the LiteLLM Transcriptions API model.",
)

# ElevenLabs Scribe v2 transcription style, see
# https://elevenlabs.io/docs/api-reference/speech-to-text/convert. SVQ queries
# are single-speaker, so speaker labels and audio event tags are disabled.
_ELEVENLABS_SCRIBE_V2_MODEL_NAME = "elevenlabs/scribe_v2"
_ELEVENLABS_SCRIBE_V2_CLEAN_KWARGS = dict(
    tag_audio_events=False,
    diarize=False,
    no_verbatim=True,
)
_ELEVENLABS_SCRIBE_V2_VERBATIM_KWARGS = dict(
    tag_audio_events=False,
    diarize=False,
    no_verbatim=False,
)

_NOVA_MME_MODEL_NAME = "bedrock/amazon.nova-2-multimodal-embeddings-v1:0"
_NOVA_MME_URL = "https://docs.aws.amazon.com/nova/latest/userguide/nova-embeddings.html"
_NOVA_MME_BASE_MODEL = "amazon-nova-2-multimodal-embeddings"
_NOVA_DEFAULT_AWS_REGION = "us-east-1"
_NOVA_MIN_AUDIO_LENGTH_SEC = 1.0
_NOVA_MAX_AUDIO_LENGTH_SEC = 30.0
_NOVA_DEFAULT_MAX_RETRY = 5

_NOVA_TASK_EMBEDDING_PURPOSES: Mapping[str, str] = py_types.MappingProxyType({
    "classification": "CLASSIFICATION",
    "ClassificationTask": "CLASSIFICATION",
    "clustering": "CLUSTERING",
    "ClusteringTask": "CLUSTERING",
    "retrieval": "GENERIC_RETRIEVAL",
    "RetrievalTask": "GENERIC_RETRIEVAL",
    "reranking": "GENERIC_RETRIEVAL",
    "RerankingTask": "GENERIC_RETRIEVAL",
    "reasoning": "GENERIC_RETRIEVAL",
    "ReasoningTask": "GENERIC_RETRIEVAL",
})


_CITATION_PATTERN = re.compile(r"\[\d+\]")


def _resolve_nova_region() -> str:
  return (
      litellm_embedding_encoder.LITELLM_AWS_REGION_NAME.value
      or os.environ.get("AWS_REGION_NAME")
      or os.environ.get("AWS_REGION")
      or _NOVA_DEFAULT_AWS_REGION
  )


def _resolve_optional_document_prompt() -> prompt_lib.Prompt:
  if encoder_registry.DOCUMENT_PROMPT_NAME.value:
    return prompt_registry.get_prompt_metadata(
        encoder_registry.DOCUMENT_PROMPT_NAME.value
    ).load()
  return prompt_lib.DefaultPrompt()


def _strip_citations_and_lowercase(text: str) -> str:
  return _CITATION_PATTERN.sub("", text.lower())


encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="litellm_embedding",
        encoder=litellm_embedding_encoder.LiteLLMEmbeddingOrLiteLLMEmbeddingEncoder,
        params=lambda: dict(
            model_name=litellm_embedding_encoder.LITELLM_EMBEDDING_MODEL_NAME.value,
            api_key=litellm_embedding_encoder.LITELLM_EMBEDDING_API_KEY.value,
            min_audio_length_sec=1.0,
            max_audio_length_sec=(
                litellm_embedding_encoder.LITELLM_MAX_AUDIO_LENGTH_SEC.value
            ),
            dimensions=litellm_embedding_encoder.LITELLM_EMBEDDING_DIM.value,
            aws_region_name=(
                litellm_embedding_encoder.LITELLM_AWS_REGION_NAME.value
            ),
            sound_embedding_purpose=(
                litellm_embedding_encoder.LITELLM_EMBEDDING_PURPOSE.value
            ),
            text_embedding_purpose=(
                litellm_embedding_encoder
                .LITELLM_DOCUMENT_EMBEDDING_PURPOSE.value
                or litellm_embedding_encoder.LITELLM_EMBEDDING_PURPOSE.value
            ),
            fail_on_error=litellm_embedding_encoder.LITELLM_FAIL_ON_ERROR.value,
        ),
        base_model="litellm",
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="litellm_embedding_or_litellm_embedding",
        encoder=litellm_embedding_encoder.LiteLLMEmbeddingOrLiteLLMEmbeddingEncoder,
        params=lambda: dict(
            model_name=litellm_embedding_encoder.LITELLM_EMBEDDING_MODEL_NAME.value,
            api_key=litellm_embedding_encoder.LITELLM_EMBEDDING_API_KEY.value,
            prompt_for_sound=prompt_registry.get_prompt_metadata(
                encoder_registry.PROMPT_NAME.value
            ).load(),
            prompt_for_text=_resolve_optional_document_prompt(),
            normalizer_for_text=_strip_citations_and_lowercase,
            max_audio_length_sec=(
                litellm_embedding_encoder.LITELLM_MAX_AUDIO_LENGTH_SEC.value
            ),
            dimensions=litellm_embedding_encoder.LITELLM_EMBEDDING_DIM.value,
            aws_region_name=(
                litellm_embedding_encoder.LITELLM_AWS_REGION_NAME.value
            ),
            sound_embedding_purpose=(
                litellm_embedding_encoder.LITELLM_EMBEDDING_PURPOSE.value
            ),
            text_embedding_purpose=(
                litellm_embedding_encoder
                .LITELLM_DOCUMENT_EMBEDDING_PURPOSE.value
            ),
            fail_on_error=litellm_embedding_encoder.LITELLM_FAIL_ON_ERROR.value,
        ),
        base_model="litellm",
    )
)


def _nova_common_params(embedding_dim: int | None = None) -> dict[str, Any]:
  """Builds shared constructor kwargs for Amazon Nova MME registrations."""
  resolved_dim = (
      embedding_dim
      or litellm_embedding_encoder.LITELLM_EMBEDDING_DIM.value
      or 3072
  )
  params: dict[str, Any] = dict(
      model_name=_NOVA_MME_MODEL_NAME,
      api_key=litellm_embedding_encoder.LITELLM_EMBEDDING_API_KEY.value,
      embedding_dim=resolved_dim,
      dimensions=resolved_dim,
      aws_region_name=_resolve_nova_region(),
      min_audio_length_sec=_NOVA_MIN_AUDIO_LENGTH_SEC,
      max_audio_length_sec=(
          litellm_embedding_encoder.LITELLM_MAX_AUDIO_LENGTH_SEC.value
          or _NOVA_MAX_AUDIO_LENGTH_SEC
      ),
      max_num_retry=_NOVA_DEFAULT_MAX_RETRY,
      fail_on_error=litellm_embedding_encoder.LITELLM_FAIL_ON_ERROR.value,
  )
  return params


def _nova_single_params(embedding_dim: int | None = None) -> dict[str, Any]:
  return {
      **_nova_common_params(embedding_dim),
      "embedding_purpose": (
          litellm_embedding_encoder.LITELLM_EMBEDDING_PURPOSE.value
      ),
      "task_embedding_purposes": _NOVA_TASK_EMBEDDING_PURPOSES,
      "default_embedding_purpose": "GENERIC_RETRIEVAL",
  }


def _nova_paired_params(embedding_dim: int | None = None) -> dict[str, Any]:
  return {
      **_nova_common_params(embedding_dim),
      "prompt_for_sound": prompt_lib.DefaultPrompt(""),
      "prompt_for_text": _resolve_optional_document_prompt(),
      "normalizer_for_text": _strip_citations_and_lowercase,
      "sound_embedding_purpose": (
          litellm_embedding_encoder.LITELLM_EMBEDDING_PURPOSE.value
          or "GENERIC_RETRIEVAL"
      ),
      "text_embedding_purpose": (
          litellm_embedding_encoder.LITELLM_DOCUMENT_EMBEDDING_PURPOSE.value
          or "GENERIC_INDEX"
      ),
  }


encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="nova_mme",
        encoder=litellm_embedding_encoder.LiteLLMEmbeddingEncoder,
        params=_nova_single_params,
        url=_NOVA_MME_URL,
        base_model=_NOVA_MME_BASE_MODEL,
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="nova_mme_1024",
        encoder=litellm_embedding_encoder.LiteLLMEmbeddingEncoder,
        params=lambda: _nova_single_params(embedding_dim=1024),
        url=_NOVA_MME_URL,
        base_model=_NOVA_MME_BASE_MODEL,
        tags=("dim_1024",),
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="nova_mme_or_nova_mme",
        encoder=litellm_embedding_encoder.LiteLLMEmbeddingOrLiteLLMEmbeddingEncoder,
        params=_nova_paired_params,
        url=_NOVA_MME_URL,
        base_model=_NOVA_MME_BASE_MODEL,
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="nova_mme_1024_or_nova_mme_1024",
        encoder=litellm_embedding_encoder.LiteLLMEmbeddingOrLiteLLMEmbeddingEncoder,
        params=lambda: _nova_paired_params(embedding_dim=1024),
        url=_NOVA_MME_URL,
        base_model=_NOVA_MME_BASE_MODEL,
        tags=("dim_1024",),
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="litellm_embedding_transcript_truth",
        encoder=litellm_embedding_encoder.LiteLLMEmbeddingTranscriptTruthOrLiteLLMEmbeddingEncoder,
        params=lambda: dict(
            model_name=litellm_embedding_encoder.LITELLM_EMBEDDING_MODEL_NAME.value,
            api_key=litellm_embedding_encoder.LITELLM_EMBEDDING_API_KEY.value,
            dimensions=litellm_embedding_encoder.LITELLM_EMBEDDING_DIM.value,
            aws_region_name=(
                litellm_embedding_encoder.LITELLM_AWS_REGION_NAME.value
            ),
            sound_embedding_purpose=(
                litellm_embedding_encoder.LITELLM_EMBEDDING_PURPOSE.value
            ),
            text_embedding_purpose=(
                litellm_embedding_encoder
                .LITELLM_DOCUMENT_EMBEDDING_PURPOSE.value
                or litellm_embedding_encoder.LITELLM_EMBEDDING_PURPOSE.value
            ),
            fail_on_error=litellm_embedding_encoder.LITELLM_FAIL_ON_ERROR.value,
        ),
        base_model="litellm",
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="litellm_embedding_transcript_truth_or_litellm_embedding",
        encoder=litellm_embedding_encoder.LiteLLMEmbeddingTranscriptTruthOrLiteLLMEmbeddingEncoder,
        params=lambda: dict(
            model_name=litellm_embedding_encoder.LITELLM_EMBEDDING_MODEL_NAME.value,
            api_key=litellm_embedding_encoder.LITELLM_EMBEDDING_API_KEY.value,
            prompt_for_sound=prompt_registry.get_prompt_metadata(
                encoder_registry.PROMPT_NAME.value
            ).load(),
            prompt_for_text=_resolve_optional_document_prompt(),
            normalizer_for_text=_strip_citations_and_lowercase,
            dimensions=litellm_embedding_encoder.LITELLM_EMBEDDING_DIM.value,
            aws_region_name=(
                litellm_embedding_encoder.LITELLM_AWS_REGION_NAME.value
            ),
            sound_embedding_purpose=(
                litellm_embedding_encoder.LITELLM_EMBEDDING_PURPOSE.value
            ),
            text_embedding_purpose=(
                litellm_embedding_encoder
                .LITELLM_DOCUMENT_EMBEDDING_PURPOSE.value
            ),
            fail_on_error=litellm_embedding_encoder.LITELLM_FAIL_ON_ERROR.value,
        ),
        base_model="litellm",
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="litellm_speech_to_text",
        encoder=litellm_s2t_encoder.LiteLLMSpeechToTextEncoder,
        params=lambda: dict(
            model_name=_LITELLM_S2T_MODEL_NAME.value,
            api_key=_LITELLM_S2T_API_KEY.value,
        ),
        base_model="litellm",
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="elevenlabs_scribe_v2",
        encoder=litellm_s2t_encoder.LiteLLMSpeechToTextEncoder,
        params=lambda: dict(
            model_name=_ELEVENLABS_SCRIBE_V2_MODEL_NAME,
            api_key=_LITELLM_S2T_API_KEY.value,
            transcription_kwargs=_ELEVENLABS_SCRIBE_V2_CLEAN_KWARGS,
        ),
        url="https://elevenlabs.io/docs/capabilities/speech-to-text",
        base_model="litellm",
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="elevenlabs_scribe_v2_verbatim",
        encoder=litellm_s2t_encoder.LiteLLMSpeechToTextEncoder,
        params=lambda: dict(
            model_name=_ELEVENLABS_SCRIBE_V2_MODEL_NAME,
            api_key=_LITELLM_S2T_API_KEY.value,
            transcription_kwargs=_ELEVENLABS_SCRIBE_V2_VERBATIM_KWARGS,
        ),
        url="https://elevenlabs.io/docs/capabilities/speech-to-text",
        base_model="litellm",
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="litellm_with_title_and_context",
        encoder=litellm_encoder.LiteLLMWithTitleAndContextEncoder,
        params=lambda: dict(
            model_name=litellm_encoder.LITELLM_MODEL_NAME.value,
            api_key=litellm_encoder.LITELLM_API_KEY.value,
            prompt=prompt_registry.get_prompt_metadata(
                encoder_registry.PROMPT_NAME.value
            ).load(),
        ),
        url="https://ai.google.dev/gemini-api/docs",
        base_model="litellm",
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="litellm_with_title_and_context_transcript_truth",
        encoder=litellm_encoder.LiteLLMWithTitleAndContextTranscriptTruthEncoder,
        params=lambda: dict(
            model_name=litellm_encoder.LITELLM_MODEL_NAME.value,
            api_key=litellm_encoder.LITELLM_API_KEY.value,
            prompt=prompt_registry.get_prompt_metadata(
                encoder_registry.PROMPT_NAME.value
            ).load(),
        ),
        url="https://ai.google.dev/gemini-api",
        base_model="litellm",
        tags=("transcript_truth",),
    )
)
