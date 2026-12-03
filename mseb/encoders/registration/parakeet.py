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

"""Registration for Parakeet (NeMo) Encoders."""

from absl import flags
from mseb.encoders import encoder_registry
from mseb.encoders import parakeet_encoder

_PARAKEET_MODEL_PATH = flags.DEFINE_string(
    "parakeet_model_path",
    None,
    "Optional override for a local directory holding a Parakeet .nemo"
    " checkpoint, a local .nemo file, or a pretrained model name.",
)

_PARAKEET_V3_MODEL_PATH = (
    parakeet_encoder.ParakeetSpeechToTextEncoder.DEFAULT_MODEL_PATH
)
_PARAKEET_V3_URL = "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3"

_PARAKEET_V2_MODEL_PATH = "nvidia/parakeet-tdt-0.6b-v2"
_PARAKEET_V2_URL = "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2"

_PARAKEET_UNIFIED_EN_MODEL_PATH = "nvidia/parakeet-unified-en-0.6b"
_PARAKEET_UNIFIED_EN_URL = (
    "https://huggingface.co/nvidia/parakeet-unified-en-0.6b"
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="parakeet_tdt_0.6b_v3",
        encoder=parakeet_encoder.ParakeetSpeechToTextEncoder,
        params=lambda: dict(
            model_path=_PARAKEET_MODEL_PATH.value or _PARAKEET_V3_MODEL_PATH
        ),
        url=_PARAKEET_V3_URL,
        base_model="parakeet",
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="parakeet_tdt_0.6b_v3_word_timestamps",
        encoder=parakeet_encoder.ParakeetSpeechToTextEncoder,
        params=lambda: dict(
            model_path=_PARAKEET_MODEL_PATH.value or _PARAKEET_V3_MODEL_PATH,
            word_timestamps=True,
        ),
        url=_PARAKEET_V3_URL,
        base_model="parakeet",
    )
)

# Long-form variant: local (Longformer-style) attention with +/-256 frames of
# context, the parakeet-tdt-0.6b-v3 model card's setup for long-form audio.
# Prefer this for tasks whose items exceed ~1 minute.
encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="parakeet_tdt_0.6b_v3_longform",
        encoder=parakeet_encoder.ParakeetSpeechToTextEncoder,
        params=lambda: dict(
            model_path=_PARAKEET_MODEL_PATH.value or _PARAKEET_V3_MODEL_PATH,
            long_form_attention=True,
            # One long file at a time; memory scales with input length.
            batch_size=1,
        ),
        url=_PARAKEET_V3_URL,
        base_model="parakeet",
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="parakeet_tdt_0.6b_v2",
        encoder=parakeet_encoder.ParakeetSpeechToTextEncoder,
        params=lambda: dict(
            model_path=_PARAKEET_MODEL_PATH.value or _PARAKEET_V2_MODEL_PATH
        ),
        url=_PARAKEET_V2_URL,
        base_model="parakeet",
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="parakeet_tdt_0.6b_v2_word_timestamps",
        encoder=parakeet_encoder.ParakeetSpeechToTextEncoder,
        params=lambda: dict(
            model_path=_PARAKEET_MODEL_PATH.value or _PARAKEET_V2_MODEL_PATH,
            word_timestamps=True,
        ),
        url=_PARAKEET_V2_URL,
        base_model="parakeet",
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="parakeet_tdt_0.6b_v2_longform",
        encoder=parakeet_encoder.ParakeetSpeechToTextEncoder,
        params=lambda: dict(
            model_path=_PARAKEET_MODEL_PATH.value or _PARAKEET_V2_MODEL_PATH,
            long_form_attention=True,
            # One long file at a time; memory scales with input length.
            batch_size=1,
        ),
        url=_PARAKEET_V2_URL,
        base_model="parakeet",
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="parakeet_unified_en_0.6b",
        encoder=parakeet_encoder.ParakeetSpeechToTextEncoder,
        params=lambda: dict(
            model_path=(
                _PARAKEET_MODEL_PATH.value or _PARAKEET_UNIFIED_EN_MODEL_PATH
            )
        ),
        url=_PARAKEET_UNIFIED_EN_URL,
        base_model="parakeet",
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="parakeet_unified_en_0.6b_word_timestamps",
        encoder=parakeet_encoder.ParakeetSpeechToTextEncoder,
        params=lambda: dict(
            model_path=(
                _PARAKEET_MODEL_PATH.value or _PARAKEET_UNIFIED_EN_MODEL_PATH
            ),
            word_timestamps=True,
        ),
        url=_PARAKEET_UNIFIED_EN_URL,
        base_model="parakeet",
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="parakeet_unified_en_0.6b_longform",
        encoder=parakeet_encoder.ParakeetSpeechToTextEncoder,
        params=lambda: dict(
            model_path=(
                _PARAKEET_MODEL_PATH.value or _PARAKEET_UNIFIED_EN_MODEL_PATH
            ),
            long_form_attention=True,
            # One long file at a time; memory scales with input length.
            batch_size=1,
        ),
        url=_PARAKEET_UNIFIED_EN_URL,
        base_model="parakeet",
    )
)
