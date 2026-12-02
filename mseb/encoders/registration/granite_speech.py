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

"""Registration for IBM Granite Speech Encoders."""

from absl import flags
from mseb.encoders import encoder_registry
from mseb.encoders import granite_speech_encoder

_GRANITE_SPEECH_MODEL_PATH = flags.DEFINE_string(
    "granite_speech_model_path",
    None,
    "Optional override for the Hugging Face model ID or local path holding a"
    " Granite Speech checkpoint.",
)

_GRANITE_SPEECH_5_0_470M_TURBOCTC_PATH = (
    granite_speech_encoder.GraniteSpeechEncoder.DEFAULT_MODEL_PATH
)
_GRANITE_SPEECH_5_0_470M_TURBOCTC_URL = (
    "https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc"
)

_GRANITE_4_0_1B_SPEECH_PATH = "ibm-granite/granite-4.0-1b-speech"
_GRANITE_4_0_1B_SPEECH_URL = (
    "https://huggingface.co/ibm-granite/granite-4.0-1b-speech"
)

_GRANITE_SPEECH_5_0_2B_PATH = "ibm-granite/granite-speech-5.0-2b"
_GRANITE_SPEECH_5_0_2B_URL = (
    "https://huggingface.co/ibm-granite/granite-speech-5.0-2b"
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="granite_speech_5.0_470m_turboctc",
        encoder=granite_speech_encoder.GraniteSpeechEncoder,
        params=lambda: dict(
            model_path=(
                _GRANITE_SPEECH_MODEL_PATH.value
                or _GRANITE_SPEECH_5_0_470M_TURBOCTC_PATH
            )
        ),
        url=_GRANITE_SPEECH_5_0_470M_TURBOCTC_URL,
        base_model="granite-speech-5.0-470m-turboctc",
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="granite_4.0_1b_speech",
        encoder=granite_speech_encoder.GraniteSpeechEncoder,
        params=lambda: dict(
            model_path=(
                _GRANITE_SPEECH_MODEL_PATH.value or _GRANITE_4_0_1B_SPEECH_PATH
            )
        ),
        url=_GRANITE_4_0_1B_SPEECH_URL,
        base_model="granite-4.0-1b-speech",
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="granite_speech_5.0_2b",
        encoder=granite_speech_encoder.GraniteSpeechEncoder,
        params=lambda: dict(
            model_path=(
                _GRANITE_SPEECH_MODEL_PATH.value or _GRANITE_SPEECH_5_0_2B_PATH
            )
        ),
        url=_GRANITE_SPEECH_5_0_2B_URL,
        base_model="granite-speech-5.0-2b",
    )
)
