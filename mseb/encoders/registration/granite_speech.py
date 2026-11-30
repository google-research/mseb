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

"""Registration for Granite Speech Encoders."""

from absl import flags
from mseb.encoders import encoder_registry
from mseb.encoders import granite_speech_encoder

_GRANITE_SPEECH_MODEL_PATH = flags.DEFINE_string(
    "granite_speech_model_path",
    "ibm-granite/granite-speech-5.0-470m-turboctc",
    "Path or Hugging Face ID for the Granite Speech CTC model.",
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="granite_speech_5_0_470m_turboctc",
        encoder=granite_speech_encoder.GraniteSpeechCTCEncoder,
        params=lambda: dict(
            model_path=_GRANITE_SPEECH_MODEL_PATH.value,
        ),
        url="https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc",
        base_model="granite-speech-5.0-470m-turboctc",
    )
)
