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

"""Registration for Qwen3-ASR Encoders."""

from absl import flags
from mseb.encoders import encoder_registry
from mseb.encoders import qwen3_asr_encoder

_QWEN3_ASR_MODEL_PATH = flags.DEFINE_string(
    "qwen3_asr_model_path",
    "",
    "Optional override for the Hugging Face model ID or local path holding a"
    " Qwen3-ASR checkpoint.",
)

_QWEN3_ASR_1_7B_PATH = qwen3_asr_encoder.Qwen3AsrEncoder.DEFAULT_MODEL_PATH
_QWEN3_ASR_1_7B_URL = "https://huggingface.co/Qwen/Qwen3-ASR-1.7B"

_QWEN3_ASR_0_6B_PATH = "Qwen/Qwen3-ASR-0.6B-hf"
_QWEN3_ASR_0_6B_URL = "https://huggingface.co/Qwen/Qwen3-ASR-0.6B"

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="qwen3_asr_1.7b",
        encoder=qwen3_asr_encoder.Qwen3AsrEncoder,
        params=lambda: dict(
            model_path=_QWEN3_ASR_MODEL_PATH.value or _QWEN3_ASR_1_7B_PATH
        ),
        url=_QWEN3_ASR_1_7B_URL,
        base_model="Qwen3-ASR-1.7B",
    )
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name="qwen3_asr_0.6b",
        encoder=qwen3_asr_encoder.Qwen3AsrEncoder,
        params=lambda: dict(
            model_path=_QWEN3_ASR_MODEL_PATH.value or _QWEN3_ASR_0_6B_PATH
        ),
        url=_QWEN3_ASR_0_6B_URL,
        base_model="Qwen3-ASR-0.6B",
    )
)
