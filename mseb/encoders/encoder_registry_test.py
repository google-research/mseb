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

from absl.testing import absltest
from absl.testing import parameterized
from mseb.encoders import encoder_registry

# This needs to be called to do the automatic import and registration of all
# encoder modules found in mseb/encoders/registration.
from mseb.encoders import registration  # pylint: disable=unused-import


class EncoderRegistryTest(parameterized.TestCase):

  @parameterized.parameters(
      "whisper_base_speech_to_text",
      "whisper_pooled",
      "whisper_base_pooled_last",
      "whisper_base_pooled_mean",
      "whisper_base_pooled_max",
      "whisper_forced_alignment",
      "laion_clap_encoder",
      "embeddinggemma2",
      "genai_llm",
      "openai_llm_with_title_and_context",
      "openai_speech_to_text",
      "litellm_speech_to_text",
      "litellm_embedding",
      "elevenlabs_sdk_scribe_v2",
      "elevenlabs_sdk_scribe_v2_verbatim",
      "elevenlabs_scribe_v2_contextual",
      "elevenlabs_scribe_v2_verbatim_contextual",
      "granite_speech_5_0_470m_turboctc",
      "raw_spectrogram_25ms_10ms_mean",
  )
  def test_load_encoder(self, name):
    meta = encoder_registry.get_encoder_metadata(name)
    encoder = meta.load()
    self.assertIsNotNone(encoder)

  def test_get_encoder_metadata(self):
    meta = encoder_registry.get_encoder_metadata(
        "raw_spectrogram_25ms_10ms_mean"
    )
    self.assertIsInstance(meta, encoder_registry.EncoderMetadata)
    self.assertEqual(meta.name, "raw_spectrogram_25ms_10ms_mean")

  def test_get_encoder_metadata_not_found(self):
    with self.assertRaises(ValueError):
      encoder_registry.get_encoder_metadata("non_existent_encoder")


if __name__ == "__main__":
  absltest.main()
