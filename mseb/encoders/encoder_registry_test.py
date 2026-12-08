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

from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
from mseb.encoders import encoder_registry

# This needs to be called to do the automatic import and registration of all
# encoder modules found in mseb/encoders/registration.
from mseb.encoders import registration  # pylint: disable=unused-import


class EncoderRegistryTest(parameterized.TestCase):

  @parameterized.parameters(
      "whisper_speech_to_text",
      "whisper_base_speech_to_text",
      "whisper_pooled",
      "whisper_base_pooled_last",
      "whisper_base_pooled_mean",
      "whisper_base_pooled_max",
      "whisper_forced_alignment",
      "whisper_base_asr_saliency",
      "laion_clap_encoder",
      "embeddinggemma2",
      "lco_omni_3b_2605",
      "lco_omni_3b_2605_frames",
      "genai_llm",
      "openai_llm_with_title_and_context",
      "openai_speech_to_text",
      "litellm_speech_to_text",
      "litellm_embedding",
      "elevenlabs_sdk_scribe_v2",
      "elevenlabs_sdk_scribe_v2_verbatim",
      "elevenlabs_scribe_v2_contextual",
      "elevenlabs_scribe_v2_verbatim_contextual",
      "elevenlabs_scribe_v3",
      "elevenlabs_scribe_v3_verbatim",
      "elevenlabs_scribe_v3_contextual",
      "elevenlabs_scribe_v3_verbatim_contextual",
      "granite_speech_5.0_470m_turboctc",
      "granite_4.0_1b_speech",
      "granite_speech_5.0_2b",
      "qwen3_asr_1.7b",
      "qwen3_asr_0.6b",
      "nova_mme",
      "nova_mme_1024",
      "nova_mme_or_nova_mme",
      "nova_mme_1024_or_nova_mme_1024",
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

  @flagsaver.flagsaver(whisper_model_path="/flag/whisper.pt")
  def test_load_whisper_with_unparsed_flags(self):
    meta = encoder_registry.get_encoder_metadata("whisper_speech_to_text")
    with mock.patch.dict(flags.FLAGS.__dict__, {"__flags_parsed": False}):
      self.assertEqual(meta.load().model_path, "/flag/whisper.pt")

  def test_load_encoder_with_param_overrides(self):
    meta = encoder_registry.get_encoder_metadata("whisper_base_speech_to_text")
    self.assertEqual(meta.load().model_path, "base")
    with flagsaver.flagsaver(whisper_use_language_hint=False):
      encoder = meta.load(model_path="/custom/whisper/large-v3.pt")
    self.assertEqual(encoder.model_path, "/custom/whisper/large-v3.pt")
    self.assertFalse(encoder.use_language_hint)
    self.assertEqual(meta.load().model_path, "base")
    with self.assertRaises(TypeError):
      meta.load(unknown_param=123)

  @parameterized.parameters(
      "whisper_speech_to_text",
      "whisper_base_speech_to_text",
  )
  def test_whisper_use_language_hint_flag(self, name):
    meta = encoder_registry.get_encoder_metadata(name)
    self.assertTrue(meta.load().use_language_hint)
    with flagsaver.flagsaver(whisper_use_language_hint=True):
      self.assertTrue(meta.load().use_language_hint)
    with flagsaver.flagsaver(whisper_use_language_hint=False):
      self.assertFalse(meta.load().use_language_hint)

  @parameterized.named_parameters(
      ("clean", "elevenlabs_scribe_v3", True, False, ()),
      ("verbatim", "elevenlabs_scribe_v3_verbatim", False, False, ()),
      (
          "contextual",
          "elevenlabs_scribe_v3_contextual",
          True,
          True,
          ("contextual",),
      ),
      (
          "verbatim_contextual",
          "elevenlabs_scribe_v3_verbatim_contextual",
          False,
          True,
          ("contextual",),
      ),
  )
  def test_elevenlabs_scribe_v3_registration(
      self, name, expected_no_verbatim, expected_use_keyterms, expected_tags
  ):
    meta = encoder_registry.get_encoder_metadata(name)
    self.assertEqual(meta.tags, expected_tags)
    encoder = meta.load()
    self.assertEqual(encoder._model_id, "scribe_v3")
    self.assertEqual(encoder._no_verbatim, expected_no_verbatim)
    self.assertEqual(encoder._use_keyterms, expected_use_keyterms)
    self.assertFalse(encoder._tag_audio_events)
    self.assertFalse(encoder._diarize)


if __name__ == "__main__":
  absltest.main()
