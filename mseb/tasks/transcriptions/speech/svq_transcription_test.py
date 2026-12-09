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

import json
import os
import pathlib
import shutil
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
import apache_beam as beam
from apache_beam.testing import test_pipeline
from apache_beam.testing import util as beam_testing_util
from mseb import dataset
from mseb import task as task_lib
from mseb import types
from mseb.tasks import transcription
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

svq = pytest.importorskip("mseb.tasks.transcriptions.speech.svq")


@pytest.mark.whisper
@pytest.mark.optional
class SVQEnUsSpeechTranscriptionTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent.parent.parent,
        "testdata",
    )
    # Add a .git marker to prevent SimpleVoiceQuestionsDataset from trying to
    # download the data from Huggingface.
    cache_dir = self.create_tempdir().full_path
    shutil.rmtree(cache_dir)
    shutil.copytree(testdata_path, cache_dir)
    os.chmod(cache_dir, 0o755)
    pathlib.Path.touch(pathlib.Path(os.path.join(cache_dir, ".git")))
    # Mirror the SVQ 2.0.0 utterance records, which carry the salient terms
    # alongside the transcript truth.
    with open(
        os.path.join(cache_dir, "speech_transcription.jsonl"), encoding="utf-8"
    ) as f_in, open(
        os.path.join(cache_dir, "utts_en_us_clean.jsonl"), "w", encoding="utf-8"
    ) as f_out:
      for line in f_in:
        record = json.loads(line)
        record["topk_salient_terms"] = ["temperature", "steel"]
        record["custom_transcript"] = (
            f"Custom transcript for {record['utt_id']}"
        )
        record["contextual_bias"] = f"Bias for {record['utt_id']}"
        f_out.write(json.dumps(record) + "\n")
    self.cache_dir = cache_dir
    self.enter_context(
        flagsaver.flagsaver((dataset._DATASET_BASEPATH, cache_dir))
    )

  def test_svq_en_us_speech_transcription_sounds_with_unparsed_flags(self):
    task = svq.SVQEnUsSpeechTranscription()
    # Resolve the dataset base path from `--dataset_basepath` up front so that
    # only the task's own flag reads run unparsed.
    _ = task.svq_dataset
    with mock.patch.dict(flags.FLAGS.__dict__, {"__flags_parsed": False}):
      sounds = list(task.multimodal_inputs())
    self.assertLen(sounds, 2)
    self.assertIs(type(sounds[0]), types.Sound)
    self.assertEqual(
        sounds[0].context.text, "At what temperature does steel melt?"
    )

  def test_svq_en_us_speech_transcription_sounds_with_transcript_key(self):
    task = svq.SVQEnUsSpeechTranscription()
    with flagsaver.flagsaver((task_lib.TRANSCRIPT_KEY, "custom_transcript")):
      sounds = list(task.multimodal_inputs())
    self.assertLen(sounds, 2)
    self.assertIs(type(sounds[0]), types.Sound)
    self.assertEqual(
        sounds[0].context.text,
        "Custom transcript for utt_11697423627206642872",
    )
    self.assertEqual(
        sounds[1].context.text,
        "Custom transcript for utt_15041124811443622614",
    )

  def test_svq_en_us_speech_transcription_sounds_with_contextual_bias_key(
      self,
  ):
    task = svq.SVQEnUsSpeechTranscription()
    with flagsaver.flagsaver(
        (transcription.CONTEXTUAL_BIAS_KEY, "contextual_bias")
    ):
      sounds = list(task.multimodal_inputs())
    self.assertLen(sounds, 2)
    self.assertIs(type(sounds[0]), types.SoundWithTitleAndContext)
    assert isinstance(sounds[0], types.SoundWithTitleAndContext)
    self.assertEqual(
        sounds[0].context_text, "Bias for utt_11697423627206642872"
    )
    self.assertEqual(
        sounds[0].context.text, "At what temperature does steel melt?"
    )
    self.assertIs(type(sounds[1]), types.SoundWithTitleAndContext)
    assert isinstance(sounds[1], types.SoundWithTitleAndContext)
    self.assertEqual(
        sounds[1].context_text, "Bias for utt_15041124811443622614"
    )

  def test_svq_en_us_speech_transcription_sounds(self):
    task = svq.SVQEnUsSpeechTranscription()
    sounds = list(task.multimodal_inputs())
    self.assertLen(sounds, 2)
    sound = sounds[0]
    self.assertEqual(sound.context.id, "utt_11697423627206642872")
    self.assertEqual(sound.context.speaker_id, "speaker_5452472707103026757")
    self.assertEqual(sound.context.speaker_age, 27)
    self.assertEqual(sound.context.language, "en_us")
    sound = sounds[1]
    self.assertEqual(sound.context.id, "utt_15041124811443622614")
    self.assertEqual(sound.context.speaker_id, "speaker_10322347911861405809")
    self.assertEqual(sound.context.speaker_age, 25)
    self.assertEqual(sound.context.language, "en_us")

  def test_svq_en_us_speech_transcription_examples(self):
    task = svq.SVQEnUsSpeechTranscription()
    examples = list(task.examples("speech_transcription"))
    self.assertLen(examples, 2)
    example = examples[0]
    self.assertEqual(example.sound_id, "utt_11697423627206642872")
    self.assertEqual(example.text, "At what temperature does steel melt?")
    self.assertEqual(example.language, "en_us")
    example = examples[1]
    self.assertEqual(example.sound_id, "utt_15041124811443622614")
    self.assertEqual(example.text, "At what temperature does steel melt?")
    self.assertEqual(example.language, "en_us")

  def test_svq_en_us_speech_transcription_multimodal_inputs_beam(self):
    task = svq.SVQEnUsSpeechTranscription()
    transform = task.multimodal_inputs_beam()
    self.assertIsNotNone(transform)

  def test_svq_en_us_speech_transcription_explicit_base_path(self):
    with flagsaver.flagsaver((dataset._DATASET_BASEPATH, "/nonexistent")):
      task = svq.SVQEnUsSpeechTranscription(base_path=self.cache_dir)
      sounds = list(task.multimodal_inputs())
      examples = list(task.examples("speech_transcription"))
    self.assertEqual(task.svq_dataset.base_path, self.cache_dir)
    self.assertLen(sounds, 2)
    self.assertEqual(sounds[0].context.id, "utt_11697423627206642872")
    self.assertEqual(sounds[1].context.id, "utt_15041124811443622614")
    self.assertLen(examples, 2)
    self.assertEqual(examples[0].sound_id, "utt_11697423627206642872")
    self.assertEqual(examples[0].text, "At what temperature does steel melt?")
    self.assertEqual(examples[1].sound_id, "utt_15041124811443622614")

  def test_svq_en_us_speech_transcription_streaming(self):
    streaming_dir = self.create_tempdir().full_path
    with open(os.path.join(self.cache_dir, "roses-are.wav"), "rb") as f_wav:
      real_wav = f_wav.read()
    with open(
        os.path.join(self.cache_dir, "utts_en_us_clean.jsonl"),
        encoding="utf-8",
    ) as f_in:
      records = [json.loads(line) for line in f_in]
    for record in records:
      record["waveform"] = {
          "bytes": real_wav,
          "path": f"{record['utt_id']}.wav",
      }
    table = pa.Table.from_pandas(pd.DataFrame(records))
    meta = {**(table.schema.metadata or {}), b"mseb_version": b"2.0.0"}
    pq.write_table(
        table.replace_schema_metadata(meta),
        os.path.join(streaming_dir, "utts_en_us_clean.parquet"),
    )
    index_records = [
        {
            "utt_id": record["utt_id"],
            "speaker_id": record["speaker_id"],
            "speaker_gender": record["speaker_gender"],
            "speaker_age": record["speaker_age"],
            "environment": record["environment"],
            "locale": record["locale"],
            "index": f"utts_en_us_clean:{idx}",
        }
        for idx, record in enumerate(records)
    ]
    pd.DataFrame(index_records).to_json(
        os.path.join(streaming_dir, "utt_index.jsonl"),
        orient="records",
        lines=True,
    )

    with (
        flagsaver.flagsaver((dataset._DATASET_BASEPATH, "/nonexistent")),
        mock.patch.object(svq.svq, "DEFAULT_BASE_PATH", None),
        mock.patch.object(
            svq.svq.utils,
            "list_hf_files",
            return_value=["utts_en_us_clean.parquet"],
            autospec=True,
        ),
        mock.patch.object(
            svq.svq.utils,
            "open_hf_file",
            side_effect=lambda repo_id, fn: open(
                os.path.join(streaming_dir, fn), "rb"
            ),
            autospec=True,
        ),
    ):
      task = svq.SVQEnUsSpeechTranscription(streaming=True)
      self.assertTrue(task.svq_dataset.streaming)
      self.assertIsNone(task.svq_dataset.base_path)
      sounds = list(task.multimodal_inputs())
      examples = list(task.examples("speech_transcription"))
      with test_pipeline.TestPipeline() as p:
        beam_sounds = p | task.multimodal_inputs_beam()
        beam_testing_util.assert_that(
            beam_sounds | beam.Map(lambda s: s.context.id),
            beam_testing_util.equal_to([
                "utt_11697423627206642872",
                "utt_15041124811443622614",
            ]),
        )

    self.assertLen(sounds, 2)
    self.assertEqual(sounds[0].context.id, "utt_11697423627206642872")
    self.assertEqual(sounds[1].context.id, "utt_15041124811443622614")
    self.assertLen(examples, 2)
    self.assertEqual(examples[0].sound_id, "utt_11697423627206642872")
    self.assertEqual(examples[0].text, "At what temperature does steel melt?")

  def test_svq_en_us_speech_transcription_streaming_default(self):
    with (
        flagsaver.flagsaver((dataset._DATASET_BASEPATH, None)),
        mock.patch.object(svq.svq, "DEFAULT_BASE_PATH", None),
    ):
      default_task = svq.SVQEnUsSpeechTranscription()
      self.assertTrue(default_task.svq_dataset.streaming)
      self.assertIsNone(default_task.svq_dataset.base_path)

      local_task = svq.SVQEnUsSpeechTranscription(base_path=self.cache_dir)
      self.assertFalse(local_task.svq_dataset.streaming)
      self.assertEqual(local_task.svq_dataset.base_path, self.cache_dir)

      with self.assertRaisesRegex(ValueError, "basepath must be provided"):
        _ = svq.SVQEnUsSpeechTranscription(streaming=False).svq_dataset


class DynamicClassGenerationTest(absltest.TestCase):
  """Tests for the factory-generated locale-specific task classes."""

  def test_all_locale_classes_exist(self):
    for locale, (suffix, _) in svq._SVQ_LOCALES.items():
      class_name = f"SVQ{suffix}SpeechTranscription"
      self.assertTrue(
          hasattr(svq, class_name),
          f"Missing class {class_name} for locale {locale}",
      )

  def test_locale_class_has_correct_locale(self):
    task_cls = getattr(svq, "SVQEnUsSpeechTranscription")
    self.assertEqual(task_cls.locale, "en_us")

  def test_locale_class_has_correct_metadata_name(self):
    task_cls = getattr(svq, "SVQArEgSpeechTranscription")
    self.assertEqual(task_cls.metadata.name, "SVQArEgSpeechTranscription")

  def test_locale_class_has_correct_eval_langs(self):
    task_cls = getattr(svq, "SVQFiFiSpeechTranscription")
    self.assertEqual(task_cls.metadata.eval_langs, ["fi-FI"])

  def test_locale_class_inherits_from_base(self):
    task_cls = getattr(svq, "SVQKoKrSpeechTranscription")
    self.assertTrue(issubclass(task_cls, svq.SVQSpeechTranscription))

  def test_locale_class_default_size_is_none(self):
    task_cls = getattr(svq, "SVQSwSpeechTranscription")
    self.assertIsNone(task_cls.size)

  def test_compact_classes_exist(self):
    for locale, (suffix, _) in svq._SVQ_LOCALES.items():
      class_name = f"SVQ{suffix}SpeechTranscriptionCompact"
      self.assertTrue(
          hasattr(svq, class_name),
          f"Missing compact class {class_name} for locale {locale}",
      )

  def test_compact_class_has_correct_size(self):
    task_cls = getattr(svq, "SVQEnUsSpeechTranscriptionCompact")
    self.assertEqual(task_cls.size, "compact")

  def test_compact_class_has_correct_locale(self):
    task_cls = getattr(svq, "SVQRuRuSpeechTranscriptionCompact")
    self.assertEqual(task_cls.locale, "ru_ru")

  def test_compact_class_inherits_from_base(self):
    task_cls = getattr(svq, "SVQTeInSpeechTranscriptionCompact")
    self.assertTrue(issubclass(task_cls, svq.SVQSpeechTranscription))

  def test_debug_classes_exist(self):
    for suffix in ("EnUs", "FiFi"):
      class_name = f"SVQ{suffix}SpeechTranscriptionDebug"
      self.assertTrue(
          hasattr(svq, class_name),
          f"Missing debug class {class_name}",
      )

  def test_debug_class_has_correct_size(self):
    task_cls = getattr(svq, "SVQEnUsSpeechTranscriptionDebug")
    self.assertEqual(task_cls.size, "debug")

  def test_debug_only_en_us_and_fi_fi(self):
    """Debug classes should only exist for en-US and fi-FI."""
    for locale, (suffix, _) in svq._SVQ_LOCALES.items():
      class_name = f"SVQ{suffix}SpeechTranscriptionDebug"
      if locale in ("en_us", "fi_fi"):
        self.assertTrue(hasattr(svq, class_name))
      else:
        self.assertFalse(
            hasattr(svq, class_name),
            f"Unexpected debug class {class_name}",
        )

  def test_metadata_type_is_speech_transcription(self):
    task_cls = getattr(svq, "SVQHiInSpeechTranscription")
    self.assertEqual(task_cls.metadata.type, "SpeechTranscription")

  def test_metadata_main_score_is_wer(self):
    task_cls = getattr(svq, "SVQJaJpSpeechTranscription")
    self.assertEqual(task_cls.metadata.main_score, "WER")

  def test_total_class_count(self):
    """26 locales * 2 (default + compact) + 2 debug = 54 classes."""
    num_expected = len(svq._SVQ_LOCALES) * 2 + 2
    generated = [
        name
        for name in dir(svq)
        if name.startswith("SVQ")
        and name != "SVQSpeechTranscription"
        and isinstance(getattr(svq, name), type)
        and issubclass(getattr(svq, name), svq.SVQSpeechTranscription)
    ]
    self.assertLen(generated, num_expected)

  def test_ur_pk_locale_exists(self):
    """Verify the new ur_pk locale is included."""
    self.assertIn("ur_pk", svq._SVQ_LOCALES)
    self.assertTrue(hasattr(svq, "SVQUrPkSpeechTranscription"))
    self.assertTrue(hasattr(svq, "SVQUrPkSpeechTranscriptionCompact"))


class BaseClassTest(absltest.TestCase):
  """Tests for SVQSpeechTranscription base class attributes."""

  def test_base_locale_is_none(self):
    self.assertIsNone(svq.SVQSpeechTranscription.locale)

  def test_base_size_is_none(self):
    self.assertIsNone(svq.SVQSpeechTranscription.size)

  def test_sub_tasks(self):
    task = svq.SVQSpeechTranscription()
    self.assertIn("speech_transcription", task.sub_tasks)
    self.assertIn("speech_transcription:clean", task.sub_tasks)
    self.assertIn("speech_transcription:media_noise", task.sub_tasks)
    self.assertIn("speech_transcription:traffic_noise", task.sub_tasks)
    self.assertIn("speech_transcription:background_speech", task.sub_tasks)

  def test_multimodal_inputs_beam_passes_locale_and_size(self):
    # Locale/size subclasses are dynamically added to globals(), so getattr
    # avoids static attribute errors in Pyrefly/pytype.
    task = getattr(svq, "SVQEnUsSpeechTranscriptionDebug")(
        base_path="/tmp/svq"
    )
    with mock.patch.object(
        task.svq_dataset, "get_task_sounds_beam", autospec=True
    ) as mock_beam:
      task.multimodal_inputs_beam()
      mock_beam.assert_called_once_with(
          "utts_en_us_*", locale="en_us", size="debug"
      )


if __name__ == "__main__":
  absltest.main()
