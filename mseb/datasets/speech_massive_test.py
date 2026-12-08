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

import os
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
import apache_beam as beam
from apache_beam.testing import test_pipeline
from apache_beam.testing import util as beam_util
from mseb.datasets import speech_massive
import numpy as np
import pandas as pd


class SpeechMassiveTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.testdata_dir = self.create_tempdir()

    lang_dir = os.path.join(self.testdata_dir.full_path, "de-DE")
    os.makedirs(lang_dir)

    mock_data = dict(
        id=["2205"],
        locale=["de-DE"],
        partition=["test"],
        scenario=[10],
        scenario_str=["audio"],
        intent_idx=[46],
        intent_str=["audio_volume_mute"],
        utt=["stille für zwei stunden"],
        annot_utt=["stille für [time : zwei stunden]"],
        worker_id=["8"],
        slot_method=[{
            "slot": np.array(["time"]),
            "method": np.array(["translation"]),
        }],
        judgments=[{
            "worker_id": np.array(["27", "28", "8"]),
            "intent_score": np.array([1, 1, 1], dtype=np.int8),
            "slots_score": np.array([1, 1, 1], dtype=np.int8),
            "grammar_score": np.array([3, 4, 4], dtype=np.int8),
            "spelling_score": np.array([2, 2, 2], dtype=np.int8),
            "language_identification": np.array(["target", "target", "target"]),
        }],
        tokens=[np.array(["stille", "für", "zwei", "stunden"])],
        labels=[np.array(["Other", "Other", "time", "time"])],
        audio=[{
            "bytes": (
                b"RIFF$\x00\x00\x00WAVEfmt"
                b" \x10\x00\x00\x00\x01\x00\x01\x00@\x1f\x00\x00\x80>\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
            ),
            "path": "c15b5445ba46918a8d678e7b59b80aa6.wav",
        }],
        path=["test/c15b5445ba46918a8d678e7b59b80aa6.wav"],
        is_transcript_reported=[False],
        is_validated=[True],
        speaker_id=["5f32d5f107d49607c3f6cf7a"],
        speaker_sex=["Female"],
        speaker_age=["40"],
        speaker_ethnicity_simple=["White"],
        speaker_country_of_birth=["Germany"],
        speaker_country_of_residence=["Germany"],
        speaker_nationality=["Germany"],
        speaker_first_language=["German"],
    )
    pd.DataFrame(mock_data).to_parquet(
        os.path.join(lang_dir, "test-00000-of-00001.parquet")
    )

  @mock.patch("mseb.utils.download_from_hf")
  def test_loading_and_parsing(self, _):
    dataset = speech_massive.SpeechMassiveDataset(
        base_path=self.testdata_dir.full_path,
        filename="de-DE/test-00000-of-00001.parquet",
    )

    self.assertLen(dataset, 1)

    task_df = dataset.get_task_data()
    self.assertIsInstance(task_df, pd.DataFrame)
    self.assertLen(task_df, 1)
    self.assertNotIn("audio", task_df.columns)

    record = task_df.iloc[0]
    self.assertEqual(record.locale, "de-DE")
    self.assertEqual(record.partition, "test")
    self.assertEqual(record.speaker_id, "5f32d5f107d49607c3f6cf7a")
    self.assertEqual(record.speaker_sex, "Female")
    self.assertEqual(record.speaker_age, "40")
    self.assertEqual(record.intent_str, "audio_volume_mute")
    self.assertEqual(record.intent_idx, 46)

  def test_default_base_path_resolution(self):
    with flagsaver.flagsaver(dataset_basepath=None):
      with mock.patch.object(
          speech_massive, "DEFAULT_BASE_PATH", self.testdata_dir.full_path
      ):
        dataset = speech_massive.SpeechMassiveDataset(
            filename="de-DE/test-00000-of-00001.parquet"
        )
        self.assertEqual(dataset.base_path, self.testdata_dir.full_path)
        self.assertLen(dataset, 1)

  @mock.patch("mseb.utils.download_from_hf")
  def test_default_base_path_missing_file_raises_without_download(
      self, mock_download
  ):
    with flagsaver.flagsaver(dataset_basepath=None):
      with mock.patch.object(
          speech_massive, "DEFAULT_BASE_PATH", self.testdata_dir.full_path
      ):
        dataset = speech_massive.SpeechMassiveDataset(
            filename="de-DE/nonexistent.parquet"
        )
        with self.assertRaises(FileNotFoundError):
          _ = len(dataset)
        mock_download.assert_not_called()

  @mock.patch("mseb.utils.download_from_hf")
  def test_get_sound(self, _):
    dataset = speech_massive.SpeechMassiveDataset(
        base_path=self.testdata_dir.full_path,
        filename="de-DE/test-?????-of-?????.parquet",
    )
    record = dataset.get_task_data(with_audio=True).iloc[0]
    sound = dataset.get_sound(record)
    self.assertEqual(
        sound.context.id, "test/c15b5445ba46918a8d678e7b59b80aa6.wav"
    )
    self.assertEqual(sound.context.text, "stille für zwei stunden")
    self.assertEqual(sound.context.speaker_id, "5f32d5f107d49607c3f6cf7a")
    self.assertEqual(sound.context.speaker_age, 40)
    self.assertEqual(sound.context.speaker_gender, "Female")
    self.assertAlmostEqual(sound.context.waveform_end_second, 0.0)

  @mock.patch("mseb.utils.download_from_hf")
  def test_get_task_data_beam(self, _):
    dataset = speech_massive.SpeechMassiveDataset(
        base_path=self.testdata_dir.full_path,
        filename="de-DE/test-?????-of-?????.parquet",
    )
    with test_pipeline.TestPipeline() as p:
      pcoll = p | dataset.get_task_data_beam()

      expected_output = [{
          "locale": "de-DE",
          "partition": "test",
          "speaker_id": "5f32d5f107d49607c3f6cf7a",
          "text": "stille für zwei stunden",
      }]

      beam_util.assert_that(
          pcoll
          | "MapToSimpleDict"
          >> beam.Map(
              lambda x: {
                  "locale": x["locale"],
                  "partition": x["partition"],
                  "speaker_id": x["speaker_id"],
                  "text": x["sound"].context.text,
              }
          ),
          beam_util.equal_to(expected_output),
      )

  @mock.patch("mseb.utils.download_from_hf")
  def test_get_task_sounds_beam(self, _):
    dataset = speech_massive.SpeechMassiveDataset(
        base_path=self.testdata_dir.full_path,
        filename="de-DE/test-?????-of-?????.parquet",
    )
    with test_pipeline.TestPipeline() as p:
      pcoll = p | dataset.get_task_sounds_beam(locale="de_de")

      expected_output = [{
          "id": "test/c15b5445ba46918a8d678e7b59b80aa6.wav",
          "language": "de_de",
      }]

      beam_util.assert_that(
          pcoll
          | "MapToSimpleDict"
          >> beam.Map(
              lambda x: {
                  "id": x.context.id,
                  "language": x.context.language,
              }
          ),
          beam_util.equal_to(expected_output),
      )

  def test_get_task_sounds_beam_filters_by_size(self):
    lang_dir = os.path.join(self.testdata_dir.full_path, "de-DE")
    parquet_path = os.path.join(lang_dir, "test-00000-of-00001.parquet")
    df = pd.read_parquet(parquet_path)
    debug_row = df.iloc[0].copy()
    debug_row["id"] = "6902"
    debug_row["path"] = "test/debug_sample.wav"
    # Invalid WAV bytes on the non-matching row prove WAV decoding is skipped.
    df.at[0, "audio"] = {"bytes": b"invalid-wav-bytes", "path": "ignored.wav"}
    pd.concat([df, pd.DataFrame([debug_row])], ignore_index=True).to_parquet(
        parquet_path
    )

    dataset = speech_massive.SpeechMassiveDataset(
        base_path=self.testdata_dir.full_path,
        filename="de-DE/test-?????-of-?????.parquet",
    )
    with test_pipeline.TestPipeline() as p:
      pcoll = p | dataset.get_task_sounds_beam(locale="de_de", size="debug")

      beam_util.assert_that(
          pcoll | "TakeIds" >> beam.Map(lambda x: x.context.id),
          beam_util.equal_to(["test/debug_sample.wav"]),
      )

  def test_get_task_sounds_beam_empty_size_match(self):
    dataset = speech_massive.SpeechMassiveDataset(
        base_path=self.testdata_dir.full_path,
        filename="de-DE/test-?????-of-?????.parquet",
    )
    with test_pipeline.TestPipeline() as p:
      pcoll = p | dataset.get_task_sounds_beam(locale="de_de", size="debug")
      beam_util.assert_that(pcoll, beam_util.equal_to([]))

  def test_get_task_sounds_beam_unknown_size_raises(self):
    dataset = speech_massive.SpeechMassiveDataset(
        base_path=self.testdata_dir.full_path,
        filename="de-DE/test-?????-of-?????.parquet",
    )
    with self.assertRaisesRegex(ValueError, "Unknown SpeechMassive size"):
      dataset.get_task_sounds_beam(locale="de_de", size="unknown")


class DebugAndCompactIdsTest(absltest.TestCase):

  def test_is_member_of_debug_true(self):
    self.assertTrue(speech_massive.is_member_of_debug("6902"))
    self.assertTrue(speech_massive.is_member_of_debug("13734"))
    self.assertTrue(speech_massive.is_member_of_debug("16603"))

  def test_is_member_of_debug_false(self):
    self.assertFalse(speech_massive.is_member_of_debug("non_existent_id"))
    self.assertFalse(speech_massive.is_member_of_debug(""))

  def test_is_member_of_compact_true(self):
    self.assertTrue(speech_massive.is_member_of_compact("0"))
    self.assertTrue(speech_massive.is_member_of_compact("10125"))

  def test_is_member_of_compact_false(self):
    self.assertFalse(speech_massive.is_member_of_compact("non_existent_id"))
    self.assertFalse(speech_massive.is_member_of_compact(""))

  def test_is_member_of_compact_size(self):
    count = 0
    for i in range(20_000):
      count += int(speech_massive.is_member_of_compact(str(i)))
    self.assertEqual(count, 500)


if __name__ == "__main__":
  absltest.main()
