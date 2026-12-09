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

from concurrent import futures
import contextlib
import copy
import os
import pathlib
import pickle
import sys
import threading
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
import apache_beam as beam
from apache_beam.testing import test_pipeline
from apache_beam.testing import util as beam_testing_util
from etils import epath
from mseb.datasets import simple_voice_questions as svq
from packaging import version
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# Mock the array_record dependency
sys.modules["array_record"] = mock.MagicMock()


class SimpleVoiceQuestionsTest(absltest.TestCase):

  def test_corpus_and_task_loading(self):
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=testdata_path)

    self.assertLen(dataset, 4)

    sound1 = dataset.get_sound({"utt_id": "utt_14868079180393484423"})
    self.assertEqual(sound1.context.id, "utt_14868079180393484423")
    self.assertEqual(sound1.context.speaker_id, "speaker_14224269439222776736")
    self.assertEqual(sound1.context.speaker_age, 40)
    self.assertEqual(sound1.context.language, "en_us")

    task_df = dataset.get_task_data("test_task")
    self.assertIsInstance(task_df, pd.DataFrame)
    self.assertLen(task_df, 1)

    task_record = task_df.iloc[0]
    self.assertEqual(task_record["utt_id"], "utt_14868079180393484423")
    self.assertEqual(task_record["task"], "retrieval_in_lang")
    self.assertIn("1480 and 1481", task_record["passage_text"])

  def test_default_base_path_resolution(self):
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    with flagsaver.flagsaver(dataset_basepath=None):
      with mock.patch.object(svq, "DEFAULT_BASE_PATH", testdata_path):
        dataset = svq.SimpleVoiceQuestionsDataset()
        self.assertEqual(dataset.base_path, testdata_path)
        self.assertLen(dataset, 4)

  def test_streaming_lookup_caches_recent_url_shards(self):
    index_df = pd.DataFrame({
        "utt_id": ["a0", "a1", "b0", "c0", "raw0", "none0", "bad0"],
        "index": [
            "utts_a:0",
            "utts_a:1",
            "utts_b:0",
            "utts_c:0",
            "utts_raw:0",
            "utts_invalid:0",
            "utts_invalid:1",
        ],
    })
    shards = {
        name: pd.DataFrame(
            {"waveform": [{"bytes": f"{name}{i}".encode()} for i in range(2)]}
        )
        for name in ("utts_a", "utts_b", "utts_c")
    }
    shards["utts_raw"] = pd.DataFrame({"waveform": [b"raw_bytes"]})
    shards["utts_invalid"] = pd.DataFrame(
        {"waveform": [{"bytes": None, "path": "x.wav"}, 123]}
    )

    def fake_read_parquet(buf, columns=None):
      self.assertEqual(columns, ["waveform"])
      return shards[buf.removesuffix(".parquet")]

    lookup = svq._UttLookup(base_path="", utt_index_df=index_df, streaming=True)
    with (
        mock.patch.object(
            svq.utils,
            "open_hf_file",
            side_effect=lambda repo_id, fn: contextlib.nullcontext(fn),
            autospec=True,
        ),
        mock.patch.object(
            svq.pd,
            "read_parquet",
            side_effect=fake_read_parquet,
            autospec=True,
        ) as read_parquet,
    ):
      # Access a0 -> b0 -> a1 -> c0 to verify LRU promotion keeps utts_a cached
      # and evicts utts_b instead.
      self.assertEqual(lookup("a0"), b"utts_a0")
      self.assertEqual(lookup("b0"), b"utts_b0")
      self.assertEqual(lookup("a1"), b"utts_a1")
      self.assertEqual(read_parquet.call_count, 2)
      self.assertEqual(lookup("c0"), b"utts_c0")  # Evicts utts_b.
      self.assertEqual(lookup("a0"), b"utts_a0")  # utts_a is still cached.
      self.assertEqual(read_parquet.call_count, 3)
      self.assertEqual(lookup("b0"), b"utts_b0")  # Re-fetches evicted utts_b.
      self.assertEqual(read_parquet.call_count, 4)
      self.assertEqual(lookup("raw0"), b"raw_bytes")
      with self.assertRaisesRegex(ValueError, "Unexpected waveform"):
        lookup("none0")
      with self.assertRaisesRegex(ValueError, "Unexpected waveform"):
        lookup("bad0")

  def test_streaming_does_not_require_base_path(self):
    with flagsaver.flagsaver(dataset_basepath=None):
      with mock.patch.object(svq, "DEFAULT_BASE_PATH", None):
        with self.assertLogs(level="INFO") as logs:
          default_dataset = svq.SimpleVoiceQuestionsDataset()
        self.assertTrue(default_dataset.streaming)
        self.assertIsNone(default_dataset.base_path)
        self.assertTrue(
            any("defaulting to streaming" in msg for msg in logs.output)
        )

        local_dataset = svq.SimpleVoiceQuestionsDataset(base_path="/local/svq")
        self.assertFalse(local_dataset.streaming)
        self.assertEqual(local_dataset.base_path, "/local/svq")

        with self.assertRaisesRegex(ValueError, "basepath must be provided"):
          svq.SimpleVoiceQuestionsDataset(streaming=False)
        dataset = svq.SimpleVoiceQuestionsDataset(streaming=True)
    self.assertTrue(dataset.streaming)
    self.assertIsNone(dataset.base_path)

    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    with open(os.path.join(testdata_path, "roses-are.wav"), "rb") as f_wav:
      real_wav = f_wav.read()

    index_df = pd.DataFrame({
        "utt_id": ["utt_stream_1"],
        "index": ["utts_en_us_clean:0"],
        "locale": ["en_us"],
        "speaker_id": ["speaker_s1"],
        "speaker_age": [30],
        "gender": ["Female"],
        "text": ["hello streaming"],
    })
    audio_df = pd.DataFrame({"waveform": [{"bytes": real_wav}]})

    with (
        mock.patch.object(
            svq.utils,
            "open_hf_file",
            side_effect=lambda repo_id, fn: contextlib.nullcontext(fn),
            autospec=True,
        ) as mock_open,
        mock.patch.object(
            pd, "read_json", return_value=index_df
        ) as mock_read_json,
        mock.patch.object(
            pd, "read_parquet", return_value=audio_df
        ) as mock_read_parquet,
    ):
      sound = dataset.get_sound({"utt_id": "utt_stream_1"})

    self.assertEqual(
        mock_open.call_args_list,
        [
            mock.call("google/mseb_svq", "utt_index.jsonl"),
            mock.call("google/mseb_svq", "utts_en_us_clean.parquet"),
        ],
    )
    mock_read_json.assert_called_once_with("utt_index.jsonl", lines=True)
    mock_read_parquet.assert_called_once_with(
        "utts_en_us_clean.parquet",
        columns=["waveform"],
    )
    self.assertEqual(sound.context.id, "utt_stream_1")
    self.assertNotEmpty(sound.waveform)

    with self.assertRaisesRegex(ValueError, "base_path must be provided"):
      dataset._get_task_path("test_task")
    with self.assertRaisesRegex(ValueError, "base_path must be provided"):
      svq._UttLookup(base_path=None, utt_index_df=index_df, streaming=False)

  def test_parquet_reading(self):
    """Verifies reading from Parquet task and audio files."""
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    temp_dir = self.create_tempdir().full_path

    # 1. Create task data parquet
    task_df = pd.DataFrame({
        "utt_id": ["utt_p1"],
        "task": ["p_task"],
        "passage_text": ["text in parquet"],
        "waveform": [b"audio bytes"],
    })
    table = pa.Table.from_pandas(task_df)
    custom_meta = {
        **(table.schema.metadata or {}),
        b"mseb_dataset": b"svq",
        b"mseb_version": b"2.0.0",
        b"mseb_schema_version": b"2",
    }
    table = table.replace_schema_metadata(custom_meta)
    pq.write_table(table, os.path.join(temp_dir, "test_p_task.parquet"))

    # 2. Use real wav for audio bytes
    with open(os.path.join(testdata_path, "roses-are.wav"), "rb") as f_wav:
      real_wav = f_wav.read()

    audio_df = pd.DataFrame({
        "utt_id": ["utt_p1"],
        "locale": ["en_us"],
        "speaker_id": ["speaker_p1"],
        "speaker_age": [25],
        "speaker_gender": ["Female"],
        "environment": ["clean"],
        "text": ["hello parquet"],
        "waveform": [real_wav],
    })
    audio_df.to_parquet(os.path.join(temp_dir, "utts_en_us_clean.parquet"))

    # 3. Load dataset
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=temp_dir)

    # 4. Verify index scan worked (no utt_index.jsonl exists)
    self.assertLen(dataset, 1)

    # 5. Verify audio reading
    sound1 = dataset.get_sound({"utt_id": "utt_p1"})
    self.assertEqual(sound1.context.id, "utt_p1")
    self.assertEqual(sound1.context.speaker_id, "speaker_p1")
    self.assertEqual(sound1.context.language, "en_us")
    self.assertNotEmpty(sound1.waveform)

    # 6. Verify task data reading
    loaded_task_df = dataset.get_task_data("test_p_task")
    self.assertLen(loaded_task_df, 1)
    self.assertEqual(loaded_task_df.iloc[0]["utt_id"], "utt_p1")
    self.assertNotIn("waveform", loaded_task_df.columns)

  def test_get_task_data_for_text_index(self):
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=testdata_path)
    examples = list(
        dataset.get_task_data("passage_retrieval_in_lang_index").itertuples()
    )
    self.assertLen(examples, 3)
    example = examples[0]
    self.assertEqual(example.id, "english-5046980532842052129-41")
    self.assertEqual(example.title, "American football")
    self.assertTrue(example.context.startswith("Football games last for a"))

    example = examples[1]
    self.assertEqual(example.id, "english-688112198501873749-3")
    self.assertEqual(
        example.title, "Cannabis classification in the United Kingdom"
    )
    self.assertTrue(example.context.startswith("Early in January 2006 Charles"))

    example = examples[2]
    self.assertEqual(example.id, "english-1064747448949054415-7")
    self.assertEqual(example.title, "Little Albert experiment")
    self.assertTrue(example.context.startswith("Albert was about one year old"))

  def test_get_task_path_with_wildcard(self):
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=testdata_path)

    # 1. task_name with wildcard: test_task*
    path = dataset._get_task_path("test_task*")
    self.assertTrue(path.endswith("test_task*.jsonl"))

    # 2. get_task_data with wildcard returns dataframe
    task_df = dataset.get_task_data("test_task*")
    self.assertIsInstance(task_df, pd.DataFrame)
    self.assertLen(task_df, 1)

  def test_get_task_data_jsonl_deprecation_warning(self):
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=testdata_path)
    with self.assertLogs(level="WARNING") as cm:
      _ = dataset.get_task_data("test_task")
    self.assertTrue(any("JSONL is deprecated" in msg for msg in cm.output))

  def test_init_and_beam_transforms_skip_eager_index_load(self):
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )

    with mock.patch.object(
        svq.SimpleVoiceQuestionsDataset, "_load_index", autospec=True
    ) as mock_load_index:
      dataset = svq.SimpleVoiceQuestionsDataset(base_path=testdata_path)
      data_transform = dataset.get_task_data_beam("test_task")
      _ = dataset.get_task_sounds_beam("test_task", locale="en_us")
      pickled_dataset_len = len(pickle.dumps(dataset))
      pickled_transform_len = len(pickle.dumps(data_transform))

    mock_load_index.assert_not_called()
    self.assertIsNone(data_transform._index)
    self.assertLess(pickled_dataset_len, 2048)
    self.assertLess(pickled_transform_len, 2048)

  def test_index_loads_once_on_demand_and_resets_across_copy(self):
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=testdata_path)

    with mock.patch.object(
        dataset, "_load_index", wraps=dataset._load_index
    ) as mock_load_index:
      corpus_len = len(dataset)
      sound = dataset.get_sound({"utt_id": "utt_14868079180393484423"})
    pickled_len = len(pickle.dumps(dataset))
    cloned_idle = copy.deepcopy(dataset)
    cloned_sound = copy.deepcopy(dataset).get_sound(
        {"utt_id": "utt_14868079180393484423"}
    )

    mock_load_index.assert_called_once()
    self.assertEqual(corpus_len, 4)
    self.assertEqual(sound.context.id, "utt_14868079180393484423")
    self.assertLess(pickled_len, 2048)
    self.assertIsNone(cloned_idle._index_df)
    self.assertEqual(cloned_sound.waveform.shape, (88320,))

  def test_concurrent_access_loads_index_once(self):
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=testdata_path)
    barrier = threading.Barrier(4)

    def read_corpus(_: int) -> tuple[int, bool]:
      barrier.wait()
      return (
          len(dataset),
          "utt_14868079180393484423" in dataset.utt_id_to_record,
      )

    with mock.patch.object(
        dataset, "_load_index", wraps=dataset._load_index
    ) as mock_load_index:
      with futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(read_corpus, range(4)))

    mock_load_index.assert_called_once()
    self.assertEqual(results, [(4, True)] * 4)

  def test_streaming_get_task_data_parquet_and_fallback(self):
    temp_dir = self.create_tempdir().full_path

    def write_task_parquet(filename: str, df: pd.DataFrame, ver: bytes):
      table = pa.Table.from_pandas(df)
      meta = {**(table.schema.metadata or {}), b"mseb_version": ver}
      pq.write_table(
          table.replace_schema_metadata(meta), os.path.join(temp_dir, filename)
      )

    write_task_parquet(
        "utts_en_us_clean.parquet",
        pd.DataFrame({
            "utt_id": ["utt_1"],
            "locale": ["en_us"],
            "transcript_truth": ["hello"],
            "waveform": [b"audio1"],
        }),
        b"2.0.0",
    )
    write_task_parquet(
        "utts_en_us_media_noise.parquet",
        pd.DataFrame({
            "utt_id": ["utt_2"],
            "locale": ["en_us"],
            "transcript_truth": ["world"],
            "waveform": [b"audio2"],
        }),
        b"2.0.0",
    )
    write_task_parquet(
        "old_task.parquet",
        pd.DataFrame({"utt_id": ["utt_old"]}),
        b"1.0.0",
    )
    with open(os.path.join(temp_dir, "legacy_task.jsonl"), "w") as f:
      f.write('{"utt_id": "utt_json"}\n')

    hf_files = [
        "utts_en_us_media_noise.parquet",
        "utts_en_us_clean.parquet",
        "utts_en_us_backup/nested.parquet",
        "utts_fi_fi_clean.parquet",
        "old_task.parquet",
        "legacy_task.jsonl",
    ]
    ds = svq.SimpleVoiceQuestionsDataset(streaming=True)
    with (
        mock.patch.object(
            svq.utils, "list_hf_files", return_value=hf_files, autospec=True
        ) as mock_list,
        mock.patch.object(
            svq.utils,
            "open_hf_file",
            side_effect=lambda repo_id, fn: open(
                os.path.join(temp_dir, fn), "rb"
            ),
            autospec=True,
        ),
    ):
      df = ds.get_task_data("utts_en_us_*")
      self.assertEqual(list(df["utt_id"]), ["utt_1", "utt_2"])
      self.assertNotIn("waveform", df.columns)

      with self.assertRaisesRegex(ValueError, "version < 2.0.0"):
        ds.get_task_data("old_task")

      with self.assertLogs(level="WARNING") as cm:
        jsonl_df = ds.get_task_data("legacy_task")
      self.assertEqual(list(jsonl_df["utt_id"]), ["utt_json"])
      self.assertTrue(any("JSONL is deprecated" in msg for msg in cm.output))

      with self.assertRaises(FileNotFoundError):
        ds.get_task_data("missing_task")

      with self.assertRaisesRegex(ValueError, "task_name must be provided"):
        ds.get_task_data()

    mock_list.assert_called_once_with("google/mseb_svq")

  def test_streaming_load_index_fallback_does_not_deadlock(self):
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    with open(os.path.join(testdata_path, "roses-are.wav"), "rb") as f_wav:
      real_wav = f_wav.read()

    shard_df = pd.DataFrame({
        "utt_id": ["utt_fallback"],
        "locale": ["en_us"],
        "speaker_id": ["speaker_fb"],
        "speaker_age": [29],
        "speaker_gender": ["Female"],
        "environment": ["clean"],
        "text": ["fallback scan"],
        "waveform": [{"bytes": real_wav}],
    })

    def fake_open_hf_file(repo_id, fn):
      del repo_id
      if fn == "utt_index.jsonl":
        raise FileNotFoundError("missing utt_index.jsonl")
      return contextlib.nullcontext(fn)

    ds = svq.SimpleVoiceQuestionsDataset(base_path=None, streaming=True)
    with (
        mock.patch.object(
            svq.utils,
            "open_hf_file",
            side_effect=fake_open_hf_file,
            autospec=True,
        ) as mock_open,
        mock.patch.object(
            svq.utils,
            "list_hf_files",
            return_value=[
                "utts_en_us_clean.parquet",
                "task_shard.parquet",
                "nested/utts_other.parquet",
            ],
            autospec=True,
        ) as mock_list,
        mock.patch.object(
            svq.pd, "read_parquet", return_value=shard_df, autospec=True
        ),
    ):
      sound = ds.get_sound({"utt_id": "utt_fallback"})

    mock_list.assert_called_once_with("google/mseb_svq")
    self.assertEqual(
        mock_open.call_args_list,
        [
            mock.call("google/mseb_svq", "utt_index.jsonl"),
            mock.call("google/mseb_svq", "utts_en_us_clean.parquet"),
            mock.call("google/mseb_svq", "utts_en_us_clean.parquet"),
        ],
    )
    self.assertEqual(
        ds._hf_files_cache,
        [
            "utts_en_us_clean.parquet",
            "task_shard.parquet",
            "nested/utts_other.parquet",
        ],
    )
    self.assertEqual(sound.context.id, "utt_fallback")
    self.assertEqual(sound.waveform.shape, (147663,))


class SimpleVoiceQuestionsBeamTest(absltest.TestCase):

  def test_get_task_data_beam(self):
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=testdata_path)
    with test_pipeline.TestPipeline() as p:
      examples = p | dataset.get_task_data_beam("test_task")
      expected_output = [{
          "text": "When did the Ottoman empire conquer Italy?",
          "utt_id": "utt_14868079180393484423",
          "waveform": (88320,),
      }]
      beam_testing_util.assert_that(
          examples
          | beam.Map(
              lambda x: {
                  "text": x["text"],
                  "utt_id": x["utt_id"],
                  "waveform": x["sound"].waveform.shape,
              }
          ),
          beam_testing_util.equal_to(expected_output),
      )

  def test_get_task_sounds_beam(self):
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=testdata_path)
    with test_pipeline.TestPipeline() as p:
      examples = p | dataset.get_task_sounds_beam("test_task")
      expected_output = [{
          "waveform": (88320,),
      }]
      beam_testing_util.assert_that(
          examples
          | beam.Map(
              lambda x: {"waveform": x.waveform.shape},
          ),
          beam_testing_util.equal_to(expected_output),
      )

  def test_get_task_data_beam_parquet_uses_embedded_waveform_without_index(
      self,
  ):
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    temp_dir = self.create_tempdir().full_path
    with open(os.path.join(testdata_path, "roses-are.wav"), "rb") as f_wav:
      real_wav = f_wav.read()
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame({
                "utt_id": ["utt_p1"],
                "locale": ["en_us"],
                "speaker_id": ["speaker_p1"],
                "speaker_age": [25],
                "speaker_gender": ["Female"],
                "text": ["hello parquet"],
                "prompt": ["question?"],
                "waveform": [{"bytes": real_wav, "path": "roses-are.wav"}],
            })
        ),
        os.path.join(temp_dir, "parquet_task.parquet"),
    )
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=temp_dir)

    with mock.patch.object(
        svq.SimpleVoiceQuestionsDataset, "_load_index", autospec=True
    ) as mock_load_index:
      with test_pipeline.TestPipeline() as p:
        examples = p | dataset.get_task_data_beam("parquet_task")
        beam_testing_util.assert_that(
            examples
            | beam.Map(
                lambda x: (
                    x["utt_id"],
                    x["prompt"],
                    "waveform" in x,
                    x["sound"].waveform.shape,
                )
            ),
            beam_testing_util.equal_to(
                [("utt_p1", "question?", False, (147663,))]
            ),
        )

    mock_load_index.assert_not_called()

  def test_load_audio_fn_falls_back_to_utt_lookup(self):
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    temp_dir = self.create_tempdir().full_path
    with open(os.path.join(testdata_path, "roses-are.wav"), "rb") as f_wav:
      real_wav = f_wav.read()
    record = {
        "utt_id": "utt_p1",
        "locale": "en_us",
        "speaker_id": "speaker_p1",
        "speaker_age": 25,
        "speaker_gender": "Female",
        "environment": "clean",
        "text": "hello parquet",
    }
    pd.DataFrame([record | {"waveform": real_wav}]).to_parquet(
        os.path.join(temp_dir, "utts_en_us_clean.parquet")
    )
    load_fn = svq._LoadAudioFn(temp_dir)

    null_bytes_out = list(
        load_fn.process(
            record | {"waveform": {"bytes": None, "path": "utt_p1.wav"}}
        )
    )
    missing_col_out = list(load_fn.process(record))

    self.assertLen(null_bytes_out, 1)
    self.assertNotIn("waveform", null_bytes_out[0])
    self.assertEqual(null_bytes_out[0]["sound"].waveform.shape, (147663,))
    self.assertLen(missing_col_out, 1)
    self.assertEqual(missing_col_out[0]["sound"].waveform.shape, (147663,))

  def test_get_task_sounds_beam_parquet_projects_sound_columns(self):
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    temp_dir = self.create_tempdir().full_path
    with open(os.path.join(testdata_path, "roses-are.wav"), "rb") as f_wav:
      real_wav = f_wav.read()
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame({
                "utt_id": ["utt_p1"],
                "locale": ["en_us"],
                "speaker_id": ["speaker_p1"],
                "speaker_age": [25],
                "speaker_gender": ["Female"],
                "text": ["hello parquet"],
                "unused_col": ["ignored"],
                "waveform": [real_wav],
            })
        ),
        os.path.join(temp_dir, "parquet_task.parquet"),
    )
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=temp_dir)
    read_fn = svq._ReadParquetRecordsFn(columns=svq._SOUND_COLUMNS)

    records = list(
        read_fn.process(os.path.join(temp_dir, "parquet_task.parquet"))
    )
    with test_pipeline.TestPipeline() as p:
      sounds = p | dataset.get_task_sounds_beam("parquet_task", locale="en_us")
      beam_testing_util.assert_that(
          sounds | beam.Map(lambda s: (s.context.id, s.waveform.shape)),
          beam_testing_util.equal_to([("utt_p1", (147663,))]),
      )

    self.assertLen(records, 1)
    self.assertEqual(
        list(records[0].keys()),
        [
            "utt_id",
            "locale",
            "speaker_id",
            "speaker_age",
            "speaker_gender",
            "text",
            "waveform",
        ],
    )

  def test_get_task_sounds_beam_streaming_parquet(self):
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    temp_dir = self.create_tempdir().full_path
    with open(os.path.join(testdata_path, "roses-are.wav"), "rb") as f_wav:
      real_wav = f_wav.read()
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame({
                "utt_id": ["utt_p1"],
                "locale": ["en_us"],
                "speaker_id": ["speaker_p1"],
                "speaker_age": [25],
                "speaker_gender": ["Female"],
                "text": ["hello parquet"],
                "waveform": [real_wav],
            })
        ),
        os.path.join(temp_dir, "utts_en_us_clean.parquet"),
    )
    dataset = svq.SimpleVoiceQuestionsDataset(streaming=True)
    with (
        mock.patch.object(
            svq.utils,
            "list_hf_files",
            return_value=["utts_en_us_clean.parquet"],
            autospec=True,
        ),
        mock.patch.object(
            svq.utils,
            "open_hf_file",
            side_effect=lambda repo_id, fn: open(
                os.path.join(temp_dir, fn), "rb"
            ),
            autospec=True,
        ),
    ):
      with test_pipeline.TestPipeline() as p:
        sounds = p | dataset.get_task_sounds_beam(
            "utts_en_us_*", locale="en_us"
        )
        beam_testing_util.assert_that(
            sounds | beam.Map(lambda s: (s.context.id, s.waveform.shape)),
            beam_testing_util.equal_to([("utt_p1", (147663,))]),
        )

  def test_get_task_data_beam_streaming_jsonl_raises(self):
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=None, streaming=True)
    with mock.patch.object(
        svq.utils,
        "list_hf_files",
        return_value=["legacy_task.jsonl"],
        autospec=True,
    ):
      with self.assertRaisesRegex(
          ValueError, "Streaming JSONL is not supported"
      ):
        dataset.get_task_data_beam("legacy_task")

  def test_load_audio_fn_streaming_falls_back_to_utt_lookup(self):
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    with open(os.path.join(testdata_path, "roses-are.wav"), "rb") as f_wav:
      real_wav = f_wav.read()

    index_df = pd.DataFrame(
        {"utt_id": ["utt_s1"], "index": ["utts_en_us_clean:0"]}
    )
    audio_df = pd.DataFrame({"waveform": [{"bytes": real_wav}]})
    record = {
        "utt_id": "utt_s1",
        "locale": "en_us",
        "speaker_id": "speaker_s1",
        "speaker_age": 25,
        "speaker_gender": "Female",
        "text": "hello streaming",
    }
    load_fn = svq._LoadAudioFn(
        base_path=None,
        index_df=index_df,
        streaming=True,
        repo_id="custom/repo",
    )
    with (
        mock.patch.object(
            svq.utils,
            "open_hf_file",
            side_effect=lambda repo_id, fn: contextlib.nullcontext(fn),
            autospec=True,
        ) as mock_open,
        mock.patch.object(
            svq.pd, "read_parquet", return_value=audio_df, autospec=True
        ) as mock_read_parquet,
    ):
      outputs = list(load_fn.process(record))

    mock_open.assert_called_once_with("custom/repo", "utts_en_us_clean.parquet")
    mock_read_parquet.assert_called_once_with(
        "utts_en_us_clean.parquet",
        columns=["waveform"],
    )
    self.assertLen(outputs, 1)
    self.assertEqual(outputs[0]["sound"].context.id, "utt_s1")
    self.assertEqual(outputs[0]["sound"].waveform.shape, (147663,))

  def test_read_task_data_validates_task_files(self):
    with self.assertRaisesRegex(ValueError, "must not be empty"):
      svq.ReadTaskData(None, None, [])
    with self.assertRaisesRegex(ValueError, "must not mix"):
      svq.ReadTaskData(None, None, ["a.parquet", "b.jsonl"])
    with self.assertRaisesRegex(ValueError, "Streaming JSONL is not supported"):
      svq.ReadTaskData(None, None, ["a.jsonl"], streaming=True)

  def test_get_parquet_version_and_missing_metadata(self):
    temp_dir = self.create_tempdir().full_path
    no_meta_path = os.path.join(temp_dir, "no_meta.parquet")
    with_meta_path = os.path.join(temp_dir, "with_meta.parquet")

    table = pa.Table.from_pandas(pd.DataFrame({"utt_id": ["u1"]}))
    pq.write_table(table, no_meta_path)
    pq.write_table(
        table.replace_schema_metadata(
            {**(table.schema.metadata or {}), b"mseb_version": b"2.0.0"}
        ),
        with_meta_path,
    )

    dataset = svq.SimpleVoiceQuestionsDataset(base_path=temp_dir)
    self.assertIsNone(dataset.get_parquet_version(epath.Path(no_meta_path)))
    self.assertEqual(
        dataset.get_parquet_version(epath.Path(with_meta_path)),
        version.Version("2.0.0"),
    )
    with self.assertRaisesRegex(ValueError, "Parquet files with version <"):
      dataset.get_task_data("no_meta")

  def _read_test_wav(self) -> bytes:
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    with open(os.path.join(testdata_path, "roses-are.wav"), "rb") as f_wav:
      return f_wav.read()

  def _write_parquet(self, path: str, columns: dict[str, list[object]]) -> None:
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(columns)), path)

  def test_get_task_sounds_beam_filters_by_size(self):
    temp_dir = self.create_tempdir().full_path
    self._write_parquet(
        os.path.join(temp_dir, "parquet_size_task.parquet"),
        {
            "utt_id": ["utt_debug", "utt_non_debug"],
            "locale": ["en_us", "en_us"],
            "speaker_id": ["s1", "s2"],
            "speaker_age": [25, 30],
            "speaker_gender": ["Female", "Male"],
            "text": ["hello debug", "hello other"],
            "span_context_id_in_lang": [
                None,
                "english-9999999999999999999-0",
            ],
            "passage_id_in_lang": [
                "english-1023841985531689286-0",
                "english-9999999999999999999-0",
            ],
            "waveform": [self._read_test_wav(), b"not-decoded-if-filtered"],
        },
    )
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=temp_dir)
    with test_pipeline.TestPipeline() as p:
      sounds = p | dataset.get_task_sounds_beam(
          "parquet_size_task", locale="en_us", size="debug"
      )
      beam_testing_util.assert_that(
          sounds | beam.Map(lambda s: s.context.id),
          beam_testing_util.equal_to(["utt_debug"]),
      )

  def test_get_task_sounds_beam_unknown_size_raises(self):
    temp_dir = self.create_tempdir().full_path
    self._write_parquet(
        os.path.join(temp_dir, "parquet_size_task.parquet"),
        {
            "utt_id": ["utt_1"],
            "passage_id_in_lang": ["english-1023841985531689286-0"],
        },
    )
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=temp_dir)
    with self.assertRaisesRegex(ValueError, "Unknown SVQ size"):
      dataset.get_task_sounds_beam("parquet_size_task", size="unknown")

  def test_read_parquet_records_missing_size_columns_raises(self):
    temp_dir = self.create_tempdir().full_path
    parquet_path = os.path.join(temp_dir, "no_size_cols.parquet")
    self._write_parquet(
        parquet_path,
        {
            "utt_id": ["utt_1"],
            "locale": ["en_us"],
            "waveform": [b"bytes"],
        },
    )
    read_fn = svq._ReadParquetRecordsFn(
        columns=svq._SOUND_COLUMNS, size="debug"
    )
    with self.assertRaisesRegex(ValueError, "No available columns for size"):
      list(read_fn.process(parquet_path))

  def test_get_task_data_beam_filters_by_size_with_default_columns(self):
    temp_dir = self.create_tempdir().full_path
    self._write_parquet(
        os.path.join(temp_dir, "parquet_default_cols.parquet"),
        {
            "utt_id": ["utt_debug", "utt_precedence_non_debug"],
            "locale": ["en_us", "en_us"],
            "speaker_id": ["s1", "s2"],
            "speaker_age": [25, 30],
            "speaker_gender": ["Female", "Male"],
            "text": ["debug", "precedence"],
            "prompt": ["keep_prompt", "drop_prompt"],
            "span_context_id_in_lang": [
                None,
                "english-9999999999999999999-0",
            ],
            "passage_id_in_lang": [
                "english-1023841985531689286-0",
                "english-1023841985531689286-0",
            ],
            "waveform": [self._read_test_wav(), b"not-decoded"],
        },
    )
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=temp_dir)
    with test_pipeline.TestPipeline() as p:
      records = p | dataset.get_task_data_beam(
          "parquet_default_cols", size="debug"
      )
      beam_testing_util.assert_that(
          records | beam.Map(lambda r: (r["utt_id"], r["prompt"])),
          beam_testing_util.equal_to([("utt_debug", "keep_prompt")]),
      )

  def test_all_null_size_columns_raises_in_beam_and_pandas(self):
    temp_dir = self.create_tempdir().full_path
    parquet_path = os.path.join(temp_dir, "parquet_all_null.parquet")
    self._write_parquet(
        parquet_path,
        {
            "utt_id": ["utt_all_null"],
            "locale": ["en_us"],
            "span_context_id_in_lang": [None],
            "passage_id_in_lang": [None],
            "waveform": [b"not-decoded"],
        },
    )
    read_fn = svq._ReadParquetRecordsFn(
        columns=svq._SOUND_COLUMNS, size="debug"
    )
    with self.assertRaisesRegex(ValueError, "has no non-null ID"):
      list(read_fn.process(parquet_path))

    df = pd.DataFrame({
        "utt_id": ["utt_all_null"],
        "span_context_id_in_lang": [None],
        "passage_id_in_lang": [None],
    })
    with self.assertRaisesRegex(ValueError, "no non-null ID"):
      svq.filter_df_by_size(df, "debug")

  def test_get_task_data_filters_by_size(self):
    temp_dir = self.create_tempdir().full_path
    jsonl_path = os.path.join(temp_dir, "jsonl_pandas_size.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
      f.write(
          '{"utt_id": "utt_debug", "locale": "en_us",'
          ' "passage_id_in_lang": "english-1023841985531689286-0"}\n'
      )
      f.write(
          '{"utt_id": "utt_other", "locale": "en_us",'
          ' "passage_id_in_lang": "english-9999999999999999999-0"}\n'
      )
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=temp_dir)
    df = dataset.get_task_data("jsonl_pandas_size", size="debug")
    self.assertEqual(list(df["utt_id"]), ["utt_debug"])

  def test_get_task_sounds_beam_jsonl_filters_by_size(self):
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, "testdata"
    )
    temp_dir = self.create_tempdir().full_path
    for name in ("utt_index.jsonl", "utts_test.array_record"):
      os.symlink(
          os.path.join(testdata_path, name), os.path.join(temp_dir, name)
      )
    jsonl_path = os.path.join(temp_dir, "jsonl_size_task.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
      f.write(
          '{"utt_id": "utt_14868079180393484423", "locale": "en_us",'
          ' "passage_id_in_lang": "english-1023841985531689286-0"}\n'
      )
      f.write(
          '{"utt_id": "utt_dropped", "locale": "en_us",'
          ' "passage_id_in_lang": "english-9999999999999999999-0"}\n'
      )
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=temp_dir)
    with test_pipeline.TestPipeline() as p:
      sounds = p | dataset.get_task_sounds_beam(
          "jsonl_size_task", locale="en_us", size="debug"
      )
      beam_testing_util.assert_that(
          sounds | beam.Map(lambda s: s.context.id),
          beam_testing_util.equal_to(["utt_14868079180393484423"]),
      )

  def test_get_task_sounds_beam_jsonl_missing_size_columns_raises(self):
    temp_dir = self.create_tempdir().full_path
    jsonl_path = os.path.join(temp_dir, "jsonl_no_size_cols.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
      f.write('{"utt_id": "utt_1", "locale": "en_us"}\n')
    dataset = svq.SimpleVoiceQuestionsDataset(base_path=temp_dir)
    # DirectRunner raises ValueError directly; OSS FnApiRunner wraps it in
    # RuntimeError with the ValueError message.
    with self.assertRaisesRegex(
        (ValueError, RuntimeError), "has no non-null ID"
    ):
      with test_pipeline.TestPipeline() as p:
        _ = p | dataset.get_task_sounds_beam(
            "jsonl_no_size_cols", locale="en_us", size="debug"
        )

  def test_filter_df_by_size_empty_dataframe_preserves_columns(self):
    empty_df = pd.DataFrame(
        columns=["utt_id", "locale", "span_context_id_in_lang"]
    )
    filtered = svq.filter_df_by_size(empty_df, "debug")
    self.assertEmpty(filtered)
    self.assertEqual(
        list(filtered.columns), ["utt_id", "locale", "span_context_id_in_lang"]
    )


class DebugAndCompactIdsTest(absltest.TestCase):

  en_us_debug_ids = frozenset(["english-1023841985531689286-0"])
  en_us_compact_ids = frozenset([
      "english-1013075043552405329-1",
      "english-1044649523385871566-unanswerable",
      "english-1064747448949054415-7",
      "english-1064747448949054415-hardneg",
      "english-1197222004524038880-1",
      "english-1264071991021340289-1",
      "english-1298723421647901462-0",
      "english-1347908151160428725-0",
      "english-1356074792695973856-4",
      "english-1359282452262011334-1",
      "english-1360114685716945666-1",
      "english-1360114685716945666-hardneg",
      "english-1375094054550680625-3",
      "english-1463732605740571606-0",
      "english-1577834323197837243-0",
      "english-1577834323197837243-hardneg",
      "english-1640258764646360549-0",
      "english-1640258764646360549-hardneg",
      "english-1662190204764100642-2",
      "english-1810054990200701266-unanswerable",
      "english-1848367054623696958-unanswerable",
      "english-1913968562111170972-0",
      "english-1942442647947361898-3",
      "english-1986059127695536116-1",
      "english-2032767756445883143-unanswerable",
      "english-2167897353717705239-69",
      "english-2309386951399761873-1",
      "english-2319527872315677300-3",
      "english-232871804352712741-unanswerable",
      "english-2355481313607243405-unanswerable",
      "english-2434442980932265153-0",
      "english-2444802273883221503-1",
      "english-2471603311286838742-21",
      "english-2517957265054881082-unanswerable",
      "english-253335608955804013-1",
      "english-2597391587796947642-0",
      "english-2641919363563907533-1",
      "english-26877567669879423-0",
      "english-2701885947129929908-unanswerable",
      "english-2820648820822461668-8",
      "english-2820648820822461668-hardneg",
      "english-2864275957596155312-7",
      "english-2882270841052454693-0",
      "english-2882292491796977240-1",
      "english-3011872850274813186-3",
      "english-3319635330094884167-unanswerable",
      "english-3358237151640751403-2",
      "english-3374165101294687391-unanswerable",
      "english-3443071400046142337-1",
      "english-3473781237720382149-1",
      "english-3539319984015733711-unanswerable",
      "english-3599721395855638525-unanswerable",
      "english-3618141739982651754-unanswerable",
      "english-3689099405642202640-unanswerable",
      "english-3812922085569725207-unanswerable",
      "english-3879445836338602469-0",
      "english-3908818313392780702-65",
      "english-3908818313392780702-hardneg",
      "english-3975196836850383080-unanswerable",
      "english-401021787859300366-0",
      "english-401021787859300366-hardneg",
      "english-4027288846005132050-unanswerable",
      "english-4163089137008587780-0",
      "english-4163667823969277427-3",
      "english-4210920905838002642-0",
      "english-421701566450088093-3",
      "english-4225037846803633098-unanswerable",
      "english-4260304375433341273-1",
      "english-4261706040863712345-0",
      "english-4323547264153241093-0",
      "english-4539097282891342191-41",
      "english-4590337798130293056-2",
      "english-4674872451828485326-unanswerable",
      "english-4725156418854269681-44",
      "english-4782903997375296544-1",
      "english-4782903997375296544-hardneg",
      "english-4790007474572433259-0",
      "english-4964977131168768525-1",
      "english-5012830287019895859-0",
      "english-5032717905348125101-unanswerable",
      "english-5060468068030676044-unanswerable",
      "english-506693546683012611-2",
      "english-5077531780679483767-0",
      "english-5104313143888469313-0",
      "english-5114159386069318359-unanswerable",
      "english-5155384431248772041-unanswerable",
      "english-5216470109383900255-2",
      "english-5216470109383900255-hardneg",
      "english-5269498633060487352-2",
      "english-5275860767708524269-1",
      "english-5301772522231969011-0",
      "english-5311113706508002399-unanswerable",
      "english-5405331830480005545-1",
      "english-5510856342282824089-unanswerable",
      "english-5523524595204420490-1",
      "english-5622166675883070691-7",
      "english-5637512466953514328-0",
      "english-5721595100193340415-0",
      "english-5780502942056463300-unanswerable",
      "english-5800215647141349484-1",
      "english-5835918546555621276-unanswerable",
      "english-5855832749626425517-unanswerable",
      "english-5876690046840863188-0",
      "english-5879729437435705942-0",
      "english-5879729437435705942-hardneg",
      "english-591070073881154771-unanswerable",
      "english-5994270192654843584-1",
      "english-6002482519002554863-1",
      "english-6147079051558956179-1",
      "english-6168271604358708687-2",
      "english-6290884808794995681-4",
      "english-6379021904018218628-0",
      "english-6407559700341446485-0",
      "english-6429059614580506234-1",
      "english-6434699501474565471-1",
      "english-6565717106776633160-0",
      "english-6610661708917736323-0",
      "english-6664356684955693556-unanswerable",
      "english-6687426756904531315-1",
      "english-6797735977740245512-1",
      "english-6876342878441633747-unanswerable",
      "english-6881830147976483569-23",
      "english-689604312092867767-0",
      "english-6902299526489826941-unanswerable",
      "english-6904755975403324445-2",
      "english-6961820136495685249-2",
      "english-722764438406881516-unanswerable",
      "english-7252180375367453563-0",
      "english-7372530028217303717-0",
      "english-7372530028217303717-hardneg",
      "english-7409343364639642124-2",
      "english-7560873334121191928-2",
      "english-7647851922052537937-16",
      "english-7741592576223040501-0",
      "english-7972826999068434556-unanswerable",
      "english-8044021069896175822-1",
      "english-8180342425271606269-3",
      "english-8220218936256154798-9",
      "english-8265415952722957754-0",
      "english-8316598853790612263-unanswerable",
      "english-8374833937470290055-1",
      "english-8374833937470290055-hardneg",
      "english-8546385239371819738-2",
      "english-8597231724078111257-3",
      "english-8672956666888086575-unanswerable",
      "english-8779422158141987627-2",
      "english-8829853015323060333-0",
      "english-8833858246473029796-0",
      "english-8869774466654254833-4",
      "english-8899274890698009155-0",
      "english-8935335957693757271-1",
      "english-8957185251033348605-2",
      "english-8978955744356268921-0",
      "english-9056403167679676010-16",
      "english-9192694517841150070-unanswerable",
      "english-946329094949257504-unanswerable",
  ])

  def test_parse_passage_id(self):
    self.assertEqual(
        svq.parse_passage_id("korean-7766157635581715307-8"),
        7766157635581715307,
    )
    self.assertEqual(
        svq.parse_passage_id("telugu-4169385342211309471-hardneg"),
        4169385342211309471,
    )
    self.assertEqual(
        svq.parse_passage_id("telugu-7821963702660540176-unanswerable"),
        7821963702660540176,
    )
    self.assertEqual(
        svq.parse_passage_id("-7615928064691233550"),
        -7615928064691233550,
    )
    self.assertEqual(
        svq.parse_passage_id("8484105171262018122"),
        8484105171262018122,
    )
    self.assertEqual(
        svq.parse_passage_id("arabic--3663137242854443418-hardneg-0"),
        -3663137242854443418,
    )
    self.assertEqual(
        svq.parse_passage_id("arabic--3663137242854443418-hardneg-97"),
        -3663137242854443418,
    )
    self.assertEqual(
        svq.parse_passage_id("-2824701212017261608-hardneg-2"),
        -2824701212017261608,
    )

  def test_is_member_of_debug_true(self):
    for passage_id in self.en_us_debug_ids:
      self.assertTrue(svq.is_member_of_debug(passage_id))
    fi_fi_debug_ids = frozenset(["finnish-6264265882157989975-0"])
    for passage_id in fi_fi_debug_ids:
      self.assertTrue(svq.is_member_of_debug(passage_id))

  def test_is_member_of_debug_false(self):
    for passage_id in self.en_us_compact_ids - self.en_us_debug_ids:
      self.assertFalse(svq.is_member_of_debug(passage_id))
    self.assertRaises(ValueError, svq.is_member_of_debug, "non_existent_id")

  def test_is_member_of_compact_true(self):
    for passage_id in self.en_us_compact_ids:
      self.assertTrue(svq.is_member_of_compact(passage_id))

  def test_is_member_of_compact_false(self):
    en_us_clean_ids = frozenset([
        "english-1006643187836546432-0",
        "english-1009049296232977537-5",
        "english-1012655370919523547-0",
        "english-1012655370919523547-hardneg",
        "english-1013075043552405329-1",
        "english-1013451500741008318-0",
        "english-1022933163132156056-0",
        "english-1023841985531689286-0",
        "english-1030902826834814846-unanswerable",
        "english-1044649523385871566-unanswerable",
        "english-104797818784953260-0",
        "english-1064747448949054415-7",
        "english-1064747448949054415-hardneg",
        "english-1075062663762088024-1",
        "english-1078480440254352318-unanswerable",
        "english-1081123452566750393-unanswerable",
        "english-1088327424233102581-0",
        "english-1119088506359576597-6",
        "english-1123662536893507935-unanswerable",
        "english-1130481139817813910-0",
        "english-1132274335775723250-unanswerable",
        "english-1135720666372697895-0",
        "english-1135958357653965540-7",
        "english-1137883380698201921-0",
        "english-1148007807433588917-18",
        "english-115693033212074862-1",
        "english-1169658216723027680-unanswerable",
        "english-1172135579852310239-1",
        "english-1187244988789050005-unanswerable",
        "english-1188019741043408688-5",
        "english-1197222004524038880-1",
        "english-1200970863074961419-unanswerable",
        "english-1203035085635529767-30",
        "english-1226583707494673904-0",
        "english-1236256350305247220-1",
        "english-1241926832511726718-0",
        "english-1241926832511726718-hardneg",
        "english-1257772232085720952-unanswerable",
        "english-1259560018037925705-unanswerable",
        "english-1260260569606400755-2",
        "english-1264071991021340289-1",
        "english-1266331938184403936-unanswerable",
        "english-1271321024866907227-0",
        "english-1274220212688955614-0",
        "english-1281251328860173310-unanswerable",
        "english-1298723421647901462-0",
        "english-1300980898166627600-unanswerable",
        "english-1312058401080950480-1",
        "english-132087108365184080-unanswerable",
        "english-1328685561597385641-1",
        "english-1339903781289250025-0",
        "english-1347908151160428725-0",
        "english-1349145957645931961-3",
        "english-1354336005157864050-unanswerable",
        "english-1356074792695973856-4",
        "english-1359282452262011334-1",
        "english-1360114685716945666-1",
        "english-1360114685716945666-hardneg",
        "english-13667982255952366-1",
        "english-1367151271044342371-0",
        "english-1375094054550680625-3",
        "english-1380252458722864037-7",
        "english-1397596740498223012-0",
        "english-1403051205681061812-0",
        "english-1403210795575660016-0",
        "english-1406290231879941702-0",
        "english-1406290231879941702-hardneg",
        "english-1411880705719921363-1",
        "english-1417753022693130608-0",
        "english-1417753022693130608-hardneg",
        "english-1418163546793833959-0",
        "english-1418381207701851706-2",
        "english-1419106156193031694-unanswerable",
        "english-1423940558074996784-0",
        "english-142844030983854903-0",
        "english-1435875563607465238-0",
        "english-145721087446352353-0",
        "english-1463732605740571606-0",
        "english-1463824301343826496-unanswerable",
        "english-1464908733290455659-0",
        "english-1475385789907800108-0",
        "english-1478053122978754257-0",
        "english-1479483375355519448-1",
        "english-1484949703878161624-unanswerable",
        "english-1486714097426716206-unanswerable",
        "english-1494142970548275694-3",
        "english-1503561570712809416-unanswerable",
        "english-1503982416709332979-0",
        "english-1504371297754345991-unanswerable",
        "english-1510698651428021090-0",
        "english-1518030195295389495-unanswerable",
        "english-1518541191913479138-10",
        "english-1536369908473714594-unanswerable",
        "english-1549323992775074660-0",
        "english-1552893258533796452-3",
        "english-1559273561566310390-unanswerable",
        "english-1568197572082974911-unanswerable",
        "english-1574484924230917002-unanswerable",
        "english-1577834323197837243-0",
        "english-1577834323197837243-hardneg",
        "english-1585063165423550717-24",
        "english-1590472406924444177-1",
        "english-159247128089336800-1",
        "english-1596127665701188136-0",
        "english-1640258764646360549-0",
        "english-1640258764646360549-hardneg",
        "english-1648037118164320659-1",
        "english-1648037118164320659-hardneg",
        "english-1650653533907276307-unanswerable",
        "english-1652234695036950800-0",
        "english-1652563375833760719-1",
        "english-1652563375833760719-hardneg",
        "english-1662190204764100642-2",
        "english-1665515912865133701-0",
        "english-166601815540422523-3",
        "english-1672995308600768613-unanswerable",
        "english-1678327222728137801-unanswerable",
        "english-1690818795501768266-0",
        "english-1704371649717882553-unanswerable",
        "english-1711794448230909910-2",
        "english-1716481999133810425-0",
        "english-1724266004935786296-0",
        "english-1729104789600151468-unanswerable",
        "english-1730372883613010216-unanswerable",
        "english-1737920040095249360-11",
        "english-1742987259591788181-0",
        "english-174323868962761979-unanswerable",
        "english-1745913682053737662-1",
        "english-1750395196689089715-0",
        "english-1759115614776961638-1",
        "english-1771879765202451501-1",
        "english-177268026341503820-2",
        "english-1779393442975551654-2",
        "english-1794564108589317399-unanswerable",
        "english-1810054990200701266-unanswerable",
        "english-1810979345015303497-23",
        "english-1812331139662173932-0",
        "english-1813612651302724619-unanswerable",
        "english-1821006394175914861-4",
        "english-1827422797737592316-10",
        "english-1827714118558158620-18",
        "english-1835901595611745213-0",
        "english-1838018434794333127-0",
        "english-1846134406878781069-1",
        "english-1848367054623696958-unanswerable",
        "english-1850754034047741781-unanswerable",
        "english-1856198750470862583-1",
        "english-1862811301727453796-4",
        "english-1863993490209895756-3",
        "english-1885177561727374493-unanswerable",
        "english-1886191442981300792-11",
        "english-1888291747238021143-unanswerable",
        "english-1906347687000435507-8",
        "english-1906347687000435507-hardneg",
        "english-1908934562932955607-unanswerable",
        "english-1910143817583387548-49",
        "english-1910143817583387548-hardneg",
        "english-1913968562111170972-0",
        "english-1918227748393785599-4",
        "english-1918227748393785599-hardneg",
        "english-1919096644327591783-0",
        "english-1928399793997430148-0",
        "english-193929726359320996-unanswerable",
        "english-1941099494368860635-0",
        "english-1942052112200907734-0",
        "english-1942442647947361898-3",
        "english-1942915601721602479-0",
        "english-1954582875206225016-0",
        "english-1954582875206225016-hardneg",
        "english-1955799472861433195-unanswerable",
        "english-1971306068685439134-2",
        "english-1978510660932978699-unanswerable",
        "english-1986059127695536116-1",
        "english-1989458972365506188-unanswerable",
        "english-2007506943513169225-1",
        "english-20137945925574011-0",
        "english-20137945925574011-hardneg",
        "english-2016368430960962552-0",
        "english-2019150211809301484-5",
        "english-2024402479857714620-unanswerable",
        "english-2032767756445883143-unanswerable",
        "english-2034028405354342918-13",
        "english-2038474130177143186-27",
        "english-2053536845165952249-unanswerable",
        "english-2055054382072962767-unanswerable",
        "english-2056308278328811573-7",
        "english-2057444418581103529-3",
        "english-2064173598722158670-2",
        "english-2064173598722158670-hardneg",
        "english-2064797062736782364-8",
        "english-2070616095669665800-unanswerable",
        "english-210320251312047261-27",
        "english-2114665037351439016-13",
        "english-21160168499098317-unanswerable",
        "english-2121899259774242743-1",
        "english-2128545166482825496-unanswerable",
        "english-2129687085686999300-unanswerable",
        "english-2135618861839213127-11",
        "english-2137724188488220663-unanswerable",
        "english-2144754837526760373-1",
        "english-2167897353717705239-69",
        "english-2181118767282618990-9",
        "english-2186137719786447747-0",
        "english-2186137719786447747-hardneg",
        "english-218942309757514348-0",
        "english-2192474165541508998-5",
        "english-219739362229892271-unanswerable",
        "english-2201474497439073197-unanswerable",
        "english-2217134329554997138-0",
        "english-2236245061989717876-unanswerable",
        "english-2238320927019331991-1",
        "english-2238320927019331991-hardneg",
        "english-2245865642014600894-0",
        "english-2246897129452998803-0",
        "english-2257914385612835351-1",
        "english-2270243816220838310-unanswerable",
        "english-2272539894158640955-0",
        "english-2272539894158640955-hardneg",
        "english-2276408421195606352-0",
        "english-227951411502603768-30",
        "english-2282273350431982585-unanswerable",
        "english-2294739118443055360-0",
        "english-2301541386502539707-unanswerable",
        "english-2309386951399761873-1",
        "english-2312759969983242154-unanswerable",
        "english-2314954037367256729-0",
        "english-2314954037367256729-hardneg",
        "english-2316650173778466960-2",
        "english-2319527872315677300-3",
        "english-2326615163889702692-unanswerable",
        "english-2328419811456471739-8",
        "english-232871804352712741-unanswerable",
        "english-2340315053613993457-0",
        "english-2343159179223019470-0",
        "english-2351225571863452325-1",
        "english-2355066555065063669-0",
        "english-2355481313607243405-unanswerable",
        "english-236586421016249176-unanswerable",
        "english-2368513559219089604-0",
        "english-2378897694411837506-2",
        "english-2380263249110504234-unanswerable",
        "english-2387103436148230940-1",
        "english-2387692181552428846-unanswerable",
        "english-2388087868973789452-unanswerable",
        "english-2392823114465540056-15",
        "english-2392996291786550560-1",
        "english-2404196003995383381-3",
        "english-2408813059050373826-1",
        "english-2417952446953531065-1",
        "english-2430672872835581780-unanswerable",
        "english-2434442980932265153-0",
        "english-2437700052626847742-0",
        "english-2444802273883221503-1",
        "english-244589797288035655-unanswerable",
        "english-2447354442048606301-2",
        "english-2448003439765515643-7",
        "english-2448003439765515643-hardneg",
        "english-245421025065463994-unanswerable",
        "english-2455107347084609541-unanswerable",
        "english-2455944447408748388-unanswerable",
        "english-2461379007479017458-unanswerable",
        "english-2469207811721486653-unanswerable",
        "english-2471257858381639782-1",
        "english-2471603311286838742-21",
        "english-2475868877069283762-0",
        "english-2483641648082790457-0",
        "english-2489957627535848249-4",
        "english-2493284010076323646-3",
        "english-2497561828795501282-unanswerable",
        "english-2517957265054881082-unanswerable",
        "english-2532661417312008578-7",
        "english-2532661417312008578-hardneg",
        "english-253335608955804013-1",
        "english-2536606761648691734-unanswerable",
        "english-2542704837547028894-0",
        "english-2555683551298886738-0",
        "english-256959683235990515-0",
        "english-2576761719408541905-1",
        "english-2582986759177567682-0",
        "english-2588134094008341838-1",
        "english-2597391587796947642-0",
        "english-2597846376691878056-unanswerable",
        "english-2610698836395917004-unanswerable",
        "english-261217656758284109-0",
        "english-2616659711547532808-unanswerable",
        "english-2625416371744049632-unanswerable",
        "english-2626634323925538646-unanswerable",
        "english-2631906580202484368-1",
        "english-2640372924290582728-2",
        "english-2640511704355654500-unanswerable",
        "english-2641919363563907533-1",
        "english-2645970656038859792-21",
        "english-2655279953912415845-unanswerable",
        "english-2683536840926146478-unanswerable",
        "english-26877567669879423-0",
        "english-2690150256644980594-unanswerable",
        "english-2701885947129929908-unanswerable",
        "english-2702993938807069534-2",
        "english-2704869738621609257-1",
        "english-2704869738621609257-hardneg",
        "english-2706346246917668274-0",
        "english-2716244767453622402-32",
        "english-2723620111255021380-unanswerable",
        "english-2725555870901581353-35",
        "english-2728771106922355729-unanswerable",
        "english-2734334628865436064-unanswerable",
        "english-2736393595511077504-unanswerable",
        "english-2741864013112528410-14",
        "english-2747805145808164936-0",
        "english-2751764984925344454-unanswerable",
        "english-2761395891262138389-0",
        "english-2765438011057965069-1",
        "english-2765438011057965069-hardneg",
        "english-2784205553788283389-0",
        "english-2792814091756483832-unanswerable",
        "english-2793335619968126759-4",
        "english-2802719528875384348-1",
        "english-2820648820822461668-8",
        "english-2820648820822461668-hardneg",
        "english-2821752121614230689-0",
        "english-28255849811327939-1",
        "english-2827242511709274660-4",
        "english-2832272737113890448-77",
        "english-2852412434797041176-6",
        "english-2852748302216338378-unanswerable",
        "english-2861998083887736947-unanswerable",
        "english-2864275957596155312-7",
        "english-287017248958769303-unanswerable",
        "english-2875712983358905256-unanswerable",
        "english-287843370250075390-2",
        "english-2880550536691422412-unanswerable",
        "english-2881226840076767954-30",
        "english-2882270841052454693-0",
        "english-2882292491796977240-1",
        "english-289363791632460404-0",
        "english-2894635559141050870-1",
        "english-2907269224292167205-2",
        "english-2920859826464221784-unanswerable",
        "english-2943567643619031353-unanswerable",
        "english-2957880619599400676-87",
        "english-2958426156515779757-0",
        "english-2969012719012849047-0",
        "english-2969901503395515190-unanswerable",
        "english-2977966621146273541-0",
        "english-2980720319573796491-0",
        "english-2980720319573796491-hardneg",
        "english-3002191326451975766-0",
        "english-3005287433229761780-0",
        "english-3005287433229761780-hardneg",
        "english-3008163048743313868-unanswerable",
        "english-3010906906692475346-unanswerable",
        "english-3011872850274813186-3",
        "english-3020678782637184448-0",
        "english-3021061585797840209-0",
        "english-3021543735503869623-unanswerable",
        "english-3026961522066535045-unanswerable",
        "english-3034680908121455120-1",
        "english-3034680908121455120-hardneg",
        "english-3037460908797586788-unanswerable",
        "english-3048400821559356858-unanswerable",
        "english-3061920646606530457-1",
        "english-3076386019698454916-unanswerable",
        "english-3086992182826957898-1",
        "english-3086992182826957898-hardneg",
        "english-3091603974270678054-4",
        "english-3102349373003445799-2",
        "english-3106071529165887588-unanswerable",
        "english-3118006489979017948-1",
        "english-3118035794881496621-6",
        "english-3119218072221085149-0",
        "english-3134491280522409689-0",
        "english-3136310200025898602-0",
        "english-3138885091880939154-0",
        "english-3141668236285318726-unanswerable",
        "english-3142591807843403389-17",
        "english-3155342629674092468-1",
        "english-3157601935314433514-43",
        "english-3159411484504296716-unanswerable",
        "english-3167123949987498746-0",
        "english-3198492278831347449-unanswerable",
        "english-3208186450621570118-unanswerable",
        "english-3211169149483333876-1",
        "english-321193185959766630-unanswerable",
        "english-3213888582459228872-18",
        "english-3215621880858840488-2",
        "english-321779266841823236-3",
        "english-3220557632741666555-18",
        "english-3229540493387275641-0",
        "english-3229540493387275641-hardneg",
        "english-3247492910984358676-unanswerable",
        "english-325208238907653965-55",
        "english-3258963293671082033-unanswerable",
        "english-3259197339918367409-unanswerable",
        "english-3259804797487131886-1",
        "english-3264319464074601889-0",
        "english-3264319464074601889-hardneg",
        "english-3269519240657144064-2",
        "english-3290651442634089444-unanswerable",
        "english-3293361191992683508-unanswerable",
        "english-3296170992743212735-unanswerable",
        "english-330612504837890986-0",
        "english-3309050096305167920-1",
        "english-3315822253238740717-unanswerable",
        "english-3319635330094884167-unanswerable",
        "english-3326304224100786071-1",
        "english-3346311704388045134-4",
        "english-3354965850256422934-unanswerable",
        "english-3358237151640751403-2",
        "english-3374165101294687391-unanswerable",
        "english-3376091156348381831-unanswerable",
        "english-3377024635847909712-0",
        "english-3387807492914608232-unanswerable",
        "english-3392980609300170739-unanswerable",
        "english-3407638368371725515-1",
        "english-3417338833590934989-1",
        "english-3424272987514483083-0",
        "english-3425477626659197480-0",
        "english-3425960794332352523-0",
        "english-3443071400046142337-1",
        "english-3451731271422113814-3",
        "english-3473781237720382149-1",
        "english-3475555223277402488-0",
        "english-3478711527697615923-1",
        "english-3482263616727771752-0",
        "english-3487252335985909450-unanswerable",
        "english-349283359315094596-3",
        "english-3492884513210961151-0",
        "english-3497505703151541255-0",
        "english-34994473797736023-0",
        "english-3513415403081482330-0",
        "english-3515619966688790551-0",
        "english-3515619966688790551-hardneg",
        "english-3525757316590228765-52",
        "english-3538335875446631750-unanswerable",
        "english-3539319984015733711-unanswerable",
        "english-3541152355168678612-unanswerable",
        "english-3541925919968950127-1",
        "english-3542488910232911031-1",
        "english-3552745612282046822-unanswerable",
        "english-3552812983800087189-0",
        "english-3556117066278343051-unanswerable",
        "english-3557372906289949949-2",
        "english-3559935252409471329-unanswerable",
        "english-3573534939523122482-unanswerable",
        "english-3574760216170672967-unanswerable",
        "english-3582942998577573865-unanswerable",
        "english-3590341605703556068-2",
        "english-3590341605703556068-hardneg",
        "english-3591699136770740774-unanswerable",
        "english-3599721395855638525-unanswerable",
        "english-3601670769775586665-unanswerable",
        "english-3610362419852983829-0",
        "english-3614721000045600084-unanswerable",
        "english-3618141739982651754-unanswerable",
        "english-3641486589293025077-0",
        "english-3650868088246634953-1",
        "english-3650868088246634953-hardneg",
        "english-3651996429406098239-unanswerable",
        "english-3652202307744631086-0",
        "english-3652426325087580498-unanswerable",
        "english-3653366885608592205-1",
        "english-3660854443656020512-unanswerable",
        "english-3661958952596706569-unanswerable",
        "english-3682894477188502428-unanswerable",
        "english-3689099405642202640-unanswerable",
        "english-3691442264728302150-unanswerable",
        "english-3692590971701948048-unanswerable",
        "english-3702186270086377138-1",
        "english-3702186270086377138-hardneg",
        "english-3705030674784603838-0",
        "english-3705533019202115036-0",
        "english-3710609169180077446-unanswerable",
        "english-3714668258044245988-unanswerable",
        "english-3725978080541399839-21",
        "english-3733085998893829681-unanswerable",
        "english-3742026495054002299-unanswerable",
        "english-3761396388930535440-0",
        "english-3771354640844962996-unanswerable",
        "english-3781654584518177819-1",
        "english-3784698701089424208-2",
        "english-3795038485528464805-0",
        "english-3796830609537589820-unanswerable",
        "english-3806826702956982859-unanswerable",
        "english-380865767894167115-unanswerable",
        "english-3812922085569725207-unanswerable",
        "english-3817757329151022152-6",
        "english-3828434573581444439-unanswerable",
        "english-383873188776267137-19",
        "english-384045981880262602-0",
        "english-3857805773521078601-1",
        "english-3861415061894891879-unanswerable",
        "english-3865972482418956534-5",
        "english-3872199110826323672-0",
        "english-3879102091695817354-unanswerable",
        "english-3879445836338602469-0",
        "english-3884272486322550315-1",
        "english-3898914531073760665-44",
        "english-3898914531073760665-hardneg",
        "english-38998748296924482-2",
        "english-3901811227295830549-0",
        "english-3908818313392780702-65",
        "english-3908818313392780702-hardneg",
        "english-3909232008367685813-unanswerable",
        "english-3915353059794512996-0",
        "english-3920471459629968369-0",
        "english-3930047206226143298-unanswerable",
        "english-3931528894910017758-0",
        "english-3931912160902778154-0",
        "english-3931912160902778154-hardneg",
        "english-3949689925860891950-unanswerable",
        "english-3955193616577646968-6",
        "english-3973255127726716241-unanswerable",
        "english-3975196836850383080-unanswerable",
        "english-3980740781423451553-unanswerable",
        "english-3981529225832553017-0",
        "english-3983814774976534346-0",
        "english-3987405901316204503-0",
        "english-4009282103120353591-0",
        "english-401021787859300366-0",
        "english-401021787859300366-hardneg",
        "english-4010277033473386357-0",
        "english-4014997617423562110-unanswerable",
        "english-4027288846005132050-unanswerable",
        "english-4031847974800172408-3",
        "english-4049728899967245403-0",
        "english-4056898476139734292-unanswerable",
        "english-4058271572682662491-0",
        "english-4064393802343128038-0",
        "english-4064883213467828711-17",
        "english-408798574816295011-unanswerable",
        "english-4097840579330008806-unanswerable",
        "english-4100539234850657851-unanswerable",
        "english-4101403767752156264-0",
        "english-4104183743922880112-7",
        "english-4110079582905056210-0",
        "english-4110079582905056210-hardneg",
        "english-4121035034381261460-unanswerable",
        "english-4125421612764532858-5",
        "english-412787084024806423-unanswerable",
        "english-4132690173605681442-0",
        "english-4159327444465462797-0",
        "english-4163089137008587780-0",
        "english-4163667823969277427-3",
        "english-4174037407542490099-13",
        "english-4177505422914996459-2",
        "english-4200427366384915987-30",
        "english-4200427366384915987-hardneg",
        "english-4201769180351864062-unanswerable",
        "english-4203138930322451621-1",
        "english-4210920905838002642-0",
        "english-421701566450088093-3",
        "english-4225037846803633098-unanswerable",
        "english-4246212397706595390-0",
        "english-4246881063936519089-7",
        "english-4248278106774938409-4",
        "english-4248278106774938409-hardneg",
        "english-4249634642059346204-35",
        "english-4249717027292896752-9",
        "english-4251341145328860822-0",
        "english-4251773423559751375-4",
        "english-4255724177222897904-0",
        "english-4260304375433341273-1",
        "english-4261679152752698167-unanswerable",
        "english-4261706040863712345-0",
        "english-4262812492594427832-unanswerable",
        "english-4275642378366388160-0",
        "english-4278524653597057590-2",
        "english-4283162129957227701-0",
        "english-4292404341547211204-unanswerable",
        "english-4302679220102302152-unanswerable",
        "english-4305919164161914098-21",
        "english-4305919164161914098-hardneg",
        "english-4315843272939516169-59",
        "english-4323547264153241093-0",
        "english-4328803667869647226-0",
        "english-4333593070396196636-5",
        "english-4334212818389895147-unanswerable",
        "english-4346586738554608263-5",
        "english-4353699716708388372-1",
        "english-4358194792614522856-21",
        "english-4362475612973408490-0",
        "english-4366377835330998212-0",
        "english-4374273550617054075-unanswerable",
        "english-4375943419642417876-0",
        "english-4380410733716739729-1",
        "english-4389188030409446936-0",
        "english-4403598667040430824-55",
        "english-4403598667040430824-hardneg",
        "english-4406448832505929824-unanswerable",
        "english-4413062027898356821-7",
        "english-4431906372517524236-0",
        "english-4441704768403958519-4",
        "english-4447718778748998248-unanswerable",
        "english-4448910379058447995-13",
        "english-4449951311082219223-19",
        "english-4464741710828745887-unanswerable",
        "english-4473013388124032518-1",
        "english-4476415685611886334-0",
        "english-4482309797359818600-1",
        "english-4483224100728895241-0",
        "english-4484373788821395092-unanswerable",
        "english-4486788729891225278-unanswerable",
        "english-4487633215530618713-unanswerable",
        "english-4495113611853093248-39",
        "english-4539097282891342191-41",
        "english-4541367506155493980-37",
        "english-4542940912633842327-0",
        "english-4548443421907062062-4",
        "english-4558972418325240605-unanswerable",
        "english-4563556658553414173-9",
        "english-4566256321620706294-30",
        "english-4571280725968423074-unanswerable",
        "english-45767512733173671-0",
        "english-45767512733173671-hardneg",
        "english-4585603254528672276-unanswerable",
        "english-458617739918378766-7",
        "english-4586595015939621585-unanswerable",
        "english-4590337798130293056-2",
        "english-4591716698452809258-unanswerable",
        "english-4592709101540640128-0",
        "english-459923409943908514-1",
        "english-4611644765500923164-0",
        "english-4624019784978937826-0",
        "english-4632140499955385445-unanswerable",
        "english-4637121868768300710-unanswerable",
        "english-4638519218427866682-unanswerable",
        "english-463864661498824157-unanswerable",
        "english-4639864346683707672-1",
        "english-4652237793340671790-unanswerable",
        "english-4674872451828485326-unanswerable",
        "english-4679513132707542831-unanswerable",
        "english-4695579456523579757-unanswerable",
        "english-4705720674232085979-1",
        "english-4715511546932451150-1",
        "english-4725156418854269681-44",
        "english-473433766072619827-0",
        "english-473433766072619827-hardneg",
        "english-4738970019108936693-2",
        "english-4755181872401133903-1",
        "english-4768026720002108607-0",
        "english-4768026720002108607-hardneg",
        "english-4769924759365400731-0",
        "english-4775266932493947589-1",
        "english-4782903997375296544-1",
        "english-4782903997375296544-hardneg",
        "english-4787050066412182179-unanswerable",
        "english-4787383968120128356-unanswerable",
        "english-4790007474572433259-0",
        "english-4794400362476376246-1",
        "english-4794400362476376246-hardneg",
        "english-4794975611556230097-2",
        "english-4797094374007094321-1",
        "english-4815027188663286670-unanswerable",
        "english-4818084747263255845-0",
        "english-4827107050418696257-unanswerable",
        "english-4833259062257947578-0",
        "english-4833259062257947578-hardneg",
        "english-4834744145292087893-1",
        "english-4836765779205323367-2",
        "english-4836765779205323367-hardneg",
        "english-4839915152380452506-0",
        "english-4843804376079380734-unanswerable",
        "english-4854127867418829020-1",
        "english-4857634796517581789-unanswerable",
        "english-4869623695825197009-0",
        "english-4875523101150099806-unanswerable",
        "english-48840257162587305-0",
        "english-4894861275960626829-unanswerable",
        "english-4897276883879247528-0",
        "english-4902415299903368292-unanswerable",
        "english-490310215124987159-1",
        "english-4904273084822117212-0",
        "english-4915912695972498473-1",
        "english-4916306911418053797-0",
        "english-4919747171209411715-0",
        "english-4923351946786270497-unanswerable",
        "english-4937377671469642272-unanswerable",
        "english-4940041470675911844-8",
        "english-4943779295459457174-1",
        "english-4943779295459457174-hardneg",
        "english-4947416884104743978-unanswerable",
        "english-4952481492896941045-4",
        "english-4952481492896941045-hardneg",
        "english-4955950229366063827-unanswerable",
        "english-4964977131168768525-1",
        "english-4972346589628545942-unanswerable",
        "english-4979797072015081554-4",
        "english-4979886021869611788-0",
        "english-4979886021869611788-hardneg",
        "english-4981663535013374025-1",
        "english-4986480595824646841-7",
        "english-4987924165134297409-1",
        "english-4989601094508322213-unanswerable",
        "english-498962987234031131-unanswerable",
        "english-4997113265472187177-unanswerable",
        "english-5001580501918756544-unanswerable",
        "english-5002177879040579198-unanswerable",
        "english-5012830287019895859-0",
        "english-5032717905348125101-unanswerable",
        "english-5039454988188178327-10",
        "english-5041493066178799707-unanswerable",
        "english-5044712271912109221-unanswerable",
        "english-5046695756669677577-unanswerable",
        "english-5046980532842052129-41",
        "english-5060468068030676044-unanswerable",
        "english-506693546683012611-2",
        "english-507255602157028915-0",
        "english-5077531780679483767-0",
        "english-5078673133320265073-4",
        "english-5094945981894641448-unanswerable",
        "english-5095448092840670197-0",
        "english-5104313143888469313-0",
        "english-5105213094539386926-unanswerable",
        "english-5114159386069318359-unanswerable",
        "english-5122831817146370755-unanswerable",
        "english-5124769789468148891-2",
        "english-5127802967711465813-unanswerable",
        "english-5128752561933915506-1",
        "english-5132840312667509188-2",
        "english-5143849717643474433-unanswerable",
        "english-5154697734650649469-unanswerable",
        "english-5155384431248772041-unanswerable",
        "english-5155854046463855692-0",
        "english-5162675390402100235-0",
        "english-5167928761639792398-1",
        "english-5173791802237915781-unanswerable",
        "english-5179860095746141662-1",
        "english-5183429103550451566-0",
        "english-5185820826016372599-unanswerable",
        "english-5191853480567291029-unanswerable",
        "english-5200098391296999267-unanswerable",
        "english-5201059284045163943-unanswerable",
        "english-5205920886255615268-4",
        "english-5208439742663987314-unanswerable",
        "english-5209888708246883465-1",
        "english-5215074044147384609-17",
        "english-5216470109383900255-2",
        "english-5216470109383900255-hardneg",
        "english-5216919856667264523-0",
        "english-5223569374856030382-0",
        "english-5224978009853143978-9",
        "english-5228618474613513329-1",
        "english-523375571512022047-12",
        "english-523588907495376241-unanswerable",
        "english-5243092537229116203-unanswerable",
        "english-5248326364311372161-unanswerable",
        "english-5249724648738401397-1",
        "english-5260804056390622207-unanswerable",
        "english-5264534124723151169-2",
        "english-5265460314224256024-unanswerable",
        "english-5269498633060487352-2",
        "english-5275860767708524269-1",
        "english-5278204366477515064-22",
        "english-528011627267586705-0",
        "english-528754620658318330-1",
        "english-5289893287776384427-2",
        "english-5299618603086798236-2",
        "english-5301417486509536903-2",
        "english-5301772522231969011-0",
        "english-5311113706508002399-unanswerable",
        "english-5348084166819899449-unanswerable",
        "english-5348298124698650930-unanswerable",
        "english-536134081336235929-unanswerable",
        "english-5365392346290403740-unanswerable",
        "english-5372324241029592902-unanswerable",
        "english-5377209987533975987-0",
        "english-5378748579860251503-0",
        "english-5382405788456718545-0",
        "english-5391941940859781543-unanswerable",
        "english-5396909101769619103-unanswerable",
        "english-5397968544391837948-5",
        "english-5405331830480005545-1",
        "english-5405523891342208569-unanswerable",
        "english-540626909128855590-0",
        "english-5430868573290371408-0",
        "english-5432166790924086732-0",
        "english-5432895630346275897-0",
        "english-5441411281255470421-0",
        "english-5443463934227068451-0",
        "english-5444422400485933164-unanswerable",
        "english-5452234917316409334-0",
        "english-5474492737513318665-unanswerable",
        "english-5476065021321214249-0",
        "english-5476065021321214249-hardneg",
        "english-5478979279845771437-33",
        "english-5483365433876466908-0",
        "english-5489873084068010746-0",
        "english-5491222938636143743-unanswerable",
        "english-5493104322241733858-unanswerable",
        "english-5496818789283867384-1",
        "english-5501973514557746652-unanswerable",
        "english-5510856342282824089-unanswerable",
        "english-5521960667009847205-36",
        "english-5523524595204420490-1",
        "english-5526354459687464135-20",
        "english-5534953903419931235-23",
        "english-5538305041748540750-8",
        "english-5546774954179855690-9",
        "english-554849564122906170-1",
        "english-5549745098051133677-0",
        "english-5566999495566044934-unanswerable",
        "english-5567241204721499990-unanswerable",
        "english-5570692656346973426-32",
        "english-5571849048375110658-unanswerable",
        "english-5572501446638144314-0",
        "english-5575080586288604148-1",
        "english-5576688735880048577-unanswerable",
        "english-5580129732952115841-0",
        "english-5584439542051520110-unanswerable",
        "english-5584695116337837692-0",
        "english-5591903543185721200-unanswerable",
        "english-5596989604944602471-2",
        "english-5604301476522225826-0",
        "english-5622166675883070691-7",
        "english-5626921590597766540-4",
        "english-5635856622816627795-48",
        "english-5637512466953514328-0",
        "english-5639108729965535684-46",
        "english-5639108729965535684-hardneg",
        "english-5640093028396955645-1",
        "english-5647127317727941309-0",
        "english-5652961434200577519-unanswerable",
        "english-566122528372750646-unanswerable",
        "english-5662611081518106638-1",
        "english-5663467954680378017-unanswerable",
        "english-5679916560100671700-0",
        "english-5704497051939970442-0",
        "english-5705515394844962068-unanswerable",
        "english-5706186565576074119-1",
        "english-5717796289605558255-unanswerable",
        "english-5718965669625264333-2",
        "english-5721595100193340415-0",
        "english-5726068932919927318-0",
        "english-5738419569852750844-unanswerable",
        "english-5748191991674615920-16",
        "english-5748191991674615920-hardneg",
        "english-5748461843580290643-unanswerable",
        "english-5752212595837972882-1",
        "english-5753468052583427636-0",
        "english-5755846902903721879-0",
        "english-5764021959924573072-1",
        "english-5764021959924573072-hardneg",
        "english-5780054858486468208-5",
        "english-5780502942056463300-unanswerable",
        "english-578493325662360385-19",
        "english-5788016279154997948-0",
        "english-5800215647141349484-1",
        "english-5808109178404451148-0",
        "english-58226683842836642-unanswerable",
        "english-5825147752814342438-unanswerable",
        "english-5828817002371994659-1",
        "english-5835918546555621276-unanswerable",
        "english-5839714410777936684-unanswerable",
        "english-5839842947969802643-0",
        "english-5844353900240679514-2",
        "english-5850522610254503666-0",
        "english-5853204105695852831-0",
        "english-585567341311829800-unanswerable",
        "english-5855832749626425517-unanswerable",
        "english-5857834049369497215-unanswerable",
        "english-5858325730822891791-unanswerable",
        "english-5865978700847507790-unanswerable",
        "english-5869490889237383586-0",
        "english-5876058698516666694-0",
        "english-5876690046840863188-0",
        "english-5879729437435705942-0",
        "english-5879729437435705942-hardneg",
        "english-5879874593651335375-unanswerable",
        "english-5888115353945373749-2",
        "english-588830895395696430-unanswerable",
        "english-591070073881154771-unanswerable",
        "english-59197565102076000-unanswerable",
        "english-5920603565942678649-0",
        "english-5920603565942678649-hardneg",
        "english-5923185285941335556-1",
        "english-5929933752630282583-unanswerable",
        "english-5931534935824271057-unanswerable",
        "english-5935541459339445980-0",
        "english-5936587011543688563-unanswerable",
        "english-5957856385301947457-58",
        "english-5962963588776939557-0",
        "english-5969428742007420041-6",
        "english-59755618514316785-unanswerable",
        "english-5978356496859468254-2",
        "english-5978356496859468254-hardneg",
        "english-5985721326340320736-0",
        "english-599343746506234988-0",
        "english-5994270192654843584-1",
        "english-5995978551368264029-0",
        "english-6002482519002554863-1",
        "english-6003659569269473263-1",
        "english-6007295127891615204-0",
        "english-6009615011949337426-0",
        "english-6015305839036747089-unanswerable",
        "english-6021648405770800201-0",
        "english-6023596754019744486-1",
        "english-6023596754019744486-hardneg",
        "english-6032709451841684026-unanswerable",
        "english-6037841464917965779-1",
        "english-6039159047480449742-1",
        "english-6041294860250984572-2",
        "english-6044997531140554845-0",
        "english-6044997531140554845-hardneg",
        "english-6047594212990596510-1",
        "english-6050333482189046422-0",
        "english-605303464078651255-20",
        "english-6054897697576954614-1",
        "english-6057268615141992015-1",
        "english-606700562703295878-unanswerable",
        "english-6067999044917194264-0",
        "english-6077580469407086051-28",
        "english-6077980604403290782-14",
        "english-6081106511271873137-3",
        "english-608275188458028227-18",
        "english-6103235184740088227-36",
        "english-6118338639419417511-0",
        "english-61212378673257493-0",
        "english-6129369667214413320-4",
        "english-6129369667214413320-hardneg",
        "english-6135733762002871714-0",
        "english-6143236239126749288-69",
        "english-6147079051558956179-1",
        "english-6152352274963834282-18",
        "english-6152671228003344803-8",
        "english-6162927429799337693-3",
        "english-6164432945947723190-0",
        "english-6166349970918425828-unanswerable",
        "english-6168271604358708687-2",
        "english-6170262629747770179-0",
        "english-6175376361734303249-0",
        "english-6186222911469138529-unanswerable",
        "english-6191156799482619230-0",
        "english-619238655688596520-9",
        "english-6197473673038868361-1",
        "english-6215108379862474695-unanswerable",
        "english-6216354159211079427-unanswerable",
        "english-6218938712942529890-3",
        "english-6234264309537052057-0",
        "english-6238150491613077898-unanswerable",
        "english-6250681429162438912-0",
        "english-6257086686471015261-unanswerable",
        "english-6257483245593805680-unanswerable",
        "english-6260356422379681846-unanswerable",
        "english-6264734577353624797-0",
        "english-6265740885182666069-0",
        "english-6266745257282415648-0",
        "english-6283318557396528834-4",
        "english-6287835628916867887-2",
        "english-6290884808794995681-4",
        "english-6292493969460569561-unanswerable",
        "english-629267894428958949-88",
        "english-629717617627175965-unanswerable",
        "english-6302429314453712512-0",
        "english-6306027938411863604-2",
        "english-6310944394938939614-0",
        "english-6318312069615766678-unanswerable",
        "english-6318542240339155977-0",
        "english-6320139637556674528-2",
        "english-6329452123861805980-unanswerable",
        "english-6332294455083447305-1",
        "english-6337401623023776701-unanswerable",
        "english-6340374338780989387-6",
        "english-6340374338780989387-hardneg",
        "english-6340711752854834289-98",
        "english-6348215315039821475-2",
        "english-6360969017744669118-unanswerable",
        "english-6369103804868460221-unanswerable",
        "english-637320516583669617-45",
        "english-6374889635032895523-0",
        "english-6374889635032895523-hardneg",
        "english-6379021904018218628-0",
        "english-6385933788758096867-0",
        "english-6386721995180119342-unanswerable",
        "english-6388452109358941861-6",
        "english-6404219566370565795-52",
        "english-6407559700341446485-0",
        "english-6413534978264299463-0",
        "english-6429059614580506234-1",
        "english-6432725889366974034-1",
        "english-6434699501474565471-1",
        "english-643776234792417707-0",
        "english-6440500917797099227-unanswerable",
        "english-6441017367551705174-0",
        "english-6482620241395345665-unanswerable",
        "english-6485093945102083976-1",
        "english-6497654549018751420-2",
        "english-6509392250676275373-0",
        "english-6518858203219668954-2",
        "english-6520354683908143195-unanswerable",
        "english-6524859205293982719-0",
        "english-6524859205293982719-hardneg",
        "english-6527766853985084998-0",
        "english-6531494332393170603-unanswerable",
        "english-6534386542736680127-1",
        "english-6538916962100871955-0",
        "english-6540686098845236298-0",
        "english-6540686098845236298-hardneg",
        "english-6546964237445383808-unanswerable",
        "english-6550182472739692505-0",
        "english-6552203037256946424-2",
        "english-6565717106776633160-0",
        "english-6584466910237419098-0",
        "english-6588667727391791730-0",
        "english-6590830798845241491-0",
        "english-6595630081955928139-1",
        "english-6599113526146656338-unanswerable",
        "english-6600029723061623091-12",
        "english-6600793798917735972-unanswerable",
        "english-6601461632990688148-3",
        "english-6604480672697946304-unanswerable",
        "english-6610661708917736323-0",
        "english-6610843927255637583-0",
        "english-6625878781069887853-0",
        "english-6625921314853348804-3",
        "english-6637658620029956429-1",
        "english-6643855865433223582-0",
        "english-6643855865433223582-hardneg",
        "english-664597218800099812-unanswerable",
        "english-6664356684955693556-unanswerable",
        "english-6665668744109470010-unanswerable",
        "english-6668028237873337449-unanswerable",
        "english-6670729458162427637-0",
        "english-668533778084159418-0",
        "english-6686051513524140284-4",
        "english-6687426756904531315-1",
        "english-6699519028435007311-unanswerable",
        "english-6699578595525057341-4",
        "english-6700992461031020920-unanswerable",
        "english-6706009144149974032-unanswerable",
        "english-6708335165399247149-unanswerable",
        "english-6719684201572292213-unanswerable",
        "english-6719802453664770710-unanswerable",
        "english-6720004720960600678-0",
        "english-6732591111355057645-7",
        "english-6732858677617602930-2",
        "english-6738023532788009254-37",
        "english-6772191119315419433-unanswerable",
        "english-677639692868524042-unanswerable",
        "english-6779411997027545905-2",
        "english-6787073288031607819-24",
        "english-6788730271388744475-1",
        "english-6797735977740245512-1",
        "english-6799646963061996287-0",
        "english-6801386219519862856-0",
        "english-6819063090467803044-0",
        "english-682567710792814091-unanswerable",
        "english-6830323723530395203-2",
        "english-6845815564472595226-20",
        "english-6857777465099564310-unanswerable",
        "english-6863916149062128101-unanswerable",
        "english-6876342878441633747-unanswerable",
        "english-688112198501873749-3",
        "english-6881830147976483569-23",
        "english-6882349440606498519-1",
        "english-6889623037723241512-0",
        "english-6891510521545342423-1",
        "english-689604312092867767-0",
        "english-6902299526489826941-unanswerable",
        "english-6904755975403324445-2",
        "english-6906295216526636057-0",
        "english-6908742230706127357-0",
        "english-6917079421494371309-4",
        "english-6921083620986470224-0",
        "english-6925345052442729873-0",
        "english-6928331600011290832-4",
        "english-693782089658312436-0",
        "english-6954687396143586331-unanswerable",
        "english-6961820136495685249-2",
        "english-6982120461282445375-0",
        "english-6983902296019411263-6",
        "english-6990582798374534966-0",
        "english-699075855001434488-29",
        "english-6991833192884860728-17",
        "english-6998065120836233272-0",
        "english-7008245698504211636-unanswerable",
        "english-7011114718789158585-2",
        "english-7026556239017136642-unanswerable",
        "english-7028312637228334110-41",
        "english-7028312637228334110-hardneg",
        "english-7036550117738043298-unanswerable",
        "english-7051090311454971617-0",
        "english-7051976412156564968-4",
        "english-7053094396771376090-unanswerable",
        "english-7053572021664202499-unanswerable",
        "english-7067328309498858187-1",
        "english-7069195218780113452-unanswerable",
        "english-7074976174131249673-1",
        "english-7094633386639198516-unanswerable",
        "english-7101675246028771057-5",
        "english-7103606323902413697-0",
        "english-7104185204420182461-unanswerable",
        "english-7116955391043897900-4",
        "english-7116955391043897900-hardneg",
        "english-7121895050631302205-unanswerable",
        "english-7128099412452365166-0",
        "english-7134610872174862108-1",
        "english-7134610872174862108-hardneg",
        "english-7137898386046402335-5",
        "english-7143613423291663770-1",
        "english-7143613423291663770-hardneg",
        "english-7169822122051800998-unanswerable",
        "english-7172711989583249427-unanswerable",
        "english-7180999816351484724-unanswerable",
        "english-7186644240221498248-1",
        "english-7192635372600580404-unanswerable",
        "english-7198518828808220915-0",
        "english-7199794022754672479-0",
        "english-7200830499112254988-unanswerable",
        "english-7223671528520017202-unanswerable",
        "english-722764438406881516-unanswerable",
        "english-7245095330831736386-unanswerable",
        "english-7246334058935503236-3",
        "english-7251490722197559169-unanswerable",
        "english-7252180375367453563-0",
        "english-7255403883751458883-1",
        "english-7259706904549043276-unanswerable",
        "english-7276185956427942497-0",
        "english-7288964589688628499-unanswerable",
        "english-7294054492486093447-1",
        "english-7297330177810145406-unanswerable",
        "english-73254220679559626-0",
        "english-7334998687855044364-1",
        "english-7334998687855044364-hardneg",
        "english-7350477781737334101-0",
        "english-7354972180238505364-unanswerable",
        "english-7367252838530814825-2",
        "english-7372530028217303717-0",
        "english-7372530028217303717-hardneg",
        "english-7379848054894114668-6",
        "english-7381446994328410361-0",
        "english-7386212011339146581-3",
        "english-738757787406487424-unanswerable",
        "english-7390445684376245584-9",
        "english-740318676934368415-unanswerable",
        "english-7409343364639642124-2",
        "english-7419901189903282405-0",
        "english-745411798111651115-0",
        "english-7479622866831990452-unanswerable",
        "english-7480558640121683724-0",
        "english-7480558640121683724-hardneg",
        "english-7492313176522370963-unanswerable",
        "english-7497385161512957615-2",
        "english-74987026134400330-0",
        "english-74987026134400330-hardneg",
        "english-7503271251357648161-0",
        "english-7509924669703464709-unanswerable",
        "english-751407757594566037-0",
        "english-7537772706210286158-0",
        "english-7539908926545595685-unanswerable",
        "english-7539965367861700373-4",
        "english-7560873334121191928-2",
        "english-7561795753547330603-unanswerable",
        "english-7566767485261599325-1",
        "english-7573082343451158976-0",
        "english-7587269930696038522-unanswerable",
        "english-7590231764098074118-0",
        "english-7597044610014168452-unanswerable",
        "english-7603491923328396643-7",
        "english-7617927699374273403-unanswerable",
        "english-7620900237549622180-unanswerable",
        "english-76240862251251311-unanswerable",
        "english-762410979815734819-unanswerable",
        "english-7628750386915556118-0",
        "english-7645358304902533147-unanswerable",
        "english-7647851922052537937-16",
        "english-7663498907189744812-unanswerable",
        "english-7669371685908119289-1",
        "english-7671421809606739911-35",
        "english-7671421809606739911-hardneg",
        "english-76781486454742467-unanswerable",
        "english-7679238425374550129-unanswerable",
        "english-7681658845306949419-0",
        "english-7684994370482374531-3",
        "english-7688794389291210795-0",
        "english-7690558512155603645-unanswerable",
        "english-7691731720888142073-1",
        "english-7695521639147450316-1",
        "english-770266920300357104-unanswerable",
        "english-7711014559592049679-0",
        "english-7719857027067017307-0",
        "english-7730780638048767875-unanswerable",
        "english-7735163269105539501-unanswerable",
        "english-7740772185887912651-0",
        "english-7741592576223040501-0",
        "english-7751001356358078208-unanswerable",
        "english-7752256443027526716-0",
        "english-7783444656948806232-unanswerable",
        "english-7801269112046250714-2",
        "english-7810113479247480311-0",
        "english-7826714017136283750-1",
        "english-7827599874306675553-0",
        "english-7829994312802576773-0",
        "english-7841315847913799586-unanswerable",
        "english-7847579661294855999-0",
        "english-7850862111089713467-2",
        "english-7862730687863773831-unanswerable",
        "english-7865066756338852538-38",
        "english-7873395838557363043-0",
        "english-7900134832447992631-34",
        "english-790603789351353116-6",
        "english-7910980135001915770-2",
        "english-7910980135001915770-hardneg",
        "english-7916249696124721578-1",
        "english-7930182960061811285-0",
        "english-7934875195018785495-36",
        "english-7936826191351911673-1",
        "english-7939843023724333314-0",
        "english-7940860261454617489-4",
        "english-7942678672319729532-unanswerable",
        "english-794861000433582189-0",
        "english-7948887754997604190-0",
        "english-795369910588989768-1",
        "english-7959089008868902511-2",
        "english-7961033553264933201-1",
        "english-7968285694809808452-unanswerable",
        "english-7972826999068434556-unanswerable",
        "english-798244277340696355-unanswerable",
        "english-7983180728388382337-2",
        "english-7992113082973392157-2",
        "english-7998633184229067314-0",
        "english-800223893605298353-unanswerable",
        "english-8004065068341235603-1",
        "english-8004979962651475571-2",
        "english-8032666897607692875-2",
        "english-8040188348303913121-0",
        "english-8040188348303913121-hardneg",
        "english-8044021069896175822-1",
        "english-8044426996172262424-3",
        "english-8048627032592800728-unanswerable",
        "english-8054390187077884325-0",
        "english-8066018534725990066-2",
        "english-8070281038156753555-3",
        "english-8108266188571977608-2",
        "english-8108266188571977608-hardneg",
        "english-810831785794848590-2",
        "english-8108817267835407788-0",
        "english-8121309575186896741-unanswerable",
        "english-8125962729188166478-unanswerable",
        "english-8133811657385174709-0",
        "english-8161748222757342739-unanswerable",
        "english-817624469281629430-unanswerable",
        "english-8180342425271606269-3",
        "english-8208376931182822906-0",
        "english-8211795846057755831-4",
        "english-8217654315958910376-unanswerable",
        "english-8220218936256154798-9",
        "english-8225314617833404150-0",
        "english-8225314617833404150-hardneg",
        "english-8233755216945179064-5",
        "english-8242993802192822543-unanswerable",
        "english-825996177175833715-0",
        "english-8265415952722957754-0",
        "english-8270110559399763842-0",
        "english-8277537578703156284-0",
        "english-8281963703322107415-5",
        "english-8281963703322107415-hardneg",
        "english-8286061710978718455-1",
        "english-8289767624222568297-0",
        "english-8293831605315078326-unanswerable",
        "english-8295206671607552720-0",
        "english-8297920254388410547-7",
        "english-8306548826444459285-0",
        "english-8316598853790612263-unanswerable",
        "english-8317792153965262443-2",
        "english-8327243501478037577-unanswerable",
        "english-8332070047739855692-33",
        "english-8339315482956087058-1",
        "english-8341864412466689287-unanswerable",
        "english-834352956851515732-0",
        "english-8355840747445434963-63",
        "english-8356431774027286599-unanswerable",
        "english-8358436996574257425-0",
        "english-8360029689906776920-3",
        "english-8373703799271686428-0",
        "english-8374833937470290055-1",
        "english-8374833937470290055-hardneg",
        "english-8375378068283227524-13",
        "english-8378490982740815890-0",
        "english-8380318115322864634-0",
        "english-839062807615920201-0",
        "english-8410006215515936820-1",
        "english-8421261589236629489-3",
        "english-8422069244524626070-0",
        "english-8422069244524626070-hardneg",
        "english-8439364205895689013-unanswerable",
        "english-8448891478049539283-12",
        "english-8455955749391491801-5",
        "english-8459902227761266695-0",
        "english-8469080243708151084-0",
        "english-8479356859619081786-2",
        "english-8486015218621193224-2",
        "english-8490082547702901442-0",
        "english-8506139559255461983-unanswerable",
        "english-8511260620587309026-unanswerable",
        "english-8535459618775832238-unanswerable",
        "english-8536376467613687253-0",
        "english-8537813233137749652-unanswerable",
        "english-8546385239371819738-2",
        "english-8554024271122321682-30",
        "english-8557502410070767898-0",
        "english-8566169484788804524-1",
        "english-8569770227508274485-1",
        "english-8574685193230166237-unanswerable",
        "english-8578476740093962744-0",
        "english-8580170849132435501-unanswerable",
        "english-858666257403282211-28",
        "english-858666257403282211-hardneg",
        "english-8597231724078111257-3",
        "english-8602868523568556190-83",
        "english-8620326161797549975-unanswerable",
        "english-8624364068510475635-unanswerable",
        "english-8626799699036969643-6",
        "english-863196166290584988-18",
        "english-8637829022769473604-unanswerable",
        "english-8651158064854341472-1",
        "english-8653857596630453916-0",
        "english-8655783827311158075-3",
        "english-8665114779806464988-0",
        "english-8665114779806464988-hardneg",
        "english-8665768662332764121-0",
        "english-8665768662332764121-hardneg",
        "english-8666225604966228820-0",
        "english-8668071656246841600-4",
        "english-867116771322243647-43",
        "english-867116771322243647-hardneg",
        "english-8672956666888086575-unanswerable",
        "english-8676840938993908822-3",
        "english-8683336034602645258-2",
        "english-8687962809917518157-unanswerable",
        "english-8693953718417985471-unanswerable",
        "english-8695232111582071974-0",
        "english-8699845038832831155-0",
        "english-8702814361215684781-1",
        "english-8721285374469124906-0",
        "english-8723456827173530877-2",
        "english-8737512027581930564-unanswerable",
        "english-8750961143071217082-unanswerable",
        "english-8756899192063939953-0",
        "english-8757722499972468311-2",
        "english-8762278278970784446-0",
        "english-8779422158141987627-2",
        "english-8780671921467295055-unanswerable",
        "english-8789009544026329133-0",
        "english-8812896740617094784-0",
        "english-8820750127045023244-0",
        "english-8821709654178528244-60",
        "english-8827950486147298295-unanswerable",
        "english-8829853015323060333-0",
        "english-8833858246473029796-0",
        "english-8847997577934429105-1",
        "english-8862090112887724533-unanswerable",
        "english-8862391421074547695-unanswerable",
        "english-8869774466654254833-4",
        "english-8886533596605904920-0",
        "english-8898624918093963190-unanswerable",
        "english-8899274890698009155-0",
        "english-891299816693517181-unanswerable",
        "english-8913596749795803561-2",
        "english-8919023036379160907-unanswerable",
        "english-8927518386889489723-0",
        "english-8930307634848862810-40",
        "english-8935335957693757271-1",
        "english-8949232385347852807-18",
        "english-8950258906453041002-2",
        "english-8955867891995114045-unanswerable",
        "english-8957185251033348605-2",
        "english-8978955744356268921-0",
        "english-8985232136312191625-0",
        "english-899212881973079489-0",
        "english-9001970560121898195-unanswerable",
        "english-9007856118732556085-1",
        "english-9007856118732556085-hardneg",
        "english-9024581296209614213-3",
        "english-9027978781775734313-1",
        "english-9041575374418655524-12",
        "english-9041575374418655524-hardneg",
        "english-9053478484375274406-1",
        "english-9056403167679676010-16",
        "english-906657191624700021-unanswerable",
        "english-9069047931211933982-unanswerable",
        "english-9075865988346604003-0",
        "english-9081615000574732446-19",
        "english-9093565714550983285-1",
        "english-9100497763594962649-unanswerable",
        "english-9102987983240632079-1",
        "english-9105708395348585314-95",
        "english-9111256621499042544-0",
        "english-9113125190893277732-unanswerable",
        "english-9115207573980827647-0",
        "english-9132677674513381281-22",
        "english-9147143183197151655-17",
        "english-9156292344490524045-unanswerable",
        "english-9160583227068377516-3",
        "english-916586007524009062-unanswerable",
        "english-9178565970594520464-unanswerable",
        "english-9184826107866981726-unanswerable",
        "english-9192694517841150070-unanswerable",
        "english-9193209292231741597-0",
        "english-9195121524207225306-unanswerable",
        "english-9200209251194999613-48",
        "english-9215439092645698092-2",
        "english-9221716928871746573-0",
        "english-926454449114154230-6",
        "english-944678554114719929-unanswerable",
        "english-946329094949257504-unanswerable",
        "english-946961022417658342-0",
        "english-955386001583991325-1",
        "english-974786333841645225-0",
        "english-976634180452146473-2",
        "english-980558779343550487-1",
        "english-983187611147031041-0",
        "english-995756620241709592-unanswerable",
    ])
    for passage_id in en_us_clean_ids - self.en_us_compact_ids:
      self.assertFalse(svq.is_member_of_compact(passage_id))

  def test_index_compact(self):
    for passage_id in frozenset([
        "english-1013075043552405329-1",
        "english-1013075043552405329-hardneg-0",
        "english-1013075043552405329-hardneg-1",
        "english-1013075043552405329-hardneg-2",
        "english-1013075043552405329-hardneg-3",
        "english-1013075043552405329-hardneg-4",
        "english-1013075043552405329-hardneg-5",
        "english-1013075043552405329-hardneg-6",
        "english-1013075043552405329-hardneg-7",
        "english-1013075043552405329-hardneg-8",
        "english-1013075043552405329-hardneg-9",
        "english-1013075043552405329-hardneg-10",
        "english-1013075043552405329-hardneg-11",
        "english-1013075043552405329-hardneg-12",
        "english-1013075043552405329-hardneg-13",
        "english-1013075043552405329-hardneg-14",
        "english-1013075043552405329-hardneg-15",
        "english-1013075043552405329-hardneg-16",
        "english-1013075043552405329-hardneg-17",
        "english-1013075043552405329-hardneg-18",
        "english-1013075043552405329-hardneg-19",
        "english-1013075043552405329-hardneg-20",
        "english-1013075043552405329-hardneg-21",
        "english-1013075043552405329-hardneg-22",
        "english-1013075043552405329-hardneg-23",
        "english-1013075043552405329-hardneg-24",
        "english-1013075043552405329-hardneg-25",
        "english-1013075043552405329-hardneg-26",
        "english-1013075043552405329-hardneg-27",
        "english-1013075043552405329-hardneg-28",
        "english-1013075043552405329-hardneg-29",
        "english-1013075043552405329-hardneg-30",
        "english-1013075043552405329-hardneg-31",
        "english-1013075043552405329-hardneg-32",
        "english-1013075043552405329-hardneg-33",
        "english-1013075043552405329-hardneg-34",
        "english-1013075043552405329-hardneg-35",
        "english-1013075043552405329-hardneg-36",
        "english-1013075043552405329-hardneg-37",
        "english-1013075043552405329-hardneg-38",
        "english-1013075043552405329-hardneg-39",
        "english-1013075043552405329-hardneg-40",
        "english-1013075043552405329-hardneg-41",
        "english-1013075043552405329-hardneg-42",
        "english-1013075043552405329-hardneg-43",
        "english-1013075043552405329-hardneg-44",
        "english-1013075043552405329-hardneg-45",
        "english-1013075043552405329-hardneg-46",
        "english-1013075043552405329-hardneg-47",
        "english-1013075043552405329-hardneg-48",
        "english-1013075043552405329-hardneg-49",
        "english-1013075043552405329-hardneg-50",
        "english-1013075043552405329-hardneg-51",
        "english-1013075043552405329-hardneg-52",
        "english-1013075043552405329-hardneg-53",
        "english-1013075043552405329-hardneg-54",
        "english-1013075043552405329-hardneg-55",
        "english-1013075043552405329-hardneg-56",
        "english-1013075043552405329-hardneg-57",
        "english-1013075043552405329-hardneg-58",
        "english-1013075043552405329-hardneg-59",
        "english-1013075043552405329-hardneg-60",
        "english-1013075043552405329-hardneg-61",
        "english-1013075043552405329-hardneg-62",
    ]):
      self.assertTrue(svq.is_member_of_compact(passage_id))


if __name__ == "__main__":
  absltest.main()
