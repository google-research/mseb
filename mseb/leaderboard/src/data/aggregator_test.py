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

import dataclasses
import importlib
import importlib.util
import json
import os
import tempfile
from unittest import mock

from absl.testing import absltest
import pandas as pd
from src import config
from src.data import aggregator
from src.data import models
from src.data import parser
from src.utils import formatting

_HAS_GRADIO = importlib.util.find_spec("gradio") is not None

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def _classification_record(score: float) -> models.EvaluationRecord:
  return models.EvaluationRecord(
      model_entry=models.ModelEntry(entry_id="model", top_model="model"),
      task_name="classification",
      dataset_name="dataset",
      main_score_name="Accuracy",
      main_score_value=score,
  )


def _sample_record(
    entry_id: str,
    top_model: str,
    sub_config: str | None,
    task_name: str,
    dataset_name: str,
    langs: list[str],
    score: float,
    domains: list[str] | None = None,
    fine_type: str = "SpeechTranscription",
) -> models.EvaluationRecord:
  me = models.ModelEntry(
      entry_id=entry_id,
      top_model=top_model,
      sub_config=sub_config,
  )
  tm = models.TaskMetadata(
      name=dataset_name,
      type=fine_type,
      domains=domains or ["speech"],
      eval_langs=langs,
  )
  return models.EvaluationRecord(
      model_entry=me,
      task_name=task_name,
      dataset_name=dataset_name,
      main_score_name="WER" if task_name == "transcription" else "Accuracy",
      main_score_value=score,
      task_metadata=tm,
      eval_langs=[config.normalize_lang_code(l) for l in langs],
  )


class AggregatorTest(absltest.TestCase):

  def test_overall_average_excludes_inactive_tasks(self):
    df = aggregator.build_overall_dataframe(
        records=[_classification_record(0.6)]
    )
    self.assertAlmostEqual(
        df.iloc[0]["Average ⬆️"], 60.0 / len(config.ACTIVE_TASK_KEYS), places=2
    )

  def test_dynamic_average_excludes_inactive_tasks(self):
    df = aggregator.build_overall_dataframe(
        records=[_classification_record(0.6)]
    )
    df = aggregator.compute_dynamic_overall_average(
        df, ["Classification", "Segmentation"]
    )
    self.assertAlmostEqual(df.iloc[0]["Average ⬆️"], 60.0)

  def test_model_filters_asr_truth_weight_and_org(self):
    recs = [
        _sample_record(
            "gemma-4-E4B-it",
            "gemma-4-E4B-it",
            None,
            "transcription",
            "MedicalDictationSpeechTranscription",
            ["en-US"],
            0.15,
            domains=["medical", "dictation", "long"],
        ),
        _sample_record(
            "gemini-2.5-flash/asr=truth",
            "gemini-2.5-flash",
            "asr=truth",
            "classification",
            "SVQEnUsSpeakerGenderClassification",
            ["en-US"],
            0.90,
            fine_type="SpeakerGenderClassification",
        ),
        _sample_record(
            "gpt-4o-transcribe",
            "gpt-4o-transcribe",
            None,
            "transcription",
            "AAEarnings22SpeechTranscription",
            ["en-US"],
            0.07,
        ),
    ]
    data = aggregator.build_leaderboard_tables(records=recs)

    # Default: asr=truth is excluded and omitted from model KPI totals.
    default_views = aggregator.compute_filtered_views(
        data, show_asr_truth=False
    )
    eids_default = set(default_views["overall_df"]["entry_id"])
    self.assertEqual(eids_default, {"gemma-4-E4B-it", "gpt-4o-transcribe"})
    self.assertEqual(default_views["kpis"]["total_models"], 2)
    self.assertEqual(default_views["kpis"]["active_models"], 2)

    # Toggle show_asr_truth=True brings gemini-2.5-flash/asr=truth back in table
    # without counting asr=truth as a separate model in the KPI counter.
    truth_views = aggregator.compute_filtered_views(data, show_asr_truth=True)
    self.assertIn(
        "gemini-2.5-flash/asr=truth",
        set(truth_views["overall_df"]["entry_id"]),
    )
    self.assertEqual(truth_views["kpis"]["total_models"], 2)
    self.assertEqual(truth_views["kpis"]["active_models"], 2)

    # Open Weight vs Closed Weight
    open_views = aggregator.compute_filtered_views(
        data, show_asr_truth=True, weight_filter="Open Weight"
    )
    self.assertEqual(
        list(open_views["overall_df"]["entry_id"]), ["gemma-4-E4B-it"]
    )

    closed_views = aggregator.compute_filtered_views(
        data, show_asr_truth=False, weight_filter="Closed Weight"
    )
    self.assertEqual(
        list(closed_views["overall_df"]["entry_id"]), ["gpt-4o-transcribe"]
    )

    # Organization tag selector
    openai_views = aggregator.compute_filtered_views(
        data, selected_orgs=["OpenAI"]
    )
    self.assertEqual(
        list(openai_views["overall_df"]["entry_id"]), ["gpt-4o-transcribe"]
    )

    # Model type tags in overall Tags column and Model Type filtering
    tags_by_eid = dict(
        zip(
            truth_views["overall_df"]["entry_id"],
            truth_views["overall_df"]["Tags"],
        )
    )
    self.assertEqual(tags_by_eid["gemma-4-E4B-it"], "LLM")
    self.assertEqual(
        tags_by_eid["gemini-2.5-flash/asr=truth"], "LLM, asr=truth"
    )
    self.assertEqual(tags_by_eid["gpt-4o-transcribe"], "ASR")

    llm_views = aggregator.compute_filtered_views(
        data, selected_model_types=["LLM"]
    )
    self.assertEqual(
        list(llm_views["overall_df"]["entry_id"]), ["gemma-4-E4B-it"]
    )

    # Fallback inference for ASR-AST (Whisper / Granite) vs Embedding (Gecko)
    self.assertEqual(
        aggregator.get_model_facet_info("whisper-large-v3")["model_type"],
        "ASR-AST",
    )
    self.assertEqual(
        aggregator.get_model_facet_info("granite-speech-5.0-2b")["model_type"],
        "ASR-AST",
    )
    self.assertEqual(
        aggregator.get_model_facet_info("gecko")["model_type"],
        "Embedding",
    )

    # LCO-Embedding maps to Alibaba
    self.assertEqual(
        config.get_model_facet_info("LCO-Embedding-Omni-3B-2605")["org"],
        "Alibaba",
    )
    self.assertEqual(
        config.get_model_facet_info("LCO-Embedding-NewModel")["org"],
        "Alibaba",
    )
    self.assertEqual(
        config.get_model_facet_info(
            "LCO-Embedding-Custom", metadata={"org": "LCO-Embedding"}
        )["org"],
        "Alibaba",
    )

  def test_task_filters_language_groups_individuals_domain_and_type(self):
    recs = [
        _sample_record(
            "gemma-4-E4B-it",
            "gemma-4-E4B-it",
            None,
            "transcription",
            "MedicalDictationSpeechTranscription",
            ["en-US"],
            0.20,
            domains=["medical", "dictation", "long"],
        ),
        _sample_record(
            "gpt-4o-transcribe",
            "gpt-4o-transcribe",
            None,
            "transcription",
            "AAEarnings22SpeechTranscription",
            ["en-US"],
            0.07,
        ),
        _sample_record(
            "gpt-4o-transcribe",
            "gpt-4o-transcribe",
            None,
            "transcription",
            "SVQJaJpSpeechTranscription",
            ["ja-JP"],
            0.12,
        ),
        _sample_record(
            "whisper-large-v3",
            "whisper-large-v3",
            None,
            "transcription",
            "FleursEnUsSpeechTranscription",
            ["en_us"],
            0.04,
        ),
    ]
    data = aggregator.build_leaderboard_tables(records=recs)

    # Language Group (Japonic -> ja-JP)
    lang_views = aggregator.compute_filtered_views(
        data,
        selected_lang_groups=["Japonic"],
    )
    self.assertEqual(
        list(lang_views["overall_df"]["entry_id"]), ["gpt-4o-transcribe"]
    )
    self.assertEqual(
        list(lang_views["tasks_df"]["Dataset"]), ["SVQJaJpSpeechTranscription"]
    )

    # Combined union of Language Group (Japonic -> ja-JP) and Individual (en-US)
    union_views = aggregator.compute_filtered_views(
        data,
        selected_lang_groups=["Japonic"],
        selected_langs=["en-US (English (US))"],
    )
    self.assertEqual(
        set(union_views["overall_df"]["entry_id"]),
        {"gemma-4-E4B-it", "gpt-4o-transcribe", "whisper-large-v3"},
    )
    self.assertEqual(
        set(union_views["tasks_df"]["Dataset"]),
        {
            "MedicalDictationSpeechTranscription",
            "AAEarnings22SpeechTranscription",
            "SVQJaJpSpeechTranscription",
            "FleursEnUsSpeechTranscription",
        },
    )

    # Display names and legacy "code (Display)" formats both resolve cleanly.
    self.assertEqual(
        aggregator.parse_lang_selection(
            ["English (US)", "Arabic (Egypt)", "en-US (English (US))"]
        ),
        {"en-US", "ar-EG"},
    )

    # Individual en-US normalized matches FleursEnUs (from en_us)
    fleurs_views = aggregator.compute_filtered_views(
        data,
        selected_langs=["en-US (English (US))"],
        selected_domains=["Audiobook & Read"],
    )
    self.assertEqual(
        list(fleurs_views["overall_df"]["entry_id"]), ["whisper-large-v3"]
    )

    # Domain = Financial
    fin_views = aggregator.compute_filtered_views(
        data, selected_domains=["Financial"]
    )
    self.assertEqual(
        list(fin_views["tasks_df"]["Dataset"]),
        ["AAEarnings22SpeechTranscription"],
    )
    # Financial has 1 task (WER=0.07 -> 93.0% accuracy)
    self.assertAlmostEqual(
        float(fin_views["overall_df"].iloc[0]["Average ⬆️"]), 93.0, places=2
    )

    # Type = Dictation + Long -> MedicalDictationSpeechTranscription
    dict_long = aggregator.compute_filtered_views(
        data,
        selected_styles=["Dictation"],
        selected_durations=["Long"],
    )
    self.assertEqual(
        list(dict_long["tasks_df"]["Dataset"]),
        ["MedicalDictationSpeechTranscription"],
    )

    # Type = Spontaneous + Long -> AAEarnings22SpeechTranscription
    spon_long = aggregator.compute_filtered_views(
        data,
        selected_styles=["Spontaneous"],
        selected_durations=["Long"],
    )
    self.assertEqual(
        list(spon_long["tasks_df"]["Dataset"]),
        ["AAEarnings22SpeechTranscription"],
    )

    # Conflicting model filters (LAION + Closed Weight) yield 0 active KPIs.
    empty_views = aggregator.compute_filtered_views(
        data,
        selected_orgs=["LAION"],
        weight_filter="Closed Weight",
    )
    self.assertTrue(empty_views["overall_df"].empty)
    self.assertTrue(empty_views["models_df"].empty)
    self.assertEqual(empty_views["kpis"]["active_models"], 0)
    self.assertEqual(empty_views["kpis"]["active_langs"], 0)
    self.assertEqual(empty_views["kpis"]["active_tasks"], 0)
    self.assertEqual(empty_views["kpis"]["active_types"], 0)

  def test_task_subsets_grouping_and_expansion(self):
    cls_cols = [
        "BirdsetHSNClassification",
        "BirdsetNBPClassification",
        "BirdsetPOWClassification",
        "FSD50KTestClassification",
        "SVQEnUsSpeakerGenderClassification",
        "SpeechMassiveDeDeSpeakerGenderClassification",
        "SpeechMassiveDeDeIntentClassification",
    ]
    self.assertEqual(
        config.get_available_task_subsets("classification", cls_cols),
        [
            "Birdset",
            "FSD50KTest",
            "SVQSpeakerGender",
            "SpeechMassiveSpeakerGender",
            "SpeechMassiveIntent",
        ],
    )
    self.assertEqual(
        config.expand_task_subsets(
            "classification", ["Birdset", "FSD50KTest"], cls_cols
        ),
        [
            "BirdsetHSNClassification",
            "BirdsetNBPClassification",
            "BirdsetPOWClassification",
            "FSD50KTestClassification",
        ],
    )
    self.assertEqual(
        config.expand_task_subsets("classification", None, cls_cols), cls_cols
    )
    self.assertEqual(
        config.expand_task_subsets("classification", [], cls_cols), []
    )
    self.assertEqual(
        config.get_available_task_subsets(
            "classification", ["BirdsetHSNClassification", "CustomDS"]
        ),
        ["Birdset", "CustomDS"],
    )

    clu_cols = [
        "BirdsetHSN",
        "BirdsetNBP",
        "FSD50KTest",
        "SVQEnUs",
        "SVQClusteringArEg",
    ]
    self.assertEqual(
        config.get_available_task_subsets("clustering", clu_cols),
        ["Birdset", "FSD50KTest", "SVQClustering"],
    )

    rsn_cols = ["SVQEnUsSpanInLangReasoning", "SVQJaJpSpanCrossLangReasoning"]
    self.assertEqual(
        config.get_available_task_subsets("reasoning", rsn_cols),
        ["SVQSpanInLang", "SVQSpanCrossLang"],
    )

    rrk_cols = ["SVQEnUsQueryReranking", "SVQJaJpQueryReranking"]
    self.assertEqual(
        config.get_available_task_subsets("reranking", rrk_cols),
        ["SVQQuery"],
    )

    ret_cols = [
        "Flickr8kEnImageRetrieval",
        "Flickr8kEnSpeechRetrieval",
        "SpokenCocoEnImageRetrieval",
        "SVQEnUsDocumentInLangRetrieval",
        "SVQEnUsDocumentInLangRetrievalSmallIndex",
        "SVQJaJpDocumentCrossLangRetrieval",
        "SVQEnUsPassageInLangRetrieval",
        "SVQJaJpPassageCrossLangRetrieval",
    ]
    self.assertEqual(
        config.get_available_task_subsets("retrieval", ret_cols),
        [
            "Flickr8k",
            "SpokenCoco",
            "SVQDocumentInLang",
            "SVQDocumentCrossLang",
            "SVQDocumentSmallIndex",
            "SVQPassageInLang",
            "SVQPassageCrossLang",
        ],
    )

    trn_cols = [
        "SVQEnUsSpeechTranscription",
        "LibriSpeechTestCleanSpeechTranscription",
        "LibriSpeechTestOtherSpeechTranscription",
        "FleursEnUsSpeechTranscription",
        "AAEarnings22SpeechTranscription",
        "AAEarnings22ChunkedSpeechTranscription",
        "AAVoxPopuliSpeechTranscription",
    ]
    self.assertEqual(
        config.get_available_task_subsets("transcription", trn_cols),
        ["SVQSpeech", "LibriSpeech", "Fleurs", "AAEarnings22", "AAVoxPopuli"],
    )

    # Also verify formatted display columns emitted by build_task_dataframe().
    self.assertEqual(
        config.get_available_task_subsets("clustering", ["SVQArEg"]),
        ["SVQClustering"],
    )
    self.assertEqual(
        config.get_available_task_subsets("classification", ["BirdsetHSN"]),
        ["Birdset"],
    )
    self.assertEqual(
        config.get_available_task_subsets(
            "retrieval", ["SVQEnUsDocumentInLangSmallIndex"]
        ),
        ["SVQDocumentSmallIndex"],
    )
    self.assertEqual(
        config.get_available_task_subsets(
            "transcription", ["AAEarnings22", "FleursEnUs"]
        ),
        ["Fleurs", "AAEarnings22"],
    )

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_overall_average_consistent_between_model_filter_and_models_catalog(
      self,
  ):
    gr = importlib.import_module("gradio")
    overall_tab = importlib.import_module("src.ui.tabs.overall_tab")
    recs = [
        _sample_record(
            "scribe-v2",
            "scribe-v2",
            None,
            "transcription",
            "FleursEnUsSpeechTranscription",
            ["en-US"],
            0.061,
        ),
        _sample_record(
            "gemini-2.5-flash",
            "gemini-2.5-flash",
            None,
            "classification",
            "SVQEnUsSpeakerGenderClassification",
            ["en-US"],
            0.85,
        ),
    ]
    data = aggregator.build_leaderboard_tables(records=recs)
    all_tasks = [t.capitalize() for t in config.ORDERED_TASK_KEYS]

    with gr.Blocks():
      handles = overall_tab.create_overall_tab(data, return_handles=True)

    unfiltered = aggregator.compute_filtered_views(data)
    _, _, search_tbl_upd, _, _ = handles["sync_overall_from_global"](
        unfiltered["overall_df"],
        "scribe-v2",
        all_tasks,
        unfiltered["has_task_filter"],
    )
    search_avg = search_tbl_upd["value"].iloc[0]["Average ⬆️"]

    asr_views = aggregator.compute_filtered_views(
        data, selected_model_types=["ASR"]
    )
    _, _, asr_tbl_upd, _, _ = handles["sync_overall_from_global"](
        asr_views["overall_df"],
        "",
        all_tasks,
        asr_views["has_task_filter"],
    )
    asr_avg = asr_tbl_upd["value"].iloc[0]["Average ⬆️"]
    models_avg = asr_views["models_df"].iloc[0]["Overall Avg ⬆️"]

    self.assertEqual(asr_avg, models_avg)
    self.assertEqual(asr_avg, search_avg)

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_task_tab_preserves_subset_selection_on_model_filter(self):
    gr = importlib.import_module("gradio")
    task_tab = importlib.import_module("src.ui.tabs.task_tab")
    recs = [
        _sample_record(
            "gemma-4-E2B-it",
            "gemma-4-E2B-it",
            None,
            "transcription",
            "LibriSpeechTestCleanSpeechTranscription",
            ["en-US"],
            0.15,
        ),
        _sample_record(
            "gemma-4-E2B-it",
            "gemma-4-E2B-it",
            None,
            "transcription",
            "FleursEnUsSpeechTranscription",
            ["en-US"],
            0.18,
        ),
        _sample_record(
            "scribe-v2",
            "scribe-v2",
            None,
            "transcription",
            "LibriSpeechTestCleanSpeechTranscription",
            ["en-US"],
            0.06,
        ),
    ]
    data = aggregator.build_leaderboard_tables(records=recs)
    with gr.Blocks():
      handles = task_tab.create_task_tab(
          "transcription", data, return_handles=True
      )

    prev_ds_cols = task_tab.extract_dataset_cols(data.task_dfs["transcription"])
    # Explicit user selection of ["LibriSpeech"] survives global filters,
    # even after a filter temporarily empties the tab and is then reset.
    user_pref, _, _, _, _ = handles["on_task_col_change"](
        data.task_dfs["transcription"],
        prev_ds_cols,
        "",
        ["LibriSpeech"],
    )
    self.assertEqual(user_pref, ["LibriSpeech"])

    open_views = aggregator.compute_filtered_views(
        data, weight_filter="Open Weight"
    )
    synced = handles["sync_task_from_global"](
        open_views["task_dfs"]["transcription"],
        "",
        user_pref,
    )
    self.assertEqual(synced[3]["value"], ["LibriSpeech"])

    empty_views = aggregator.compute_filtered_views(
        data, selected_orgs=["LAION"]
    )
    emptied = handles["sync_task_from_global"](
        empty_views["task_dfs"]["transcription"],
        "",
        user_pref,
    )
    self.assertEqual(emptied[3]["value"], [])

    reset_views = aggregator.compute_filtered_views(data)
    restored = handles["sync_task_from_global"](
        reset_views["task_dfs"]["transcription"],
        "",
        user_pref,
    )
    self.assertEqual(restored[3]["value"], ["LibriSpeech"])

    # Default auto-all preference (None) also recovers after an empty filter.
    emptied_default = handles["sync_task_from_global"](
        empty_views["task_dfs"]["transcription"],
        "",
        None,
    )
    self.assertEqual(emptied_default[3]["value"], [])
    restored_default = handles["sync_task_from_global"](
        reset_views["task_dfs"]["transcription"],
        "",
        None,
    )
    self.assertEqual(restored_default[3]["value"], ["LibriSpeech", "Fleurs"])
    self.assertEqual(restored_default[4], "Deselect all")
    self.assertFalse(restored_default[5]["value"].empty)

  def test_tasks_catalog_excludes_asr_truth_by_default(self):
    recs = [
        _sample_record(
            "gemma-4-E4B-it",
            "gemma-4-E4B-it",
            None,
            "transcription",
            "FleursEnUsSpeechTranscription",
            ["en-US"],
            0.12,
        ),
        _sample_record(
            "gemini-2.5-flash/asr=truth",
            "gemini-2.5-flash",
            "asr=truth",
            "transcription",
            "FleursEnUsSpeechTranscription",
            ["en-US"],
            0.05,
        ),
    ]
    data = aggregator.build_leaderboard_tables(records=recs)
    hidden_views = aggregator.compute_filtered_views(data, show_asr_truth=False)
    shown_views = aggregator.compute_filtered_views(data, show_asr_truth=True)
    self.assertEqual(
        int(hidden_views["tasks_df"].iloc[0]["Models Evaluated"]), 1
    )
    self.assertEqual(
        int(shown_views["tasks_df"].iloc[0]["Models Evaluated"]), 2
    )

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_resolve_table_column_widths(self):
    components = importlib.import_module("src.ui.components")
    empty_df = pd.DataFrame(columns=["Rank", "Model", "Tags", "CustomDataset"])
    self.assertIsNone(components.resolve_table_column_widths(empty_df))
    df = pd.DataFrame(
        [{"Rank": 1, "Model": "m", "Tags": "LLM", "CustomDataset": "10.00"}]
    )
    self.assertEqual(
        components.resolve_table_column_widths(df),
        ["52px", "188px", "165px", "130px"],
    )

  def test_write_summary_csv(self):
    sample = pd.DataFrame([{
        "Rank": 1,
        "Model": "[gemini](https://example.com)",
        "Average ⬆️": "93.00",
        "entry_id": "gemini",
        "Transcription__url": "https://example.com/t.jsonl",
    }])
    csv_paths = [
        formatting.write_summary_csv(sample, prefix=f"mseb_tab{i}_")
        for i in range(12)
    ]
    self.addCleanup(
        lambda: [os.path.exists(p) and os.remove(p) for p in csv_paths]
    )
    exported = pd.read_csv(csv_paths[0])
    self.assertEqual(list(exported.columns), ["Rank", "Model", "Average ⬆️"])
    for p in csv_paths:
      self.assertTrue(os.path.exists(p))

  def _write_sample_transcription_jsonl(
      self, path: str, dataset_name: str, wer: float = 0.15
  ) -> None:
    record = {
        "name": "demo_stt",
        "sub_task_name": "speech_transcription",
        "task_metadata": {
            "name": dataset_name,
            "type": "SpeechTranscription",
            "main_score": "WER",
            "eval_langs": ["en-US"],
            "domains": ["speech"],
        },
        "scores": [{
            "metric": "WER",
            "value": wer,
            "min": 0,
            "max": 1.0,
        }],
    }
    with open(path, "w", encoding="utf-8") as f:
      f.write(json.dumps(record) + "\n")

  def test_resolve_internal_result_prefix(self):
    self.assertEqual(
        config.resolve_internal_result_prefix("/private/evals/"),
        "private/evals",
    )
    self.assertIsNone(config.resolve_internal_result_prefix(""))
    with self.assertRaises(ValueError):
      config.resolve_internal_result_prefix("../secret")
    with mock.patch.dict(
        os.environ, {"MSEB_INTERNAL_RESULT_PREFIX": "custom_dir/"}
    ):
      self.assertEqual(config.resolve_internal_result_prefix(), "custom_dir")
      self.assertIsNone(config.resolve_internal_result_prefix(""))
    with mock.patch.dict(os.environ, {"MSEB_INTERNAL_RESULT_PREFIX": ""}):
      self.assertIsNone(config.resolve_internal_result_prefix())

  def test_internal_result_prefix_overlay_and_visibility(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      canonical_dir = os.path.join(tmpdir, "demo-model")
      overlay_dir = os.path.join(tmpdir, "private", "demo-model")
      os.makedirs(canonical_dir)
      os.makedirs(overlay_dir)
      with open(
          os.path.join(canonical_dir, "model.json"), "w", encoding="utf-8"
      ) as f:
        json.dump(
            {"name": "Demo Model Display", "url": "https://example.com/demo"},
            f,
        )
      self._write_sample_transcription_jsonl(
          os.path.join(canonical_dir, "FleursEnUsSpeechTranscription.jsonl"),
          "FleursEnUsSpeechTranscription",
          wer=0.10,
      )
      self._write_sample_transcription_jsonl(
          os.path.join(overlay_dir, "InternalCustomSpeechTranscription.jsonl"),
          "InternalCustomSpeechTranscription",
          wer=0.05,
      )

      discovered = parser.discover_models(
          tmpdir, internal_result_prefix="private"
      )
      self.assertEqual([d.entry_id for d in discovered], ["demo-model"])
      self.assertEqual(discovered[0].display_name, "Demo Model Display")

      recs = parser.load_all_evaluation_data(
          tmpdir, internal_result_prefix="private"
      )
      by_ds = {r.dataset_name: r for r in recs}
      self.assertFalse(by_ds["FleursEnUsSpeechTranscription"].is_internal)
      self.assertTrue(by_ds["InternalCustomSpeechTranscription"].is_internal)

      disabled_recs = parser.load_all_evaluation_data(
          tmpdir, internal_result_prefix=""
      )
      self.assertTrue(all(not r.is_internal for r in disabled_recs))
      self.assertEqual(
          sorted(r.model_entry.entry_id for r in disabled_recs),
          ["demo-model", "private/demo-model"],
      )

  def test_visibility_filtering_and_classification(self):
    pub_rec = _sample_record(
        "model-a",
        "model-a",
        None,
        "transcription",
        "FleursEnUsSpeechTranscription",
        ["en-US"],
        0.10,
    )
    shared_pub = _sample_record(
        "model-a",
        "model-a",
        None,
        "transcription",
        "SVQEnUsSpeechTranscription",
        ["en-US"],
        0.12,
    )
    shared_int = dataclasses.replace(
        _sample_record(
            "model-b",
            "model-b",
            None,
            "transcription",
            "SVQEnUsSpeechTranscription",
            ["en-US"],
            0.14,
        ),
        is_internal=True,
    )
    internal_only = dataclasses.replace(
        _sample_record(
            "model-a",
            "model-a",
            None,
            "transcription",
            "InternalCustomSpeechTranscription",
            ["en-US"],
            0.08,
        ),
        is_internal=True,
    )

    public_only_data = aggregator.build_leaderboard_tables(
        records=[pub_rec, shared_pub]
    )
    public_only_views = aggregator.compute_filtered_views(public_only_data)
    self.assertNotIn("Visibility", public_only_views["tasks_df"].columns)

    mixed_recs = [pub_rec, shared_pub, shared_int, internal_only]
    vis_map = aggregator.classify_dataset_visibility(mixed_recs)
    self.assertEqual(
        vis_map,
        {
            "FleursEnUsSpeechTranscription": "Public",
            "SVQEnUsSpeechTranscription": "Public",
            "InternalCustomSpeechTranscription": "Internal",
        },
    )

    mixed_data = aggregator.build_leaderboard_tables(records=mixed_recs)
    unfiltered = aggregator.compute_filtered_views(mixed_data)
    self.assertIn("Visibility", unfiltered["tasks_df"].columns)
    self.assertFalse(unfiltered["has_task_filter"])
    self.assertEqual(unfiltered["kpis"]["active_filter_count"], 0)
    vis_by_ds = dict(
        zip(
            unfiltered["tasks_df"]["Dataset"],
            unfiltered["tasks_df"]["Visibility"],
        )
    )
    self.assertEqual(vis_by_ds["FleursEnUsSpeechTranscription"], "Public")
    self.assertEqual(vis_by_ds["SVQEnUsSpeechTranscription"], "Public")
    self.assertEqual(vis_by_ds["InternalCustomSpeechTranscription"], "Internal")

    only_internal = aggregator.compute_filtered_views(
        mixed_data, selected_visibilities=["Internal"]
    )
    self.assertTrue(only_internal["has_task_filter"])
    self.assertEqual(only_internal["kpis"]["active_filter_count"], 1)
    self.assertEqual(
        list(only_internal["tasks_df"]["Dataset"]),
        ["InternalCustomSpeechTranscription"],
    )

    only_public = aggregator.compute_filtered_views(
        mixed_data, selected_visibilities=["Public"]
    )
    self.assertTrue(only_public["has_task_filter"])
    self.assertEqual(only_public["kpis"]["active_filter_count"], 1)
    self.assertEqual(
        sorted(only_public["tasks_df"]["Dataset"]),
        ["FleursEnUsSpeechTranscription", "SVQEnUsSpeechTranscription"],
    )

    both = aggregator.compute_filtered_views(
        mixed_data, selected_visibilities=["Public", "Internal"]
    )
    self.assertTrue(both["has_task_filter"])
    self.assertEqual(both["kpis"]["active_tasks"], 3)

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_visibility_filter_ui_with_internal_result_prefix(self):
    app_mod = importlib.import_module("app")
    gr = importlib.import_module("gradio")

    with tempfile.TemporaryDirectory() as public_dir:
      canonical_dir = os.path.join(public_dir, "demo-model")
      os.makedirs(canonical_dir)
      self._write_sample_transcription_jsonl(
          os.path.join(canonical_dir, "FleursEnUsSpeechTranscription.jsonl"),
          "FleursEnUsSpeechTranscription",
      )
      pub_data = aggregator.build_leaderboard_tables(
          records=parser.load_all_evaluation_data(
              public_dir, internal_result_prefix="private"
          )
      )
      pub_choices = app_mod._discover_filter_choices(pub_data)
      self.assertEqual(pub_choices["visibilities"], [])
      pub_demo = app_mod.create_app(
          public_dir, internal_result_prefix="private"
      )
      pub_vis_groups = [
          c
          for c in pub_demo.blocks.values()
          if isinstance(c, gr.CheckboxGroup)
          and getattr(c, "choices", None)
          == [("Public", "Public"), ("Internal", "Internal")]
      ]
      self.assertEqual(pub_vis_groups, [])

    with tempfile.TemporaryDirectory() as internal_dir:
      canonical_dir = os.path.join(internal_dir, "demo-model")
      overlay_dir = os.path.join(internal_dir, "private", "demo-model")
      os.makedirs(canonical_dir)
      os.makedirs(overlay_dir)
      self._write_sample_transcription_jsonl(
          os.path.join(canonical_dir, "FleursEnUsSpeechTranscription.jsonl"),
          "FleursEnUsSpeechTranscription",
      )
      self._write_sample_transcription_jsonl(
          os.path.join(overlay_dir, "InternalCustomSpeechTranscription.jsonl"),
          "InternalCustomSpeechTranscription",
      )
      int_data = aggregator.build_leaderboard_tables(
          records=parser.load_all_evaluation_data(
              internal_dir, internal_result_prefix="private"
          )
      )
      int_choices = app_mod._discover_filter_choices(int_data)
      self.assertEqual(int_choices["visibilities"], ["Public", "Internal"])
      int_demo = app_mod.create_app(
          internal_dir, internal_result_prefix="private"
      )
      int_vis_groups = [
          c
          for c in int_demo.blocks.values()
          if isinstance(c, gr.CheckboxGroup)
          and getattr(c, "choices", None)
          == [("Public", "Public"), ("Internal", "Internal")]
      ]
      self.assertLen(int_vis_groups, 1)
      self.assertTrue(int_vis_groups[0].parent.visible)


if __name__ == "__main__":
  absltest.main()
