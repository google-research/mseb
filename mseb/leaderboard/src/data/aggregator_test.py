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
    metadata: dict[str, object] | None = None,
) -> models.EvaluationRecord:
  me = models.ModelEntry(
      entry_id=entry_id,
      top_model=top_model,
      sub_config=sub_config,
      metadata=dict(metadata or {}),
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
            metadata={
                "org": "Google",
                "model_type": "LLM",
                "open_weights": True,
                "architecture": (
                    "Gemma 4 E4B Native Audio-Text-Image Transformer"
                ),
                "params": "4B",
            },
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
            metadata={
                "org": "Google",
                "model_type": "LLM",
                "open_weights": False,
                "architecture": "Multimodal Native Audio-Text Transformer",
                "params": "—",
            },
        ),
        _sample_record(
            "gpt-4o-transcribe",
            "gpt-4o-transcribe",
            None,
            "transcription",
            "AAEarnings22SpeechTranscription",
            ["en-US"],
            0.07,
            metadata={
                "org": "OpenAI",
                "model_type": "ASR",
                "open_weights": False,
                "architecture": "GPT-4o ASR Model",
                "params": "—",
            },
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
    self.assertEqual(
        aggregator.get_model_facet_info("gemini-decision-1")["model_type"],
        "Decision",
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
        "FSD50KTestClassificationCommercial",
        "SVQEnUsSpeakerGenderClassification",
        "SpeechMassiveDeDeSpeakerGenderClassification",
        "SpeechMassiveDeDeIntentClassification",
    ]
    self.assertEqual(
        config.get_available_task_subsets("classification", cls_cols),
        [
            "Birdset",
            "FSD50KTest",
            "FSD50KTestCommercial",
            "SVQSpeakerGender",
            "SpeechMassiveSpeakerGender",
            "SpeechMassiveIntent",
        ],
    )
    self.assertEqual(
        config.get_available_task_subsets(
            "classification", ["FSD50KTest", "FSD50KTestCommercial"]
        ),
        ["FSD50KTest", "FSD50KTestCommercial"],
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
        config.expand_task_subsets(
            "classification", ["FSD50KTestCommercial"], cls_cols
        ),
        ["FSD50KTestClassificationCommercial"],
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
        "FSD50KTestCommercial",
        "FSD50KTestClusteringCommercial",
        "SVQEnUs",
        "SVQClusteringArEg",
    ]
    self.assertEqual(
        config.get_available_task_subsets("clustering", clu_cols),
        ["Birdset", "FSD50KTest", "FSD50KTestCommercial", "SVQClustering"],
    )
    self.assertEqual(
        config.expand_task_subsets(
            "clustering", ["FSD50KTestCommercial"], clu_cols
        ),
        ["FSD50KTestCommercial", "FSD50KTestClusteringCommercial"],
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
        "WaxalAchUgSpeechTranscription",
        "WaxalAmEtSpeechTranscription",
        "AAEarnings22SpeechTranscription",
        "AAEarnings22ChunkedSpeechTranscription",
        "AAVoxPopuliSpeechTranscription",
    ]
    self.assertEqual(
        config.get_available_task_subsets("transcription", trn_cols),
        [
            "SVQSpeech",
            "LibriSpeech",
            "Fleurs",
            "Waxal",
            "AAEarnings22",
            "AAVoxPopuli",
        ],
    )
    self.assertEqual(
        config.expand_task_subsets("transcription", ["Waxal"], trn_cols),
        ["WaxalAchUgSpeechTranscription", "WaxalAmEtSpeechTranscription"],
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
            "transcription", ["AAEarnings22", "FleursEnUs", "WaxalAchUg"]
        ),
        ["Fleurs", "Waxal", "AAEarnings22"],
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
    search_tbl_upd, _, _, _ = handles["render_overall_view"](
        unfiltered["overall_df"],
        "scribe-v2",
        all_tasks,
        unfiltered["has_task_filter"],
    )
    search_avg = search_tbl_upd["value"].data.iloc[0]["Average ↑"]

    asr_views = aggregator.compute_filtered_views(
        data, selected_model_types=["ASR"]
    )
    asr_tbl_upd, _, _, _ = handles["render_overall_view"](
        asr_views["overall_df"],
        "",
        all_tasks,
        asr_views["has_task_filter"],
    )
    asr_avg = asr_tbl_upd["value"].data.iloc[0]["Average ↑"]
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
            metadata={
                "org": "Google",
                "model_type": "LLM",
                "open_weights": True,
            },
        ),
        _sample_record(
            "gemma-4-E2B-it",
            "gemma-4-E2B-it",
            None,
            "transcription",
            "FleursEnUsSpeechTranscription",
            ["en-US"],
            0.18,
            metadata={
                "org": "Google",
                "model_type": "LLM",
                "open_weights": True,
            },
        ),
        _sample_record(
            "scribe-v2",
            "scribe-v2",
            None,
            "transcription",
            "LibriSpeechTestCleanSpeechTranscription",
            ["en-US"],
            0.06,
            metadata={
                "org": "ElevenLabs",
                "model_type": "ASR",
                "open_weights": False,
            },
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
    user_pref, _, _, _, _, _ = handles["on_task_col_change"](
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
    self.assertEqual(restored_default[4], "Clear")
    self.assertFalse(restored_default[5]["value"].data.empty)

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
    # Every column gets a width (Gradio 6 has no 50-column limit), so long
    # dataset headers past column 50 do not wrap into narrow columns.
    wide_df = pd.DataFrame([{f"Dataset{i}": 1.0 for i in range(60)}])
    self.assertLen(components.resolve_table_column_widths(wide_df), 60)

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

  def test_score_header_labels_mark_better_direction(self):
    self.assertEqual(
        formatting.score_header_labels(
            ["Rank", "Model", "Tags", "Average ⬆️", "Transcription"]
        ),
        {"Average ⬆️": "Average ↑", "Transcription": "Transcription ↓"},
    )
    self.assertEqual(
        formatting.score_header_labels(
            ["Model", "Task Average", "FleursEnUs"], "transcription"
        ),
        {
            "Task Average": "Task Average (100 - WER) ↑",
            "FleursEnUs": "FleursEnUs ↓",
        },
    )
    self.assertEqual(
        formatting.score_header_labels(["Task Average", "D"], "classification"),
        {"Task Average": "Task Average ↑", "D": "D ↑"},
    )

  def test_numeric_table_value_and_plain_csv_export(self):
    source = pd.DataFrame([
        {
            "Model": "gpt",
            "url": "https://example.com/gpt",
            "Tags": "ASR",
            "Average ⬆️": 64.35,
            "Classification": 9.83,
            "Classification__url": "https://example.com/c.jsonl",
            "entry_id": "gpt",
        },
        {
            "Model": "local",
            "url": None,
            "Tags": "LLM",
            "Average ⬆️": 9.21,
            "Classification": float("nan"),
            "Classification__url": None,
            "entry_id": "local",
        },
    ])
    display = formatting.format_dataframe_for_display(
        source, is_overall=True, numeric_scores=True
    )
    self.assertEqual(
        list(display.columns),
        ["Rank", "Model", "Tags", "Average ⬆️", "Classification"],
    )
    # Scores stay numeric so Gradio sorts 64.35 above 9.83 (not as strings).
    self.assertEqual(
        formatting.table_datatypes(display),
        ["number", "markdown", "markdown", "number", "number"],
    )
    labels = formatting.score_header_labels(display.columns)
    styler = formatting.build_table_value(display, labels)
    self.assertEqual(styler.data.iloc[0]["Average ↑"], 64.35)
    # Missing scores sort at the "worse" end (Gradio 6 sorts nulls
    # unpredictably) but still render as "—".
    self.assertLess(styler.data.iloc[1]["Classification ↑"], -1e6)
    lower = formatting.build_table_value(
        pd.DataFrame({"Model": ["a", "b"], "WER ↓": [5.0, float("nan")]})
    )
    self.assertGreater(lower.data.iloc[1]["WER ↓"], 1e6)
    self.assertIn(">—<", lower.to_html())
    rendered = styler.to_html()
    self.assertIn(">9.83<", rendered)
    self.assertIn(">—<", rendered)

    export = formatting.build_csv_export_df(source, display.columns, labels)
    path = formatting.write_summary_csv(export, prefix="mseb_test_export_")
    self.addCleanup(lambda: os.path.exists(path) and os.remove(path))
    with open(path, encoding="utf-8") as f:
      csv_text = f.read()
    self.assertNotIn("[", csv_text)
    self.assertNotIn("—", csv_text)
    exported = pd.read_csv(path)
    self.assertEqual(
        list(exported.columns),
        ["Rank", "Model", "Model URL", "Tags", "Average", "Classification"],
    )
    self.assertEqual(list(exported["Model"]), ["gpt", "local"])
    self.assertEqual(exported.iloc[0]["Model URL"], "https://example.com/gpt")
    self.assertTrue(pd.isna(exported.iloc[1]["Classification"]))

  def test_table_value_shows_integer_counts_without_decimals(self):
    catalog = pd.DataFrame({
        "Model": ["a", "b"],
        "Datasets": [33, 4],
        "Overall Avg ⬆️": [12.5, float("nan")],
    })
    rendered = formatting.build_table_value(catalog).to_html()
    self.assertIn(">33<", rendered)
    self.assertNotIn("33.00", rendered)
    self.assertIn(">12.50<", rendered)
    self.assertIn(">—<", rendered)
    # A count column with a missing value is float but still shows integers.
    sparse = pd.DataFrame(
        {"Task": ["x", "y"], "Models Evaluated": [4.0, float("nan")]}
    )
    rendered = formatting.build_table_value(sparse).to_html()
    self.assertIn(">4<", rendered)
    self.assertNotIn("4.00", rendered)

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_detail_pane_formats_integer_metrics_without_exponent(self):
    detail_pane = importlib.import_module("src.ui.detail_pane")
    fmt = detail_pane._format_metric_value  # pylint: disable=protected-access
    self.assertEqual(fmt(1234567.0, False), "1234567")
    self.assertEqual(fmt(42, False), "42")
    self.assertEqual(fmt(123.456, False), "123.456")
    self.assertEqual(fmt(0.12345, False), "0.12345")

  def test_tasks_catalog_links_dataset_when_reference_is_bibtex(self):
    tm = models.TaskMetadata.from_dict({
        "name": "FSD50KTestClassification",
        "reference": "@article{fonseca2022fsd50k, title={FSD50K}}",
        "dataset": {"path": "https://huggingface.co/datasets/Fhrozen/FSD50k"},
    })
    rec = dataclasses.replace(
        _classification_record(0.5),
        dataset_name="FSD50KTestClassification",
        task_metadata=tm,
    )
    tasks_df = aggregator.build_tasks_catalog_df([rec])
    self.assertEqual(
        tasks_df.iloc[0]["Dataset"],
        "[FSD50KTestClassification]"
        "(https://huggingface.co/datasets/Fhrozen/FSD50k)",
    )

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_models_view_honors_sidebar_model_name_filter(self):
    directory_tabs = importlib.import_module("src.ui.tabs.directory_tabs")
    models_df = pd.DataFrame([
        {"Model": "[gpt-4o](https://openai.com/x)", "Overall Avg ⬆️": 50.0},
        {"Model": "whisper", "Overall Avg ⬆️": float("nan")},
    ])
    # Matches link text only, not the URL ("openai" is only in the URL).
    self.assertTrue(
        directory_tabs.filter_models_by_name(models_df, "openai").empty
    )
    count_md, _, table_upd = directory_tabs.render_models_view(
        models_df, "", "GPT"
    )
    self.assertEqual(count_md, "## Models (1 matching)")
    self.assertEqual(list(table_upd["value"].data.columns)[1], "Overall Avg ↑")

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_about_markdown_uses_live_scope_counts(self):
    about_tab = importlib.import_module("src.ui.tabs.about_tab")
    text = about_tab.render_about_markdown(
        {"total_types": 6, "total_tasks": 293, "total_langs": 38}
    )
    self.assertIn(
        "6 active task families, 293 evaluation datasets, and 38 language"
        " locales",
        text,
    )
    self.assertNotIn("330+", text)
    self.assertIn("This is a preview of the MSEB Leaderboard.", text)
    self.assertNotIn("__INTERNAL_", text)

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_about_markdown_lists_internal_only_datasets(self):
    about_tab = importlib.import_module("src.ui.tabs.about_tab")
    with mock.patch.dict(
        about_tab._INTERNAL_DATASETS, {"RETRIEVAL": "Example"}, clear=True
    ):
      text = about_tab.render_about_markdown()
    self.assertEqual(text.count("**Internal-only datasets:**"), 1)
    self.assertIn("- **Internal-only datasets:** Example.", text)
    self.assertNotIn("__INTERNAL_", text)

  def test_model_json_metadata_flows_to_models_catalog(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      model_dir = os.path.join(tmpdir, "custom-audio-model")
      os.makedirs(model_dir)
      with open(
          os.path.join(model_dir, "model.json"), "w", encoding="utf-8"
      ) as f:
        json.dump(
            {
                "name": "Custom Audio Model",
                "url": "https://example.com/custom-audio",
                "org": "CustomOrg",
                "model_type": "LLM",
                "open_weights": True,
                "architecture": "Custom Native Audio Transformer",
                "params": "7B",
            },
            f,
        )
      with open(
          os.path.join(model_dir, "SVQEnUsSpanInLangReasoning.jsonl"),
          "w",
          encoding="utf-8",
      ) as f:
        json.dump(
            {
                "name": "custom-audio-model",
                "sub_task_name": "span_reasoning",
                "task_metadata": {
                    "name": "SVQEnUsSpanInLangReasoning",
                    "type": "SpanInLangReasoning",
                    "main_score": "GmeanF1",
                    "eval_langs": ["en-US"],
                },
                "scores": [{"metric": "GmeanF1", "value": 0.75}],
            },
            f,
        )
        f.write("\n")

      data = aggregator.build_leaderboard_tables(results_dir=tmpdir)
      views = aggregator.compute_filtered_views(
          data,
          selected_orgs=["CustomOrg"],
          selected_model_types=["LLM"],
          weight_filter="Open Weight",
      )
      models_df = views["models_df"]
      self.assertLen(models_df, 1)
      row = models_df.iloc[0]
      self.assertEqual(row["Organization"], "CustomOrg")
      self.assertEqual(row["Type"], "LLM")
      self.assertEqual(row["Weights"], "Open Weight")
      self.assertEqual(row["Architecture"], "Custom Native Audio Transformer")
      self.assertEqual(row["Params"], "7B")

      # Unvalidated whitespace-only or string open_weights fall back safely.
      facet = config.get_model_facet_info(
          "custom-audio-model",
          metadata={
              "org": "  MyOrg  ",
              "model_type": "  ",
              "open_weights": "false",
              "architecture": "   ",
              "params": "",
          },
      )
      self.assertEqual(facet["org"], "MyOrg")
      self.assertEqual(facet["model_type"], "Embedding")
      self.assertFalse(facet["open_weights"])
      self.assertEqual(facet["architecture"], "Audio / Multimodal Model")
      self.assertEqual(facet["params"], "—")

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

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_filters_reset_clears_task_subset_choices(self):
    components = importlib.import_module("src.ui.components")
    self.assertEqual(
        components.reset_sync_preferences(
            "gemini", ["Retrieval"], "gpt", "svq", ["SVQ"], [], None
        ),
        ["", None, "gpt", "svq", None, None, None],
    )

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_ranked_tables_center_headers_and_responsive_css_in_head(self):
    components = importlib.import_module("src.ui.components")
    styles = importlib.import_module("src.ui.styles")
    df = pd.DataFrame({"Rank": [1], "Model": ["m"], "Tags": [""]})
    ranked = components.create_leaderboard_table(df, ranked=True)
    directory = components.create_leaderboard_table(df, pinned_columns=1)
    self.assertIn("mseb-ranked-table", ranked.elem_classes)
    self.assertNotIn("mseb-ranked-table", directory.elem_classes)
    # Gradio rewrites @media selectors in custom CSS so they never match;
    # viewport rules belong in HEAD_CSS.
    self.assertNotIn("@media", styles.CUSTOM_CSS)
    self.assertIn("#mseb-detail-pane", styles.HEAD_CSS)

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_selection_toggle_three_states_and_collapsible_panes(self):
    components = importlib.import_module("src.ui.components")
    overall_tab = importlib.import_module("src.ui.tabs.overall_tab")
    task_tab = importlib.import_module("src.ui.tabs.task_tab")
    app_mod = importlib.import_module("app")
    gr = importlib.import_module("gradio")

    choices = ["A", "B", "C"]
    self.assertEqual(
        components.resolve_selection_toggle_label(choices, choices), "Clear"
    )
    self.assertEqual(
        components.resolve_selection_toggle_label(["A", "B"], choices), "All"
    )
    self.assertEqual(
        components.resolve_selection_toggle_label([], choices), "All"
    )
    tuple_choices = [("Alpha", "a"), ("Beta", "b")]
    self.assertEqual(
        components.resolve_selection_toggle_label(["a", "b"], tuple_choices),
        "Clear",
    )
    self.assertEqual(
        components.resolve_selection_toggle_label(["a"], tuple_choices), "All"
    )

    recs = [
        _sample_record(
            "gemma-4-E2B-it",
            "gemma-4-E2B-it",
            None,
            "transcription",
            "LibriSpeechTestCleanSpeechTranscription",
            ["en-US"],
            0.15,
            metadata={
                "org": "Google",
                "model_type": "LLM",
                "open_weights": True,
            },
        ),
        _sample_record(
            "gemma-4-E2B-it",
            "gemma-4-E2B-it",
            None,
            "transcription",
            "FleursEnUsSpeechTranscription",
            ["en-US"],
            0.18,
            metadata={
                "org": "Google",
                "model_type": "LLM",
                "open_weights": True,
            },
        ),
    ]
    data = aggregator.build_leaderboard_tables(records=recs)
    all_ov = [t.capitalize() for t in config.ORDERED_TASK_KEYS]

    with gr.Blocks():
      ov_handles = overall_tab.create_overall_tab(data, return_handles=True)
      t_handles = task_tab.create_task_tab(
          "transcription", data, return_handles=True
      )

    # Overall Visible Task Columns: All -> Clear -> Empty -> All -> Partial
    _, _, _, lbl_partial, _, _ = ov_handles["on_col_selector_change"](
        data.overall_df, "", all_ov[:2], False, all_ov
    )
    self.assertEqual(lbl_partial, "All")
    _, sel_from_partial, lbl_from_partial, _, _, _, _ = ov_handles[
        "on_toggle_btn_click"
    ](data.overall_df, "", all_ov[:2], False, all_ov)
    self.assertEqual(sel_from_partial, all_ov)
    self.assertEqual(lbl_from_partial, "Clear")
    _, sel_cleared, lbl_cleared, _, _, _, _ = ov_handles["on_toggle_btn_click"](
        data.overall_df, "", all_ov, False, all_ov
    )
    self.assertEqual(sel_cleared, [])
    self.assertEqual(lbl_cleared, "All")
    _, sel_restored, lbl_restored, _, _, _, _ = ov_handles[
        "on_toggle_btn_click"
    ](data.overall_df, "", [], False, all_ov)
    self.assertEqual(sel_restored, all_ov)
    self.assertEqual(lbl_restored, "Clear")

    # Task subsets: same 3-state machine
    ds_cols = task_tab.extract_dataset_cols(data.task_dfs["transcription"])
    _, _, _, lbl_t_partial, _, _ = t_handles["on_task_col_change"](
        data.task_dfs["transcription"], ds_cols, "", ["LibriSpeech"]
    )
    self.assertEqual(lbl_t_partial, "All")
    _, sel_t_all, lbl_t_all, _, _, _, _ = t_handles["on_task_toggle_click"](
        data.task_dfs["transcription"], ds_cols, "", ["LibriSpeech"]
    )
    self.assertEqual(sel_t_all, ["LibriSpeech", "Fleurs"])
    self.assertEqual(lbl_t_all, "Clear")
    _, sel_t_none, lbl_t_none, _, _, _, _ = t_handles["on_task_toggle_click"](
        data.task_dfs["transcription"], ds_cols, "", ["LibriSpeech", "Fleurs"]
    )
    self.assertEqual(sel_t_none, [])
    self.assertEqual(lbl_t_none, "All")

    # App pane collapse/open buttons + sidebar subfilter toggles exist cleanly
    with tempfile.TemporaryDirectory() as tmpdir:
      canonical_dir = os.path.join(tmpdir, "demo-model")
      os.makedirs(canonical_dir)
      self._write_sample_transcription_jsonl(
          os.path.join(canonical_dir, "FleursEnUsSpeechTranscription.jsonl"),
          "FleursEnUsSpeechTranscription",
      )
      demo = app_mod.create_app(tmpdir, internal_result_prefix="private")
      self.assertTrue(getattr(demo, "fill_width", False))
      pane_btns = [
          c
          for c in demo.blocks.values()
          if isinstance(c, gr.Button)
          and getattr(c, "value", None) == app_mod.PANE_OPEN_LABEL
      ]
      self.assertLen(pane_btns, 2)
      # One shared, visible Model name filter (in the Model Filters pane)
      # replaces the per-tab search boxes.
      model_name_boxes = [
          c
          for c in demo.blocks.values()
          if isinstance(c, gr.Textbox)
          and getattr(c, "label", None) == "Model name filter"
      ]
      self.assertLen(model_name_boxes, 1)
      self.assertTrue(model_name_boxes[0].visible)
      clear_btns = [
          c
          for c in demo.blocks.values()
          if isinstance(c, gr.Button) and getattr(c, "value", None) == "Clear"
      ]
      # 6 always-visible subfilter cards in Model/Task Filters + Overall col
      # toggle + active task subset toggle start all-selected ("Clear").
      self.assertGreaterEqual(len(clear_btns), 7)
      # All visible sidebar checkbox groups default to all options selected.
      for eid in (
          "mseb-f-model-types",
          "mseb-f-orgs",
          "mseb-f-lang-groups",
          "mseb-f-langs",
          "mseb-f-domains",
          "mseb-f-styles",
          "mseb-f-durations",
      ):
        matches = [
            c
            for c in demo.blocks.values()
            if getattr(c, "elem_id", None) == eid
        ]
        self.assertLen(matches, 1)
        expected_vals = components.extract_choice_values(matches[0].choices)
        self.assertEqual(matches[0].value, expected_vals)

  def test_strict_empty_selection_returns_empty_views(self):
    recs = [
        _sample_record(
            "gemma-4-E2B-it",
            "gemma-4-E2B-it",
            None,
            "transcription",
            "FleursEnUsSpeechTranscription",
            ["en-US"],
            0.12,
            metadata={
                "org": "Google",
                "model_type": "LLM",
                "open_weights": True,
            },
        ),
    ]
    data = aggregator.build_leaderboard_tables(records=recs)
    # None stays unfiltered; explicit [] yields 0 matches under strict mode.
    unfiltered = aggregator.compute_filtered_views(
        data, strict_empty_selection=True
    )
    self.assertEqual(unfiltered["kpis"]["active_models"], 1)
    self.assertEqual(unfiltered["kpis"]["active_tasks"], 1)
    self.assertEqual(unfiltered["kpis"]["active_filter_count"], 0)

    cleared_orgs = aggregator.compute_filtered_views(
        data, selected_orgs=[], strict_empty_selection=True
    )
    self.assertEqual(cleared_orgs["kpis"]["active_models"], 0)
    self.assertEqual(cleared_orgs["kpis"]["active_filter_count"], 1)
    self.assertTrue(cleared_orgs["overall_df"].empty)

    cleared_langs = aggregator.compute_filtered_views(
        data, selected_langs=[], strict_empty_selection=True
    )
    self.assertEqual(cleared_langs["kpis"]["active_tasks"], 0)
    self.assertEqual(cleared_langs["kpis"]["active_models"], 0)
    self.assertTrue(cleared_langs["has_task_filter"])
    self.assertEqual(cleared_langs["kpis"]["active_filter_count"], 1)

    cleared_types = aggregator.compute_filtered_views(
        data,
        selected_styles=[],
        selected_durations=[],
        strict_empty_selection=True,
    )
    self.assertEqual(cleared_types["kpis"]["active_tasks"], 0)
    self.assertEqual(cleared_types["kpis"]["active_filter_count"], 1)

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_cross_filter_lang_sync_and_dynamic_overall_columns(self):
    gr = importlib.import_module("gradio")
    overall_tab = importlib.import_module("src.ui.tabs.overall_tab")
    app_mod = importlib.import_module("app")

    lang_choices = [
        ("Arabic (Egypt)", "ar-EG"),
        ("Arabic (Saudi Arabia)", "ar-SA"),
        ("English (US)", "en-US"),
    ]
    all_lang_codes = ["ar-EG", "ar-SA", "en-US"]
    all_lang_groups = ["Afro-Asiatic (Arabic)", "Germanic"]
    group_to_langs, _ = app_mod._build_lang_group_index(lang_choices)

    # Unchecking one Arabic locale leaves Afro-Asiatic (Arabic) checked+partial.
    derived, partial, counts = app_mod._derive_lang_groups_from_langs(
        ["ar-SA", "en-US"], all_lang_groups, group_to_langs
    )
    self.assertEqual(derived, ["Afro-Asiatic (Arabic)", "Germanic"])
    self.assertEqual(partial, {"Afro-Asiatic (Arabic)"})
    self.assertEqual(counts["Afro-Asiatic (Arabic)"], (1, 2))
    self.assertEqual(counts["Germanic"], (1, 1))

    # Removing Afro-Asiatic (Arabic) group removes all Arabic locales.
    new_langs, new_groups, new_partial = app_mod._sync_langs_from_group_change(
        ["Germanic"],
        ["Afro-Asiatic (Arabic)", "Germanic"],
        ["ar-SA", "en-US"],
        all_lang_codes,
        all_lang_groups,
        group_to_langs,
    )
    self.assertEqual(new_langs, ["en-US"])
    self.assertEqual(new_groups, ["Germanic"])
    self.assertEqual(new_partial, set())

    # Re-adding Afro-Asiatic (Arabic) checks all Arabic locales again.
    restored_langs, restored_groups, restored_partial = (
        app_mod._sync_langs_from_group_change(
            ["Afro-Asiatic (Arabic)", "Germanic"],
            ["Germanic"],
            ["en-US"],
            all_lang_codes,
            all_lang_groups,
            group_to_langs,
        )
    )
    self.assertEqual(restored_langs, all_lang_codes)
    self.assertEqual(restored_groups, all_lang_groups)
    self.assertEqual(restored_partial, set())

    # Dynamic Visible Task Columns: drop 0-task columns, preserve user prefs.
    recs = [
        _sample_record(
            "demo-model",
            "demo-model",
            None,
            "transcription",
            "FleursEnUsSpeechTranscription",
            ["en-US"],
            0.10,
        ),
        _sample_record(
            "demo-model",
            "demo-model",
            None,
            "classification",
            "SVQEnUsSpeakerGenderClassification",
            ["en-US"],
            0.85,
        ),
    ]
    data = aggregator.build_leaderboard_tables(records=recs)
    with gr.Blocks():
      ov = overall_tab.create_overall_tab(
          data,
          initial_available_cols=["Classification", "Transcription"],
          return_handles=True,
      )
    self.assertEqual(
        ov["col_selector"].choices,
        [
            ("Classification", "Classification"),
            ("Transcription", "Transcription"),
        ],
    )

    # Filter drops Classification -> only Transcription remains.
    _, _, avail, col_upd, toggle_lbl, tbl_upd, _, _, _ = ov[
        "sync_overall_with_columns"
    ](data.overall_df, "", ["Transcription"], None, True)
    self.assertEqual(avail, ["Transcription"])
    self.assertEqual(col_upd["choices"], ["Transcription"])
    self.assertEqual(col_upd["value"], ["Transcription"])
    self.assertEqual(toggle_lbl, "Clear")
    self.assertIn("Transcription ↓", tbl_upd["value"].data.columns)
    self.assertNotIn("Classification ↑", tbl_upd["value"].data.columns)

    # Relaxing filters restores both columns and respects explicit user_pref.
    _, _, avail2, col_upd2, toggle_lbl2, tbl_upd2, _, _, _ = ov[
        "sync_overall_with_columns"
    ](
        data.overall_df,
        "",
        ["Classification", "Transcription"],
        ["Classification"],
        False,
    )
    self.assertEqual(avail2, ["Classification", "Transcription"])
    self.assertEqual(col_upd2["value"], ["Classification"])
    self.assertEqual(toggle_lbl2, "All")
    self.assertIn("Classification ↑", tbl_upd2["value"].data.columns)
    self.assertNotIn("Transcription ↓", tbl_upd2["value"].data.columns)

    # Serialized pill states HTML escapes JSON cleanly for client-side styling.
    html_snippet = app_mod._render_pill_states_html(
        {"mseb-ov-cols": {"Transcription": {"s": "partial", "t": "7 of 43"}}}
    )
    self.assertIn('id="mseb-pill-states"', html_snippet)
    self.assertIn("Transcription", html_snippet)
    self.assertIn("partial", html_snippet)

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_detail_pane_derived_and_jsonl_rendering(self):
    detail_pane = importlib.import_module("src.ui.detail_pane")
    app_mod = importlib.import_module("app")

    with tempfile.TemporaryDirectory() as tmpdir:
      model_dir = os.path.join(tmpdir, "demo-model")
      os.makedirs(model_dir)
      with open(
          os.path.join(model_dir, "model.json"), "w", encoding="utf-8"
      ) as f:
        json.dump(
            {
                "name": "Demo Model",
                "url": "https://example.com/demo-model",
                "org": "Google",
                "model_type": "LLM",
                "open_weights": True,
            },
            f,
        )
      jsonl_path = os.path.join(
          model_dir, "FleursEnUsSpeechTranscription.jsonl"
      )
      rec_obj = {
          "name": "demo-model",
          "sub_task_name": "speech_transcription",
          "task_metadata": {
              "name": "FleursEnUsSpeechTranscription",
              "description": "See https://example.com/fleurs-docs for details.",
              "reference": "https://arxiv.org/abs/2205.12446",
              "type": "SpeechTranscription",
              "main_score": "WER",
              "eval_langs": ["en-US"],
              "domains": ["speech"],
              "dataset": {"path": "google/fleurs", "revision": "1.0.0"},
          },
          "scores": [
              {
                  "metric": "WER",
                  "value": 0.08,
                  "std": 0.02,
                  "min": 0,
                  "max": 1.0,
              },
              {
                  "metric": "SER",
                  "value": 0.25,
                  "std": 0.0,
                  "min": 0,
                  "max": 1.0,
              },
              {
                  "metric": "NoResultRate",
                  "value": 0.0,
                  "std": 0.0,
                  "min": 0,
                  "max": 1.0,
              },
          ],
      }
      with open(jsonl_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(rec_obj) + "\n")

      with mock.patch.dict(
          os.environ, {"MSEB_URL_BASE": "https://example.com/results/"}
      ):
        data = aggregator.build_leaderboard_tables(
            results_dir=tmpdir, internal_result_prefix=""
        )
        models_by_id = {m.entry_id: m for m in data.models}

        # Overall Average derived dimension detail
        ov_meta = {
            "entry_ids": ["demo-model"],
            "columns": ["Rank", "Model", "Tags", "Average ⬆️", "Transcription"],
            "avg_cols": ["Classification", "Transcription"],
            "avg_by_entry_id": {"demo-model": 46.0},
        }
        avg_html = detail_pane.build_overall_cell_detail(
            row_idx=0,
            col_idx=3,
            display_meta=ov_meta,
            base_df=data.overall_df,
            models_by_id=models_by_id,
            scoped_records=data.records,
            task_only_records=data.records,
        )
        self.assertIsNotNone(avg_html)
        self.assertIn("Derived Dimension", avg_html)
        self.assertIn("46.00", avg_html)
        self.assertIn("100 −", avg_html)
        self.assertIn("Imputed as 0.0", avg_html)
        # Missing Classification shows 0.00 (missing), never a perfect score.
        self.assertIn("0.00 (missing)", avg_html)
        self.assertIn("WER (%)", avg_html)
        self.assertIn("https://example.com/demo-model", avg_html)

        # Overall Task Category derived detail
        task_cat_html = detail_pane.build_overall_cell_detail(
            row_idx=0,
            col_idx=4,
            display_meta=ov_meta,
            base_df=data.overall_df,
            models_by_id=models_by_id,
            scoped_records=data.records,
            task_only_records=data.records,
        )
        self.assertIsNotNone(task_cat_html)
        self.assertIn("FleursEnUsSpeechTranscription", task_cat_html)
        self.assertIn("Raw JSONL", task_cat_html)

        # Task tab: Task Average + leaf JSONL Result Details
        t_df = data.task_dfs["transcription"]
        t_meta = {
            "entry_ids": ["demo-model"],
            "columns": ["Rank", "Model", "Tags", "Task Average", "FleursEnUs"],
            "selected_ds_cols": ["FleursEnUs"],
            "avg_by_entry_id": {"demo-model": 92.0},
        }
        t_avg_html = detail_pane.build_task_cell_detail(
            task_key="transcription",
            row_idx=0,
            col_idx=3,
            display_meta=t_meta,
            base_df=t_df,
            models_by_id=models_by_id,
            scoped_records=data.records,
        )
        self.assertIsNotNone(t_avg_html)
        self.assertIn("100 − MEAN", t_avg_html)
        self.assertIn("92.00", t_avg_html)

        leaf_html = detail_pane.build_task_cell_detail(
            task_key="transcription",
            row_idx=0,
            col_idx=4,
            display_meta=t_meta,
            base_df=t_df,
            models_by_id=models_by_id,
            scoped_records=data.records,
            dataset_visibility={"FleursEnUsSpeechTranscription": "Public"},
        )
        self.assertIsNotNone(leaf_html)
        self.assertIn("Result Details", leaf_html)
        self.assertIn("Raw JSONL", leaf_html)
        self.assertIn("https://arxiv.org/abs/2205.12446", leaf_html)
        self.assertIn(
            "https://huggingface.co/datasets/google/fleurs", leaf_html
        )
        self.assertIn("https://example.com/fleurs-docs", leaf_html)
        self.assertIn("mseb-dp-metric-primary", leaf_html)
        self.assertIn("WER (%)", leaf_html)
        self.assertIn(">8.00%<", leaf_html)
        self.assertIn("SER (%)", leaf_html)
        self.assertIn(">25.00%<", leaf_html)
        self.assertIn("NoResultRate (%)", leaf_html)
        self.assertIn(">0.00%<", leaf_html)
        # Metrics omit the "± std" variance.
        self.assertNotIn("±", leaf_html)
        self.assertIn("Formatted JSON Output", leaf_html)

        # Noise-condition splits are labeled "<split>/<metric>".
        split_rec = dataclasses.replace(
            data.records[0],
            condition_scores={"clean": 0.2357, "media_noise": 0.2838},
        )
        split_html = detail_pane._render_metrics_table(split_rec, {})
        self.assertIn("clean/WER (%)", split_html)
        self.assertIn(">23.57%<", split_html)
        self.assertIn("media_noise/WER (%)", split_html)
        self.assertIn(">28.38%<", split_html)

        # Score cells omit direct markdown links when link_scores=False
        plain_df = formatting.format_dataframe_for_display(
            t_df, is_overall=False, task_key="transcription", link_scores=False
        )
        self.assertEqual(plain_df.iloc[0]["FleursEnUs"], "8.00")
        self.assertIn(
            "https://example.com/demo-model", plain_df.iloc[0]["Model"]
        )

        # App wires rightmost detail pane (hidden by default) + top-right X btn
        demo = app_mod.create_app(tmpdir, internal_result_prefix="")
        pane = [
            c
            for c in demo.blocks.values()
            if getattr(c, "elem_id", None) == "mseb-detail-pane"
        ]
        close_btn = [
            c
            for c in demo.blocks.values()
            if getattr(c, "elem_id", None) == "mseb-detail-close-btn"
        ]
        self.assertLen(pane, 1)
        self.assertFalse(pane[0].visible)
        self.assertLen(close_btn, 1)
        self.assertEqual(close_btn[0].value, "✕")

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_detail_pane_escapes_untrusted_content_and_explains_slices(self):
    # src.ui's package __init__ eagerly imports gradio, hence the guard.
    detail_pane = importlib.import_module("src.ui.detail_pane")
    evil = "<script>alert(1)</script>"
    model = models.ModelEntry(
        entry_id="m",
        top_model="m",
        display_name=f"Model {evil}",
        url="javascript:alert(1)",
    )
    tm = models.TaskMetadata(
        name="EvilSpeechTranscription",
        description=f"Desc {evil} https://ok.example.com/x",
        type="SpeechTranscription",
        eval_langs=["en-US"],
    )
    slices = [
        models.EvaluationRecord(
            model_entry=model,
            task_name="transcription",
            dataset_name="EvilSpeechTranscription",
            sub_task_name=sub,
            main_score_name="WER",
            main_score_value=wer,
            all_scores={"WER": wer, f"Note{evil}": 1.0},
            task_metadata=tm,
        )
        for sub, wer in (("clean", 0.10), ("noisy", 0.30))
    ]
    leaf = detail_pane.render_dataset_result_detail(
        model=model,
        task_key="transcription",
        dataset_col=aggregator.format_dataset_display_name(
            "EvilSpeechTranscription", "transcription"
        ),
        records=slices,
        dataset_visibility={"EvilSpeechTranscription": f"Internal{evil}"},
    )
    self.assertNotIn("<script>", leaf)
    self.assertIn("&lt;script&gt;", leaf)
    self.assertNotIn("javascript:", leaf.split("Formatted JSON Output")[0])
    self.assertIn('href="https://ok.example.com/x"', leaf)
    self.assertIn("Mean of 2 slices", leaf)
    # No source JSONL line exists, so the JSON block is labeled synthesized.
    self.assertIn("synthesized summary", leaf)
    self.assertIn("20.00%", leaf)
    self.assertIn("clean", leaf)
    self.assertIn("noisy", leaf)
    self.assertIsNone(detail_pane._dataset_hub_url("gs://bucket/data"))
    self.assertIsNone(detail_pane._dataset_hub_url("/abs/path/data"))
    self.assertEqual(
        detail_pane._dataset_hub_url("google/fleurs"),
        "https://huggingface.co/datasets/google/fleurs",
    )

    # Rank (first cell) maps client-side-sorted rows back to original rows.
    self.assertEqual(
        detail_pane.resolve_selected_row_idx(["3", "m"], 0, num_rows=5), 2
    )
    self.assertEqual(
        detail_pane.resolve_selected_row_idx(["99", "m"], 1, num_rows=5), 1
    )
    self.assertEqual(detail_pane.resolve_selected_row_idx(None, 4, 5), 4)
    # Numeric Rank cells may arrive as int or float, not just str.
    self.assertEqual(detail_pane.resolve_selected_row_idx([3, "m"], 0, 5), 2)
    self.assertEqual(detail_pane.resolve_selected_row_idx([3.0, "m"], 0, 5), 2)
    self.assertEqual(
        detail_pane.resolve_selected_row_idx(["3.0", "m"], 0, 5), 2
    )
    self.assertEqual(detail_pane.resolve_selected_row_idx([2.5, "m"], 4, 5), 4)
    self.assertEqual(detail_pane.resolve_selected_row_idx([0, "m"], 4, 5), 4)
    self.assertEqual(
        detail_pane.resolve_selected_row_idx(["🥇", "m"], 4, 5), 4
    )

  def test_overall_and_task_tab_impute_over_same_datasets(self):
    def rec(eid, mtype, ds, wer):
      return _sample_record(
          eid,
          eid,
          None,
          "transcription",
          ds,
          ["en-US"],
          wer,
          metadata={"model_type": mtype},
      )

    data = aggregator.build_leaderboard_tables(
        records=[
            rec("llm-model", "LLM", "DatasetASpeechTranscription", 0.10),
            rec("asr-model", "ASR", "DatasetASpeechTranscription", 0.20),
            rec("asr-model", "ASR", "DatasetBSpeechTranscription", 0.30),
        ]
    )
    # Hiding the only model that evaluated DatasetB must not change the
    # denominator: both views impute DatasetB as 100% WER for llm-model.
    views = aggregator.compute_filtered_views(
        data, selected_model_types=["LLM"]
    )
    ov_wer = float(
        views["overall_df"]
        .set_index("entry_id")
        .loc["llm-model", "Transcription"]
    )
    task_avg = float(
        views["task_dfs"]["transcription"]
        .set_index("entry_id")
        .loc["llm-model", "Task Average"]
    )
    self.assertAlmostEqual(ov_wer, 55.0, places=2)
    self.assertAlmostEqual(task_avg, 100.0 - ov_wer, places=2)

  def test_transcription_score_clamped_at_zero_for_wer_above_100(self):
    data = aggregator.build_leaderboard_tables(
        records=[
            _sample_record(
                "bad-asr",
                "bad-asr",
                None,
                "transcription",
                "DatasetASpeechTranscription",
                ["en-US"],
                1.5,
            )
        ]
    )
    views = aggregator.compute_filtered_views(data)
    overall = views["overall_df"].set_index("entry_id").loc["bad-asr"]
    task_avg = float(
        views["task_dfs"]["transcription"]
        .set_index("entry_id")
        .loc["bad-asr", "Task Average"]
    )
    # 150% WER must not score below a missing task (0.0).
    self.assertAlmostEqual(float(overall["Transcription"]), 150.0, places=2)
    self.assertAlmostEqual(float(overall["Average ⬆️"]), 0.0, places=2)
    self.assertAlmostEqual(task_avg, 0.0, places=2)
    dyn = aggregator.compute_dynamic_overall_average(
        views["overall_df"], ["Transcription"]
    )
    self.assertAlmostEqual(float(dyn.iloc[0]["Average ⬆️"]), 0.0, places=2)

  def test_task_mean_imputes_missing_datasets(self):
    recs = [
        _sample_record(
            "full-model",
            "full-model",
            None,
            "classification",
            "DatasetAClassification",
            ["en-US"],
            0.80,
        ),
        _sample_record(
            "full-model",
            "full-model",
            None,
            "classification",
            "DatasetBClassification",
            ["en-US"],
            0.60,
        ),
        _sample_record(
            "full-model",
            "full-model",
            None,
            "transcription",
            "DatasetASpeechTranscription",
            ["en-US"],
            0.10,
        ),
        _sample_record(
            "full-model",
            "full-model",
            None,
            "transcription",
            "DatasetBSpeechTranscription",
            ["en-US"],
            0.20,
        ),
        _sample_record(
            "partial-model",
            "partial-model",
            None,
            "classification",
            "DatasetAClassification",
            ["en-US"],
            0.80,
        ),
        _sample_record(
            "partial-model",
            "partial-model",
            None,
            "transcription",
            "DatasetASpeechTranscription",
            ["en-US"],
            0.10,
        ),
    ]
    data = aggregator.build_leaderboard_tables(records=recs)
    views = aggregator.compute_filtered_views(data)
    ov = views["overall_df"].set_index("entry_id")
    cls_tab = views["task_dfs"]["classification"].set_index("entry_id")
    trn_tab = views["task_dfs"]["transcription"].set_index("entry_id")

    # Classification: (80 + 0) / 2 = 40.00 on both Overall and Task tab
    self.assertAlmostEqual(
        float(ov.loc["partial-model", "Classification"]), 40.0, places=2
    )
    self.assertAlmostEqual(
        float(cls_tab.loc["partial-model", "Task Average"]), 40.0, places=2
    )

    # Transcription: missing imputed as 100% WER -> mean WER = (10 + 100)/2 = 55
    # and Task Average = 100 - 55 = 45.00
    self.assertAlmostEqual(
        float(ov.loc["partial-model", "Transcription"]), 55.0, places=2
    )
    self.assertAlmostEqual(
        float(trn_tab.loc["partial-model", "Task Average"]), 45.0, places=2
    )


if __name__ == "__main__":
  absltest.main()
