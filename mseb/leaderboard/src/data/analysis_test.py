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

import importlib
import importlib.util
import json
import os
import sys

from absl.testing import absltest

_LEADERBOARD_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if _LEADERBOARD_DIR not in sys.path:
  sys.path.append(_LEADERBOARD_DIR)

# Space-root imports, resolved via sys.path as in validate_results.py.
# pylint: disable=g-import-not-at-top
from src.data import analysis  # pyrefly: ignore[missing-import]
from src.data import models  # pyrefly: ignore[missing-import]

# pylint: enable=g-import-not-at-top

# The chart modules do not use gradio, but importing them runs
# src/ui/__init__.py, which does.
_HAS_GRADIO = importlib.util.find_spec("gradio") is not None


def _rec(
    entry_id: str,
    dataset: str,
    lang: str,
    wer: float,
    conditions: dict[str, float] | None = None,
    task: str = "transcription",
    metric: str = "WER",
) -> models.EvaluationRecord:
  return models.EvaluationRecord(
      model_entry=models.ModelEntry(entry_id=entry_id, top_model=entry_id),
      task_name=task,
      dataset_name=dataset,
      main_score_name=metric,
      main_score_value=wer,
      condition_scores=dict(conditions or {}),
      eval_langs=[lang],
  )


_CONDS_A = {
    "clean": 0.10,
    "media_noise": 0.12,
    "traffic_noise": 0.20,
    "background_speech": 0.15,
}
_CONDS_B = {
    "clean": 0.20,
    "media_noise": 0.22,
    "traffic_noise": 0.25,
    "background_speech": 0.40,
}

_RECORDS = [
    _rec("a", "SVQEnUsSpeechTranscription", "en-US", 0.10, _CONDS_A),
    _rec("a", "SVQEnGbSpeechTranscription", "en-GB", 0.20, _CONDS_A),
    _rec("a", "SVQHiInSpeechTranscription", "hi-IN", 0.40, _CONDS_A),
    _rec("a", "SVQJaJpSpeechTranscription", "ja-JP", 1.50),
    _rec("b", "SVQEnUsSpeechTranscription", "en-US", 0.30, _CONDS_B),
    _rec("b", "SVQEnGbSpeechTranscription", "en-GB", 0.30, _CONDS_B),
    _rec("b", "FleursEnUsSpeechTranscription", "en-US", 0.50),
]


def _acc(
    entry_id: str,
    dataset: str,
    lang: str,
    accuracy: float,
    conditions: dict[str, float] | None = None,
) -> models.EvaluationRecord:
  return _rec(
      entry_id,
      dataset,
      lang,
      accuracy,
      conditions,
      task="classification",
      metric="Accuracy",
  )


_ACC_CONDS = {
    "clean": 0.90,
    "media_noise": 0.85,
    "traffic_noise": 0.60,
    "background_speech": 0.80,
}

# A higher-is-better task: Germanic mean 80 (en-US 90, en-GB 70).
_ACC_RECORDS = [
    _acc("a", "SVQEnUsSpeakerGenderClassification", "en-US", 0.90, _ACC_CONDS),
    _acc("a", "SVQEnGbSpeakerGenderClassification", "en-GB", 0.70, _ACC_CONDS),
    _acc("a", "SVQHiInSpeakerGenderClassification", "hi-IN", 0.50),
]


class AnalysisTest(absltest.TestCase):

  def test_task_records_filters_by_subset_and_model(self):
    recs = analysis.task_records(_RECORDS, "transcription", ["Fleurs"], ["b"])
    self.assertEqual(
        [r.dataset_name for r in recs], ["FleursEnUsSpeechTranscription"]
    )
    self.assertEqual(
        analysis.available_subsets(_RECORDS, "transcription"),
        ["SVQSpeech", "Fleurs"],
    )
    self.assertEqual(
        analysis.default_subsets(["SVQSpeech", "Fleurs"]),
        ["SVQSpeech"],
    )

  def test_language_profile_groups_locales(self):
    profile = analysis.language_profile(
        _RECORDS, "transcription", ["SVQSpeech"], ["a", "b"]
    )
    self.assertEqual(profile.metric, "WER")
    self.assertTrue(profile.lower_is_better)
    self.assertEqual(profile.groups, ("Germanic", "Indo-Aryan", "Japonic"))
    germanic = profile.scores["a"]["Germanic"]
    self.assertAlmostEqual(germanic.mean, 15.0)
    self.assertAlmostEqual(germanic.minimum, 10.0)
    self.assertAlmostEqual(germanic.maximum, 20.0)
    self.assertLen(germanic.locales, 2)
    self.assertNotIn("Indo-Aryan", profile.scores["b"])
    self.assertAlmostEqual(profile.overall["a"], (10 + 20 + 40 + 150) / 4)

  def test_normalized_score_clamps(self):
    self.assertEqual(analysis.normalized_score(150.0, True), 0.0)
    self.assertEqual(analysis.normalized_score(25.0, True), 75.0)
    self.assertEqual(analysis.normalized_score(64.0, False), 64.0)

  def test_noise_profile_uses_shared_datasets(self):
    profile = analysis.noise_profile(
        _RECORDS, "transcription", ["SVQSpeech"], ["a", "b"]
    )
    self.assertEqual(profile.conditions, analysis.CONDITION_ORDER)
    # hi-IN only has conditions for model a, so it is left out.
    self.assertEqual(
        profile.datasets,
        ("SVQEnGbSpeechTranscription", "SVQEnUsSpeechTranscription"),
    )
    self.assertAlmostEqual(profile.scores["a"]["traffic_noise"], 20.0)
    self.assertAlmostEqual(profile.scores["b"]["background_speech"], 40.0)

  def test_noise_profile_empty_without_conditions(self):
    profile = analysis.noise_profile(
        _RECORDS, "transcription", ["Fleurs"], ["b"]
    )
    self.assertEqual(profile.conditions, ())
    self.assertEqual(profile.scores, {})

  def test_condition_data_collects_per_dataset_slices(self):
    data = analysis.condition_data(
        _RECORDS, "transcription", ["SVQSpeech"], ["a", "b"]
    )
    self.assertEqual(data.conditions, analysis.CONDITION_ORDER)
    self.assertAlmostEqual(
        data.cells["a"]["SVQHiInSpeechTranscription"]["traffic_noise"], 20.0
    )
    self.assertEqual(
        data.dataset_labels["SVQHiInSpeechTranscription"],
        ("SVQHiIn", "Indo-Aryan"),
    )
    self.assertLen(data.shared.datasets, 2)

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_figures_carry_record_values(self):
    figures = importlib.import_module("src.ui.analysis_figures")
    names = {"a": "Model A", "b": "Model B"}
    profile = analysis.language_profile(
        _RECORDS, "transcription", ["SVQSpeech"], ["a", "b"]
    )
    radar = json.loads(figures.radar_figure(profile, ["a", "b"], names).plot)
    self.assertEqual(radar["data"][0]["type"], "scatterpolar")
    # Model A Germanic: mean WER 15 -> normalized 85.
    self.assertEqual(radar["data"][0]["r"][0], 85.0)
    bars = json.loads(
        figures.grouped_bar_figure(profile, ["a", "b"], names).plot
    )
    self.assertEqual(bars["data"][0]["y"][0], 15.0)
    payload = figures.tower_payload(profile, ["a", "b"], names)
    self.assertEqual(payload["models"][0]["cells"]["Japonic"]["rawMean"], 150.0)
    self.assertIn("<iframe", figures.tower_html(profile, ["a", "b"], names))

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_condition_views_render_without_conclusions(self):
    conditions = importlib.import_module("src.ui.analysis_conditions")
    names = {"a": "Model A", "b": "Model B"}
    colors = {"a": "#2563eb", "b": "#0d9488"}
    data = analysis.condition_data(
        _RECORDS, "transcription", ["SVQSpeech"], ["a", "b"]
    )
    outputs = [
        conditions.conditions_html(data, ["a", "b"], names, colors),
        conditions.conditions_html(
            data, ["a", "b"], names, colors, row_mode="group"
        ),
        conditions.conditions_html(
            data, ["a", "b"], names, colors, row_mode="dataset", focal="a"
        ),
        conditions.conditions_html(
            data, ["a", "b"], names, colors, mode="slope", value_mode="rank"
        ),
        conditions.conditions_html(
            data, ["a", "b"], names, colors, mode="matrix", focal="a"
        ),
    ]
    for out in outputs:
      self.assertIn("data-mseb-tip", out)
      for word in ("best", "most", "winner", "leader", "resilient"):
        self.assertNotIn(word, out.lower())
    self.assertIn("+10.0 pp", outputs[0])  # Model A: traffic 20 vs clean 10.
    self.assertIn("SVQHiIn", outputs[2])
    empty = analysis.condition_data(
        _RECORDS, "transcription", ["Fleurs"], ["b"]
    )
    self.assertIn(
        "mseb-an-empty", conditions.conditions_html(empty, ["b"], names, colors)
    )

  def test_shared_profile_leaves_out_models_missing_a_condition(self):
    # Model c only has clean audio; it must not empty the shared datasets.
    records = _RECORDS + [
        _rec("c", "SVQEnUsSpeechTranscription", "en-US", 0.3, {"clean": 0.3}),
    ]
    data = analysis.condition_data(
        iter(records), "transcription", ["SVQSpeech"], ["a", "b", "c"]
    )
    self.assertEqual(data.shared.excluded, ("c",))
    self.assertCountEqual(data.shared.scores, ["a", "b"])
    self.assertLen(data.shared.datasets, 2)
    self.assertAlmostEqual(data.shared.scores["b"]["background_speech"], 40.0)

  def test_extra_condition_keys_stay_out_of_shared_means(self):
    records = _RECORDS + [
        _rec(
            "a",
            "SVQHiInSpeechTranscription",
            "hi-IN",
            0.4,
            {**_CONDS_A, "reverb": 0.5},
        ),
    ]
    data = analysis.condition_data(
        records, "transcription", ["SVQSpeech"], ["a", "b"]
    )
    self.assertEqual(data.conditions, (*analysis.CONDITION_ORDER, "reverb"))
    self.assertEqual(data.shared.conditions, analysis.CONDITION_ORDER)
    self.assertEqual(data.shared.excluded, ())
    self.assertLen(data.shared.datasets, 2)

  def test_higher_is_better_task_keeps_raw_scores(self):
    profile = analysis.language_profile(
        _ACC_RECORDS, "classification", None, ["a"]
    )
    self.assertFalse(profile.lower_is_better)
    self.assertAlmostEqual(profile.scores["a"]["Germanic"].mean, 80.0)
    data = analysis.condition_data(_ACC_RECORDS, "classification", None, ["a"])
    self.assertFalse(data.lower_is_better)
    self.assertAlmostEqual(data.shared.scores["a"]["traffic_noise"], 60.0)

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_per_group_bars_plot_raw_values_when_higher_is_better(self):
    figures = importlib.import_module("src.ui.analysis_figures")
    profile = analysis.language_profile(
        _ACC_RECORDS, "classification", None, ["a"]
    )
    payload = figures.tower_payload(profile, ["a"], {"a": "Model A"})
    self.assertFalse(payload["lowerIsBetter"])
    self.assertEqual(payload["arrow"], "\u2191")
    germanic = payload["models"][0]["cells"]["Germanic"]
    # The bar is the accuracy itself (80), not its gap from 100 (20).
    self.assertEqual(germanic["value"], 80.0)
    self.assertEqual(germanic["rawMean"], 80.0)
    # Worst locale first: the lower accuracy.
    self.assertEqual(
        [l["code"] for l in germanic["locales"]], ["en-GB", "en-US"]
    )
    wer = analysis.language_profile(
        _RECORDS, "transcription", ["SVQSpeech"], ["a"]
    )
    wer_payload = figures.tower_payload(wer, ["a"], {"a": "Model A"})
    self.assertEqual(wer_payload["arrow"], "\u2193")
    self.assertEqual(
        [
            l["code"]
            for l in wer_payload["models"][0]["cells"]["Germanic"]["locales"]
        ],
        ["en-GB", "en-US"],  # WER 20 before WER 10.
    )

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_condition_views_handle_higher_is_better(self):
    conditions = importlib.import_module("src.ui.analysis_conditions")
    names, colors = {"a": "Model A"}, {"a": "#2563eb"}
    data = analysis.condition_data(_ACC_RECORDS, "classification", None, ["a"])
    dumbbell = conditions.conditions_html(data, ["a"], names, colors)
    # Traffic 60 vs clean 90 is the largest drop.
    self.assertIn("-30.0 pp", dumbbell)
    self.assertIn(
        "higher is better", conditions.slope_html(data, ["a"], names, colors)
    )
    for value_mode in ("delta", "rank"):
      self.assertIn(
          "<svg", conditions.slope_html(data, ["a"], names, colors, value_mode)
      )

  @absltest.skipUnless(_HAS_GRADIO, "gradio not installed")
  def test_condition_views_handle_extra_and_missing_conditions(self):
    conditions = importlib.import_module("src.ui.analysis_conditions")
    names = {"a": "Model A", "b": "Model B", "c": "Model C"}
    colors = {"a": "#2563eb", "b": "#0d9488", "c": "#ea580c"}
    records = _RECORDS + [
        # An extra condition on one dataset, and a row without clean audio.
        _rec(
            "a",
            "SVQHiInSpeechTranscription",
            "hi-IN",
            0.4,
            {**_CONDS_A, "reverb": 0.5},
        ),
        _rec(
            "c",
            "SVQEnUsSpeechTranscription",
            "en-US",
            0.3,
            {"media_noise": 0.3, "traffic_noise": 0.5},
        ),
    ]
    ids = ["a", "b", "c"]
    data = analysis.condition_data(records, "transcription", ["SVQSpeech"], ids)
    for value_mode in ("absolute", "delta", "rank"):
      slope = conditions.slope_html(data, ids, names, colors, value_mode)
      self.assertIn("<svg", slope)
      self.assertNotIn("Reverb", slope)
      self.assertIn(
          "not shown, no dataset with every condition: Model C", slope
      )
    self.assertIn("Reverb", conditions.matrix_html(data, ids, names, focal="a"))
    by_dataset = conditions.dumbbell_html(
        data, ids, names, colors, row_mode="dataset", focal="c"
    )
    # Model C has no clean result, so there is no change-vs-clean to report.
    self.assertIn(">\u2014</text>", by_dataset)
    self.assertNotIn(" pp</text>", by_dataset)
    for row_mode in ("model", "group"):
      self.assertIn(
          "<svg", conditions.dumbbell_html(data, ids, names, colors, row_mode)
      )
    no_clean = analysis.condition_data(
        [records[-1]], "transcription", ["SVQSpeech"], ["c"]
    )
    self.assertIn(
        "mseb-an-empty",
        conditions.conditions_html(no_clean, ["c"], names, colors),
    )


if __name__ == "__main__":
  absltest.main()
