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

from absl.testing import absltest
from absl.testing import flagsaver
from mseb import dataset
from mseb.evaluators import reasoning_evaluator
from mseb.tasks import reasoning
from mseb.tasks.reasonings.span_cross_lang import svq


NO_ANSWER_STR = reasoning_evaluator.NO_ANSWER_STR

_SAMPLE_TITLE = "Red-short carbon steel"
_SAMPLE_CONTEXT = (
    "Iron or steel, when heated to above 900 \\u00b0F (460 \\u00b0C), "
    "glows with a red color."
)
_SAMPLE_CUSTOM_CONTEXT = "Custom passage text for override test."
_SAMPLE_SPANS = (
    "At what temperature does steel melt?",
    "At what temperature does steel melts?",
    "At what tempo, does shale melt?",
    "At what degree does steel liquify?",
    "At what heat intensity does steel melt?",
)


class SVQBnBdSpanCrossLangReasoningTest(absltest.TestCase):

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

    records = [
        {
            "text": "At what temperature does steel melt?",
            "speaker_id": "speaker_5452472707103026757",
            "speaker_gender": "non_binary",
            "speaker_age": 27,
            "environment": "clean",
            "locale": "bn_bd",
            "utt_id": "utt_11697423627206642872",
            "reasonings/span_cross_lang": True,
            "spans_cross_lang": _SAMPLE_SPANS,
            "span_cross_lang": "above 900 \\u00b0F",
            "span_context_title_cross_lang": _SAMPLE_TITLE,
            "span_context_text_cross_lang": _SAMPLE_CONTEXT,
            "custom_context_text": _SAMPLE_CUSTOM_CONTEXT,
        },
        {
            "text": "At what temperature does steel melt?",
            "speaker_id": "speaker_10322347911861405809",
            "speaker_gender": "male",
            "speaker_age": 25,
            "environment": "clean",
            "locale": "bn_bd",
            "utt_id": "utt_15041124811443622614",
            "reasonings/span_cross_lang": True,
            "spans_cross_lang": _SAMPLE_SPANS,
            "span_cross_lang": NO_ANSWER_STR,
            "span_context_title_cross_lang": _SAMPLE_TITLE,
            "span_context_text_cross_lang": _SAMPLE_CONTEXT,
            "custom_context_text": _SAMPLE_CUSTOM_CONTEXT,
        },
    ]
    with open(
        os.path.join(cache_dir, "utts_bn_bd_clean.jsonl"), "w", encoding="utf-8"
    ) as f:
      for record in records:
        f.write(json.dumps(record) + "\n")

    self.enter_context(
        flagsaver.flagsaver((dataset._DATASET_BASEPATH, cache_dir))
    )

  def test_multimodal_inputs_uses_context_text_by_default(self):
    with flagsaver.flagsaver((reasoning.CONTEXT_KEY, None)):
      task: svq.SVQSpanCrossLangReasoning = getattr(
          svq, "SVQBnBdSpanCrossLangReasoning"
      )()
      sounds = list(task.multimodal_inputs())
    self.assertLen(sounds, 2)
    sound = sounds[0]
    self.assertEqual(sound.context.id, "utt_11697423627206642872")
    self.assertEqual(sound.context.speaker_id, "speaker_5452472707103026757")
    self.assertEqual(sound.context.speaker_age, 27)
    # SimpleVoiceQuestionsDataset.get_sound() reads SoundContextParams from
    # testdata/utt_index.jsonl, which records "en_us" for this utterance ID.
    self.assertEqual(sound.context.language, "en_us")
    self.assertEqual(sound.title_text, _SAMPLE_TITLE)
    self.assertEqual(sound.context_text, _SAMPLE_CONTEXT)
    self.assertNotEqual(sound.title_text, sound.context_text)

  def test_multimodal_inputs_respects_context_key_flag(self):
    with flagsaver.flagsaver((reasoning.CONTEXT_KEY, "custom_context_text")):
      task: svq.SVQSpanCrossLangReasoning = getattr(
          svq, "SVQBnBdSpanCrossLangReasoning"
      )()
      sounds = list(task.multimodal_inputs())
    self.assertLen(sounds, 2)
    self.assertEqual(sounds[0].title_text, _SAMPLE_TITLE)
    self.assertEqual(sounds[0].context_text, _SAMPLE_CUSTOM_CONTEXT)

  def test_span_lists(self):
    task: svq.SVQSpanCrossLangReasoning = getattr(
        svq, "SVQBnBdSpanCrossLangReasoning"
    )()
    self.assertEqual(task.sub_tasks[0], "span_reasoning_cross_lang")
    span_lists = list(task.span_lists())
    self.assertLen(span_lists, 2)
    spans = span_lists[1]
    self.assertSequenceEqual([span.text for span in spans], _SAMPLE_SPANS)
    self.assertSequenceEqual([span.context.id for span in spans], _SAMPLE_SPANS)
    self.assertIsNone(spans[0].context.title)

  def test_examples(self):
    task: svq.SVQSpanCrossLangReasoning = getattr(
        svq, "SVQBnBdSpanCrossLangReasoning"
    )()
    examples = list(task.examples("span_reasoning_cross_lang"))
    self.assertLen(examples, 2)
    self.assertEqual(examples[0].sound_id, "utt_11697423627206642872")
    self.assertSequenceEqual(examples[0].texts, _SAMPLE_SPANS)
    self.assertEqual(examples[0].reference_answer, "above 900 \\u00b0F")
    self.assertEqual(examples[1].sound_id, "utt_15041124811443622614")
    self.assertSequenceEqual(examples[1].texts, _SAMPLE_SPANS)
    self.assertEqual(examples[1].reference_answer, NO_ANSWER_STR)


if __name__ == "__main__":
  absltest.main()
