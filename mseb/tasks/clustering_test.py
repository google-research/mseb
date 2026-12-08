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

from collections.abc import Iterable

from absl.testing import absltest
from mseb import types
from mseb.evaluators import clustering_evaluator
from mseb.tasks import clustering
import numpy as np


class _DummyMultiLabelClusteringTask(clustering.MultiLabelClusteringTask):

  metadata = types.TaskMetadata(
      name="DummyMultiLabelClustering",
      description="Dummy multi-label clustering task.",
      reference="https://example.com",
      type="Clustering",
      category="audio",
      main_score="SoftVMeasure",
      revision="1.0.0",
      dataset=types.Dataset(
          name="Dummy", path="https://example.com", revision="1.0.0"
      ),
      scores=[
          clustering_evaluator.soft_vmeasure_score(),
          clustering_evaluator.extended_bcubed_f1_score(),
          clustering_evaluator.onmi_score(),
      ],
      eval_splits=["test"],
      eval_langs=["und"],
      domains=["audio"],
      task_subtypes=["clustering"],
  )

  @property
  def sub_tasks(self) -> list[str]:
    return ["sound_event"]

  def multimodal_inputs(self) -> Iterable[types.Sound]:
    return ()

  def examples(
      self, sub_task: str
  ) -> Iterable[clustering_evaluator.MultiLabelClusteringExample]:
    del sub_task
    return [
        clustering_evaluator.MultiLabelClusteringExample("c0", ["a"]),
        clustering_evaluator.MultiLabelClusteringExample("c1", ["b"]),
        clustering_evaluator.MultiLabelClusteringExample("c2", ["a", "b"]),
    ]


def _make_sound_embedding(
    sound_id: str, values: list[float]
) -> types.SoundEmbedding:
  return types.SoundEmbedding(
      embedding=np.array([values], dtype=np.float32),
      timestamps=np.array([[0.0, 1.0]], dtype=np.float32),
      context=types.SoundContextParams(
          id=sound_id, sample_rate=16000, length=16000
      ),
  )


class MultiLabelClusteringTaskTest(absltest.TestCase):

  def test_compute_scores(self):
    task_instance = _DummyMultiLabelClusteringTask()
    embeddings = {
        "c0": _make_sound_embedding("c0", [1.0, 0.0, 0.0]),
        "c1": _make_sound_embedding("c1", [0.0, 1.0, 0.0]),
        "c2": _make_sound_embedding("c2", [0.7, 0.7, 0.0]),
    }
    scores = task_instance.compute_scores(embeddings)
    self.assertIn("sound_event", scores)
    self.assertEqual(
        [s.metric for s in scores["sound_event"]],
        ["SoftVMeasure", "ExtendedBCubedF1", "ONMI"],
    )
    for score in scores["sound_event"]:
      self.assertGreater(score.value, 0.0)
      self.assertLessEqual(score.value, 1.0)

  def test_compute_scores_accepts_text_embeddings(self):
    task_instance = _DummyMultiLabelClusteringTask()
    embeddings = {
        "c0": types.TextEmbedding(
            embedding=np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
            spans=np.array([[0, 2]], dtype=np.int32),  # pyrefly: ignore[bad-argument-type]
            context=types.TextContextParams(id="c0"),
        ),
        "c1": _make_sound_embedding("c1", [0.0, 1.0, 0.0]),
        "c2": _make_sound_embedding("c2", [0.7, 0.7, 0.0]),
    }
    scores = task_instance.compute_scores(embeddings)
    self.assertLen(scores["sound_event"], 3)

  def test_compute_scores_invalid_embedding_raises_type_error(self):
    task_instance = _DummyMultiLabelClusteringTask()
    with self.assertRaises(TypeError):
      task_instance.compute_scores({"c0": "not_an_embedding"})  # type: ignore[dict-item]


if __name__ == "__main__":
  absltest.main()
