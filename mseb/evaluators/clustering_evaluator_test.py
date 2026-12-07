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
from mseb import types
from mseb.evaluators import clustering_evaluator
import numpy as np
import sklearn.metrics


class ClusterKmeansTest(absltest.TestCase):

  def test_is_deterministic(self):
    data = np.random.default_rng(seed=0).normal(size=(100, 8))
    labels = clustering_evaluator.cluster_kmeans(
        data, nlabels=5, batch_size=32
    )
    for _ in range(3):
      np.testing.assert_array_equal(
          clustering_evaluator.cluster_kmeans(data, nlabels=5, batch_size=32),
          labels,
      )


class ClusterSimplexKmeansTest(absltest.TestCase):

  def test_is_deterministic_and_stochastic(self):
    data = np.random.default_rng(seed=0).normal(size=(60, 16))
    memberships = clustering_evaluator.cluster_simplex_kmeans(
        data, nlabels=4, batch_size=32
    )
    self.assertEqual(memberships.shape, (60, 4))
    self.assertTrue(np.all(memberships >= 0.0))
    np.testing.assert_allclose(memberships.sum(axis=1), np.ones(60), atol=1e-6)
    for _ in range(3):
      np.testing.assert_allclose(
          clustering_evaluator.cluster_simplex_kmeans(
              data, nlabels=4, batch_size=32
          ),
          memberships,
          atol=1e-7,
      )

  def test_recovers_hard_and_soft_mixtures(self):
    # Orthogonal basis vectors for 3 clusters plus a 50/50 mixture clip.
    e0 = np.array([1.0, 0.0, 0.0, 0.0])
    e1 = np.array([0.0, 1.0, 0.0, 0.0])
    e2 = np.array([0.0, 0.0, 1.0, 0.0])
    mix_01 = (e0 + e1) / np.sqrt(2.0)
    data = np.vstack([e0, e0, e1, e1, e2, e2, mix_01])
    memberships = clustering_evaluator.cluster_simplex_kmeans(
        data, nlabels=3, batch_size=7
    )
    # Pure clips sit near simplex vertices (max weight > 0.9).
    self.assertTrue(np.all(memberships[:6].max(axis=1) > 0.9))
    # Mixture clip splits mass across two active clusters.
    sorted_mix = np.sort(memberships[6])[::-1]
    self.assertGreater(sorted_mix[0], 0.4)
    self.assertGreater(sorted_mix[1], 0.3)
    self.assertLess(sorted_mix[2], 0.05)

  def test_edge_case_shapes(self):
    empty = np.zeros((0, 4), dtype=np.float64)
    self.assertEqual(
        clustering_evaluator.cluster_simplex_kmeans(empty, nlabels=3).shape,
        (0, 3),
    )
    data = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    self.assertEqual(
        clustering_evaluator.cluster_simplex_kmeans(data, nlabels=0).shape,
        (2, 0),
    )
    np.testing.assert_array_equal(
        clustering_evaluator.cluster_simplex_kmeans(data, nlabels=1),
        np.ones((2, 1), dtype=np.float64),
    )
    clamped = clustering_evaluator.cluster_simplex_kmeans(data, nlabels=5)
    self.assertEqual(clamped.shape, (2, 2))
    np.testing.assert_allclose(clamped.sum(axis=1), np.ones(2), atol=1e-6)

  def test_scale_invariance_with_non_unit_inputs(self):
    # Antipodal clusters plus an orthogonal midpoint with non-unit row scales.
    unit_data = np.array([
        [1.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.0],
        [-1.0, 0.0],
        [-1.0, 0.0],
        [-1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
    ])
    scales = np.array(
        [[10.0], [0.25], [3.0], [50.0], [5.0], [2.0], [0.5], [20.0], [7.0]]
    )
    scaled_memberships = clustering_evaluator.cluster_simplex_kmeans(
        unit_data * scales, nlabels=2, batch_size=9
    )
    unit_memberships = clustering_evaluator.cluster_simplex_kmeans(
        unit_data, nlabels=2, batch_size=9
    )
    np.testing.assert_allclose(scaled_memberships, unit_memberships, atol=1e-6)
    # Orthogonal midpoint between antipodal clusters splits weight across both.
    self.assertGreater(float(np.min(scaled_memberships[8])), 0.3)


class MultiLabelClusteringMetricsTest(absltest.TestCase):

  def test_soft_vmeasure_matches_sklearn_on_hard_labels(self):
    labels_list = [['a'], ['a'], ['b'], ['b'], ['c'], ['c']]
    hard_pred = np.array([0, 0, 1, 2, 2, 1])
    memberships = np.eye(3, dtype=np.float64)[hard_pred]
    expected = sklearn.metrics.v_measure_score(
        ['a', 'a', 'b', 'b', 'c', 'c'], hard_pred
    )
    actual = clustering_evaluator.compute_soft_vmeasure(
        labels_list, memberships
    )
    self.assertAlmostEqual(actual, expected, places=6)

  def test_perfect_overlapping_metrics(self):
    labels_list = [['a'], ['b'], ['a', 'b'], ['c']]
    memberships = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.0, 1.0],
    ])
    self.assertAlmostEqual(
        clustering_evaluator.compute_extended_bcubed_f1(
            labels_list, memberships
        ),
        1.0,
        places=6,
    )
    self.assertAlmostEqual(
        clustering_evaluator.compute_onmi(labels_list, memberships),
        1.0,
        places=6,
    )
    self.assertGreater(
        clustering_evaluator.compute_soft_vmeasure(labels_list, memberships),
        0.65,
    )

  def test_min_weight_controls_active_clusters(self):
    labels_list = [['a'], ['b'], ['a', 'b']]
    memberships = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.5, 0.5],
    ])
    # Default chance floor (0.5) uses strict >, so [0.5, 0.5] activates 1.
    self.assertLess(
        clustering_evaluator.compute_extended_bcubed_f1(
            labels_list, memberships, min_weight=None
        ),
        1.0,
    )
    self.assertAlmostEqual(
        clustering_evaluator.compute_extended_bcubed_f1(
            labels_list, memberships, min_weight=0.25
        ),
        1.0,
        places=6,
    )

  def test_imperfect_overlap_hand_calculation(self):
    # Sample 0: gt={a}, pred={0}; Sample 1: gt={a, b}, pred={0};
    # Sample 2: gt={b}, pred={1}.
    labels_list = [['a'], ['a', 'b'], ['b']]
    memberships = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    # Precision = 1.0; per-sample recalls = [1.0, 0.5, 0.5] -> avg R = 2/3.
    expected_f1 = 2.0 * 1.0 * (2.0 / 3.0) / (1.0 + 2.0 / 3.0)
    self.assertAlmostEqual(
        clustering_evaluator.compute_extended_bcubed_f1(
            labels_list, memberships
        ),
        expected_f1,
        places=6,
    )
    onmi = clustering_evaluator.compute_onmi(labels_list, memberships)
    self.assertGreater(onmi, 0.0)
    self.assertLess(onmi, 1.0)

  def test_non_square_contingency_metrics(self):
    # Rectangular contingency with n_classes (3) > n_clusters (2).
    labels_3x2 = [['a'], ['a'], ['b'], ['b'], ['c'], ['c']]
    hard_pred_2 = np.array([0, 0, 0, 1, 1, 1])
    memberships_2 = np.eye(2, dtype=np.float64)[hard_pred_2]
    expected_3x2 = sklearn.metrics.v_measure_score(
        ['a', 'a', 'b', 'b', 'c', 'c'], hard_pred_2
    )
    self.assertAlmostEqual(
        clustering_evaluator.compute_soft_vmeasure(labels_3x2, memberships_2),
        expected_3x2,
        places=6,
    )

    # Rectangular contingency with n_classes (2) < n_clusters (3) and soft rows.
    labels_2x3 = [['a'], ['a', 'b'], ['b'], ['b']]
    memberships_3 = np.array([
        [1.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.5],
        [0.0, 0.0, 1.0],
    ])
    # Exact joint = [[5/16, 1/16, 0], [1/16, 3/16, 6/16]],
    # class_marg = [3/8, 5/8], cluster_marg = [3/8, 1/4, 3/8].
    h_c = -(3 / 8) * np.log(3 / 8) - (5 / 8) * np.log(5 / 8)
    h_k = -2 * (3 / 8) * np.log(3 / 8) - (1 / 4) * np.log(1 / 4)
    h_c_given_k = (
        -(5 / 16) * np.log(5 / 6)
        - (1 / 16) * np.log(1 / 6)
        - (1 / 16) * np.log(1 / 4)
        - (3 / 16) * np.log(3 / 4)
    )
    h_k_given_c = (
        -(5 / 16) * np.log(5 / 6)
        - (1 / 16) * np.log(1 / 6)
        - (1 / 16) * np.log(1 / 10)
        - (3 / 16) * np.log(3 / 10)
        - (6 / 16) * np.log(6 / 10)
    )
    hom = 1.0 - h_c_given_k / h_c
    comp = 1.0 - h_k_given_c / h_k
    expected_2x3 = float(2.0 * hom * comp / (hom + comp))
    self.assertAlmostEqual(
        clustering_evaluator.compute_soft_vmeasure(labels_2x3, memberships_3),
        expected_2x3,
        places=6,
    )
    self.assertGreater(
        clustering_evaluator.compute_extended_bcubed_f1(
            labels_2x3, memberships_3
        ),
        0.5,
    )
    self.assertGreater(
        clustering_evaluator.compute_onmi(labels_2x3, memberships_3), 0.0
    )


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


class MultiLabelClusteringEvaluatorTest(absltest.TestCase):

  def test_evaluates_multi_label_examples(self):
    embeddings = {
        'c0': _make_sound_embedding('c0', [1.0, 0.0, 0.0, 0.0]),
        'c1': _make_sound_embedding('c1', [0.0, 1.0, 0.0, 0.0]),
        'c2': _make_sound_embedding('c2', [0.7, 0.7, 0.0, 0.0]),
        'c3': _make_sound_embedding('c3', [0.0, 0.0, 1.0, 0.0]),
    }
    examples = [
        clustering_evaluator.MultiLabelClusteringExample('c0', ['a']),
        clustering_evaluator.MultiLabelClusteringExample('c1', ['b']),
        clustering_evaluator.MultiLabelClusteringExample('c2', ['a', 'b']),
        clustering_evaluator.MultiLabelClusteringExample('c3', ['c']),
    ]
    scores = clustering_evaluator.MultiLabelClusteringEvaluator()(
        embeddings, examples
    )
    self.assertEqual(
        [s.metric for s in scores],
        ['SoftVMeasure', 'ExtendedBCubedF1', 'ONMI'],
    )
    for score in scores:
      self.assertGreater(score.value, 0.5)
      self.assertLessEqual(score.value, 1.0)

  def test_empty_examples_returns_zero_scores(self):
    scores = clustering_evaluator.MultiLabelClusteringEvaluator()({}, [])
    self.assertEqual(
        [(s.metric, s.value) for s in scores],
        [('SoftVMeasure', 0.0), ('ExtendedBCubedF1', 0.0), ('ONMI', 0.0)],
    )

  def test_invalid_embedding_type_raises_type_error(self):
    with self.assertRaises(TypeError):
      clustering_evaluator.MultiLabelClusteringEvaluator()(
          {'c0': 'not_an_embedding'},  # type: ignore[dict-item]
          [clustering_evaluator.MultiLabelClusteringExample('c0', ['a'])],
      )


if __name__ == '__main__':
  absltest.main()
