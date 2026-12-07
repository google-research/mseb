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

"""Clustering evaluator."""

from collections.abc import Iterable, Sequence
import dataclasses

from mseb import types
import numpy as np
import sklearn
import sklearn.cluster
import sklearn.metrics


def cluster_kmeans(
    data: np.ndarray, nlabels: int, batch_size: int
) -> np.ndarray:
  # Fixed seed, so that the scores are reproducible.
  model = sklearn.cluster.MiniBatchKMeans(
      n_clusters=nlabels, batch_size=batch_size, n_init='auto', random_state=0
  )
  model.fit(data)
  return model.labels_


def vmeasure_score(value: float = 0.0) -> types.Score:
  return types.Score(
      metric='VMeasure',
      description=(
          'V-measure clustering metric: Normalised mutal information'
          ' against a set of labels.'
      ),
      value=value,
      min=0,
      max=1,
  )


def soft_vmeasure_score(value: float = 0.0) -> types.Score:
  """Returns a `Score` proto for Soft V-measure."""
  return types.Score(
      metric='SoftVMeasure',
      description=(
          'Soft V-measure clustering metric over continuous cluster'
          ' memberships and normalized multi-label ground truth.'
      ),
      value=value,
      min=0,
      max=1,
  )


def extended_bcubed_f1_score(value: float = 0.0) -> types.Score:
  """Returns a `Score` proto for Extended B-Cubed F1."""
  return types.Score(
      metric='ExtendedBCubedF1',
      description=(
          'Extended B-Cubed F1 metric for overlapping multi-label clustering.'
      ),
      value=value,
      min=0,
      max=1,
  )


def onmi_score(value: float = 0.0) -> types.Score:
  """Returns a `Score` proto for Overlapping Normalized Mutual Information."""
  return types.Score(
      metric='ONMI',
      description=(
          'Overlapping Normalized Mutual Information (McDaid et al., 2011)'
          ' across active cluster covers.'
      ),
      value=value,
      min=0,
      max=1,
  )


def _l2_normalize_rows(array: np.ndarray) -> np.ndarray:
  norms = np.linalg.norm(array, axis=1, keepdims=True)
  return array / np.maximum(norms, 1e-12)


def _project_onto_simplex(values: np.ndarray) -> np.ndarray:
  """Projects each row of `values` onto the probability simplex."""
  sorted_vals = np.sort(values, axis=1)[:, ::-1]
  cumsum_vals = np.cumsum(sorted_vals, axis=1) - 1.0
  indices = np.arange(1, values.shape[1] + 1)
  cond = sorted_vals - cumsum_vals / indices > 0
  rho = np.maximum(cond.sum(axis=1), 1)
  theta = cumsum_vals[np.arange(values.shape[0]), rho - 1] / rho
  return np.maximum(values - theta[:, None], 0.0)


def cluster_simplex_kmeans(
    data: np.ndarray,
    nlabels: int,
    batch_size: int = 32,
    max_iter: int = 200,
) -> np.ndarray:
  """Clusters embeddings via Simplex / Convex-Hull Soft K-Means.

  Fits L2-normalized centroids with deterministic MiniBatchKMeans and projects
  each L2-normalized sample onto the convex hull of those centroids over the
  probability simplex.

  Args:
    data: Input embedding matrix of shape `(n_samples, n_dims)`.
    nlabels: Number of clusters `K`.
    batch_size: Mini-batch size for `MiniBatchKMeans`.
    max_iter: Maximum number of FISTA iterations for simplex projection.

  Returns:
    Row-stochastic membership matrix of shape
    `(n_samples, min(max(nlabels, 0), n_samples))` (or `(0, max(nlabels, 0))`
    when `n_samples == 0`) with entries in `[0, 1]` and row sums equal to `1.0`.
  """
  n_samples = data.shape[0]
  if nlabels <= 0:
    return np.zeros((n_samples, 0), dtype=np.float64)
  if n_samples == 0:
    return np.zeros((0, nlabels), dtype=np.float64)
  n_clusters = min(nlabels, n_samples)
  if n_clusters == 1:
    return np.ones((n_samples, 1), dtype=np.float64)

  unit_data = _l2_normalize_rows(np.asarray(data, dtype=np.float64))
  model = sklearn.cluster.MiniBatchKMeans(
      n_clusters=n_clusters,
      batch_size=batch_size,
      n_init='auto',
      random_state=0,
  )
  model.fit(unit_data)
  centroids = _l2_normalize_rows(
      np.asarray(model.cluster_centers_, dtype=np.float64)
  )

  gram = centroids @ centroids.T
  linear_term = unit_data @ centroids.T
  lipschitz = max(float(np.linalg.norm(gram, ord=2)), 1e-12)

  memberships = _project_onto_simplex(linear_term)
  y = memberships.copy()
  momentum_t = 1.0
  for _ in range(max_iter):
    grad = y @ gram - linear_term
    next_memberships = _project_onto_simplex(y - grad / lipschitz)
    if np.max(np.abs(next_memberships - memberships)) < 1e-6:
      memberships = next_memberships
      break
    next_t = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * momentum_t * momentum_t))
    y = next_memberships + ((momentum_t - 1.0) / next_t) * (
        next_memberships - memberships
    )
    memberships = next_memberships
    momentum_t = next_t

  row_sums = np.maximum(memberships.sum(axis=1, keepdims=True), 1e-12)
  return memberships / row_sums


def _build_ground_truth_matrix(
    labels_list: Sequence[Sequence[str]],
) -> np.ndarray:
  """Builds a binary `(n_samples, n_classes)` matrix of ground-truth labels."""
  vocab: dict[str, int] = {}
  for labels in labels_list:
    for label in labels:
      if label not in vocab:
        vocab[label] = len(vocab)
  matrix = np.zeros((len(labels_list), len(vocab)), dtype=np.float64)
  for row_idx, labels in enumerate(labels_list):
    for label in labels:
      matrix[row_idx, vocab[label]] = 1.0
  return matrix


def _active_cluster_matrix(
    memberships: np.ndarray, min_weight: float | None = None
) -> np.ndarray:
  """Extracts binary active cluster indicators via `memberships > threshold`.

  When `min_weight` is `None`, uses the chance floor `1.0 / n_clusters`. Because
  activation uses strict `>`, a 2-cluster `[0.5, 0.5]` row falls back to
  `argmax` and activates a single cluster unless an explicit `min_weight < 0.5`
  is given.

  Args:
    memberships: Row-stochastic membership matrix `(n_samples, n_clusters)`.
    min_weight: Activation threshold; defaults to `1.0 / n_clusters`.

  Returns:
    Binary matrix of shape `(n_samples, n_clusters)` with at least one active
    cluster per non-empty row.
  """
  n_samples, n_clusters = memberships.shape
  if n_samples == 0 or n_clusters == 0:
    return np.zeros((n_samples, n_clusters), dtype=np.float64)
  threshold = (1.0 / n_clusters) if min_weight is None else min_weight
  active = (memberships > threshold).astype(np.float64)
  empty_rows = active.sum(axis=1) == 0
  if np.any(empty_rows):
    best_cols = np.argmax(memberships[empty_rows], axis=1)
    active[empty_rows, best_cols] = 1.0
  return active


def _entropy_from_probs(probs: np.ndarray) -> float:
  positive = probs[probs > 0]
  return float(-np.sum(positive * np.log(positive)))


def compute_soft_vmeasure(
    labels_list: Sequence[Sequence[str]], memberships: np.ndarray
) -> float:
  """Computes threshold-free Soft V-Measure over continuous memberships.

  Args:
    labels_list: Ground-truth label sequences, one per sample.
    memberships: Row-stochastic cluster membership matrix of shape `(n_samples,
      n_clusters)`.

  Returns:
    Soft V-Measure in `[0.0, 1.0]`, or `0.0` for empty inputs.
  """
  if not labels_list:
    return 0.0
  gt_binary = _build_ground_truth_matrix(labels_list)
  gt_sums = np.maximum(gt_binary.sum(axis=1, keepdims=True), 1e-12)
  gt_dist = gt_binary / gt_sums

  contingency = gt_dist.T @ memberships
  total = float(np.sum(contingency))
  if total <= 0.0:
    return 0.0
  joint = contingency / total
  class_marg = joint.sum(axis=1)
  cluster_marg = joint.sum(axis=0)

  h_c = _entropy_from_probs(class_marg)
  h_k = _entropy_from_probs(cluster_marg)

  nz_c_given_k = joint > 0
  cond_c_k = np.zeros_like(joint)
  cond_c_k[nz_c_given_k] = (
      joint[nz_c_given_k]
      / np.broadcast_to(cluster_marg, joint.shape)[nz_c_given_k]
  )
  h_c_given_k = float(
      -np.sum(joint[nz_c_given_k] * np.log(cond_c_k[nz_c_given_k]))
  )

  cond_k_c = np.zeros_like(joint)
  cond_k_c[nz_c_given_k] = (
      joint[nz_c_given_k]
      / np.broadcast_to(class_marg[:, None], joint.shape)[nz_c_given_k]
  )
  h_k_given_c = float(
      -np.sum(joint[nz_c_given_k] * np.log(cond_k_c[nz_c_given_k]))
  )

  homogeneity = 1.0 if h_c == 0.0 else max(0.0, 1.0 - h_c_given_k / h_c)
  completeness = 1.0 if h_k == 0.0 else max(0.0, 1.0 - h_k_given_c / h_k)
  if homogeneity + completeness == 0.0:
    return 0.0
  return 2.0 * homogeneity * completeness / (homogeneity + completeness)


def compute_extended_bcubed_f1(
    labels_list: Sequence[Sequence[str]],
    memberships: np.ndarray,
    min_weight: float | None = None,
) -> float:
  """Computes Extended B-Cubed F1 (Amigo et al., 2009) on active clusters.

  Args:
    labels_list: Ground-truth label sequences, one per sample.
    memberships: Row-stochastic cluster membership matrix of shape `(n_samples,
      n_clusters)`.
    min_weight: Minimum membership weight for a cluster to be marked active
      (`memberships > min_weight`). Defaults to `1.0 / n_clusters` (chance
      floor) when `None`.

  Returns:
    Extended B-Cubed F1 score in `[0.0, 1.0]`, or `0.0` for empty inputs.
  """
  n_samples = len(labels_list)
  if n_samples == 0:
    return 0.0
  gt_binary = _build_ground_truth_matrix(labels_list)
  pred_binary = _active_cluster_matrix(memberships, min_weight=min_weight)

  precision_sum = 0.0
  recall_sum = 0.0
  chunk_size = 512
  for start in range(0, n_samples, chunk_size):
    end = min(start + chunk_size, n_samples)
    gt_shared = gt_binary[start:end] @ gt_binary.T
    pred_shared = pred_binary[start:end] @ pred_binary.T
    min_shared = np.minimum(gt_shared, pred_shared)

    pred_mask = pred_shared > 0
    pred_denom = np.where(pred_mask, pred_shared, 1.0)
    pred_counts = np.maximum(pred_mask.sum(axis=1), 1)
    precision_sum += float(
        np.sum(
            np.where(pred_mask, min_shared / pred_denom, 0.0).sum(axis=1)
            / pred_counts
        )
    )

    gt_mask = gt_shared > 0
    gt_denom = np.where(gt_mask, gt_shared, 1.0)
    gt_counts = np.maximum(gt_mask.sum(axis=1), 1)
    recall_sum += float(
        np.sum(
            np.where(gt_mask, min_shared / gt_denom, 0.0).sum(axis=1)
            / gt_counts
        )
    )

  precision = precision_sum / n_samples
  recall = recall_sum / n_samples
  if precision + recall == 0.0:
    return 0.0
  return 2.0 * precision * recall / (precision + recall)


def _binary_entropy(probs: np.ndarray) -> np.ndarray:
  probs_clipped = np.clip(probs, 0.0, 1.0)
  out = np.zeros_like(probs_clipped, dtype=np.float64)
  mask = probs_clipped > 0
  out[mask] = -probs_clipped[mask] * np.log(probs_clipped[mask])
  return out


def _conditional_cover_entropy(
    target_covers: np.ndarray, given_covers: np.ndarray
) -> tuple[float, float]:
  """Computes `(H(target), H(target | given))` per McDaid et al. (2011)."""
  n_samples = target_covers.shape[0]
  if n_samples == 0 or target_covers.shape[1] == 0:
    return 0.0, 0.0
  p_t1 = target_covers.mean(axis=0)
  h_t = _binary_entropy(p_t1) + _binary_entropy(1.0 - p_t1)
  total_h_t = float(np.sum(h_t))
  if given_covers.shape[1] == 0:
    return total_h_t, total_h_t

  n11 = target_covers.T @ given_covers
  n1 = target_covers.sum(axis=0)[:, None]
  m1 = given_covers.sum(axis=0)[None, :]
  n10 = n1 - n11
  n01 = m1 - n11
  n00 = n_samples - n11 - n10 - n01

  h11 = _binary_entropy(n11 / n_samples)
  h00 = _binary_entropy(n00 / n_samples)
  h10 = _binary_entropy(n10 / n_samples)
  h01 = _binary_entropy(n01 / n_samples)

  p_g1 = m1 / n_samples
  h_g = _binary_entropy(p_g1) + _binary_entropy(1.0 - p_g1)
  h_t_given_g = (h11 + h00 + h10 + h01) - h_g

  valid = (h11 + h00) >= (h10 + h01)
  h_t_broadcast = np.broadcast_to(h_t[:, None], h_t_given_g.shape)
  constrained = np.where(valid, np.maximum(h_t_given_g, 0.0), h_t_broadcast)
  return total_h_t, float(np.sum(np.min(constrained, axis=1)))


def compute_onmi(
    labels_list: Sequence[Sequence[str]],
    memberships: np.ndarray,
    min_weight: float | None = None,
) -> float:
  """Computes ONMI_max (McDaid et al., 2011) on active cluster covers.

  Args:
    labels_list: Ground-truth label sequences, one per sample.
    memberships: Row-stochastic cluster membership matrix of shape `(n_samples,
      n_clusters)`.
    min_weight: Minimum membership weight for a cluster to be marked active
      (`memberships > min_weight`). Defaults to `1.0 / n_clusters` (chance
      floor) when `None`.

  Returns:
    ONMI_max score in `[0.0, 1.0]`, or `0.0` for empty or degenerate inputs.
  """
  if not labels_list:
    return 0.0
  gt_binary = _build_ground_truth_matrix(labels_list)
  pred_binary = _active_cluster_matrix(memberships, min_weight=min_weight)
  pred_nonempty = pred_binary[:, pred_binary.sum(axis=0) > 0]
  gt_nonempty = gt_binary[:, gt_binary.sum(axis=0) > 0]

  h_x, h_x_given_y = _conditional_cover_entropy(gt_nonempty, pred_nonempty)
  h_y, h_y_given_x = _conditional_cover_entropy(pred_nonempty, gt_nonempty)
  denom = max(h_x, h_y)
  if denom <= 0.0:
    return 0.0
  mi = 0.5 * ((h_x - h_x_given_y) + (h_y - h_y_given_x))
  return float(np.clip(mi / denom, 0.0, 1.0))


@dataclasses.dataclass
class ClusteringExample:
  sound_id: str
  label: str


@dataclasses.dataclass
class MultiLabelClusteringExample:
  """A ground-truth example for a multi-label clustering task.

  Attributes:
    sound_id: Unique identifier of the audio clip.
    labels: Unpropagated ground-truth labels assigned to the clip.
  """

  sound_id: str
  labels: Sequence[str]


class ClusteringEvaluator:
  """Evaluator for KMeans clustering."""

  def __call__(
      self,
      embeddings: types.MultiModalEmbeddingCache,
      examples: Iterable[ClusteringExample],
  ) -> list[types.Score]:
    embedded = []
    labels = []
    for ex in examples:
      embedding = embeddings[ex.sound_id]
      assert hasattr(embedding, 'embedding')
      embedded.append(embedding.embedding)
      labels.append(ex.label)
    data = np.vstack(embedded)
    clusters = cluster_kmeans(data, nlabels=len(set(labels)), batch_size=32)
    v_measure = sklearn.metrics.v_measure_score(
        labels_true=labels, labels_pred=clusters
    )
    return [vmeasure_score(v_measure)]


class MultiLabelClusteringEvaluator:
  """Evaluator for multi-label clustering using Simplex Soft K-Means."""

  def __call__(
      self,
      embeddings: types.MultiModalEmbeddingCache,
      examples: Iterable[MultiLabelClusteringExample],
  ) -> list[types.Score]:
    """Clusters embeddings with Simplex Soft K-Means and computes metrics.

    Args:
      embeddings: Mapping from `sound_id` to `SoundEmbedding` or
        `TextEmbedding`.
      examples: Ground-truth multi-label clustering examples.

    Returns:
      List of `SoftVMeasure`, `ExtendedBCubedF1`, and `ONMI` `Score`s.

    Raises:
      TypeError: If an embedding is not a `SoundEmbedding` or `TextEmbedding`.
    """
    embedded = []
    labels_list: list[Sequence[str]] = []
    unique_labels: set[str] = set()
    for ex in examples:
      embedding = embeddings[ex.sound_id]
      if not isinstance(embedding, (types.SoundEmbedding, types.TextEmbedding)):
        raise TypeError(
            f'Expected SoundEmbedding or TextEmbedding, got {type(embedding)}.'
        )
      embedded.append(embedding.embedding)
      labels_list.append(ex.labels)
      unique_labels.update(ex.labels)

    if not embedded:
      return [
          soft_vmeasure_score(0.0),
          extended_bcubed_f1_score(0.0),
          onmi_score(0.0),
      ]

    data = np.vstack(embedded)
    memberships = cluster_simplex_kmeans(
        data, nlabels=len(unique_labels), batch_size=32
    )
    return [
        soft_vmeasure_score(compute_soft_vmeasure(labels_list, memberships)),
        extended_bcubed_f1_score(
            compute_extended_bcubed_f1(labels_list, memberships)
        ),
        onmi_score(compute_onmi(labels_list, memberships)),
    ]
