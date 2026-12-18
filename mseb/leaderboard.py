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

"""Leaderboard generation.

This module contains functions for running task/encoder pairs and recording
and reporting the results.
"""

import collections
import dataclasses
import json
from typing import Any, AnyStr, Callable, Dict, IO, Iterable, Iterator, List
import mseb
from mseb import runner as runner_lib
from mseb import task as task_lib
from mseb import types
import numpy as np


@dataclasses.dataclass
class LeaderboardResult:
  """Results of a single task evaluation."""

  name: str
  sub_task_name: str  # Update as sub-tasks removed/merged into task metadata.
  task_metadata: types.TaskMetadata
  scores: list[types.Score]
  url: str | None = None  # URL for information about the encoder model.
  base_model: str | None = None  # Base model name for grouping.
  tags: list[str] = dataclasses.field(default_factory=list)
  prompt: str | None = None
  task_specific_data: dict[str, Any] | None = None
  # `mseb.__version__` at generation time; None for results predating this
  # field. Between releases, code carries a dev version (e.g. `0.6.0.dev0`),
  # so a final version such as `0.5.0` means the result came from release code.
  mseb_version: str | None = None

  def to_json(self) -> str:
    """Convert metrics to JSON string."""
    return json.dumps(dataclasses.asdict(self))

  @staticmethod
  def from_json(json_str: str) -> 'LeaderboardResult':
    """Convert metrics from JSON string."""
    data = json.loads(json_str)
    scores = [types.Score(**x) for x in data['scores']]
    task_metadata_dict = data['task_metadata']
    dataset_dict = task_metadata_dict['dataset']
    task_metadata = types.TaskMetadata(
        dataset=types.Dataset(**dataset_dict),
        scores=[types.Score(**x) for x in task_metadata_dict['scores']],
        **{
            k: v
            for k, v in task_metadata_dict.items()
            if k not in ['dataset', 'scores']
        }
    )
    # TODO(mseb-dev): Also restore `prompt` and `task_specific_data` (or read
    # every dataclass field), and cover them in the round-trip test; they are
    # currently dropped, e.g. by scripts/partition_results.py.
    return LeaderboardResult(
        name=data['name'],
        sub_task_name=data['sub_task_name'],
        task_metadata=task_metadata,
        scores=scores,
        url=data.get('url'),
        base_model=data.get('base_model'),
        tags=data.get('tags', []),
        mseb_version=data.get('mseb_version'),
    )


def get_encoding_scores(
    embeddings: types.MultiModalEmbeddingCache,
) -> list[types.Score]:
  """Get scores for encoding statistics."""
  stats = [x.encoding_stats for x in embeddings.values() if x.encoding_stats]
  return [
      types.Score(
          metric='mean_encoding_size_bytes',
          description='Mean encoding size in bytes.',
          value=np.mean([x.embedding_size_bytes for x in stats]),  # pyrefly: ignore[bad-argument-type]
          min=0,
          max=np.inf,
      ),
      types.Score(
          metric='flops',
          description='Flops used to encode.',
          # TODO(mseb-dev): Correct aggregation?
          value=float(stats[0].flops) if stats[0].flops is not None else 0.0,
          min=0,
          max=np.inf,
      ),
  ]


def evaluate_task(
    encoder_name: str,
    task: task_lib.MSEBTask,
    embeddings: types.MultiModalEmbeddingCache,
    runner: runner_lib.EncoderRunner,
    url: str | None = None,
    base_model: str | None = None,
    tags: list[str] | None = None,
) -> list[LeaderboardResult]:
  """Evaluates a task on already-computed embeddings."""
  results = task.compute_scores(embeddings)
  if isinstance(results, tuple):
    scores, task_specific_data = results
  else:
    scores = results
    task_specific_data = None
  encoding_scores = get_encoding_scores(embeddings)

  prompt_str = None
  if hasattr(runner.encoder, 'get_last_used_prompt'):
    used_prompt = runner.encoder.get_last_used_prompt()
    if used_prompt:
      prompt_str = used_prompt.GetPromptTemplate()

  return [
      LeaderboardResult(
          name=encoder_name,
          sub_task_name=sub_task_name,
          task_metadata=task.metadata,
          scores=scores + encoding_scores,
          url=url,
          base_model=base_model,
          tags=tags if tags is not None else [],
          prompt=prompt_str,
          task_specific_data=task_specific_data.get(sub_task_name)
          if task_specific_data
          else None,
          mseb_version=mseb.__version__,
      )
      for sub_task_name, scores in scores.items()
  ]


def run_benchmark(
    encoder_name: str,
    task: task_lib.MSEBTask,
    *,
    runner: runner_lib.EncoderRunner | None = None,
    url: str | None = None,
    base_model: str | None = None,
    tags: list[str] | None = None,
) -> list[LeaderboardResult]:
  """Run a task evaluation.

  When `runner` is omitted, `encoder_name` must be a registered encoder: import
  `mseb.encoders.registration` (or the module registering the encoder) and
  parse `absl.flags` before calling, since encoder parameters may read flags.
  A fresh encoder is loaded on every such call; to reuse a loaded encoder across
  calls (or to configure batching, threading, or caching), pass an explicit
  `runner`.

  Args:
    encoder_name: Encoder name used for the leaderboard results (and, when
      `runner` is omitted, to look up the registered encoder).
    task: Task to evaluate. When `runner` is omitted,
      `task.setup(runner=runner)` is called before encoding; with an explicit
      `runner`, the caller is responsible for setting up the task.
    runner: Runner used to encode inputs. When omitted, loads the registered
      encoder for `encoder_name` into a default `runner.DirectRunner` and fills
      `url`, `base_model`, and `tags` from its `EncoderMetadata` when they are
      left as `None`. Metadata is not auto-populated for an explicit `runner`.
    url: Optional encoder info URL.
    base_model: Optional base model name.
    tags: Optional tag list.

  Returns:
    List of `LeaderboardResult` entries for the evaluated sub-tasks.
  """
  if runner is None:
    # Imported lazily so that `LeaderboardResult` consumers do not register
    # encoder-specific flags.
    from mseb.encoders import encoder_registry  # pylint: disable=g-import-not-at-top

    metadata = encoder_registry.get_encoder_metadata(encoder_name)
    runner = runner_lib.DirectRunner(encoder=metadata.load())
    if url is None:
      url = metadata.url
    if base_model is None:
      base_model = metadata.base_model
    if tags is None:
      tags = list(metadata.tags)
    task.setup(runner=runner)
  runner.set_task(task)
  if isinstance(runner, runner_lib.BeamRunner):
    embeddings = runner.run(task.multimodal_inputs_beam())
  else:
    embeddings = runner.run(task.multimodal_inputs())
  return evaluate_task(
      encoder_name=encoder_name,
      task=task,
      embeddings=embeddings,
      runner=runner,
      url=url,
      base_model=base_model,
      tags=tags,
  )


@dataclasses.dataclass
class FlattenedLeaderboardResult:
  """Flattened leaderboard result for analysis."""

  name: str
  task_name: str
  task_type: str
  task_subtypes: list[str]
  task_languages: list[str]
  main_score_metric: str
  main_score_value: float
  metric: str
  metric_value: float
  metric_description: str
  metric_min: int | float
  metric_max: int | float
  metric_std: float | None
  dataset_name: str
  sub_task_name: str
  url: str | None = None
  documentation_file: str | None = None
  dataset_documentation_file: str | None = None
  base_model: str | None = None
  tags: list[str] = dataclasses.field(default_factory=list)


def flatten_leaderboard_results(
    results: Iterator[str],
) -> List[FlattenedLeaderboardResult]:
  """Parses and flattens leaderboard results for analysis.

  Args:
    results: An iterator of JSON strings, each representing a LeaderboardResult.

  Returns:
    A list of FlattenedLeaderboardResult objects.
  """
  flattened_results = []
  for result_json in results:
    result = LeaderboardResult.from_json(result_json)
    task_metadata = result.task_metadata
    main_score_metric = task_metadata.main_score
    main_score_value = None
    for score in result.scores:
      if score.metric == main_score_metric:
        main_score_value = score.value
        break

    for score in result.scores:
      flattened_results.append(
          FlattenedLeaderboardResult(
              name=result.name,
              task_name=f'{task_metadata.name}/{result.sub_task_name}',
              task_type=task_metadata.type,
              task_subtypes=task_metadata.task_subtypes,
              task_languages=task_metadata.eval_langs,
              main_score_metric=main_score_metric,
              main_score_value=main_score_value,  # pyrefly: ignore[bad-argument-type]
              metric=score.metric,
              metric_value=score.value,
              metric_description=score.description,
              metric_min=score.min,
              metric_max=score.max,
              metric_std=score.std,
              dataset_name=task_metadata.dataset.name,  # pyrefly: ignore[bad-argument-type]
              sub_task_name=result.sub_task_name,
              url=result.url,
              documentation_file=task_metadata.documentation_file,
              dataset_documentation_file=task_metadata.dataset_documentation_file,
              base_model=result.base_model,
              tags=result.tags,
          )
      )
  return flattened_results


def partition_leaderboard_results(
    results: Iterator[str],
    naming_fn: Callable[[LeaderboardResult], str],
) -> Dict[str, List[LeaderboardResult]]:
  """Partitions leaderboard results based on a naming function.

  Args:
    results: An iterator of JSON strings, each representing a LeaderboardResult.
    naming_fn: A function that takes a LeaderboardResult and returns a string
      key.

  Returns:
    A dictionary mapping keys from naming_fn to lists of LeaderboardResult
    objects.
  """
  partitions = collections.defaultdict(list)
  for result_json in results:
    result = LeaderboardResult.from_json(result_json)
    key = naming_fn(result)
    partitions[key].append(result)
  return partitions


def write_dataclasses_to_jsonl(
    results: Iterable[Any],
    f: IO[AnyStr],
) -> None:
  """Writes an iterable of dataclass objects to a file as JSONL.

  Args:
    results: An iterable of dataclass objects.
    f: An open file object to write to.
  """
  for result in results:
    json.dump(dataclasses.asdict(result), f)  # pyrefly: ignore[bad-argument-type]
    f.write('\n')  # pyrefly: ignore[no-matching-overload]
