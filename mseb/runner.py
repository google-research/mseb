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

"""Runners for executing encoders and storing embeddings."""

import abc
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent import futures
import itertools
import json
import math
import os
import time
from typing import Any

from absl import flags
from absl import logging
import apache_beam as beam
from apache_beam.utils import shared
from apache_beam.utils import windowed_value
from mseb import beam as mseb_beam
from mseb import encoder as encoder_lib
from mseb import record
from mseb import types
import tqdm



cpu_resource_hints = dict()
tqdm = tqdm.tqdm

Encoder = encoder_lib.MultiModalEncoder


RUNNER_CACHE_BASEPATH = flags.DEFINE_string(
    'runner_cache_basepath',
    None,
    'Base path for the runner cache.',
)


def get_num_shards(num_examples: int, examples_per_shard: int = 25_000) -> int:
  return math.ceil(num_examples / examples_per_shard)


class EncoderRunner(abc.ABC):
  """Interface for running a MultiModalEncoder to get a cache of embeddings.

  Usage:

  # Create a runner, encode task multimodal inputs, and run on the embeddings.
  runner = ...
  cache = runner.run(task.sounds())
  task.compute_scores(cache)
  """

  def __init__(self, encoder: Encoder):
    self._encoder = encoder
    self._task = None

  @property
  def encoder(self) -> Encoder:
    """Returns the encoder used by this runner."""
    return self._encoder

  def set_task(self, task):
    """Sets the current task for the runner and encoder."""
    self._task = task
    if hasattr(self._encoder, 'set_task'):
      self._encoder.set_task(task)

  @abc.abstractmethod
  def run(
      self,
      elements: Iterable[types.MultiModalObject],
      output_name: str = 'embeddings',
      output_path: str | None = None,
      num_examples: int | None = None,
  ) -> types.MultiModalEmbeddingCache:
    """Encode the given multimodal objects and return a cache of embeddings."""

  def encoder_output_type(self) -> type[types.MultiModalEmbedding]:
    """The type of the output of the encoder."""
    return self._encoder.output_type()  # pyrefly: ignore[bad-return]


class DirectRunner(EncoderRunner):
  """Simple runner that encodes locally, stores results in a dict in-memory."""

  embeddings: dict[str, types.MultiModalEmbedding] = {}

  def __init__(
      self,
      batch_size=1,
      num_threads: int = 1,
      output_path: str | None = None,
      **kwargs,
  ):
    super().__init__(**kwargs)
    self._batch_size = batch_size
    self._num_threads = num_threads
    self._output_path = output_path

  def _encode_batch(
      self, batch: Sequence[types.MultiModalObject]
  ) -> Sequence[tuple[str, types.MultiModalEmbedding]]:
    encoded = self._encoder.encode(batch)
    return [  # pyrefly: ignore[bad-return]
        (element.context.id, embedding)
        for element, embedding in zip(batch, encoded)
    ]

  def run(
      self,
      elements: Iterable[types.MultiModalObject],
      output_name: str = 'embeddings',
      output_path: str | None = None,
      num_examples: int | None = None,
  ) -> types.MultiModalEmbeddingCache:
    if num_examples is not None:
      elements = itertools.islice(elements, num_examples)
    output_path = output_path or self._output_path
    if output_path is not None:
      output_prefix = os.path.join(output_path, output_name)
    else:
      output_prefix = None
    if output_prefix is not None:
      try:
        return load_embeddings(output_prefix)
      except (FileNotFoundError, ValueError):
        pass

    embeddings = {}
    self._encoder.setup()
    if self._num_threads > 1:
      with futures.ThreadPoolExecutor(
          max_workers=self._num_threads
      ) as executor:
        for element_id_and_embedding_batch in tqdm(  # pyrefly: ignore[not-callable]
            executor.map(self._encode_batch,
                         itertools.batched(elements, self._batch_size)),
            desc=f'Encoding batches of {self._batch_size} elements',
        ):
          for element_id, embedding in element_id_and_embedding_batch:
            embeddings[element_id] = embedding
    else:
      for batch in tqdm(  # pyrefly: ignore[not-callable]
          itertools.batched(elements, self._batch_size),
          desc=f'Encoding batches of {self._batch_size} elements',
      ):
        encoded = self._encoder.encode(batch)
        for element, embedding in zip(batch, encoded):
          embeddings[element.context.id] = embedding

    if output_prefix is not None:
      save_embeddings(output_prefix, embeddings)

    return embeddings


class EncodeDoFn(beam.DoFn):
  """A DoFn that wraps an Encoder."""

  def __init__(self, encoder: Encoder, batch_size: int = 0):
    self._encoder = encoder
    self._shared_handle = shared.Shared()
    self._batch_size = batch_size
    self._batch = []

  def setup(self):
    self._encoder: Encoder = self._shared_handle.acquire(lambda: self._encoder)
    self._encoder.setup()

  def start_bundle(self) -> None:
    """Resets the batch."""
    self._batch = []

  def process(self, element: types.MultiModalObject):
    self._batch.append(element)
    if len(self._batch) == self._batch_size:
      start_time = time.time()
      embeds = self._encoder.encode(self._batch)
      logging.info(
          'EncodeDoFn: Encoded batch of %d in %.2f seconds',
          len(self._batch),
          time.time() - start_time,
      )
      for embed in embeds:
        beam.metrics.Metrics.counter('EncodeDoFn', 'num_embeddings').inc()
        yield embed
      self._batch = []

  def finish_bundle(self) -> Iterator[windowed_value.WindowedValue]:
    """Writes the remaining batch."""
    if self._batch:
      start_time = time.time()
      embeds = self._encoder.encode(self._batch)
      logging.info(
          'EncodeDoFn: Encoded remaining batch of %d in %.2f seconds',
          len(self._batch),
          time.time() - start_time,
      )
      for embed in embeds:
        beam.metrics.Metrics.counter('EncodeDoFn', 'num_embeddings').inc()
        yield beam.transforms.window.GlobalWindows.windowed_value(embed)
    self._batch = []


def load_embeddings(output_prefix: str) -> types.MultiModalEmbeddingCache:
  """Loads embeddings from Bagz files into a dict."""
  return record.play(output_prefix)  # pyrefly: ignore[bad-return]


def save_embeddings(
    output_prefix: str,
    embeddings: types.MultiModalEmbeddingCache,
    examples_per_shard: int = 25_000,
):
  """Saves embeddings from a dict into Bagz files."""
  num_shards = get_num_shards(
      len(embeddings), examples_per_shard=examples_per_shard
  )
  record.etch(output_prefix, embeddings, num_shards=num_shards)


def parse_resource_hints(
    resource_hints: str | Mapping[Any, Any] | None,
    accelerator: str | None = None,
) -> Mapping[str, Any]:
  """Parses the resource hints."""
  if isinstance(resource_hints, Mapping):
    return resource_hints
  elif isinstance(resource_hints, str):
    # If the resource hints are passed as a json-string, parse them.
    return json.loads(resource_hints)
  else:
    assert resource_hints is None
    return cpu_resource_hints


class BeamRunner(EncoderRunner):
  """Runner that encodes using beam, then loads results into in-memory dict."""

  def __init__(
      self,
      output_path: str,
      runner: beam.runners.PipelineRunner,
      batch_size: int = 1,
      accelerator: str | None = None,
      resource_hints: str | Mapping[Any, Any] | None = None,
      **kwargs,
  ):
    """Initializes the BeamRunner.

    Args:
      output_path: The root directory to write temporary output files to.
      runner: The beam pipeline runner to use.
      batch_size: The batch size to use for encoding.
      accelerator: The accelerator to use for encoding.
      resource_hints: The resource hints to use for encoding. The resource hints
        can be passed as a dictionary or as json-string thereof. If None, the
        default accelerator-specific resource hints will be used.
      **kwargs: Additional keyword arguments for the base class.
    """
    super().__init__(**kwargs)
    self._output_path = output_path
    self._runner = runner
    self._batch_size = batch_size
    self._resource_hints = parse_resource_hints(resource_hints, accelerator)

  def run(
      self,
      elements: Iterable[types.MultiModalObject] | beam.PTransform,
      output_name: str = 'embeddings',
      output_path: str | None = None,
      num_examples: int | None = None,
  ) -> types.MultiModalEmbeddingCache:
    output_path = output_path or self._output_path
    output_prefix = os.path.join(output_path, output_name)
    try:
      logging.info('Loading embeddings from %s', output_prefix)
      return load_embeddings(output_prefix)
    except (FileNotFoundError, ValueError):
      logging.info('No embeddings found at %s', output_prefix)
      pass

    pipeline = beam.Pipeline(runner=self._runner)

    if isinstance(elements, beam.PTransform):
      pcoll = pipeline | elements
      if num_examples is not None:
        pcoll = (
            pcoll
            | beam.combiners.Sample.FixedSizeGlobally(num_examples)
            | beam.FlatMap(lambda x: x)
        )
      num_examples = getattr(elements, 'num_examples', None)
      logging.info(
          'Using Beam PTransform for elements. num_examples=%s', num_examples
      )
    else:
      logging.info('Consuming elements iterable into a list...')
      start_time = time.time()
      last_log_time = start_time
      elements_list = []
      if num_examples is not None:
        elements = itertools.islice(elements, num_examples)
      for element in elements:
        elements_list.append(element)
        current_time = time.time()
        if current_time - last_log_time > 10:
          logging.info('Read %d elements so far...', len(elements_list))
          last_log_time = current_time
      elements = elements_list
      logging.info(
          'Consumed %d elements in %.2f seconds',
          len(elements),
          time.time() - start_time,
      )
      pcoll = pipeline | 'ReadExamples' >> beam.Create(elements, reshuffle=True)
      num_examples = len(elements)

    if num_examples is not None:
      num_shards = get_num_shards(num_examples)
    else:
      num_shards = 10  # Fallback default
      logging.warning(
          'Could not determine num_examples, using default num_shards=%d',
          num_shards,
      )

    _ = (
        pcoll
        | 'ReshuffleElements' >> beam.Reshuffle()
        | 'Encode'
        >> beam.ParDo(
            EncodeDoFn(self._encoder, batch_size=self._batch_size)
        ).with_resource_hints(**self._resource_hints)
        | 'WriteBagz'
        >> mseb_beam.WriteToBagz(
            output_prefix,
            # Explicitly set num_shards to avoid an excessive number of shards,
            # which unnecessarily slows down loading.
            num_shards=num_shards,
        )
    )
    logging.info('Running pipeline')
    pipeline.run().wait_until_finish()
    logging.info('Loading embeddings from %s', output_prefix)
    return load_embeddings(output_prefix)
