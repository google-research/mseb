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

"""MSEB types."""

import abc
import dataclasses
import json
import logging
from typing import Any, Mapping, Optional, Sequence

import jaxtyping
import numpy as np

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class DatasetMetadata:
  """Structured high-level information about a dataset."""

  name: str
  description: str
  homepage: str
  version: str
  license: str
  mseb_tasks: list[str]
  citation: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class EncodingStats:
  """Information about how an embedding was encoded."""

  input_size_bytes: int  # Size of the input in bytes.
  embedding_size_bytes: int  # Size of the embedding in bytes.
  flops: Optional[int] = None  # Number of floating point operations.

  @property
  def compression_ratio(self) -> float:
    """Ratio of output embedding size to features input size."""
    return self.embedding_size_bytes / self.input_size_bytes


@dataclasses.dataclass
class TextContextParams:
  """Parameters for a text example."""

  id: str  # Identifier for the text example unique within the dataset.
  title: Optional[str] = None
  context: Optional[str] = None
  text: Optional[str] = None
  debug_text: Optional[str] = None  # Text for debugging purposes.
  task_name: Optional[str] = None
  prompt: Optional[Any] = None
  # Natural language name, e.g. English.
  language_name: Optional[str] = None


@dataclasses.dataclass
class Text:
  """A dataclass for a text."""

  text: str
  context: TextContextParams

  @property
  def size_bytes(self) -> int:
    """Returns the size of the text in bytes."""
    return len(self.text.encode("utf-8"))


@dataclasses.dataclass
class SoundContextParams:
  """Parameters for a sound example."""

  id: str  # Identifier for the sound example unique within the dataset.
  sample_rate: int
  length: int

  # BCP-47 like language tag, with underscores instead of hypens, e.g. en_us.
  language: Optional[str] = None  # BCP-47 like language tag, with underscores.
  # Natural language name, e.g. English.
  language_name: Optional[str] = None
  speaker_id: Optional[str] = None
  speaker_age: Optional[int] = None
  speaker_gender: Optional[int] = None
  text: Optional[str] = None
  # The starting second of the relevant waveform segment.
  # Defaults to 0, representing the beginning of the waveform array.
  waveform_start_second: float = 0.0
  # The exclusive ending second for the segment. The
  # slice of sound segment is `[start:end]`. Defaults to the
  # maximum float32 value to signify "to the end of the waveform."
  waveform_end_second: float = np.finfo(np.float32).max  # pyrefly: ignore[bad-assignment]
  debug_text: Optional[str] = None  # Text for debugging purposes.
  task_name: Optional[str] = None
  prompt: Optional[Any] = None


@dataclasses.dataclass
class SoundEmbeddingCollection:
  """A container for multiple representations of the same sound.

  This allows an encoder to return a 'bundle' of embeddings (e.g.,
  continuous bottleneck latents + discrete codebook indices) in a single pass.
  """

  # A mapping of head names to their respective embedding objects.
  # e.g., {"latents": SoundEmbedding(...), "codes": TextPrediction(...)}
  embeddings: Mapping[str, "MultiModalEmbedding"]
  context: SoundContextParams
  encoding_stats: Optional[EncodingStats] = None

  @property
  def size_bytes(self) -> int:
    """Returns the total size of all bundled embeddings in bytes."""
    return sum(e.size_bytes for e in self.embeddings.values())


@dataclasses.dataclass
class Sound:
  """A sound with context."""

  waveform: (
      jaxtyping.Float[jaxtyping.Array, "T"]
      | jaxtyping.Int[jaxtyping.Array, "T"]
  )
  context: SoundContextParams

  @property
  def size_bytes(self) -> int:
    """Returns the size of the waveform in bytes."""
    return self.waveform.size * self.waveform.dtype.itemsize


@dataclasses.dataclass
class ImageContextParams:
  """Parameters for an image example."""

  id: str  # Identifier for the image example unique within the dataset.
  height: int
  width: int
  channels: int

  text: Optional[str] = None
  debug_text: Optional[str] = None  # Text for debugging purposes.


@dataclasses.dataclass
class Image:
  """An image with context."""

  image: (
      jaxtyping.Float[jaxtyping.Array, "H W C"]
      | jaxtyping.Int[jaxtyping.Array, "H W C"]
  )
  context: ImageContextParams

  @property
  def size_bytes(self) -> int:
    """Returns the size of the image in bytes."""
    return self.image.size * self.image.dtype.itemsize


@dataclasses.dataclass
class SoundEmbedding:
  """A sound embedding with context."""

  # N embeddings, where the embeddings are either all float vectors or strings.
  embedding: (
      jaxtyping.Float[jaxtyping.Array, "N D"]
      | jaxtyping.Shaped[np.ndarray, "N"]
  )
  # Each row is a timestamp, i.e., a [start, end] pair indicating a segment
  # where start and end are in seconds.
  # There are two common cases for the relation between embeddings (n) and
  # timestamps (m):
  #    - Frame-Aligned (m == n): The i-th timestamp corresponds directly to the
  #      i-th embedding vector.
  #    - Utterance-Level (m == 1): A single timestamp pair represents the start
  #      and end of the entire audio segment from which the embeddings were
  #      extracted.
  timestamps: (
      jaxtyping.Float[jaxtyping.Array, "M 2"]
      | jaxtyping.Float[np.ndarray, "M 2"]
  )
  context: SoundContextParams
  encoding_stats: Optional[EncodingStats] = None
  # Optional field for scores associated with each embedding vector. This can
  # serve as confidence score, or saliency score, or any other score relevant
  # for each task.
  scores: Optional[jaxtyping.Float[jaxtyping.Array, "N"]] = None
  # Optional field for streaming stats when the embedding is generated by a
  # streaming model.
  streaming_stats: Optional["StreamingStats"] = None

  @property
  def size_bytes(self) -> int:
    """Returns the size of the embedding in bytes."""
    return self.embedding.size * self.embedding.dtype.itemsize


@dataclasses.dataclass
class TextEmbedding:
  """A dataclass for text embeddings."""

  # N embeddings, where the embeddings are either all float vectors or strings.
  embedding: (
      jaxtyping.Float[jaxtyping.Array, "N D"]
      | jaxtyping.Shaped[np.ndarray, "N"]
  )
  # Each row is a span, i.e., a tuple of the start (inclusive) and end
  # (exclusive) index of the span in the text (in characters).
  # There are two common cases for the relation between embeddings (n) and
  # spans (m):
  #    - Character-Aligned (m == n): The i-th span corresponds directly to the
  #      i-th embedding vector.
  #    - Text-Level (m == 1): A single span pair represents the start and end of
  #      the entire text segment from which the embeddings were extracted.
  spans: jaxtyping.Int[jaxtyping.Array, "M 2"]
  context: TextContextParams
  encoding_stats: Optional[EncodingStats] = None

  @property
  def size_bytes(self) -> int:
    """Returns the size of the embedding in bytes."""
    return self.embedding.size * self.embedding.dtype.itemsize


@dataclasses.dataclass
class ImageEmbedding:
  """An image embedding with context."""

  # N embeddings, where the embeddings are either all float vectors or strings.
  embedding: (
      jaxtyping.Float[jaxtyping.Array, "N D"]
      | jaxtyping.Shaped[np.ndarray, "N"]
  )
  # Each row corresponds to a patch in the image, represented as a
  # [height_start, height_end, width_start, width_end] tuple.
  # There are two common cases for the relation between embeddings (n) and
  # patch indices (m):
  #    - Patch-Aligned (m == number of patches): The i-th patch index tuple
  #      corresponds directly to the i-th embedding vector.
  #    - Image-Level (m == 1): A single patch represents the entire image from
  #      which the embeddings were extracted.
  patch_indices: jaxtyping.Int[jaxtyping.Array, "M 4"]
  context: ImageContextParams
  encoding_stats: Optional[EncodingStats] = None
  # Optional field for scores associated with each embedding vector. This can
  # serve as confidence score, or saliency score, or any other score relevant
  # for each task.
  scores: Optional[jaxtyping.Float[jaxtyping.Array, "N"]] = None

  @property
  def size_bytes(self) -> int:
    """Returns the size of the embedding in bytes."""
    return self.embedding.size * self.embedding.dtype.itemsize


@dataclasses.dataclass
class PredictionContextParams:
  """Parameters for a reasoning example."""

  id: str  # Identifier for the task example unique within the dataset.
  debug_text: Optional[str] = None  # Text for debugging purposes.
  task_name: Optional[str] = None
  prompt: Optional[Any] = None


@dataclasses.dataclass
class TextPrediction:
  """A dataclass for textual predictions."""

  prediction: str
  context: PredictionContextParams
  encoding_stats: Optional[EncodingStats] = None
  streaming_stats: Optional["StreamingStats"] = None

  @property
  def size_bytes(self) -> int:
    """Returns the size of the answer in bytes."""
    return len(self.prediction.encode("utf-8"))


LLM_INVALID_ANSWER_STR = ""
LLM_NO_RESPONSE_STR = "NO_RESPONSE"


class ListPrediction(abc.ABC):
  """A class to represent a valid or invalid list prediction."""

  NO_RESPONSE_STR = LLM_NO_RESPONSE_STR
  INVALID_ANSWER_STR = LLM_INVALID_ANSWER_STR

  @abc.abstractmethod
  def to_json(self) -> str:
    """Returns the string/JSON representation of the prediction."""
    raise NotImplementedError()

  @staticmethod
  def from_json(serialized: str) -> "ListPrediction":
    if serialized == ListPrediction.NO_RESPONSE_STR:
      return NoResponseListPrediction()
    elif serialized == ListPrediction.INVALID_ANSWER_STR:
      return InvalidAnswerListPrediction()
    else:
      return ValidListPrediction(json.loads(serialized))


class ValidListPrediction(ListPrediction):
  """A class to represent a valid list prediction."""

  def __init__(self, items: Sequence[Mapping[str, Any]]):
    """Initializes a valid list prediction.

    Args:
      items: The items to be returned as the prediction. Each item is a mapping
        that must contain an 'id' key and optionally 'score' and 'text' keys.
    """
    super().__init__()
    self.items = items

  def to_json(self) -> str:
    return json.dumps(self.items, ensure_ascii=False)

  def normalize(self, *, k: int | None = None):
    """Normalizes the prediction.

    This function sorts the items in the prediction by score in descending
    order, and truncates the sequence to the top k items if k is provided. If
    duplicate document IDs are present, only the last occurrence is kept.

    Args:
      k: The number of top items to return after sorting. If None, all items are
        kept.
    """

    items = {x["id"]: x for x in self.items}
    if len(items) < len(self.items):
      logger.warning(
          "Duplicate doc ids found in predictions: %s",
          self.items,
      )
    if all("score" in x for x in items.values()):
      items = sorted(items.values(), key=lambda x: x["score"], reverse=True)
    else:
      items = list(items.values())
    if k is not None:
      items = items[:k]
    self.items = items

  def merge(self, other: "ValidListPrediction", *, k: int | None = None):
    """Merges the other prediction with the current one.

    Args:
      other: The other (partial) prediction.
      k: The number of top items to return after merging. If None, all merged
        items are returned.
    """

    items = [item for item in self.items]
    for item in other.items:
      items.append(item)
    self.items = items
    self.normalize(k=k)


class InvalidAnswerListPrediction(ListPrediction):

  def to_json(self) -> str:
    return ListPrediction.INVALID_ANSWER_STR


class NoResponseListPrediction(ListPrediction):

  def to_json(self) -> str:
    return ListPrediction.NO_RESPONSE_STR


@dataclasses.dataclass
class TextWithTitleAndContext(Text):
  """A text with title and context."""

  title_text: str | None = None
  context_text: str | None = None


@dataclasses.dataclass
class SoundWithTitleAndContext(Sound):
  """A sound with title and context."""

  title_text: str | None = None
  context_text: str | None = None

  @property
  def size_bytes(self) -> int:
    """Returns the size of the waveform in bytes."""
    return self.waveform.size * self.waveform.dtype.itemsize


@dataclasses.dataclass
class SoundEmbeddingWithTitleAndContext(SoundEmbedding):
  """A sound embedding with title and context."""

  title_text: str | None = None
  context_text: str | None = None


@dataclasses.dataclass(frozen=True)
class Score:
  """A dataclass for a single evaluation metric."""

  metric: str
  description: str
  value: float
  min: int | float
  max: int | float
  std: float | None = None

  def __post_init__(self):
    """Validates the score data."""
    if not isinstance(self.metric, str) or not self.metric:
      raise TypeError("Score 'metric' must be a non-empty string. {self}")
    if not isinstance(self.description, str):
      raise TypeError("Score 'description' must be a string. {self}")
    if not isinstance(self.value, float):
      raise TypeError(f"Score 'value' must be a float. {self}")
    if not isinstance(self.min, (int, float)) or not isinstance(
        self.max, (int, float)
    ):
      raise TypeError("Score 'min' and 'max' must be numbers.")
    if self.min > self.max:
      raise ValueError(
          f"Score 'min' ({self.min}) cannot be greater than 'max' ({self.max})."
      )
    if self.std is not None and (
        not isinstance(self.std, float) or self.std < 0
    ):
      raise ValueError(
          f"Score 'std' ({self.std}) must be a non-negative float."
      )


@dataclasses.dataclass(frozen=True)
class WeightedValue:
  """A dataclass for a single weighted value."""

  value: float
  weight: float = 1.0


@dataclasses.dataclass(frozen=True)
class Dataset:
  """A dataclass for dataset metadata."""

  path: str
  revision: str
  documentation_file: Optional[str] = None
  name: Optional[str] = None

  def __post_init__(self):
    """Validates the dataset data."""
    if not isinstance(self.path, str) or not self.path:
      raise TypeError("Dataset 'path' must be a non-empty string.")
    if not isinstance(self.revision, str) or not self.revision:
      raise TypeError("Dataset 'revision' must be a non-empty string.")


@dataclasses.dataclass(frozen=True)
class TaskMetadata:
  """A dataclass for storing the metadata of a task."""

  # Attributes with straightforward types
  name: str
  description: str
  reference: str
  type: str
  category: str
  main_score: str
  revision: str

  # Nested dataclass attributes
  dataset: Dataset
  scores: list[Score]

  # List attributes
  eval_splits: list[str]
  eval_langs: list[str]
  domains: list[str] = dataclasses.field(default_factory=list)
  task_subtypes: list[str] = dataclasses.field(default_factory=list)
  documentation_file: Optional[str] = None
  dataset_documentation_file: Optional[str] = None

  def __post_init__(self):
    """Validates task meta data."""
    for field in dataclasses.fields(self):
      value = getattr(self, field.name)
      if field.type is str and not value:
        raise TypeError(
            f"Metadata attribute '{field.name}' must be a non-empty string."
        )

    for attr_name in ["eval_splits", "eval_langs", "scores"]:
      if not getattr(self, attr_name):
        raise TypeError(
            f"Metadata attribute '{attr_name}' must be a non-empty list."
        )

    for attr_name in ["eval_splits", "eval_langs", "domains", "task_subtypes"]:
      attr_value = getattr(self, attr_name)
      if not isinstance(attr_value, list):
        raise TypeError(f"Metadata attribute '{attr_name}' must be a list.")
      if not all(isinstance(item, str) for item in attr_value):
        raise TypeError(
            f"All items in metadata attribute '{attr_name}' must be strings."
        )

    defined_metrics = {s.metric for s in self.scores}
    if self.main_score not in defined_metrics:
      raise ValueError(
          f"main_score '{self.main_score}' is not defined in the 'scores' list."
      )


@dataclasses.dataclass
class StreamingSpeechToTextEvent:
  """A streaming speech-to-text event.

  We can view a streaming speech-to-text service as a pair of (in, out) streams.
  We feed audio to `in`, and get events from `out`. An event from `out` is
  essentially timestamped hypothesis text, of what the model has recognized so
  far.

  ## Hypothesis text

  The hypothesis text in a single event consists of two parts,
  -   The first part is the _finalized_ text, which will not change in the
      future.
  -   The second part is the _partial_ text, which always comes after the
      finalized text, which may still change in the future.

  At any point in time, the hypothesis text of what has been recognized so far
  is the concatenation of all the finalized texts so far, and the last partial
  text.

  For example, suppose we sent a recording of the pronunciation of the
  word "homophone", and received the following events (we use the letters in
  lieu of timestamps):
  -   At time "ho",
      -   We received finalized text "", and partial text "ho".
      -   The hypothesis text is "" (finalized) + "ho" (partial) == "ho".
  -   At time "homo",
      -   We received finalized text "homo", and partial text " ".
      -   The hypothesis text is "" (finalized) + "homo" (finalized) + " "
          (partial) == "homo ".
  -   At time "homoph",
      -   We received finalized text "", and partial text " f".
      -   The hypothesis text is "" (finalized) + "homo" (finalized) + ""
          (finalized) + " f" == "homo f".
  -   At time "homophone",
      -   We received finalized text "phon", and partial text "e".
      -   The hypothesis text is "" (finalized) + "homo" (finalized) + ""
          (finalized) + "phon" (finalized) + "e" (partial) == "homophone".

  ## Timestamps

  Extra caution should be taken when discussing timestamps when evaluating
  streaming ASR. In most cases, we are interested in the *content time*, which
  is the amount of audio the model has seen when this event is produced. Content
  time is an intrinsic property of a model, making it reproducible across
  inference setups and free of various kinds of noise.

  An event may also be associated with a *wall time*, which is the real-world
  clock time elapsed since some pre-specified reference point. When comparing
  wall time based results, it's extremely important to make sure two systems
  report wall time in the same manner.

  Attributes:
    content_time: Content time timestamp in seconds, or None if not available.
    wall_time: Wall time timestamp in seconds, or None if not available.
    finalized: Hypothesis text that will no longer change.
    partial: Hypothesis text that may still change.
  """

  content_time: float | None
  wall_time: float | None
  finalized: str
  partial: str

  @classmethod
  def validate(cls, events: Sequence["StreamingSpeechToTextEvent"]) -> None:
    """Performs basic validation on a sequence of events.

    A valid sequence of events should meet the following requirements:
    -   Timestamps should be non-negative.
    -   Events should either all have content time or all not have content time.
    -   Events should either all have wall time or all not have wall time.
    -   If available, content time should be non-decreasing.
    -   If available, wall time should be non-decreasing.

    Args:
      events: A sequence of events to validate.
    """
    if not events:
      return
    iterator = iter(events)
    event = next(iterator)
    has_content_time = event.content_time is not None
    if has_content_time and event.content_time < 0:  # pyrefly: ignore[unsupported-operation]
      raise ValueError(
          f"Content time cannot be negative, got {event.content_time=} for the"
          " first event."
      )
    has_wall_time = event.wall_time is not None
    if has_wall_time and event.wall_time < 0:  # pyrefly: ignore[unsupported-operation]
      raise ValueError(
          f"Wall time cannot be negative, got {event.wall_time=} for the first"
          " event."
      )
    last_content_time = event.content_time
    last_wall_time = event.wall_time
    for event in iterator:
      event_has_content_time = event.content_time is not None
      if has_content_time != event_has_content_time:
        raise ValueError(
            "Events should either all have content time or all not have"
            f" content time, got {has_content_time=} from previous events but"
            f" {event=}."
        )
      if has_content_time and event.content_time < last_content_time:  # pyrefly: ignore[unsupported-operation]
        raise ValueError(
            f"Content time should be non-decreasing, got {last_content_time=}"
            f" but {event=}."
        )
      last_content_time = event.content_time

      event_has_wall_time = event.wall_time is not None
      if has_wall_time != event_has_wall_time:
        raise ValueError(
            "Events should either all have wall time or all not have wall"
            f" time, got {has_wall_time=} from previous events but {event=}"
        )
      if has_wall_time and event.wall_time < last_wall_time:  # pyrefly: ignore[unsupported-operation]
        raise ValueError(
            f"Wall time should be non-decreasing, got {last_wall_time=}"
            f" but {event=}."
        )
      last_wall_time = event.wall_time


@dataclasses.dataclass
class StreamingStats:
  """A dataclass for streaming stats.

  Attributes:
    events: The sequence of events received from the server.
    chunk_duration: The duration of each chunk in seconds.
    wait_duration: The duration to wait between each chunk in seconds.
  """
  events: Sequence[StreamingSpeechToTextEvent]
  chunk_duration: float | None = None
  wait_duration: float | None = None


MultiModalEmbedding = (
    SoundEmbedding
    | TextEmbedding
    | ImageEmbedding
    | TextPrediction
    | SoundEmbeddingCollection
)
MultiModalObject = Sound | Text | Image | MultiModalEmbedding
MultiModalEmbeddingCache = Mapping[str, MultiModalEmbedding]
