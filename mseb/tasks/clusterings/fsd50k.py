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

"""FSD50K sound event clustering tasks."""

from collections.abc import Iterable, Mapping, Sequence
import functools
import types as py_types
from typing import Any, override

from mseb import types
from mseb.datasets import fsd50k
from mseb.evaluators import clustering_evaluator
from mseb.tasks import clustering

__all__ = [
    "FSD50KClustering",
    "FSD50KMultiLabelClustering",
    "FSD50KMultiLabelTestClustering",
    "FSD50KMultiLabelTestClusteringDebug",
    "FSD50KTestClustering",
    "FSD50KTestClusteringCommercial",
    "FSD50KTestClusteringDebug",
]

_DOCUMENTATION_FILE = (
    "https://github.com/google-research/mseb/blob/main/docs/fsd50k_clustering.md"
)
_DATASET_DOCUMENTATION_FILE = (
    "https://github.com/google-research/mseb/blob/main/docs/dataset_fsd50k.md"
)

# Direct parent-to-children edges of the AudioSet Ontology
# (https://github.com/audioset/ontology/blob/master/ontology.json) induced on
# the 200 FSD50K vocabulary classes, including edges bridged across intermediate
# AudioSet classes that are outside FSD50K's 200-class vocabulary.
_CHILD_LABELS_BY_PARENT: Mapping[str, tuple[str, ...]] = (
    py_types.MappingProxyType({
        "Aircraft": ("Fixed-wing_aircraft_and_airplane",),
        "Alarm": (
            "Bicycle_bell",
            "Doorbell",
            "Siren",
            "Telephone",
            "Vehicle_horn_and_car_horn_and_honking",
        ),
        "Animal": (
            "Domestic_animals_and_pets",
            "Livestock_and_farm_animals_and_working_animals",
            "Wild_animals",
        ),
        "Bell": ("Bicycle_bell", "Chime", "Church_bell", "Cowbell"),
        "Bicycle": ("Bicycle_bell",),
        "Bird": (
            "Bird_vocalization_and_bird_call_and_bird_song",
            "Crow",
            "Gull_and_seagull",
        ),
        "Bird_vocalization_and_bird_call_and_bird_song": ("Chirp_and_tweet",),
        "Brass_instrument": ("Trumpet",),
        "Breathing": ("Gasp",),
        "Car": (
            "Car_passing_by",
            "Race_car_and_auto_racing",
            "Vehicle_horn_and_car_horn_and_honking",
        ),
        "Cat": ("Growling", "Hiss", "Meow", "Purr"),
        "Chime": ("Wind_chime",),
        "Clock": ("Tick", "Tick-tock"),
        "Cymbal": ("Crash_cymbal", "Hi-hat"),
        "Dog": ("Bark", "Growling"),
        "Domestic_animals_and_pets": ("Cat", "Dog"),
        "Domestic_sounds_and_home_sounds": (
            "Bathtub_(filling_or_washing)",
            "Coin_(dropping)",
            "Cupboard_open_or_close",
            "Cutlery_and_silverware",
            "Dishes_and_pots_and_pans",
            "Door",
            "Drawer_open_or_close",
            "Frying_(food)",
            "Keys_jangling",
            "Microwave_oven",
            "Packing_tape_and_duct_tape",
            "Scissors",
            "Sink_(filling_or_washing)",
            "Toilet_flush",
            "Typing",
            "Water_tap_and_faucet",
            "Writing",
            "Zipper_(clothing)",
        ),
        "Door": (
            "Doorbell",
            "Knock",
            "Slam",
            "Sliding_door",
            "Squeak",
            "Tap",
        ),
        "Drum": ("Bass_drum", "Snare_drum", "Tabla"),
        "Engine": (
            "Accelerating_and_revving_and_vroom",
            "Engine_starting",
            "Idling",
        ),
        "Explosion": ("Boom", "Fireworks", "Gunshot_and_gunfire"),
        "Fire": ("Crackle",),
        "Fowl": ("Chicken_and_rooster",),
        "Glass": ("Chink_and_clink", "Shatter"),
        "Guitar": (
            "Acoustic_guitar",
            "Bass_guitar",
            "Electric_guitar",
            "Strum",
        ),
        "Hands": ("Clapping", "Finger_snapping"),
        "Human_group_actions": (
            "Applause",
            "Chatter",
            "Cheering",
            "Clapping",
            "Crowd",
        ),
        "Human_voice": (
            "Crying_and_sobbing",
            "Laughter",
            "Screaming",
            "Shout",
            "Sigh",
            "Singing",
            "Speech",
            "Whispering",
        ),
        "Insect": ("Buzz", "Cricket"),
        "Keyboard_(musical)": ("Organ", "Piano"),
        "Laughter": ("Chuckle_and_chortle", "Giggle"),
        "Liquid": (
            "Boiling",
            "Drip",
            "Fill_(with_liquid)",
            "Pour",
            "Splash_and_splatter",
        ),
        "Livestock_and_farm_animals_and_working_animals": ("Cowbell", "Fowl"),
        "Mallet_percussion": ("Glockenspiel", "Marimba_and_xylophone"),
        "Mechanisms": (
            "Camera",
            "Clock",
            "Mechanical_fan",
            "Printer",
            "Ratchet_and_pawl",
        ),
        "Motor_vehicle_(road)": (
            "Bus",
            "Car",
            "Motorcycle",
            "Traffic_noise_and_roadway_noise",
            "Truck",
        ),
        "Music": ("Musical_instrument",),
        "Musical_instrument": (
            "Accordion",
            "Bell",
            "Bowed_string_instrument",
            "Brass_instrument",
            "Harmonica",
            "Harp",
            "Keyboard_(musical)",
            "Percussion",
            "Plucked_string_instrument",
            "Scratching_(performance_technique)",
            "Wind_instrument_and_woodwind_instrument",
        ),
        "Ocean": ("Waves_and_surf",),
        "Percussion": (
            "Cowbell",
            "Cymbal",
            "Drum",
            "Drum_kit",
            "Gong",
            "Mallet_percussion",
            "Rattle_(instrument)",
            "Tambourine",
        ),
        "Plucked_string_instrument": ("Guitar",),
        "Pour": ("Trickle_and_dribble",),
        "Power_tool": ("Drill",),
        "Rail_transport": ("Subway_and_metro_and_underground", "Train"),
        "Rain": ("Raindrop",),
        "Respiratory_sounds": ("Breathing", "Cough", "Sneeze"),
        "Shout": ("Yell",),
        "Singing": ("Female_singing", "Male_singing"),
        "Speech": (
            "Child_speech_and_kid_speaking",
            "Conversation",
            "Female_speech_and_woman_speaking",
            "Male_speech_and_man_speaking",
            "Speech_synthesizer",
        ),
        "Telephone": ("Ringtone",),
        "Thunderstorm": ("Thunder",),
        "Tools": ("Hammer", "Power_tool", "Sawing"),
        "Typing": ("Computer_keyboard", "Typewriter"),
        "Vehicle": (
            "Aircraft",
            "Bicycle",
            "Boat_and_Water_vehicle",
            "Motor_vehicle_(road)",
            "Rail_transport",
            "Skateboard",
        ),
        "Water": ("Gurgling", "Hiss", "Ocean", "Rain", "Stream"),
        "Wild_animals": (
            "Bird",
            "Frog",
            "Growling",
            "Hiss",
            "Insect",
            "Rattle",
        ),
        "Wood": ("Crack",),
    })
)


def _build_ancestor_labels_by_label(
    child_labels_by_parent: Mapping[str, tuple[str, ...]],
) -> Mapping[str, frozenset[str]]:
  """Computes strict AudioSet Ontology ancestors for each FSD50K label."""
  direct_parents: dict[str, set[str]] = {}
  for parent, children in child_labels_by_parent.items():
    for child in children:
      direct_parents.setdefault(child, set()).add(parent)

  ancestors_by_label: dict[str, frozenset[str]] = {}

  def _resolve_ancestors(label: str) -> frozenset[str]:
    if label in ancestors_by_label:
      return ancestors_by_label[label]
    ancestors: set[str] = set()
    for parent in direct_parents.get(label, ()):
      ancestors.add(parent)
      ancestors.update(_resolve_ancestors(parent))
    result = frozenset(ancestors)
    ancestors_by_label[label] = result
    return result

  for child in direct_parents:
    _resolve_ancestors(child)
  return py_types.MappingProxyType(ancestors_by_label)


_ANCESTOR_LABELS_BY_LABEL: Mapping[str, frozenset[str]] = (
    _build_ancestor_labels_by_label(_CHILD_LABELS_BY_PARENT)
)


def get_leaf_labels(labels: Iterable[str]) -> Sequence[str]:
  """Strips propagated AudioSet Ontology ancestors, keeping leaf labels.

  Given the FSD50K class labels assigned to a clip, drops any label that is a
  strict AudioSet Ontology ancestor of another label present on the same clip,
  preserving first-seen order and ignoring empty strings. This applies across
  the full induced AudioSet Ontology graph, including multi-parent edges that
  FSD50K does not unconditionally propagate in `eval.csv`.

  Args:
    labels: FSD50K class display names assigned to a clip.

  Returns:
    Unpropagated leaf labels in their first-seen order.
  """
  non_empty = [label for label in labels if label]
  ancestors: set[str] = set()
  for label in non_empty:
    ancestors.update(_ANCESTOR_LABELS_BY_LABEL.get(label, ()))
  seen: set[str] = set()
  leaf_labels: list[str] = []
  for label in non_empty:
    if label not in ancestors and label not in seen:
      seen.add(label)
      leaf_labels.append(label)
  return leaf_labels


_FSD50K_REFERENCE = """@article{fonseca2022fsd50k,
 author  = {Eduardo Fonseca and Xavier Favory and Jordi Pons and Frederic Font and Xavier Serra},
 title   = {{FSD50K}: an Open Dataset of Human-Labeled Sound Events},
 journal   = {IEEE/ACM Transactions on Audio, Speech, and Language Processing},
 volume  = {30},
 pages   = {829--852},
 year    = {2021},
 doi     = {10.1109/TASLP.2022.3149014}
}"""


def _build_metadata(
    *,
    name: str,
    description: str,
    revision: str,
    dataset_revision: str,
    main_score: str = "VMeasure",
    scores: Sequence[types.Score] | None = None,
) -> types.TaskMetadata:
  """Builds TaskMetadata for an FSD50K sound event clustering task."""
  return types.TaskMetadata(
      name=name,
      description=description,
      reference=_FSD50K_REFERENCE,
      documentation_file=_DOCUMENTATION_FILE,
      dataset_documentation_file=_DATASET_DOCUMENTATION_FILE,
      type="Clustering",
      category="audio",
      main_score=main_score,
      revision=revision,
      dataset=types.Dataset(
          name="FSD50K",
          path="https://huggingface.co/datasets/Fhrozen/FSD50k",
          revision=dataset_revision,
      ),
      scores=list(scores)
      if scores is not None
      else [clustering_evaluator.vmeasure_score()],
      eval_splits=["test"],
      eval_langs=["und"],
      domains=["audio", "acoustic", "environmental"],
      task_subtypes=["clustering"],
  )


class _FSD50KClusteringMixin:
  """Shared dataset loading and leaf-label extraction for FSD50K clustering."""

  split: str | None = None
  size: str | None = None
  dataset_cls: type[fsd50k.FSD50KDataset] = fsd50k.FSD50KCommercialDataset

  @functools.cached_property
  def _fsd_dataset(self) -> fsd50k.FSD50KDataset:
    if self.split is None:
      raise ValueError("`split` must be set by a concrete task subclass.")
    filter_fn = None
    if self.size is not None:
      filter_fn = getattr(fsd50k, f"is_member_of_{self.size}")
    return self.dataset_cls(
        split=self.split,
        filter_fn=filter_fn,
    )

  @property
  def sub_tasks(self) -> list[str]:
    return ["sound_event"]

  def _leaf_records(
      self,
  ) -> Iterable[tuple[dict[str, Any], Sequence[str]]]:
    """Yields `(record, leaf_labels)` for clips with at least one leaf."""
    task_data = self._fsd_dataset.get_task_data()
    for record in task_data.to_dict("records"):
      raw_labels = record["labels"]
      if not isinstance(raw_labels, str):
        continue
      leaf_labels = get_leaf_labels(raw_labels.split(","))
      if leaf_labels:
        yield record, leaf_labels


class FSD50KClustering(_FSD50KClusteringMixin, clustering.ClusteringTask):
  """Base class for single-label sound event clustering on FSD50K."""

  def _single_leaf_records(self) -> Iterable[tuple[dict[str, Any], str]]:
    """Yields `(record, leaf_label)` pairs for clips with one leaf label."""
    for record, leaf_labels in self._leaf_records():
      if len(leaf_labels) == 1:
        yield record, leaf_labels[0]

  def multimodal_inputs(self) -> Iterable[types.Sound]:
    for record, _ in self._single_leaf_records():
      yield self._fsd_dataset.get_sound(record)

  def examples(
      self, sub_task: str
  ) -> Iterable[clustering_evaluator.ClusteringExample]:
    del sub_task
    for record, label in self._single_leaf_records():
      yield clustering_evaluator.ClusteringExample(str(record["fname"]), label)


class FSD50KMultiLabelClustering(
    _FSD50KClusteringMixin, clustering.MultiLabelClusteringTask
):
  """Base class for multi-label sound event clustering on FSD50K."""

  @override
  def multimodal_inputs(self) -> Iterable[types.Sound]:
    for record, _ in self._leaf_records():
      yield self._fsd_dataset.get_sound(record)

  @override
  def examples(
      self, sub_task: str
  ) -> Iterable[clustering_evaluator.MultiLabelClusteringExample]:
    del sub_task
    for record, leaf_labels in self._leaf_records():
      yield clustering_evaluator.MultiLabelClusteringExample(
          str(record["fname"]), leaf_labels
      )


class FSD50KTestClustering(FSD50KClustering):
  split = "test"
  dataset_cls = fsd50k.FSD50KDataset
  metadata = _build_metadata(
      name="FSD50KTestClustering",
      description=(
          "Sound event clustering on the single-label subset of the FSD50K"
          " test split."
      ),
      revision="2.0.0",
      dataset_revision=fsd50k.FULL_VERSION,
  )


class FSD50KTestClusteringCommercial(FSD50KClustering):
  split = "test"
  dataset_cls = fsd50k.FSD50KCommercialDataset
  metadata = _build_metadata(
      name="FSD50KTestClusteringCommercial",
      description=(
          "Sound event clustering on the commercial-licensed single-label"
          " subset of the FSD50K test split."
      ),
      revision="2.0.0",
      dataset_revision=fsd50k.COMMERCIAL_VERSION,
  )


class FSD50KTestClusteringDebug(FSD50KClustering):
  split = "test"
  size = "debug"
  dataset_cls = fsd50k.FSD50KDataset
  metadata = _build_metadata(
      name="FSD50KTestClusteringDebug",
      description=(
          "Sound event clustering on the debug single-label subset of the"
          " FSD50K test split."
      ),
      revision="2.0.0",
      dataset_revision=fsd50k.FULL_VERSION,
  )


class FSD50KMultiLabelTestClustering(FSD50KMultiLabelClustering):
  split = "test"
  dataset_cls = fsd50k.FSD50KDataset
  metadata = _build_metadata(
      name="FSD50KMultiLabelTestClustering",
      description=(
          "Multi-label sound event clustering on the full test split of the"
          " FSD50K dataset."
      ),
      revision="1.0.0",
      dataset_revision=fsd50k.FULL_VERSION,
      main_score="SoftVMeasure",
      scores=[
          clustering_evaluator.soft_vmeasure_score(),
          clustering_evaluator.extended_bcubed_f1_score(),
          clustering_evaluator.onmi_score(),
      ],
  )


class FSD50KMultiLabelTestClusteringDebug(FSD50KMultiLabelClustering):
  split = "test"
  size = "multilabel_debug"
  dataset_cls = fsd50k.FSD50KDataset
  metadata = _build_metadata(
      name="FSD50KMultiLabelTestClusteringDebug",
      description=(
          "Multi-label sound event clustering on the debug subset of the"
          " FSD50K test split."
      ),
      revision="1.0.0",
      dataset_revision=fsd50k.FULL_VERSION,
      main_score="SoftVMeasure",
      scores=[
          clustering_evaluator.soft_vmeasure_score(),
          clustering_evaluator.extended_bcubed_f1_score(),
          clustering_evaluator.onmi_score(),
      ],
  )
