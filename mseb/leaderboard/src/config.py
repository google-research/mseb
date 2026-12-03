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

"""Centralized configuration and constants for the MSEB Gradio Leaderboard."""

from __future__ import annotations

import dataclasses
import enum
import math
import os
import pathlib
from typing import Dict, List, Optional, Set

Enum = enum.Enum


class MetricDirection(Enum):
  """Orientation of a benchmark metric."""

  HIGHER_IS_BETTER = "higher"
  LOWER_IS_BETTER = "lower"

  @property
  def symbol(self) -> str:
    """Unicode arrow indicator for UI headers."""
    return "⬆️" if self == MetricDirection.HIGHER_IS_BETTER else "⬇️"


@dataclasses.dataclass(frozen=True)
class TaskSpec:
  """Specification and metadata for an MSEB task."""

  key: str
  display_name: str
  col_name: str
  primary_metric: str
  metric_direction: MetricDirection
  category: str
  description: str
  is_active: bool
  secondary_metrics: List[str] = dataclasses.field(default_factory=list)
  default_unit: str = "percentage"  # "percentage" or "raw"


# ---------------------------------------------------------------------------
# Canonical MSEB Tasks
# ---------------------------------------------------------------------------
MSEB_TASKS: Dict[str, TaskSpec] = {
    "classification": TaskSpec(
        key="classification",
        display_name="Classification",
        col_name="Classification ⬆️",
        primary_metric="Accuracy",
        metric_direction=MetricDirection.HIGHER_IS_BETTER,
        category="speech/audio",
        description=(
            "Categorize spoken audio or sound events into target classes."
        ),
        is_active=True,
        secondary_metrics=[
            "mAP",
            "Balanced Accuracy",
            "Top-5 Accuracy",
            "Weighted F1-Score",
            "Weighted Precision",
            "Weighted Recall",
            "Macro F1",
            "Micro F1",
            "Hamming Loss",
            "Subset Accuracy",
            "InvalidResultRate",
            "MissingResultRate",
        ],
        default_unit="percentage",
    ),
    "clustering": TaskSpec(
        key="clustering",
        display_name="Clustering",
        col_name="Clustering ⬆️",
        primary_metric="VMeasure",
        metric_direction=MetricDirection.HIGHER_IS_BETTER,
        category="speech/audio",
        description=(
            "Unsupervised grouping of audio embeddings (speaker gender, age,"
            " ID)."
        ),
        is_active=True,
        secondary_metrics=["Homogeneity", "Completeness"],
        default_unit="percentage",
    ),
    "reasoning": TaskSpec(
        key="reasoning",
        display_name="Reasoning",
        col_name="Reasoning ⬆️",
        primary_metric="GmeanF1",
        metric_direction=MetricDirection.HIGHER_IS_BETTER,
        category="speech",
        description=(
            "Spoken question answering and target text span identification."
        ),
        is_active=True,
        secondary_metrics=["F1", "InvalidResultRate", "MissingResultRate"],
        default_unit="percentage",
    ),
    "reranking": TaskSpec(
        key="reranking",
        display_name="Reranking",
        col_name="Reranking ⬆️",
        primary_metric="MAP",
        metric_direction=MetricDirection.HIGHER_IS_BETTER,
        category="speech",
        description=(
            "Re-ranking candidate text transcripts given spoken audio"
            " embedding."
        ),
        is_active=True,
        secondary_metrics=[
            "MRR",
            "WER",
            "CER",
            "InvalidResultRate",
            "NoResultRate",
        ],
        default_unit="percentage",
    ),
    "retrieval": TaskSpec(
        key="retrieval",
        display_name="Retrieval",
        col_name="Retrieval ⬆️",
        primary_metric="MRR",
        metric_direction=MetricDirection.HIGHER_IS_BETTER,
        category="speech/multimodal",
        description=(
            "Nearest-neighbor search across document/passage/image corpora."
        ),
        is_active=True,
        secondary_metrics=[
            "EM",
            "NDCG@10",
            "Recall@10",
            "Recall@Inf",
            "InvalidResultRate",
            "NoResultRate",
        ],
        default_unit="percentage",
    ),
    "segmentation": TaskSpec(
        key="segmentation",
        display_name="Segmentation",
        col_name="Segmentation ⬆️",
        primary_metric="TimestampsAndEmbeddingsAccuracy",
        metric_direction=MetricDirection.HIGHER_IS_BETTER,
        category="speech",
        description="Salient term boundary timestamp and label detection.",
        is_active=False,
        secondary_metrics=[
            "TimestampsAccuracy",
            "EmbeddingsAccuracy",
            "mAP",
            "NDCG",
            "WordErrorRate",
            "InvalidResultRate",
            "MissingResultRate",
        ],
        default_unit="percentage",
    ),
    "transcription": TaskSpec(
        key="transcription",
        display_name="Transcription",
        col_name="Transcription ⬇️",
        primary_metric="WER",
        metric_direction=MetricDirection.LOWER_IS_BETTER,
        category="speech",
        description=(
            "Speech-to-text automatic speech recognition across languages."
        ),
        is_active=True,
        secondary_metrics=[
            "SER",
            "NoResultRate",
            "UtteranceCount",
            "WordCount",
        ],
        default_unit="percentage",
    ),
}

ORDERED_TASK_KEYS: List[str] = [
    "classification",
    "clustering",
    "reasoning",
    "reranking",
    "retrieval",
    "segmentation",
    "transcription",
]

ACTIVE_TASK_KEYS: List[str] = [k for k, t in MSEB_TASKS.items() if t.is_active]

TASK_PRIMARY_METRICS: Dict[str, str] = {
    k: t.primary_metric for k, t in MSEB_TASKS.items()
}
TASK_PRIMARY_METRIC = TASK_PRIMARY_METRICS


# ---------------------------------------------------------------------------
# Metric Directionality Dictionary & Lookup
# ---------------------------------------------------------------------------
METRIC_DIRECTIONS: Dict[str, MetricDirection] = {
    # Higher is better (⬆️)
    "Accuracy": MetricDirection.HIGHER_IS_BETTER,
    "accuracy": MetricDirection.HIGHER_IS_BETTER,
    "mAP": MetricDirection.HIGHER_IS_BETTER,
    "map": MetricDirection.HIGHER_IS_BETTER,
    "MAP": MetricDirection.HIGHER_IS_BETTER,
    "VMeasure": MetricDirection.HIGHER_IS_BETTER,
    "vmeasure": MetricDirection.HIGHER_IS_BETTER,
    "GmeanF1": MetricDirection.HIGHER_IS_BETTER,
    "gmeanf1": MetricDirection.HIGHER_IS_BETTER,
    "F1": MetricDirection.HIGHER_IS_BETTER,
    "f1": MetricDirection.HIGHER_IS_BETTER,
    "MRR": MetricDirection.HIGHER_IS_BETTER,
    "mrr": MetricDirection.HIGHER_IS_BETTER,
    "EM": MetricDirection.HIGHER_IS_BETTER,
    "em": MetricDirection.HIGHER_IS_BETTER,
    "NDCG@10": MetricDirection.HIGHER_IS_BETTER,
    "NDCG": MetricDirection.HIGHER_IS_BETTER,
    "ndcg": MetricDirection.HIGHER_IS_BETTER,
    "Recall@10": MetricDirection.HIGHER_IS_BETTER,
    "RecallAt10": MetricDirection.HIGHER_IS_BETTER,
    "Recall@Inf": MetricDirection.HIGHER_IS_BETTER,
    "RecallAtInf": MetricDirection.HIGHER_IS_BETTER,
    "recall": MetricDirection.HIGHER_IS_BETTER,
    "Balanced Accuracy": MetricDirection.HIGHER_IS_BETTER,
    "Top-5 Accuracy": MetricDirection.HIGHER_IS_BETTER,
    "Weighted F1-Score": MetricDirection.HIGHER_IS_BETTER,
    "Weighted Precision": MetricDirection.HIGHER_IS_BETTER,
    "Weighted Recall": MetricDirection.HIGHER_IS_BETTER,
    "Macro F1": MetricDirection.HIGHER_IS_BETTER,
    "Micro F1": MetricDirection.HIGHER_IS_BETTER,
    "Subset Accuracy": MetricDirection.HIGHER_IS_BETTER,
    "Overall Accuracy": MetricDirection.HIGHER_IS_BETTER,
    "overall_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "TimestampsAndEmbeddingsAccuracy": MetricDirection.HIGHER_IS_BETTER,
    "TimestampsAccuracy": MetricDirection.HIGHER_IS_BETTER,
    "timestamps_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "EmbeddingsAccuracy": MetricDirection.HIGHER_IS_BETTER,
    "embeddings_accuracy": MetricDirection.HIGHER_IS_BETTER,
    "Homogeneity": MetricDirection.HIGHER_IS_BETTER,
    "Completeness": MetricDirection.HIGHER_IS_BETTER,
    # Lower is better (⬇️)
    "WER": MetricDirection.LOWER_IS_BETTER,
    "wer": MetricDirection.LOWER_IS_BETTER,
    "WordErrorRate": MetricDirection.LOWER_IS_BETTER,
    "SER": MetricDirection.LOWER_IS_BETTER,
    "ser": MetricDirection.LOWER_IS_BETTER,
    "CER": MetricDirection.LOWER_IS_BETTER,
    "cer": MetricDirection.LOWER_IS_BETTER,
    "CED": MetricDirection.LOWER_IS_BETTER,
    "ced": MetricDirection.LOWER_IS_BETTER,
    "Corpus_Mean_CED": MetricDirection.LOWER_IS_BETTER,
    "Corpus_Mean_UED": MetricDirection.LOWER_IS_BETTER,
    "Mean_Local_IS_CED": MetricDirection.LOWER_IS_BETTER,
    "Mean_Local_IS_UED": MetricDirection.LOWER_IS_BETTER,
    "Corpus_Mean_DTW": MetricDirection.LOWER_IS_BETTER,
    "dtw": MetricDirection.LOWER_IS_BETTER,
    "Corpus_Mean_L2": MetricDirection.LOWER_IS_BETTER,
    "l2": MetricDirection.LOWER_IS_BETTER,
    "ued": MetricDirection.LOWER_IS_BETTER,
    "FAD": MetricDirection.LOWER_IS_BETTER,
    "fad": MetricDirection.LOWER_IS_BETTER,
    "KAD": MetricDirection.LOWER_IS_BETTER,
    "kad": MetricDirection.LOWER_IS_BETTER,
    "Embedding MSE": MetricDirection.LOWER_IS_BETTER,
    "mse": MetricDirection.LOWER_IS_BETTER,
    "InvalidResultRate": MetricDirection.LOWER_IS_BETTER,
    "MissingResultRate": MetricDirection.LOWER_IS_BETTER,
    "NoResultRate": MetricDirection.LOWER_IS_BETTER,
    "Hamming Loss": MetricDirection.LOWER_IS_BETTER,
}

LOWER_IS_BETTER_METRICS: Set[str] = {
    "wer",
    "worderrorrate",
    "ser",
    "cer",
    "ced",
    "corpus_mean_ced",
    "corpus_mean_ued",
    "mean_local_is_ced",
    "mean_local_is_ued",
    "corpus_mean_dtw",
    "dtw",
    "corpus_mean_l2",
    "l2",
    "ued",
    "fad",
    "kad",
    "embedding mse",
    "mse",
    "invalidresultrate",
    "missingresultrate",
    "noresultrate",
    "hamming loss",
}

HIGHER_IS_BETTER_METRICS: Set[str] = {
    "accuracy",
    "map",
    "vmeasure",
    "gmeanf1",
    "f1",
    "mrr",
    "em",
    "ndcg@10",
    "ndcg",
    "recall@10",
    "recallat10",
    "recall@inf",
    "recallatinf",
    "recall",
    "balanced accuracy",
    "top-5 accuracy",
    "weighted f1-score",
    "weighted precision",
    "weighted recall",
    "macro f1",
    "micro f1",
    "subset accuracy",
    "overall accuracy",
    "overall_accuracy",
    "timestampsandembeddingsaccuracy",
    "timestampsaccuracy",
    "timestamps_accuracy",
    "embeddingsaccuracy",
    "embeddings_accuracy",
    "homogeneity",
    "completeness",
}


def get_metric_direction(metric_name: str) -> MetricDirection:
  """Returns the direction of a metric, defaulting to HIGHER_IS_BETTER."""
  clean = metric_name.strip()
  if clean in METRIC_DIRECTIONS:
    return METRIC_DIRECTIONS[clean]
  if clean.lower() in LOWER_IS_BETTER_METRICS:
    return MetricDirection.LOWER_IS_BETTER
  return MetricDirection.HIGHER_IS_BETTER


def is_lower_is_better(metric_name: str) -> bool:
  """Returns True if the metric is lower-is-better."""
  return get_metric_direction(metric_name) == MetricDirection.LOWER_IS_BETTER


def normalize_metric_for_svq(score: float, metric_name: str) -> float:
  """Normalize score for SVQ aggregation so higher is always better (0-100 scale)."""
  if score is None or math.isnan(score):
    return float("nan")

  is_lib = is_lower_is_better(metric_name)
  m_lower = metric_name.lower().strip()

  if is_lib:
    if m_lower in ("wer", "ser", "cer", "worderrorrate"):
      # Report percentage speech recognition error rate.
      val = score * 100.0
      return max(0.0, 100.0 - val)
    elif m_lower in (
        "fad",
        "kad",
        "mse",
        "embedding mse",
        "ced",
        "corpus_mean_ced",
        "dtw",
        "corpus_mean_dtw",
        "l2",
        "corpus_mean_l2",
        "ued",
        "corpus_mean_ued",
    ):
      # Distance / error metric: map lower to higher score
      return max(0.0, 100.0 / (1.0 + max(0.0, score)))
    else:
      val = score * 100.0 if score <= 1.0 and score >= 0.0 else score
      return max(0.0, 100.0 - val)
  else:
    # Higher is better
    return score * 100.0 if 0.0 <= score <= 1.0 else score


def get_source_file_url(file_path: Optional[str]) -> Optional[str]:
  """Converts a source file path to a clickable URL using MSEB_URL_BASE."""
  if not file_path:
    return None
  p = str(file_path).strip()
  if not p:
    return None
  if p.startswith("http://") or p.startswith("https://"):
    return p

  base_url = os.environ.get("MSEB_URL_BASE")
  if not base_url:
    return f"file://{p}"

  results_dir = resolve_results_dir()

  in_results_dir = False
  if os.path.isabs(p):
    abs_p = os.path.abspath(p)
    abs_res = os.path.abspath(results_dir)
    in_results_dir = pathlib.Path(abs_p).is_relative_to(abs_res)

  if in_results_dir:
    rel_path = os.path.relpath(p, results_dir)
  else:
    # Fallback if somehow not inside results_dir: include grandparent directory
    # if parent_dir is a sub_config folder (e.g. 'gecko/asr=truth/file.jsonl').
    parent_path = os.path.dirname(p)
    parent_dir = os.path.basename(parent_path)
    grandparent_dir = os.path.basename(os.path.dirname(parent_path))
    if (
        parent_dir
        and grandparent_dir
        and ("=" in parent_dir or parent_dir.startswith("asr"))
    ):
      rel_path = f"{grandparent_dir}/{parent_dir}/{os.path.basename(p)}"
    elif parent_dir:
      rel_path = f"{parent_dir}/{os.path.basename(p)}"
    else:
      rel_path = os.path.basename(p)

  base_url = base_url.rstrip("/")
  return f"{base_url}/{rel_path.replace(os.sep, '/')}"


# ---------------------------------------------------------------------------
# Subtask Noise Conditions & Patterns
# ---------------------------------------------------------------------------
NOISE_CONDITIONS: Set[str] = {
    "clean",
    "media_noise",
    "traffic_noise",
    "background_speech",
}

CLUSTERING_TARGETS: Set[str] = {
    "speaker_gender",
    "speaker_age",
    "speaker_id",
}

RESOURCE_METRIC_KEYS: Set[str] = {
    "flops",
    "mean_encoding_size_bytes",
}


def is_noise_slice(sub_task_name: str) -> bool:
  """Returns True if sub_task_name is a noise condition slice (contains a colon)."""
  return ":" in sub_task_name


def get_noise_condition(sub_task_name: str) -> Optional[str]:
  """Extracts the noise condition string from a sub_task_name, or None if aggregate."""
  if ":" in sub_task_name:
    return sub_task_name.split(":", 1)[1]
  return None


def get_base_subtask_name(sub_task_name: str) -> str:
  """Returns the base sub-task name without the noise condition suffix."""
  if ":" in sub_task_name:
    return sub_task_name.split(":", 1)[0]
  return sub_task_name


# ---------------------------------------------------------------------------
# Filesystem Paths & Directory Resolution
# ---------------------------------------------------------------------------
def resolve_results_dir(custom_path: Optional[str] = None) -> str:
  """Returns the evaluation results directory."""
  if custom_path:
    return os.path.abspath(custom_path)

  env_path = os.environ.get("MSEB_RESULTS_DIR")
  if env_path and os.path.isdir(env_path):
    return os.path.abspath(env_path)

  # config.py is in src/, so app.py is in the parent directory
  base_dir = pathlib.Path(__file__).resolve().parent.parent
  results_dir = str(base_dir / "results")
  return results_dir


def resolve_internal_result_prefix(
    custom_prefix: Optional[str] = None,
) -> Optional[str]:
  """Returns the normalized subdirectory prefix for internal results."""
  raw_prefix = custom_prefix
  if raw_prefix is None:
    raw_prefix = os.environ.get("MSEB_INTERNAL_RESULT_PREFIX")
  if raw_prefix is None:
    return None

  parts = [
      p
      for p in raw_prefix.replace("\\", "/").strip().split("/")
      if p and p != "."
  ]
  if ".." in parts:
    raise ValueError(
        f"internal_result_prefix cannot contain '..': {custom_prefix!r}"
    )
  return "/".join(parts) or None


# ---------------------------------------------------------------------------
# Multilingual Language, Organization, Domain & Speech-Type Taxonomies
# ---------------------------------------------------------------------------
LANGUAGE_NAMES: Dict[str, str] = {
    "ar-EG": "Arabic (Egypt)",
    "ar-SA": "Arabic (Saudi Arabia)",
    "ar-x-gulf": "Arabic (Gulf)",
    "ar-x-levant": "Arabic (Levant)",
    "ar-x-maghrebi": "Arabic (Maghrebi)",
    "bn-BD": "Bengali (Bangladesh)",
    "bn-IN": "Bengali (India)",
    "de-DE": "German (Germany)",
    "en": "English",
    "en-AU": "English (Australia)",
    "en-GB": "English (UK)",
    "en-IN": "English (India)",
    "en-PH": "English (Philippines)",
    "en-US": "English (US)",
    "es-ES": "Spanish (Spain)",
    "fi-FI": "Finnish (Finland)",
    "fr-FR": "French (France)",
    "gu-IN": "Gujarati (India)",
    "hi-IN": "Hindi (India)",
    "hu-HU": "Hungarian (Hungary)",
    "id-ID": "Indonesian (Indonesia)",
    "ja-JP": "Japanese (Japan)",
    "kn-IN": "Kannada (India)",
    "ko-KR": "Korean (South Korea)",
    "ml-IN": "Malayalam (India)",
    "mr-IN": "Marathi (India)",
    "nl-NL": "Dutch (Netherlands)",
    "pl-PL": "Polish (Poland)",
    "pt-PT": "Portuguese (Portugal)",
    "ru-RU": "Russian (Russia)",
    "sw": "Swahili",
    "ta-IN": "Tamil (India)",
    "te-IN": "Telugu (India)",
    "tr-TR": "Turkish (Turkey)",
    "und": "Non-Speech / Environmental",
    "ur-IN": "Urdu (India)",
    "ur-PK": "Urdu (Pakistan)",
    "vi-VN": "Vietnamese (Vietnam)",
}

LANGUAGE_FAMILIES: Dict[str, str] = {
    "ar-EG": "Afro-Asiatic (Arabic)",
    "ar-SA": "Afro-Asiatic (Arabic)",
    "ar-x-gulf": "Afro-Asiatic (Arabic)",
    "ar-x-levant": "Afro-Asiatic (Arabic)",
    "ar-x-maghrebi": "Afro-Asiatic (Arabic)",
    "bn-BD": "Indo-Aryan",
    "bn-IN": "Indo-Aryan",
    "gu-IN": "Indo-Aryan",
    "hi-IN": "Indo-Aryan",
    "mr-IN": "Indo-Aryan",
    "ur-IN": "Indo-Aryan",
    "ur-PK": "Indo-Aryan",
    "kn-IN": "Dravidian",
    "ml-IN": "Dravidian",
    "ta-IN": "Dravidian",
    "te-IN": "Dravidian",
    "de-DE": "Germanic",
    "en": "Germanic",
    "en-AU": "Germanic",
    "en-GB": "Germanic",
    "en-IN": "Germanic",
    "en-PH": "Germanic",
    "en-US": "Germanic",
    "nl-NL": "Germanic",
    "es-ES": "Romance",
    "fr-FR": "Romance",
    "pt-PT": "Romance",
    "pl-PL": "Slavic",
    "ru-RU": "Slavic",
    "fi-FI": "Uralic",
    "hu-HU": "Uralic",
    "id-ID": "Austronesian",
    "ja-JP": "Japonic",
    "ko-KR": "Koreanic",
    "sw": "Niger-Congo",
    "tr-TR": "Turkic",
    "vi-VN": "Austroasiatic",
    "und": "Non-Speech",
}

LANGUAGE_GROUP_ORDER: List[str] = [
    "Germanic",
    "Indo-Aryan",
    "Afro-Asiatic (Arabic)",
    "Dravidian",
    "Romance",
    "Slavic",
    "Uralic",
    "Japonic",
    "Koreanic",
    "Austronesian",
    "Austroasiatic",
    "Niger-Congo",
    "Turkic",
    "Non-Speech",
]

_LANG_CANONICAL_BY_LOWER: Dict[str, str] = {
    code.lower(): code for code in LANGUAGE_NAMES
}
_LANG_CODE_BY_DISPLAY_LOWER: Dict[str, str] = {
    name.lower(): code for code, name in LANGUAGE_NAMES.items()
}


def normalize_lang_code(lang: str) -> str:
  """Normalizes locale codes and display names (e.g. en_us -> en-US)."""
  cleaned = str(lang or "").strip()
  if not cleaned:
    return ""
  by_display = _LANG_CODE_BY_DISPLAY_LOWER.get(cleaned.lower())
  if by_display:
    return by_display
  hyphenated = cleaned.replace("_", "-")
  return _LANG_CANONICAL_BY_LOWER.get(hyphenated.lower(), hyphenated)


def get_language_group(lang: str) -> str:
  """Returns the canonical language group for a locale code."""
  norm = normalize_lang_code(lang)
  return LANGUAGE_FAMILIES.get(norm, "Other")


MODEL_TYPE_OPTIONS: List[str] = [
    "LLM",
    "Embedding",
    "ASR-AST",
    "ASR",
]

ORGANIZATIONS_ORDER: List[str] = [
    "Google",
    "OpenAI",
    "Meta",
    "Alibaba",
    "ElevenLabs",
    "LAION",
    "Baseline",
]

BASE_MODEL_METADATA: Dict[str, Dict[str, object]] = {
    "clap-htsat-unfused": {
        "org": "LAION",
        "model_type": "Embedding",
        "open_weights": True,
        "architecture": "HTSAT + RoBERTa Dual Encoder",
        "params": "153M",
    },
    "gecko": {
        "org": "Google",
        "model_type": "Embedding",
        "open_weights": False,
        "architecture": "Cascaded ASR + Gecko Text Embedding",
        "params": "1.2B",
    },
    "gemini-2.5-flash": {
        "org": "Google",
        "model_type": "LLM",
        "open_weights": False,
        "architecture": "Multimodal Native Audio-Text Transformer",
        "params": "—",
    },
    "gemini-2.5-flash-lite": {
        "org": "Google",
        "model_type": "LLM",
        "open_weights": False,
        "architecture": "Lightweight Multimodal Audio-Text Transformer",
        "params": "—",
    },
    "gemini-2.5-pro": {
        "org": "Google",
        "model_type": "LLM",
        "open_weights": False,
        "architecture": "Frontier Multimodal Transformer",
        "params": "—",
    },
    "gemini-3-flash-preview": {
        "org": "Google",
        "model_type": "LLM",
        "open_weights": False,
        "architecture": "Next-Gen Multimodal Native Audio-Text Model",
        "params": "—",
    },
    "gemini-embedding-001": {
        "org": "Google",
        "model_type": "Embedding",
        "open_weights": False,
        "architecture": "Cascaded ASR + Gemini Dense Embedding",
        "params": "—",
    },
    "gemini-embedding-2": {
        "org": "Google",
        "model_type": "Embedding",
        "open_weights": False,
        "architecture": "Native Multimodal Audio-Text-Image Embedding",
        "params": "—",
    },
    "gemma-3-27b-it": {
        "org": "Google",
        "model_type": "LLM",
        "open_weights": True,
        "architecture": "Gemma 3 27B Instruction-Tuned Transformer",
        "params": "27B",
    },
    "gemma-4-E2B-it": {
        "org": "Google",
        "model_type": "LLM",
        "open_weights": True,
        "architecture": "Gemma 4 E2B Native Audio-Text-Image Transformer",
        "params": "2B",
    },
    "gemma-4-E4B-it": {
        "org": "Google",
        "model_type": "LLM",
        "open_weights": True,
        "architecture": "Gemma 4 E4B Native Audio-Text-Image Transformer",
        "params": "4B",
    },
    "gpt-4o-mini": {
        "org": "OpenAI",
        "model_type": "LLM",
        "open_weights": False,
        "architecture": "GPT-4o Mini Multimodal Transformer",
        "params": "—",
    },
    "gpt-4o-mini-audio": {
        "org": "OpenAI",
        "model_type": "LLM",
        "open_weights": False,
        "architecture": "GPT-4o Mini Native Audio-Text Transformer",
        "params": "—",
    },
    "gpt-4o-mini-transcribe": {
        "org": "OpenAI",
        "model_type": "ASR",
        "open_weights": False,
        "architecture": "GPT-4o Mini ASR Model",
        "params": "—",
    },
    "gpt-4o-transcribe": {
        "org": "OpenAI",
        "model_type": "ASR",
        "open_weights": False,
        "architecture": "GPT-4o ASR Model",
        "params": "—",
    },
    "gpt-transcribe": {
        "org": "OpenAI",
        "model_type": "ASR",
        "open_weights": False,
        "architecture": "GPT ASR Model",
        "params": "—",
    },
    "hubert-large-ls960-ft": {
        "org": "Meta",
        "model_type": "Embedding",
        "open_weights": True,
        "architecture": "HuBERT Large Self-Supervised Speech Encoder",
        "params": "316M",
    },
    "LCO-Embedding-Omni-3B-2605": {
        "org": "Alibaba",
        "model_type": "Embedding",
        "open_weights": True,
        "architecture": "Qwen2.5-Omni-3B Audio-Text-Image Thinker",
        "params": "4.7B",
    },
    "perch": {
        "org": "Google",
        "model_type": "Embedding",
        "open_weights": True,
        "architecture": "EfficientNet-B1 Bioacoustics Encoder",
        "params": "80M",
    },
    "raw-spectrogram": {
        "org": "Baseline",
        "model_type": "Embedding",
        "open_weights": True,
        "architecture": "Raw Log-Mel / STFT Spectrogram Baseline",
        "params": "0M",
    },
    "scribe-v2": {
        "org": "ElevenLabs",
        "model_type": "ASR",
        "open_weights": False,
        "architecture": "ElevenLabs Scribe v2 Multilingual ASR",
        "params": "—",
    },
    "wav2vec2-large-960h-lv60": {
        "org": "Meta",
        "model_type": "Embedding",
        "open_weights": True,
        "architecture": "Wav2Vec 2.0 Large Speech Encoder",
        "params": "317M",
    },
    "whisper-large-v3": {
        "org": "OpenAI",
        "model_type": "ASR-AST",
        "open_weights": True,
        "architecture": "Whisper Large v3 Multilingual ASR",
        "params": "1.55B",
    },
}


def _infer_model_type(top_model: str) -> str:
  """Infers canonical model type (LLM, Embedding, ASR-AST, ASR) from name."""
  low = (top_model or "").lower()
  if "whisper" in low or "granite" in low:
    return "ASR-AST"
  if any(
      tok in low
      for tok in (
          "embedding",
          "gecko",
          "clap",
          "perch",
          "wav2vec",
          "hubert",
          "spectrogram",
      )
  ):
    return "Embedding"
  if any(tok in low for tok in ("transcribe", "scribe", "asr", "canary")):
    return "ASR"
  if any(
      tok in low
      for tok in ("gemini", "gemma", "gpt-", "qwen", "claude", "llama")
  ):
    return "LLM"
  return "Embedding"


def get_model_facet_info(
    top_model: str,
    sub_config: Optional[str] = None,
    metadata: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
  """Returns canonical organization, type, openness, and architecture metadata."""
  meta = dict(metadata or {})
  known = dict(BASE_MODEL_METADATA.get(top_model, {}))
  org = str(
      meta.get("org") or meta.get("provider") or known.get("org") or "Other"
  )
  if org.lower() in ("lco-embedding", "lco") or (
      org == "Other" and "lco-embedding" in top_model.lower()
  ):
    org = "Alibaba"
  model_type = str(
      meta.get("model_type")
      or known.get("model_type")
      or _infer_model_type(top_model)
  )
  if "open_weights" in meta:
    open_weights = bool(meta["open_weights"])
  elif "open_weights" in known:
    open_weights = bool(known["open_weights"])
  else:
    open_weights = False
  sub = (sub_config or "").strip()
  is_asr_truth = "asr=truth" in sub.lower()
  return {
      "org": org,
      "model_type": model_type,
      "open_weights": open_weights,
      "weight_label": "Open Weight" if open_weights else "Closed Weight",
      "architecture": str(
          meta.get("architecture")
          or known.get("architecture")
          or "Audio / Multimodal Model"
      ),
      "params": str(meta.get("params") or known.get("params") or "—"),
      "is_asr_truth": is_asr_truth,
  }


DOMAIN_OPTIONS: List[str] = [
    "Health",
    "Financial",
    "Civic & Politics",
    "Audiobook & Read",
    "Voice Search & Assistant",
    "Bioacoustics",
    "Environmental Audio",
    "Multimodal (Image-Audio)",
]

SPEAKING_STYLE_OPTIONS: List[str] = ["Dictation", "Spontaneous"]
DURATION_TYPE_OPTIONS: List[str] = ["Short", "Long"]
TASK_VISIBILITY_OPTIONS: List[str] = ["Public", "Internal"]


def classify_task_facets(
    dataset_name: str,
    raw_domains: Optional[List[str]] = None,
    fine_type: str = "",
) -> Dict[str, List[str]]:
  """Maps a dataset into canonical UI Domains, Speaking Styles, and Lengths."""
  dname = (dataset_name or "").strip()
  dlow = dname.lower()
  raw_dom_set = {str(d).lower().strip() for d in raw_domains or [] if d}
  ft_low = (fine_type or "").lower().strip()

  domains: List[str] = []
  if "medical" in raw_dom_set or "health" in raw_dom_set:
    domains.append("Health")
  if "earnings22" in dlow or "financial" in raw_dom_set:
    domains.append("Financial")
  if "voxpopuli" in dlow or "civic" in raw_dom_set:
    domains.append("Civic & Politics")
  if "librispeech" in dlow or "fleurs" in dlow or "audiobook" in raw_dom_set:
    domains.append("Audiobook & Read")
  if dlow.startswith("svq") or dlow.startswith("speechmassive"):
    domains.append("Voice Search & Assistant")
  if (
      "birdset" in dlow
      or "bioacoustics" in raw_dom_set
      or "natural sounds" in raw_dom_set
  ):
    domains.append("Bioacoustics")
  if (
      "fsd50k" in dlow
      or "environmental" in raw_dom_set
      or "acoustic" in raw_dom_set
  ):
    domains.append("Environmental Audio")
  if (
      "flickr8k" in dlow
      or "spokencoco" in dlow
      or "image" in raw_dom_set
      or ft_low in ("imageretrieval", "speechretrieval")
  ):
    domains.append("Multimodal (Image-Audio)")
  if not domains:
    domains.append("Voice Search & Assistant")

  styles: List[str] = []
  is_dictation = (
      "librispeech" in dlow
      or "fleurs" in dlow
      or "flickr8k" in dlow
      or "spokencoco" in dlow
      or "dictation" in dlow
      or "dictation" in raw_dom_set
      or "read" in raw_dom_set
  )
  if is_dictation:
    styles.append("Dictation")
  elif (
      "earnings22" in dlow
      or "voxpopuli" in dlow
      or dlow.startswith("svq")
      or dlow.startswith("speechmassive")
  ):
    styles.append("Spontaneous")

  durations: List[str] = []
  is_long = (
      (dlow.startswith("aaearnings22") and "chunked" not in dlow)
      or "long" in raw_dom_set
      or "long-form" in raw_dom_set
  )
  if is_long:
    durations.append("Long")
  else:
    durations.append("Short")

  return {
      "domains": domains,
      "styles": styles,
      "durations": durations,
  }


TASK_SUBSET_ORDER: Dict[str, List[str]] = {
    "classification": [
        "Birdset",
        "FSD50KTest",
        "SVQSpeakerGender",
        "SpeechMassiveSpeakerGender",
        "SpeechMassiveIntent",
    ],
    "clustering": [
        "Birdset",
        "FSD50KTest",
        "SVQClustering",
    ],
    "reasoning": [
        "SVQSpanInLang",
        "SVQSpanCrossLang",
    ],
    "reranking": [
        "SVQQuery",
    ],
    "retrieval": [
        "Flickr8k",
        "SpokenCoco",
        "SVQDocumentInLang",
        "SVQDocumentCrossLang",
        "SVQDocumentSmallIndex",
        "SVQPassageInLang",
        "SVQPassageCrossLang",
    ],
    "segmentation": [
        "SVQSalientTermSegmentation",
        "SVQSalientTermReranking",
    ],
    "transcription": [
        "SVQSpeech",
        "LibriSpeech",
        "Fleurs",
        "AAEarnings22",
        "AAVoxPopuli",
    ],
}


def get_task_subset(task_key: str, dataset_name: str) -> str:
  """Maps an individual dataset name into its UI task subset group."""
  tkey = (task_key or "").strip().lower()
  dname = (dataset_name or "").strip()
  dlow = dname.lower()

  if tkey == "classification":
    if dlow.startswith("birdset"):
      return "Birdset"
    if dlow.startswith("fsd50k"):
      return "FSD50KTest"
    if dlow.startswith("svq") and "speakergender" in dlow:
      return "SVQSpeakerGender"
    if dlow.startswith("speechmassive") and "speakergender" in dlow:
      return "SpeechMassiveSpeakerGender"
    if dlow.startswith("speechmassive") and "intent" in dlow:
      return "SpeechMassiveIntent"
  elif tkey == "clustering":
    if dlow.startswith("birdset"):
      return "Birdset"
    if dlow.startswith("fsd50k"):
      return "FSD50KTest"
    if dlow.startswith("svq"):
      return "SVQClustering"
  elif tkey == "reasoning":
    if "spaninlang" in dlow:
      return "SVQSpanInLang"
    if "spancrosslang" in dlow:
      return "SVQSpanCrossLang"
  elif tkey == "reranking":
    if "query" in dlow and dlow.startswith("svq"):
      return "SVQQuery"
  elif tkey == "retrieval":
    if dlow.startswith("flickr8k"):
      return "Flickr8k"
    if dlow.startswith("spokencoco"):
      return "SpokenCoco"
    if "smallindex" in dlow and dlow.startswith("svq"):
      return "SVQDocumentSmallIndex"
    if "documentinlang" in dlow and dlow.startswith("svq"):
      return "SVQDocumentInLang"
    if "documentcrosslang" in dlow and dlow.startswith("svq"):
      return "SVQDocumentCrossLang"
    if "passageinlang" in dlow and dlow.startswith("svq"):
      return "SVQPassageInLang"
    if "passagecrosslang" in dlow and dlow.startswith("svq"):
      return "SVQPassageCrossLang"
  elif tkey == "segmentation":
    if "salienttermsegmentation" in dlow:
      return "SVQSalientTermSegmentation"
    if "salienttermreranking" in dlow:
      return "SVQSalientTermReranking"
  elif tkey == "transcription":
    if dlow.startswith("svq"):
      return "SVQSpeech"
    if dlow.startswith("librispeech"):
      return "LibriSpeech"
    if dlow.startswith("fleurs"):
      return "Fleurs"
    if dlow.startswith("aaearnings22"):
      return "AAEarnings22"
    if dlow.startswith("aavoxpopuli"):
      return "AAVoxPopuli"

  return dname


def get_available_task_subsets(
    task_key: str, available_datasets: List[str]
) -> List[str]:
  """Returns ordered subset names present in available_datasets for a task tab."""
  seen = {get_task_subset(task_key, d) for d in available_datasets}
  ordered = [
      s
      for s in TASK_SUBSET_ORDER.get((task_key or "").strip().lower(), [])
      if s in seen
  ]
  extras = sorted(seen - set(ordered))
  return ordered + extras


def expand_task_subsets(
    task_key: str,
    selected_subsets: Optional[List[str]],
    available_datasets: List[str],
) -> List[str]:
  """Expands selected task subsets into ordered matching dataset column names."""
  if selected_subsets is None:
    return list(available_datasets)
  selected_set = set(selected_subsets)
  return [
      d
      for d in available_datasets
      if get_task_subset(task_key, d) in selected_set
  ]


# ---------------------------------------------------------------------------
# UI Column Definitions & Metadata Taxonomies
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class ColumnConfig:
  """Configuration descriptor for a leaderboard table column."""

  id: str
  label: str
  datatype: str  # "str", "number", "markdown", "bool"
  displayed_by_default: bool = True
  never_hidden: bool = False
  hidden: bool = False


OVERALL_COLUMNS: List[ColumnConfig] = [
    ColumnConfig("model_type_symbol", "T", "str", True, never_hidden=True),
    ColumnConfig("model", "Model", "markdown", True, never_hidden=True),
    ColumnConfig(
        "overall_svq", "Overall SVQ ⬆️", "number", True, never_hidden=True
    ),
    ColumnConfig("classification", "Classification ⬆️", "number", True),
    ColumnConfig("clustering", "Clustering ⬆️", "number", True),
    ColumnConfig("reasoning", "Reasoning ⬆️", "number", True),
    ColumnConfig("reranking", "Reranking ⬆️", "number", True),
    ColumnConfig("retrieval", "Retrieval ⬆️", "number", True),
    ColumnConfig("segmentation", "Segmentation ⬆️", "number", False),
    ColumnConfig("transcription", "Transcription ⬇️", "number", True),
    ColumnConfig("model_type", "Type", "str", False),
    ColumnConfig("architecture", "Architecture", "str", False),
    ColumnConfig("precision", "Precision", "str", False),
    ColumnConfig("params", "#Params (B)", "number", False),
    ColumnConfig("license", "Hub License", "str", False),
    ColumnConfig("still_on_hub", "Available on Hub", "bool", False),
]


@dataclasses.dataclass(frozen=True)
class ModelTypeDetail:
  name: str
  symbol: str


class ModelType(Enum):
  """Model training/tuning type."""

  PT = ModelTypeDetail("pretrained", "🟢")
  FT = ModelTypeDetail("fine-tuned", "🔶")
  IFT = ModelTypeDetail("instruction-tuned", "⭕")
  RL = ModelTypeDetail("RL-tuned", "🟦")
  UNKNOWN = ModelTypeDetail("", "?")

  def to_str(self, separator: str = " ") -> str:
    return f"{self.value.symbol}{separator}{self.value.name}"

  @staticmethod
  def from_str(type_str: str) -> ModelType:
    if not type_str:
      return ModelType.UNKNOWN
    type_lower = type_str.lower()
    if "fine-tuned" in type_lower or "🔶" in type_str:
      return ModelType.FT
    if "pretrained" in type_lower or "🟢" in type_str:
      return ModelType.PT
    if "rl-tuned" in type_lower or "🟦" in type_str:
      return ModelType.RL
    if "instruction-tuned" in type_lower or "⭕" in type_str:
      return ModelType.IFT
    return ModelType.UNKNOWN


NON_DATASET_COLS: frozenset[str] = frozenset({
    "Model",
    "Tags",
    "Task Average",
    "entry_id",
    "top_model",
    "sub_config",
    "url",
    "Rank",
})
