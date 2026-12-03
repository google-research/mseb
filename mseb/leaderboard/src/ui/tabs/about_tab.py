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

"""About & Documentation Tab for the MSEB Gradio Leaderboard."""

from __future__ import annotations

import gradio as gr

CITATION_BUTTON_TEXT = r"""
@inproceedings{heigold2025mseb,
  title={{Massive Sound Embedding Benchmark (MSEB)}},
  author={Heigold, Georg and Variani, Ehsan and Bagby, Tom and Allauzen, Cyril and Ma, Ji and Kumar, Shankar and Riley, Michael},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2025}
}
"""

ABOUT_MARKDOWN = """
## About Massive Sound Embedding Benchmark (MSEB)

The **Massive Sound Embedding Benchmark (MSEB)** evaluates speech, audio, and multimodal foundation models across 7 task families, 330+ evaluation datasets, and dozens of languages and acoustic domains.

**Resources:** [NeurIPS 2025 Paper ↗](https://proceedings.neurips.cc/paper_files/paper/2025/file/2c878aec1c052a835511c262033ad348-Paper-Datasets_and_Benchmarks_Track.pdf) &bull; [NeurIPS Poster ↗](https://neurips.cc/virtual/2025/loc/san-diego/poster/121597) &bull; [GitHub Repository ↗](https://github.com/google-research/mseb) &bull; [Documentation ↗](https://github.com/google-research/mseb/tree/main/docs)

---

## MSEB Tasks

### 1. 🏷️ Classification (⬆️ Higher is better)
- **Objective:** Categorize spoken utterances or acoustic event recordings into target discrete classes (single-label multi-class or multi-label).
- **Primary Metric:** `Accuracy` (for multi-class) / `mAP` (Mean Average Precision for multi-label).
- **Datasets:** SVQ Multilingual Speaker Gender Classification (26 locales), Speech-MASSIVE Intent & Gender Classification (24 datasets across 12 languages), and Bioacoustic / Sound Event Classification (BirdSet HSN/NBP/POW, FSD50K).

### 2. 👥 Clustering (⬆️ Higher is better)
- **Objective:** Unsupervised grouping of acoustic embedding representations to discover latent speaker identities or acoustic clusters using MiniBatch K-Means.
- **Primary Metric:** `V-Measure` (harmonic mean of Homogeneity and Completeness).
- **Datasets:** SVQ Multilingual Speaker Clustering (26 locales) and Bioacoustic / Sound Event Clustering (BirdSet, FSD50K).

### 3. 🧠 Reasoning (⬆️ Higher is better)
- **Objective:** Spoken question answering and contextual text span identification given spoken audio inputs.
- **Primary Metric:** `GmeanF1` (Geometric Mean F1 score balancing answer vs no-answer questions: √(F1_NoAnswer × F1_Answer)).
- **Datasets:** SVQ In-Language Span Reasoning (17 locales) and SVQ Cross-Language Span Reasoning (10 locales).

### 4. 🔀 Reranking (⬆️ Higher is better)
- **Objective:** Re-rank candidate textual hypotheses/transcripts given a spoken audio embedding to place the true transcript at rank 1.
- **Primary Metric:** `mAP` / `MAP` (Mean Average Precision) and `MRR`.
- **Datasets:** SVQ Multilingual Query Reranking across 26 languages and dialects.

### 5. 🔍 Retrieval (⬆️ Higher is better)
- **Objective:** Nearest-neighbor embedding search across large document, passage, and speech corpora (e.g. ScaNN indexing).
- **Primary Metric:** `MRR` (Mean Reciprocal Rank), `Recall@10`, `NDCG@10`.
- **Datasets:** 112 datasets including Document In-Language & Cross-Language Retrieval, Passage In-Language & Cross-Language Retrieval, Small Index evaluations, and Multimodal Audio-Visual Retrieval (Flickr8k, SpokenCOCO).

### 6. ✂️ Segmentation (⬆️ Higher is better)
- **Objective:** Detect precise temporal boundaries (start/end timestamps within tolerance τ) and classify salient spoken terms.
- **Primary Metric:** `TimestampsAndEmbeddingsAccuracy` (Overall Accuracy requiring both timestamp alignment and correct label identification).
- **Datasets:** SVQ Multilingual Salient Term Segmentation across 26 languages.

### 7. ✍️ Transcription (⬇️ Lower is better)
- **Objective:** Automatic speech recognition (ASR) converting spoken audio into verbatim text.
- **Primary Metric:** `WER` (Word Error Rate: (S + D + I) / N).
- **Datasets:** SVQ Speech Transcription across 26 languages and dialects, Artificial Analysis Earnings22 & VoxPopuli, LibriSpeech, and FLEURS.

---

## Macro-Averaging Methodology

1. **Orientation Normalization:**
   - For higher-is-better metrics (Accuracy, VMeasure, GmeanF1, MAP, MRR), scores `[0, 1]` are scaled to percentages `[0, 100]`.
   - For lower-is-better error metrics (WER, SER), scores are inverted: `max(0, 100 − WER%)`.
   - For distance metrics (CED, FAD), scores are mapped smoothly: `100 / (1 + distance)`.
2. **Task & Overall Averaging:**
   - For each model and task, the Overall category column shows the mean of evaluated dataset scores across the active scope (raw `WER%` for Transcription). Each task tab's **Task Average** averages across all active datasets in that tab (treating missing datasets as `0.0` for higher-is-better tasks and `100.0` for lower-is-better tasks such as Transcription WER, then inverting lower-is-better Task Averages via `max(0, 100 − avg_WER%)`).
   - The **Average ⬆️** score is computed across active tasks in scope (treating missing higher-is-better tasks as `0.0` and missing lower-is-better tasks as `100.0` -> `0.0` normalized), and updates dynamically as you toggle Model and Task filters.

---

## Model Configurations & Subfolders

Models with multiple ASR backends or prompting strategies appear as distinct rows:
- `base_model` (e.g. `gemini-2.5-flash`): Direct audio input / default model architecture.
- `base_model (asr=truth)`: Oracle cascade using ground-truth reference transcripts (hidden by default; enable in Model Filters).
- `base_model (asr=whisper)`: Audio cascade using Whisper ASR transcripts.
- `base_model (asr=gpt-4o-transcribe)`: Audio cascade using GPT-4o transcripts.

---

## ✉️ Submission Instructions

To submit your model to the MSEB Leaderboard:

1. Clone [`google-research/mseb`](https://github.com/google-research/mseb), install in editable mode (`pip install -e ".[dev]"`), and run `run_task` (directly or with a coding agent via `AGENTS.md` and `.agents/skills/`).
2. Add `mseb/results/<model-slug>/model.json` and your validated `<TaskName>.jsonl` files, verify them locally with `python mseb/leaderboard/validate_results.py --model=<model-slug>`, and open a Pull Request to [`google-research/mseb`](https://github.com/google-research/mseb) (see `CONTRIBUTING.md`).
3. Questions? Contact mseb-dev@google.com.
"""


def create_about_tab() -> gr.TabItem:
  """Constructs the About & Documentation tab."""
  with gr.TabItem("About", id="tab-about"):
    gr.Markdown(ABOUT_MARKDOWN, elem_classes=["markdown-text"])

    with gr.Accordion("BibTeX Citation", open=True):
      gr.Textbox(
          value=CITATION_BUTTON_TEXT.strip(),
          label="Copy BibTeX Citation",
          lines=8,
          elem_id="citation-textbox",
          show_copy_button=True,
          interactive=False,
      )
