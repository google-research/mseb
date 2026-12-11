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

import re
from typing import Dict, Optional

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

The **Massive Sound Embedding Benchmark (MSEB)** evaluates speech, audio, and multimodal foundation models across __MSEB_SCOPE__.

> **Preview:** This is a preview of the MSEB Leaderboard. We aim to first doublecheck all results and make sure they are fully replicable before it is made generally available. Please notify mseb-dev@google.com if there are any issues.

**Resources:** [NeurIPS 2025 Paper ↗](https://proceedings.neurips.cc/paper_files/paper/2025/file/2c878aec1c052a835511c262033ad348-Paper-Datasets_and_Benchmarks_Track.pdf) &bull; [NeurIPS Poster ↗](https://neurips.cc/virtual/2025/loc/san-diego/poster/121597) &bull; [GitHub Repository ↗](https://github.com/google-research/mseb) &bull; [Documentation ↗](https://github.com/google-research/mseb/tree/main/docs)

**Views:** **Benchmarks** ranks models overall and per task family, with per-dataset columns and a Filters pane for models and task subsets. **Models** and **Tasks** list every model and evaluation dataset. **Analysis** charts results by language group and acoustic condition.

---

## MSEB Tasks

### 1. 🏷️ Classification (↑ Higher is better)
- **Objective:** Categorize spoken utterances or acoustic event recordings into target discrete classes (single-label multi-class or multi-label).
- **Primary Metric:** `Accuracy` (for multi-class) / `mAP` (Mean Average Precision for multi-label).
- **Datasets:** SVQ Speaker Gender Classification (26 locales), Speech-MASSIVE Intent & Speaker Gender Classification (24 datasets across 12 languages), BirdSet bioacoustic classification (HSN, NBP, POW), and FSD50K sound event classification (commercially licensed test split).__INTERNAL_CLASSIFICATION__

### 2. 👥 Clustering (↑ Higher is better)
- **Objective:** Unsupervised grouping of acoustic embedding representations to discover latent speaker identities or acoustic clusters using MiniBatch K-Means.
- **Primary Metric:** `V-Measure` (harmonic mean of Homogeneity and Completeness).
- **Datasets:** SVQ Speaker Clustering (26 locales), BirdSet bioacoustic clustering (HSN, NBP, POW), and FSD50K sound event clustering (commercially licensed test split).__INTERNAL_CLUSTERING__

### 3. 🧠 Reasoning (↑ Higher is better)
- **Objective:** Spoken question answering and contextual text span identification given spoken audio inputs.
- **Primary Metric:** `GmeanF1` (Geometric Mean F1 score balancing answer vs no-answer questions: √(F1_NoAnswer × F1_Answer)).
- **Datasets:** SVQ In-Language Span Reasoning (17 locales) and SVQ Cross-Language Span Reasoning (19 locales).__INTERNAL_REASONING__

### 4. 🔀 Reranking (↑ Higher is better)
- **Objective:** Re-rank candidate textual hypotheses/transcripts given a spoken audio embedding to place the true transcript at rank 1.
- **Primary Metric:** `MAP` (Mean Average Precision); `MRR` is also reported.
- **Datasets:** SVQ Query Reranking (26 locales).__INTERNAL_RERANKING__

### 5. 🔍 Retrieval (↑ Higher is better)
- **Objective:** Nearest-neighbor embedding search across large document, passage, and speech corpora (e.g. ScaNN indexing).
- **Primary Metric:** `MRR` (Mean Reciprocal Rank); `Recall@10` and `NDCG@10` are also reported.
- **Datasets:** SVQ Document Retrieval (full and small indexes) and Passage Retrieval, in-language and cross-language (26 locales), plus Flickr8k image and speech retrieval.__INTERNAL_RETRIEVAL__

### 6. ✂️ Segmentation (↑ Higher is better) — coming soon, no results yet
- **Objective:** Detect precise temporal boundaries (start/end timestamps within tolerance τ) and classify salient spoken terms.
- **Primary Metric:** `TimestampsAndEmbeddingsAccuracy` (Overall Accuracy requiring both timestamp alignment and correct label identification).
- **Datasets:** SVQ Salient Term Segmentation (26 locales).

### 7. ✍️ Transcription (↓ Lower WER is better; Task Average = 100 − WER, i.e. word accuracy ↑)
- **Objective:** Automatic speech recognition (ASR) converting spoken audio into verbatim text.
- **Primary Metric:** `WER` (Word Error Rate: (S + D + I) / N).
- **Datasets:** SVQ Speech Transcription (26 locales), FLEURS (21 locales), and LibriSpeech (dev/test, clean/other). SVQ records also carry WER under clean audio, media noise, traffic noise, and background speech (see **Analysis**).__INTERNAL_TRANSCRIPTION__

---

## Macro-Averaging Methodology

1. **Orientation Normalization:**
   - For higher-is-better metrics (Accuracy, VMeasure, GmeanF1, MAP, MRR), scores `[0, 1]` are scaled to percentages `[0, 100]`.
   - For lower-is-better error metrics (WER, SER), scores are inverted and clamped at 0: `max(0, 100 − WER%)` (for Transcription, applied to the task's mean WER).
   - For distance metrics (CED, FAD), scores are mapped smoothly: `100 / (1 + distance)`.
2. **Task & Overall Averaging:**
   - For each model and task, the mean is computed over all of the task's active datasets in scope; datasets a model was not evaluated on are imputed as `0.0` (`100%` WER for Transcription), so missing results lower the score rather than being skipped.
   - The **Average ↑** score is computed across active tasks in scope (treating unevaluated tasks as `0.0`), and updates dynamically as you change the Model and Task Filters.

---

## Model Configurations & Subfolders

Models with multiple ASR backends or prompting strategies appear as distinct rows:
- `base_model` (e.g. `gemini-2.5-flash`): Direct audio input / default model architecture.
- `base_model (asr=truth)`: Oracle cascade using ground-truth reference transcripts (hidden by default; turn on **Show asr=truth results** under Model Filters).
- `base_model (asr=whisper)` / `base_model (asr=whisper-large-v3)`: Audio cascade using Whisper ASR transcripts.
- `base_model (asr=gpt-4o-transcribe)`: Audio cascade using GPT-4o transcripts.

---

## ✉️ Submission Instructions

To add or update a model on the MSEB Leaderboard:

1. **Run the evaluations** with `run_task` in whichever way suits you:
   - **Locally or on a GPU VM:** clone [`google-research/mseb`](https://github.com/google-research/mseb), install it in editable mode (`pip install -e ".[dev]"`), and run `run_task`.
   - **In Google Colab:** start from the notebooks in [`mseb/colab/`](https://github.com/google-research/mseb/tree/main/mseb/colab) (`encoder.ipynb`, `svq.ipynb`, `benchmark.ipynb`), which walk through encoders, data, and a full evaluation run.
   - **With a coding agent:** open the repository in your agent; `AGENTS.md` and the skills in `.agents/skills/` (`mseb-add-encoder`, `mseb-run-eval`, `mseb-submit-results`) guide it through adding an encoder, running evaluations, and packaging results.
2. **Package the results:** add `mseb/results/<model-slug>/model.json` (`name`, `url`, `org`, `model_type`, `open_weights`, `architecture`, `params`) and place the `.jsonl` files under `mseb/results/<model-slug>/` (or `mseb/results/<model-slug>/asr=<asr-model>/` for ASR-cascade runs).
3. **Validate locally:** `python mseb/leaderboard/validate_results.py --model=<model-slug>` checks that every `.jsonl` parses and that error-rate metrics (`NoResultRate`, `MissingResultRate`, `InvalidResultRate`) are `0.0`.
4. **Open a Pull Request** to [`google-research/mseb`](https://github.com/google-research/mseb) with the `mseb` commit, dataset revision, hardware, and `run_task` commands in the description (see `CONTRIBUTING.md`). Results are added to the leaderboard once maintainers have checked that they can be reproduced.
5. **Questions?** Contact mseb-dev@google.com.
"""

# Datasets shown only on the internal leaderboard (stripped from exports).
_INTERNAL_DATASETS: Dict[str, str] = {
}


def render_about_markdown(kpis: Optional[Dict[str, int]] = None) -> str:
  """Returns ABOUT_MARKDOWN with live scope counts (matching the hero KPIs).

  Args:
    kpis: ``compute_filtered_views(...)["kpis"]``; generic wording if None.

  Returns:
    The About/Home markdown.
  """
  if kpis:
    scope = (
        f"{kpis.get('total_types', 0)} active task families,"
        f" {kpis.get('total_tasks', 0)} evaluation datasets, and"
        f" {kpis.get('total_langs', 0)} language locales"
    )
  else:
    scope = "multiple task families, evaluation datasets, and language locales"

  def internal_note(match: re.Match[str]) -> str:
    extra = _INTERNAL_DATASETS.get(match.group(1))
    return f"\n- **Internal-only datasets:** {extra}." if extra else ""

  text = ABOUT_MARKDOWN.replace("__MSEB_SCOPE__", scope)
  return re.sub(r"__INTERNAL_([A-Z]+)__", internal_note, text)


def create_about_tab() -> gr.TabItem:
  """Constructs the About & Documentation tab."""
  with gr.TabItem("About", id="tab-about"):
    gr.Markdown(render_about_markdown(), elem_classes=["markdown-text"])

    with gr.Accordion("BibTeX Citation", open=True):
      gr.Textbox(
          value=CITATION_BUTTON_TEXT.strip(),
          label="Copy BibTeX Citation",
          lines=8,
          elem_id="citation-textbox",
          show_copy_button=True,
          interactive=False,
      )
