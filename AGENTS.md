# AGENTS.md - Massive Sound Embedding Benchmark (MSEB)

Instructions for coding agents (Antigravity, Gemini CLI, ADK, and compatible
clients) working in `https://github.com/google-research/mseb`.

## Overview & Repository Layout

MSEB evaluates speech, audio, and multimodal models across classification,
clustering, reasoning, reranking, retrieval, segmentation, stability,
reconstruction, and transcription
(`https://huggingface.co/spaces/google/mseb-leaderboard`).

In a GitHub checkout, the Python package lives under `mseb/`:

- `mseb/encoder.py`, `mseb/encoders/`: `MultiModalEncoder`,
  `CollectionEncoder`, `CascadeEncoder`, encoder implementations, and
  `mseb/encoders/registration/` (`EncoderMetadata` auto-discovery).
- `mseb/dataset.py`, `mseb/datasets/`: dataset loaders
  (`SimpleVoiceQuestionsDataset` for `google/mseb_svq`, `FSD50KDataset`,
  `SpeechMassiveDataset`, `BirdsetDataset`, `Flickr8kDataset`,
  `SpokenCocoDataset`, `DoppelgangerDataset`).
- `mseb/task.py`, `mseb/tasks/`: `MSEBTask` subclasses discovered via
  `mseb.tasks.get_name_to_task()`, plus task and dataset docs in `docs/`.
- `mseb/track.py`, `mseb/tracks/`: grouped evaluation suites (`asr`,
  `retrieval`, `generative`) at three sizes (`Size.DEBUG`, `Size.COMPACT`,
  `Size.FULL`).
- `mseb/scripts/`: `run_task` console script plus helper modules invoked via
  `python -m mseb.scripts.<name>` (`run_task_setup`, `partition_results`,
  `flatten_results`).
- `mseb/leaderboard/`: Gradio leaderboard app (`app.py`), submission validator
  CLI (`validate_results.py`), JSONL parser (`src/data/parser.py`), and score
  aggregator (`src/data/aggregator.py`).
- `mseb/results/<model>/`: published leaderboard submissions (`model.json` and
  `<TaskName>.jsonl`).
- `mseb/testdata/`: small audio, JSONL, and checkpoint fixtures
  (`utt_index.jsonl`, `utts_test.array_record`, `svq_mini/`, `tiny.en.pt`) for
  fast hermetic smoke checks.

## Environment & Installation Rules

1. **Use a fresh virtualenv and editable install (not PyPI `0.1.0`):**
   PyPI `mseb==0.1.0` predates encoder auto-discovery
   (`mseb.encoders.registration`), `mseb.tracks`, and `*Debug`/`*Compact` task
   variants, and pulled in Graphite `whisper` (`whisper.py`), which shadows
   `openai-whisper` (`module 'whisper' has no attribute 'load_model'`). Always
   create a clean virtualenv and install from your git clone:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev]"
   ```
2. **Optional extras (`pyproject.toml`):**
   - Large-corpus ScaNN search (`--allow_scann`): `pip install -e ".[scann]"`
   - SentenceTransformers / EmbeddingGemma 2:
     `pip install -e ".[sentence-transformers]"`
   - Salient-term segmentation (`SpacyRetokenizer`):
     `pip install -e ".[spacy]"`
   - SoundStream LiteRT encoder: `pip install -e ".[litert]"`
3. **CPU-only Linux hosts:** Pre-install CPU PyTorch wheels before
   `pip install -e .` to avoid downloading multi-GB CUDA wheels:
   ```bash
   pip install torch torchvision torchaudio \
     --index-url https://download.pytorch.org/whl/cpu
   ```

## Core Architecture & Gotchas

- **Encoder registration (`mseb/encoders/registration/`):**
  `from mseb.encoders import registration` imports every module in
  `mseb/encoders/registration/`, catching `ModuleNotFoundError` for uninstalled
  optional packages. Pass flag-backed constructor arguments inside a `lambda`
  (`params=lambda: dict(model_path=_MY_FLAG.value)`) so `absl.flags` are read
  after CLI parsing, and keep heavy/optional library imports inside `_setup()`.
- **Dataset base-path precedence (`mseb/dataset.py`):** `base_path` constructor
  argument > `--dataset_basepath` CLI flag > `default_basepath` in
  `dataset.get_base_path()` (`None` in open-source builds). Download public
  datasets locally (for example `google/mseb_svq` from Hugging Face) and pass
  `--dataset_basepath=/path/to/data`.
- **Runner & task caches (`--runner_cache_basepath`, `--task_cache_basepath`):**
  `DirectRunner` reuses existing `embeddings*` files in
  `--runner_cache_basepath`, so give every `(encoder, task)` pair its own
  directory (`.../cache/<task>`). `Classification`, `Reasoning`, `Reranking`,
  and `Retrieval` tasks also require `--task_cache_basepath` during `setup()`
  (default `None`, raising `TypeError` if omitted) and do not namespace setup
  artifacts by encoder; give each encoder its own `--task_cache_basepath`
  (`.../task_cache`) and delete both caches after model or flag changes.
- **Whisper flag gotcha (`mseb/encoders/registration/whisper.py`):**
  `whisper_speech_to_text`, `whisper_pooled`, `whisper_base_pooled_mean`,
  `whisper_forced_alignment`, and `whisper_joint` read `--whisper_model_path`
  (default `"large-v3"`, accepting Whisper size names or a local `.pt` path
  like `mseb/testdata/tiny.en.pt`). By contrast, `whisper_base_speech_to_text`,
  `whisper_base_pooled_last`, `whisper_base_pooled_max`, and
  `whisper_base_joint` hardcode `model_path="base"`.
- **Staged verification (`testdata` -> `Debug` -> `Compact` / `Full`):** Never
  launch a full multi-hour suite cold. Verify encoder wiring on
  `mseb/testdata/` or a `*Debug` task first, check that any emitted error-rate
  metrics (`NoResultRate`, `MissingResultRate`, `InvalidResultRate`) are `0.0`,
  and ask the user before downloading large datasets/checkpoints, starting long
  GPU runs, or opening a GitHub PR.

## Workflows & Skills (`.agents/skills/`)

Load the matching skill before starting one of these workflows:

- **Add a new model or encoder**:
  [`mseb-add-encoder`](.agents/skills/mseb-add-encoder/SKILL.md)
- **Run & validate evaluations (SVQ, Whisper, tracks, GPU runs)**:
  [`mseb-run-eval`](.agents/skills/mseb-run-eval/SKILL.md)
- **Format, validate, preview & submit leaderboard results**:
  [`mseb-submit-results`](.agents/skills/mseb-submit-results/SKILL.md)

## Code Style & Testing

- Follow Google Python style: **2-space indentation**, **80-character line
  limit** (`pyink` config in `pyproject.toml`), type annotations, and
  `absl.flags` / `absl.app` for CLI scripts.
- Run unit tests with `pytest -vv mseb/encoders/<your_encoder>_test.py` and
  `pytest -vv mseb/encoders/encoder_registry_test.py` (or
  `pytest -vv -m "not optional"` for the core CI suite).
- Never commit API keys, downloaded datasets, `.venv` directories, runner
  caches, or unapproved model weights.
