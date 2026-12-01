---
name: mseb-submit-results
description: >-
  Organizes validated MSEB evaluation JSONLs and model.json under
  mseb/results/<model>/, runs the leaderboard parser and aggregator checks,
  launches an optional local Gradio leaderboard preview, and prepares a GitHub
  Pull Request to google-research/mseb. Use when packaging evaluation outputs
  for the MSEB Leaderboard, previewing a model's leaderboard scores locally, or
  submitting a model PR. Don't use for implementing encoders (use
  mseb-add-encoder) or running benchmark evaluations (use mseb-run-eval).
---

# Package, Preview & Submit Leaderboard Results (`mseb-submit-results`)

## 1. Submission Layout (`mseb/results/<model-slug>/`)

`google-research/mseb` (`mseb/results/`) is the version-controlled source of
truth that replicates to GitHub Pages and the Hugging Face Space
(`https://huggingface.co/spaces/google/mseb-leaderboard`).

- **Standard / direct audio models:**
  ```text
  mseb/results/<model-slug>/
    model.json
    SVQEnUsSpeechTranscription.jsonl
    SVQClusteringEnUs.jsonl
    ...
  ```
- **ASR-cascade sub-configurations (`asr=<asr-model>` or `asr=truth`):**
  Place cascade JSONLs inside a subfolder under the base model directory so the
  leaderboard renders `<Model Name> (asr=<asr-model>)`:
  ```text
  mseb/results/<model-slug>/
    model.json
    asr=whisper-large-v3/
      SVQEnUsQueryReranking.jsonl
      SVQEnUsSpanInLangReasoning.jsonl
  ```
- **Full-size tasks only:** Official leaderboard submissions must contain
  `Full` task results (never `*Debug` or `*Compact` smoke-test files).

## 2. Partition Full-Track Outputs & Create `model.json`

1. First validate every raw `FULL`-track `.jsonl` file so any emitted
   error-rate metrics (`NoResultRate`, `MissingResultRate`,
   `InvalidResultRate`) equal `0.0` (see `mseb-run-eval`).
2. Partition Stage 3 `FULL` outputs by `(encoder_name, task_metadata.name)`
   using `partition_results` (never point `--input_glob` at `./runs/debug/`):
   ```bash
   python -m mseb.scripts.partition_results \
     --input_glob="./runs/*_FULL/raw/*.jsonl" \
     --output_dir="/tmp/mseb_partitioned"
   ```
   Move the partitioned `<TaskName>.jsonl` files into
   `mseb/results/<model-slug>/` (or
   `mseb/results/<model-slug>/asr=<asr-model>/`).
3. Create `mseb/results/<model-slug>/model.json` with the public display name
   and model card / paper URL:
   ```json
   {
     "name": "my-model-v1",
     "url": "https://huggingface.co/my-org/my-model-v1"
   }
   ```

## 3. Validate with the Leaderboard Parser & Aggregator

Reject accidentally staged `*Debug`/`*Compact` files and run the leaderboard's
discovery, parser, and table builder across every `<model-slug>` row:

```bash
PYTHONPATH=mseb/leaderboard python -c "
import glob, os, sys
from src.data.aggregator import build_leaderboard_tables

slug = 'my-model-v1'  # Replace with your <model-slug> directory name
non_full = [
    p for p in glob.glob(f'mseb/results/{slug}/**/*.jsonl', recursive=True)
    if os.path.basename(p).endswith(('Debug.jsonl', 'Compact.jsonl'))
]
if non_full:
  print('ERROR: Debug/Compact JSONLs in results:', non_full, file=sys.stderr)
  sys.exit(1)

data = build_leaderboard_tables(results_dir='mseb/results')
matches = data.overall_df[data.overall_df['top_model'] == slug]
if matches.empty:
  print(f'ERROR: {slug!r} was not discovered in mseb/results', file=sys.stderr)
  sys.exit(1)
print('=== Overall Leaderboard Row(s) ===')
print(matches.to_string(index=False))
for task_key, df in data.task_dfs.items():
  if not df.empty and 'top_model' in df.columns:
    t_match = df[df['top_model'] == slug]
    for _, row in t_match.iterrows():
      eid, avg = row['entry_id'], row['Task Average']
      print(f'Task [{task_key}] ({eid}): Task Average = {avg}')
"
```

Also run the aggregator unit tests (no extra dependencies beyond `.[dev]`):

```bash
PYTHONPATH=mseb/leaderboard pytest -vv \
  mseb/leaderboard/src/data/aggregator_test.py
```

## 4. Preview Locally in Gradio (Optional)

To inspect your model interactively in the full multi-tab MSEB Leaderboard UI
before opening a PR:

```bash
pip install -r mseb/leaderboard/requirements.txt
MSEB_RESULTS_DIR="$PWD/mseb/results" python mseb/leaderboard/app.py
```

Open `http://localhost:7860` and check the **Overall** tab and each evaluated
task tab.

## 5. Pre-PR Checklist & Opening the Pull Request

Ask the human author for confirmation before pushing a branch or opening a
GitHub PR:

- [ ] **Google CLA signed** at `https://cla.developers.google.com/`.
- [ ] **Human review & authorship:** A human author has reviewed the numbers
  and commands; do **not** list AI tools as an author or co-author.
- [ ] **Clean git diff (`git status`):** Only `mseb/results/<model-slug>/**`
  (and any intentional encoder registration files) are staged; no `.venv`,
  runner caches, downloaded datasets, or model weights.
- [ ] **Reproducibility metadata in PR description:** Record the `mseb` git
  commit / version, dataset revision (e.g. `google/svq` `2.0.0`), hardware
  used, and exact `run_task` command(s) so reviewers can reproduce the
  submission.
