---
name: mseb-run-eval
description: >-
  Downloads public MSEB datasets, runs single tasks or structured tracks
  (Debug, Compact, Full) with run_task, and validates output JSONL metrics (such
  as SVQ + Whisper transcription, clustering, classification, reranking, and
  retrieval). Use when running MSEB evaluations locally or on a GPU VM, testing
  an encoder end-to-end on SVQ or other public datasets, resuming interrupted
  runs, or checking evaluation results. Don't use for writing a new encoder
  class (use mseb-add-encoder) or opening a leaderboard PR (use
  mseb-submit-results).
---

# Run & Validate MSEB Evaluations (`mseb-run-eval`)

This skill targets the https://github.com/google-research/mseb repository.

## 1. Discover Available Encoders, Tasks, and Tracks

Verify exact registered names from an editable checkout
(`pip install -e ".[dev]"`):

```bash
python -c "
from mseb import tasks, track, tracks
from mseb.encoders import encoder_registry, registration

print('Tracks:', tracks.list_tracks())
for name in tracks.list_tracks():
  print(tracks.get_track_by_name(name).describe())
print('Whisper encoders:', [
    k for k in sorted(encoder_registry._REGISTRY) if 'whisper' in k
])
print('Total registered tasks:', len(tasks.get_name_to_task()))
"
```

- **Tracks (`mseb.tracks`):** `asr` (SVQ transcription), `retrieval`, and
  `generative`, each offering `Size.DEBUG` (2-15 tiny tasks for smoke checks),
  `Size.COMPACT` (~10% deterministic hash subsample per SVQ locale), and
  `Size.FULL` (leaderboard-grade evaluation).

## 2. Stage 1: Zero-Download Hermetic Smoke Check (`testdata`)

Before downloading multi-GB datasets or checkpoints, confirm the CLI, runner,
and Whisper/encoder stack work on checked-in `testdata` (`tiny.en.pt` +
`utt_index.jsonl` + `utts_test.array_record`):

```bash
SMOKE_DIR=$(mktemp -d)
export SMOKE_DIR
TESTDATA=$(python -c "
import collections, json, os, shutil
from etils import epath

td = os.fspath(epath.resource_path('mseb') / 'testdata')
out = os.path.join(os.environ['SMOKE_DIR'], 'svq_smoke')
os.makedirs(out, exist_ok=True)
for f in ('utt_index.jsonl', 'utts_test.array_record'):
  shutil.copyfile(os.path.join(td, f), os.path.join(out, f))
by_key = collections.defaultdict(list)
with open(os.path.join(out, 'utt_index.jsonl')) as fh:
  for line in fh:
    if line.strip():
      r = json.loads(line)
      by_key[(r['locale'], r['environment'])].append(r)
for (loc, env), recs in by_key.items():
  with open(os.path.join(out, f'utts_{loc}_{env}.jsonl'), 'w') as w:
    w.writelines(json.dumps(r) + '\n' for r in recs)
print(td)
")
run_task \
  --encoder=whisper_base_pooled_mean \
  --whisper_model_path="${TESTDATA}/tiny.en.pt" \
  --task=SVQClusteringEnUs \
  --dataset_basepath="${SMOKE_DIR}/svq_smoke" \
  --runner_cache_basepath="${SMOKE_DIR}/cache/whisper_clustering" \
  --results_jsonl="${SMOKE_DIR}/smoke_clustering.jsonl"
```

## 3. Stage 2: Download Public Dataset & Run `Debug` Split (SVQ + Whisper)

Ask the user before downloading large datasets or checkpoints. For Simple Voice
Questions (`https://huggingface.co/datasets/google/mseb_svq`), you can download
the English (`en_us`) and Finnish (`fi_fi`) `Debug`-track subsets plus shared
retrieval/span index tables (~2 GB) to verify `Debug` tasks and `Size.DEBUG`
tracks quickly, or omit `allow_patterns` for all 17 languages (`COMPACT` /
`FULL` tracks). Optionally pass `revision='<commit-sha>'` (or print the
resolved Hub commit SHA via `HfApi().dataset_info('google/mseb_svq').sha`) for
reproducible benchmark runs:

```bash
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='google/mseb_svq',
    repo_type='dataset',
    local_dir='./data/svq',
    allow_patterns=[
        'README.md',
        'utt_index.jsonl',
        'utts_en_us_*.parquet',
        'utts_fi_fi_*.parquet',
        'passage_retrieval_in_lang_index.parquet',
        'passage_retrieval_cross_lang_index.parquet',
        'document_retrieval_in_lang_small_index.parquet',
        'document_retrieval_cross_lang_small_index.parquet',
        'span_retrieval_in_lang_index.parquet',
        'span_retrieval_cross_lang_index.parquet',
    ],
)
"
```

Run `Debug` tasks first for both Whisper ASR (`whisper_speech_to_text`) and
Whisper pooled audio embeddings (`whisper_base_pooled_mean`):

```bash
mkdir -p ./runs/debug/raw ./runs/debug/task_cache
rm -rf ./runs/debug/cache

# 1) Speech Transcription (ASR) on SVQ en_us Debug
run_task \
  --encoder=whisper_speech_to_text \
  --whisper_model_path=base \
  --task=SVQEnUsSpeechTranscriptionDebug \
  --dataset_basepath=./data/svq \
  --runner_cache_basepath=./runs/debug/cache/whisper_asr_debug \
  --results_jsonl=./runs/debug/raw/SVQEnUsSpeechTranscriptionDebug.jsonl

# 2) Speaker Clustering on SVQ en_us Debug
run_task \
  --encoder=whisper_base_pooled_mean \
  --whisper_model_path=base \
  --task=SVQClusteringEnUsDebug \
  --dataset_basepath=./data/svq \
  --runner_cache_basepath=./runs/debug/cache/whisper_cluster_debug \
  --results_jsonl=./runs/debug/raw/SVQClusteringEnUsDebug.jsonl
```

### Dataset, Index & Multi-Track Gotchas

See `Core Architecture & Gotchas` in `AGENTS.md` for `--runner_cache_basepath`,
`--task_cache_basepath`, and `--whisper_model_path` rules. In addition:

- **Classification, Reasoning, Reranking & Retrieval setup:** Always pass an
  encoder-specific `--task_cache_basepath` (`./runs/<encoder>/task_cache`). To
  pre-build setup indexes separately before `run_task`, run
  `python -m mseb.scripts.run_task_setup` with `--encoder`, `--task`,
  `--batch_size=8` (`>= 1` required), `--dataset_basepath`, and
  `--task_cache_basepath`.
- **SVQ Retrieval indexes & ScaNN:** Track tasks use `passage_retrieval_*` and
  `document_retrieval_*_small_index.parquet` with brute-force search by default
  (`--allow_scann=False`). `pip install -e ".[scann]"` + `--allow_scann` is
  only needed for corpora of `>= 50,000` documents (such as full-Wikipedia
  `SVQ*Document*Retrieval` tasks using sharded
  `document_retrieval_*_index-*.parquet`).
- **Multi-dataset tracks (`retrieval`, `generative`):** While `asr` contains
  only SVQ tasks, `retrieval` and `generative` also include `FSD50K`,
  `SpeechMassive`, `SpokenCoco`, and `Birdset`. Filter to `SVQ*` tasks when
  passing `--dataset_basepath=./data/svq`, or run each dataset family against
  its own `--dataset_basepath`.

## 4. Stage 3: Run a Track (`Compact` or `Full`) with Safe Resume

Confirm compute device (`nvidia-smi` for GPU runs) and user approval before
launching `Compact` or `Full` suites (and re-run `snapshot_download` without
`allow_patterns` first if `./data/svq` only has the Stage 2 `en_us` + `fi_fi`
`Debug` subset). Loop over SVQ tasks in `mseb.tracks` with isolated
`--runner_cache_basepath` and `--task_cache_basepath`:

```bash
ENCODER=whisper_speech_to_text
TRACK=asr
SIZE=FULL  # DEBUG, COMPACT, or FULL
DATA_DIR=./data/svq
OUT_DIR=./runs/${ENCODER}_${SIZE}
mkdir -p "${OUT_DIR}/raw" "${OUT_DIR}/cache" "${OUT_DIR}/task_cache"

TASKS=$(python -c "
from mseb import track, tracks
t = tracks.get_track_by_name('${TRACK}')
print(' '.join(
    name for name in t.list_tasks(track.Size.${SIZE}) if name.startswith('SVQ')
))
")

for TASK in ${TASKS}; do
  OUT_FILE="${OUT_DIR}/raw/${TASK}.jsonl"
  if [ -s "${OUT_FILE}" ]; then
    echo "Skipping completed ${TASK}"
    continue
  fi
  run_task \
    --encoder="${ENCODER}" \
    --task="${TASK}" \
    --dataset_basepath="${DATA_DIR}" \
    --batch_size=8 \
    --task_cache_basepath="${OUT_DIR}/task_cache" \
    --runner_cache_basepath="${OUT_DIR}/cache/${TASK}" \
    --results_jsonl="${OUT_FILE}"
done
```

## 5. Validate Output JSONLs (Mandatory Check)

Every JSONL file must parse cleanly via `LeaderboardResult.from_json` and have
any emitted error-rate metrics (`NoResultRate`, `MissingResultRate`,
`InvalidResultRate`) equal to `0.0`. Multi-slice tasks write multiple lines to
one `.jsonl` file:

- `SVQ*SpeechTranscription*.jsonl`: **5 lines** (`sub_task_name ==
  "speech_transcription"` is overall WER across all 4 conditions; `:clean`,
  `:media_noise`, `:traffic_noise`, and `:background_speech` are per-condition
  slices, so do not overwrite a dict keyed only by `task_metadata.name` or you
  will keep `:background_speech` instead of overall WER!).
- `SVQClustering*.jsonl`: **3 lines** (`speaker_gender`, `speaker_age`,
  `speaker_id`).

Run this check on all generated JSONLs:

```bash
python -c "
import glob, sys
from mseb import leaderboard

bad = []
for path in sorted(glob.glob('./runs/**/*.jsonl', recursive=True)):
  with open(path) as f:
    lines = [line.strip() for line in f if line.strip()]
  if not lines:
    bad.append((path, 'empty file'))
    continue
  for line in lines:
    res = leaderboard.LeaderboardResult.from_json(line)
    scores = {s.metric: s.value for s in res.scores}
    for err_key in ('NoResultRate', 'MissingResultRate', 'InvalidResultRate'):
      if scores.get(err_key, 0.0) > 0.0:
        bad.append((path, f'{res.sub_task_name}: {err_key}={scores[err_key]}'))
    if ':' not in res.sub_task_name:
      main = res.task_metadata.main_score
      val = scores.get(main)
      print(f'{res.task_metadata.name} [{res.sub_task_name}]: {main}={val:.4f}')

if bad:
  print('VALIDATION FAILED:', bad, file=sys.stderr)
  sys.exit(1)
print('All JSONL files validated cleanly.')
"
```
