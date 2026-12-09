---
name: mseb-add-encoder
description: >-
  Wraps a Hugging Face, local checkpoint, or API speech/audio/multimodal model
  as an MSEB encoder, registers it in mseb/encoders/registration/, and verifies
  it hermetically against mseb/testdata/. Use when adding a new model or encoder
  to MSEB, adapting an existing encoder for ASR, classification, clustering,
  reranking, retrieval, or reasoning, or writing encoder unit tests. Don't use
  for running full benchmark suites (use mseb-run-eval) or packaging leaderboard
  PRs (use mseb-submit-results).
---

# Add a Model / Encoder to MSEB (`mseb-add-encoder`)

This skill targets the https://github.com/google-research/mseb repository.

## 1. Choose the Right Encoder Pattern

Inspect what inputs the target MSEB tasks feed to the encoder and what
`SoundEmbedding` / `TextEmbedding` outputs their evaluators expect
(`mseb/encoders/whisper_encoder.py` and
`mseb/encoders/embeddinggemma2_encoder.py` are clean reference
implementations):

1. **Speech-to-Text / ASR (`SpeechTranscription` tasks, e.g.
   `SVQEnUsSpeechTranscription`):**
   - Subclass `encoder.MultiModalEncoder`.
   - Accept `types.Sound` in `_check_input_types`; resample with
     `sound = encoder.resample_sound(sound, target_sample_rate)`.
   - Extract the ISO language hint when needed via
     `sound.context.language.split('_')[0] if sound.context.language else None`
     (SVQ passes locales like `'en_us'`).
   - Return `types.SoundEmbedding` with
     `embedding=np.array([transcript_str], dtype=object)`,
     `timestamps=np.array([[start_s, end_s]], dtype=float)`, and
     `context=sound.context`.
   - Reference: `whisper_encoder.SpeechToTextEncoder`
     (`mseb/encoders/whisper_encoder.py`).

2. **Utterance-Pooled Audio Embeddings (`Clustering` tasks, e.g.
   `SVQClusteringEnUs`, `FSD50KTestClustering`):**
   - Subclass `encoder.MultiModalEncoder` accepting `types.Sound`.
   - Return utterance-pooled `types.SoundEmbedding` with `embedding` of shape
     `(1, D)` (`np.float32`) and `timestamps` of shape `(1, 2)`
     (`[[0.0, duration_s]]`). `ClusteringEvaluator` vertically stacks all
     utterance vectors and fails if frame count `T > 1`.
   - Reference: `whisper_encoder.PooledAudioEncoder(..., pooling='mean')` (note
     `pooling=None` returns unpooled `(T, D)` frames) and
     `hf_sound_encoder.HFSoundEncoder(..., pooling='mean')`.

3. **Dual-Tower Audio + Text Embeddings (`Zero-Shot Classification`,
   `Passage/DocumentRetrieval`, `QueryReranking`):**
   - Map both `types.Sound` and `types.Text` into the same normalized `(1, D)`
     embedding space via `encoder.CollectionEncoder` or a `MultiModalEncoder`
     handling both input types.
   - `ClassificationTask.setup(runner)` encodes class-label `types.Text`
     prompts through the same runner whenever pre-trained linear classifier
     weights are not already cached in `--task_cache_basepath` (passing an
     audio-only encoder raises `ValueError`), and `RetrievalTask.setup(runner)`
     indexes corpus documents directly with the dual-tower encoder.
   - Reference: `embeddinggemma2_encoder.EmbeddingGemma2Encoder`
     (`mseb/encoders/embeddinggemma2_encoder.py`). (`RetrievalEncoder` is a
     separate RAG wrapper that loads an already-built index to augment text
     queries for downstream LLM cascades.)

4. **ASR-to-Text Cascade (`SpanInLangReasoning`, `SalientTermSegmentation`,
   text-LLM cascades):**
   - Compose `[asr_encoder, converter_or_segmenter, downstream_encoder]` with
     `encoder.CascadeEncoder`.
   - Reference: `segmentation_encoder.create_asr_saliency_cascade` and
     `litellm_whisper_encoder.py`.

## 2. Implementation Rules & Gotchas

- **Lazy-load models and optional packages in `_setup(self)`:**
  `__init__` must only store configuration and set `self._model = None`. Load
  weights and import optional third-party libraries inside `_setup(self)`
  (`MultiModalEncoder.setup()` calls `_setup()` once before `_encode()`).
  Top-level imports of uninstalled extras break `pytest` collection and skip
  registration in `mseb/encoders/registration/__init__.py`.
- **Keep runtime return annotations on `_encode`:**
  Do **not** add `from __future__ import annotations` in a direct
  `MultiModalEncoder` subclass unless you also override `output_type(self)`:
  `MultiModalEncoder.output_type` inspects `_encode`'s subscripted return type
  annotation (`Sequence[types.SoundEmbedding | ...]`) at runtime during
  classification and reasoning setup.
- **Device auto-detection:**
  Default `device: str | None = None` and resolve
  `device = self.device or ('cuda' if torch.cuda.is_available() else 'cpu')`
  inside `_setup()`.
- **Preserve `context`:**
  Always pass `context=sound.context` on the returned `types.SoundEmbedding` so
  downstream evaluators match predictions to `sound.context.id`.
- **Follow repository style:**
  2-space indentation, 80-char line limit (`pyink`), full type annotations, and
  no hardcoded API keys or local user paths.

## 3. Register the Encoder (`mseb/encoders/registration/<my_model>.py`)

Create a registration module under `mseb/encoders/registration/` so `run_task`
discovers your encoder automatically:

```python
"""Registration for MyModel encoders."""

from absl import flags
from mseb.encoders import encoder_registry
from mseb.encoders import my_model_encoder

_MY_MODEL_PATH = flags.DEFINE_string(
    'my_model_path',
    'org/my-model-id',
    'Hugging Face repo ID or local path for MyModel.',
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name='my_model_asr',
        encoder=my_model_encoder.MyModelAsrEncoder,
        # IMPORTANT: Use a lambda so flags are read after CLI parsing.
        params=lambda: dict(model_path=_MY_MODEL_PATH.value),
        url='https://huggingface.co/org/my-model-id',
        base_model='my-model',
    )
)
```

- **Unique flag names:** Prefix `flags.DEFINE_*` names with your model family
  (for example `--my_model_path`) because `run_task` imports all modules under
  `mseb/encoders/registration/` in one process and duplicate `absl.flags` names
  raise `DuplicateFlagError`.

## 4. Verify Hermetically Before Running Real Datasets

1. **Registry import & instantiation check (<5s without downloading weights):**
   Add `'my_model_asr'` to `EncoderRegistryTest.test_load_encoder` in
   `mseb/encoders/encoder_registry_test.py` and run:
   ```bash
   pytest -vv mseb/encoders/encoder_registry_test.py
   ```
2. **Hermetic unit test (`mseb/encoders/my_model_encoder_test.py`):**
   Test `_encode` on a tiny synthetic checkpoint or mock model using a real
   waveform from `mseb/testdata/en_us.parquet` (48 kHz int16 waveform; divide
   by `32767.0` to float32 as in `whisper_encoder_test.py`) to verify
   resampling, output shapes, dtypes, and `timestamps`:
   ```bash
   pytest -vv mseb/encoders/my_model_encoder_test.py
   ```
3. **End-to-end `run_task` smoke test:**
   Proceed to `.agents/skills/mseb-run-eval/SKILL.md` to run a `*Debug` task
   (such as `SVQEnUsSpeechTranscriptionDebug` or `SVQClusteringEnUsDebug`)
   before launching full evaluations.
