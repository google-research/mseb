> **Note:** This plugin bundle is auto-generated from the `main` branch
> (`.agents/`); submit edits and pull requests against `main` rather than the
> `plugin` branch.

# Massive Sound Embedding Benchmark (MSEB)

[![Unittests](https://github.com/google-research/mseb/actions/workflows/pytest_and_autopublish.yml/badge.svg)](https://github.com/google-research/mseb/actions/workflows/pytest_and_autopublish.yml)
[![PyPI version](https://badge.fury.io/py/mseb.svg)](https://badge.fury.io/py/mseb)

*This is not an officially supported Google product.*

The Massive Sound Embedding Benchmark (MSEB) provides a framework for assessing
sound embedding methods across diverse sound categories and tasks that leverage
improved sound representations.

The published leaderboard can be found at: https://huggingface.co/spaces/google/mseb-leaderboard

Task types, datasets, and task documentation are indexed in the
[documentation guide](https://github.com/google-research/mseb/blob/main/docs/README.md).

## Evaluate with a Coding Agent

This repository includes agent instructions (`AGENTS.md` / `GEMINI.md`) and
workflow skills (`.agents/skills/`) for coding agents such as
[Google Antigravity](https://antigravity.google) and
[Gemini CLI](https://github.com/google-gemini/gemini-cli):

```bash
git clone https://github.com/google-research/mseb.git
cd mseb
pip install -e ".[dev]"
```

Optionally, install the MSEB skills globally in Google Antigravity via the `agy`
CLI (for use outside a local checkout; re-run to update):

```bash
agy plugin install https://github.com/google-research/mseb/tree/plugin
```

Open the repository in your coding agent and try prompts such as:

- *"Add a new MSEB encoder for `<huggingface-org/model>` and verify it on
  `testdata`."*
- *"Download the English SVQ split, run Whisper on
  `SVQEnUsSpeechTranscriptionDebug` and `SVQClusteringEnUsDebug`, and validate
  the output JSONLs."*
- *"Package my validated evaluation JSONLs under `mseb/results/<my-model>/`,
  verify them with `mseb/leaderboard/validate_results.py`, and prepare a
  submission PR."*
