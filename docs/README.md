# MSEB Documentation

Index of documentation for the Massive Sound Embedding Benchmark (MSEB).

## Getting Started

-   [Project Overview](https://github.com/google-research/mseb/blob/main/README.md): Repository
    overview and coding-agent quickstart.
-   [Interactive Colab Walkthroughs](https://github.com/google-research/mseb/blob/main/mseb/colab/README.md):
    Notebooks covering encoder registration, dataset streaming, and end-to-end
    benchmark runs.
-   [Coding Agent Instructions](https://github.com/google-research/mseb/blob/main/AGENTS.md):
    Repository layout, installation rules, architecture notes, and workflow
    skills.
-   [Contributing & Leaderboard Submissions](https://github.com/google-research/mseb/blob/main/CONTRIBUTING.md):
    CLA, PR review workflow, and result validation/submission steps.
-   [Public Leaderboard](https://huggingface.co/spaces/google/mseb-leaderboard):
    Published evaluation results on Hugging Face Spaces.

## Task Types

-   [Classification](type_classification.md): Assign one or more predefined
    labels to an audio segment.
-   [Clustering](type_clustering.md): Group sound embeddings by semantic or
    acoustic similarity without supervised labels.
-   [Reasoning](type_reasoning.md): Identify the text span in a document that
    answers a voice query.
-   [Reranking](type_reranking.md): Re-order candidate text answers given a
    voice query.
-   [Retrieval](type_retrieval.md): Find relevant documents or passages matching
    a voice query.
-   [Segmentation](type_segmentation.md): Locate timestamps for salient terms
    or keywords in an audio stream.
-   [Transcription](type_transcription.md): Convert spoken language into written
    text (ASR).

## Datasets

-   [BirdSet](dataset_birdset.md): Bioacoustic dataset for multi-label bird
    species classification from 5-second recordings.
-   [Doppelganger](dataset_doppelganger.md): 3,065 real-to-synthetic sound
    effect pairs across 34 Universal Category System events.
-   [FSD50K](dataset_fsd50k.md): 51,197 human-labeled sound event clips (108.3
    hours) across 200 AudioSet classes.
-   [Simple Voice Questions (SVQ)](dataset_svq.md): Multilingual Wikipedia voice
    queries across 17 languages and 4 acoustic environments.
-   [Speech MASSIVE](dataset_speech_massive.md): Multilingual speech intent
    classification across 12 languages and 60 intents.

## Task Implementations

-   [BirdSet Classification](birdset_classification.md): Multi-label bird
    species classification using eBird codes.
-   [BirdSet Clustering](birdset_clustering.md): Unsupervised clustering of bird
    vocalizations by species (V-Measure).
-   [Doppelganger Retrieval](doppelganger_retrieval.md): Bidirectional
    real-synthetic retrieval (`exact_source` and `category` subtasks, MAP/EM).
-   [FSD50K Classification](fsd50k_classification.md): Multi-label sound event
    classification across 200 categories (mAP).
-   [FSD50K Clustering](fsd50k_clustering.md): Clustering of single-label FSD50K
    clips by unpropagated AudioSet leaf class.
-   [Speech MASSIVE Classification](speech_massive_classification.md): Speech
    intent classification across 60 predefined intents.
-   [SVQ Classification](svq_classification.md): Binary speaker gender
    classification on voice queries.
-   [SVQ Clustering](svq_clustering.md): Unsupervised grouping by speaker
    attributes (`speaker_id`, `speaker_gender`, `speaker_age`).
-   [SVQ Reasoning (Span Retrieval)](svq_reasoning.md): In-language and
    cross-language answer span prediction in Wikipedia articles.
-   [SVQ Reranking](svq_reranking.md): Re-ranking candidate text answers for a
    voice query.
-   [SVQ Retrieval](svq_retrieval.md): In-language and cross-language document
    and passage retrieval over Wikipedia.
-   [SVQ Segmentation](svq_segmentation.md): Timestamp boundary detection for
    salient terms in voice queries.
-   [SVQ Transcription](svq_transcription.md): Speech-to-text transcription of
    voice queries (WER and SER).
