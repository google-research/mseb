# How to Contribute

We'd love to accept your patches and contributions to this project. There are
just a few small guidelines you need to follow.

## Contributor License Agreement

Contributions to this project must be accompanied by a Contributor License
Agreement (CLA). You (or your employer) retain the copyright to your
contribution; this simply gives us permission to use and redistribute your
contributions as part of the project. Head over to
<https://cla.developers.google.com/> to see your current agreements on file or
to sign a new one.

You generally only need to submit a CLA once, so if you've already submitted one
(even if it was for a different project), you probably don't need to do it
again.

## Code Reviews

All submissions, including submissions by project members, require review. We
use GitHub pull requests for this purpose. Consult
[GitHub Help](https://help.github.com/articles/about-pull-requests/) for more
information on using pull requests.

Changes made with coding assistance tools, including AI, may be accepted as long
as they comply with the applicable Google CLA terms and the AI-integrated tool
is not listed as an author or co-author. It is important that the human author
carefully reviews the AI-assisted solution to make sure it is correct and
reasonably concise for the problem.

## Submitting Leaderboard Results

To add or update a model on the
[MSEB Leaderboard](https://huggingface.co/spaces/google/mseb-leaderboard):

1. Run the full evaluation task(s) from an editable checkout
   (`pip install -e .`) using `run_task`, and confirm every `.jsonl` output
   parses cleanly with any emitted error-rate metrics (`NoResultRate`,
   `MissingResultRate`, `InvalidResultRate`) equal to `0.0`.
2. Place `model.json` at `mseb/results/<model-slug>/model.json` with model
   metadata (`name`, `url`, `org`, `model_type`, `open_weights`,
   `architecture`, `params`, using `"\u2014"` for undisclosed `params`), and
   place per-task `<TaskName>.jsonl` files under
   `mseb/results/<model-slug>/` (or
   `mseb/results/<model-slug>/asr=<asr-model>/` for ASR-cascade runs):

   ```json
   {
     "name": "<Display Name>",
     "url": "<Model Card URL>",
     "org": "<Organization>",
     "model_type": "LLM",
     "open_weights": false,
     "architecture": "<Architecture>",
     "params": "1.2B"
   }
   ```
3. Verify your entry loads cleanly with the leaderboard validator:

   ```bash
   python mseb/leaderboard/validate_results.py --model=<model-slug>
   ```

4. Open a pull request against `https://github.com/google-research/mseb` with
   the `mseb` commit, dataset revision, hardware used, and `run_task` commands
   in the PR description. Accepted PRs replicate to the public Hugging Face
   leaderboard. See `.agents/skills/mseb-submit-results/SKILL.md` for an
   agent-guided walkthrough.

## Community Guidelines

This project follows
[Google's Open Source Community Guidelines](https://opensource.google/conduct/).
