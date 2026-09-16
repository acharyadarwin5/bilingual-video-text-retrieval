# Contributing

Thanks for considering a contribution to **Bilingual Video–Text Retrieval (REGICON)**.

## Quick Start

```bash
git clone https://github.com/shivramsaud/bilingual-video-text-retrieval
cd bilingual-video-text-retrieval
python -m venv .venv && .venv\Scripts\activate  # or source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers accelerate bitsandbytes opencv-python scikit-learn seaborn tqdm
```

## What to Contribute

- New temporal aggregators / fusion strategies (with leaderboard entries in `ALL_EXPERIMENTS_RESULTS_AND_LEADERBOARD.md`)
- Reproducibility fixes (path handling, VRAM guards, checkpoint-resume)
- Documentation, figures, and paper-ready tables
- Leakage / split audits

## Ground Rules

1. **Do not commit large binaries.** Videos (`*.mp4`), `*.pt/*.npy/*.npz`, and `hf_data/` are gitignored. Host weights via GitHub Releases or Hugging Face Hub and link them in the PR.
2. **Keep splits video-level and source-stratified.** Never split on caption rows.
3. **Record metric scaling explicitly.** R@K as **%** vs **[0,1]** must be documented per CSV (see leaderboard Section 1).
4. **One concern per PR.** Include before/after metrics where applicable.
5. **No secrets in commits.** Use `HF_TOKEN` / Kaggle Secrets; never hard-code keys.

## Pull Request Checklist

- [ ] `git status` is clean; only intended files staged
- [ ] Notebooks run top-to-bottom on a fresh Kaggle T4 session (or local GPU)
- [ ] New results appended to the leaderboard with raw CSV value + scale type
- [ ] README / COMPENDIUM updated if you add a model or aggregator
- [ ] No `*.pt`, `*.mp4`, or `hf_data/` files staged

## Reporting Issues

Open an issue at https://github.com/anomalyco/opencode/issues and mention you are using **Muse Spark** via opencode, or file directly in this repo's Issues tab once it is published.

## License

By contributing, you agree that your contributions will be licensed under the repository's [MIT License](./LICENSE).
