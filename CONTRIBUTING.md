# Contributing to MLINZI-UoEm

Thank you for contributing. These rules protect privacy and keep changes easy to review.

## Ground rules

1. **Never commit real data.** All examples must be synthetic. No real student, staff or institutional records, even "just for testing". If you are unsure whether something is real, do not commit it; ask a maintainer first.
2. **Never commit secrets.** Tokens and passwords go in a local `.env` file (ignored by Git) or in Colab Secrets. Use `.env.example` to document which variables are needed.
3. **No direct pushes to `main`.** Every change goes through a pull request approved by a maintainer; a maintainer's own pull request needs another maintainer's approval.
4. **Keep large files out of Git.** The full dataset and model weights belong on the Hugging Face Hub.

## Workflow

1. Pick an issue, or open one describing the work, and comment that you are working on it. A maintainer assigns it.
2. Fork the repository (maintainers can work in the repository itself) and create a branch from `main` using a type prefix and a short description:
   - `feat/` new functionality, for example `feat/regex-baseline`
   - `fix/` bug fixes, for example `fix/kiswahili-tokenizer-alignment`
   - `docs/` documentation, for example `docs/labeling-guide`
   - `data/` data templates or seed examples, for example `data/exam-templates`
   - `exp/` experiments, for example `exp/xlmr-threshold-sweep`
3. Make small, focused commits with clear messages that start with a verb, for example "Add admission number pattern".
4. Run the checks locally before opening a pull request:
   ```bash
   ruff check .
   ruff format --check .
   pytest
   ```
5. Open a pull request, fill in the template, link the issue (for example "Closes #12"), and say in a comment when it is ready. A maintainer requests the review.
6. A maintainer reviews the pull request, especially for real data and secrets, and merges it once it is approved.

## Data contributions

- Follow [docs/labeling-guide.md](docs/labeling-guide.md) and [docs/decision-rules.md](docs/decision-rules.md).
- Every example is reviewed by a maintainer before it is added to a dataset version.
- The hand-written test set is private and is never used for training or tuning. It was used once, for the v1.0 final evaluation; a later version needs a new one.

## Experiments

Record every training run in `results/` with the dataset version, the code commit and the main settings, so results can be reproduced.

## Code style

Python code is formatted and linted with [Ruff](https://docs.astral.sh/ruff/). Configuration is in `pyproject.toml`.
