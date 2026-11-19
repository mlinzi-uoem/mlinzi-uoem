# Contributing to MLINZI-UoEm

Thank you for helping. These rules keep the project safe to open-source and easy to review.

## Ground rules

1. **Never commit real data.** All examples must be synthetic. No real student, staff or institutional records, even "just for testing". If you are unsure whether something is real, do not commit it and ask the team.
2. **Never commit secrets.** Tokens and passwords go in a local `.env` file (ignored by Git) or in Colab Secrets. Use `.env.example` to document which variables are needed.
3. **No direct pushes to `main`.** Every change goes through a pull request with at least one approval from another team member.
4. **Keep large files out of Git.** The full dataset and model weights belong on the Hugging Face Hub.

## Workflow

1. Pick an issue, or open one describing the work, and assign yourself.
2. Create a branch from `main` using a type prefix and a short description:
   - `feat/` new functionality, for example `feat/regex-baseline`
   - `fix/` bug fixes, for example `fix/kiswahili-tokenizer-alignment`
   - `docs/` documentation, for example `docs/labeling-guide`
   - `data/` data templates or seed examples, for example `data/exam-templates`
   - `exp/` experiments, for example `exp/xlmr-threshold-sweep`
3. Make small, focused commits with clear messages in the imperative mood, for example "Add admission number pattern".
4. Run the checks locally before opening a pull request:
   ```bash
   ruff check .
   ruff format --check .
   pytest
   ```
5. Open a pull request, fill in the template, link the issue (for example "Closes #12") and request a review.
6. The reviewer checks the pull request, especially for real data and secrets, then approves. The author merges.

## Data contributions

- Follow [docs/labeling-guide.md](docs/labeling-guide.md) and [docs/decision-rules.md](docs/decision-rules.md).
- Kiswahili examples must be checked by a fluent speaker before they are added to a dataset version.
- Do not look at or train on the hand-written test set. It is used only once, for the final evaluation.

## Experiments

Record every training run in `results/` with the dataset version, the code commit and the main settings, so results can be reproduced.

## Code style

Python code is formatted and linted with [Ruff](https://docs.astral.sh/ruff/). Configuration is in `pyproject.toml`.
