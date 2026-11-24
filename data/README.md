# Data

This folder contains two small sets of files:

- `templates/`: sentence patterns used to generate the synthetic dataset.
- `seed/seed.jsonl`: 20 examples written and labeled by the team, used to check that everyone applies the labeling guide the same way.

The full generated dataset is stored on the Hugging Face Hub. The hand-written test set is kept separate and is used only once, for the final evaluation.

**All data must be synthetic. Never add real student, staff or institutional records.** See [../docs/labeling-guide.md](../docs/labeling-guide.md).
