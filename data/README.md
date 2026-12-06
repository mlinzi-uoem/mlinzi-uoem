# Data

This folder contains two small sets of files:

- `templates/`: sentence patterns used to generate the synthetic dataset.
- `seed/seed.jsonl`: 20 examples written and labeled by the team, used to check that everyone applies the labeling guide the same way.

The full generated dataset is on the Hugging Face Hub as [mlinzi-uoem/mlinzi-data](https://huggingface.co/datasets/mlinzi-uoem/mlinzi-data). The hand-written test set is kept separate and private; it was used once, for the final evaluation in [../results/README.md](../results/README.md).

**All data must be synthetic. Never add real student, staff or institutional records.** See [../docs/labeling-guide.md](../docs/labeling-guide.md).
