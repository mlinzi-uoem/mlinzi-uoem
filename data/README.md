# Data

Only small, hand-checked files are kept in Git:

- `templates/`: templates used to generate synthetic examples.
- `seed/seed.jsonl`: 20 hand-written, labeled examples used to check that the labeling guide is applied consistently.

The full generated dataset is versioned on the Hugging Face Hub. The hand-written test set is kept separate and is used only once, for the final evaluation.

**All data must be synthetic. Never add real student, staff or institutional records.** See [../docs/labeling-guide.md](../docs/labeling-guide.md).
