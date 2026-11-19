# Data

Only small, hand-checked files are kept in Git:

- `templates/`: templates used to generate synthetic examples.
- `seed/`: the small seed set used to agree the labeling guide.

The full generated dataset is versioned on the Hugging Face Hub (private until release). The hand-written test set is kept in a separate private Hugging Face repository and is used only once, for the final evaluation.

**All data must be synthetic. Never add real student, staff or institutional records.** See [../docs/labeling-guide.md](../docs/labeling-guide.md).
