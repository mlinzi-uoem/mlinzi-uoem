# Model choice

Which trained models MLINZI-UoEm uses, chosen from validation results before the test sets were used. Choosing before testing keeps the test results an honest estimate: a model picked because it did well on the test set would look better there than it is.

## Choice

AfroXLMR-base trained with seed 46, for both tasks:

| Task | Repository | Branch | Commit |
|---|---|---|---|
| Word-level details | `mlinzi-uoem/mlinzi-afroxlmr-tokens` | `seed-46` | `ff12898a6d7209acaafb8488f99307300caea7df` |
| Whole-text label | `mlinzi-uoem/mlinzi-afroxlmr-document` | `seed-46` | `55961f37d7695bee54742bc6897868a1a8c7abc9` |

Load these models by commit, for example `AutoModelForTokenClassification.from_pretrained(repo, revision=commit)`, so later uploads to the branch do not change them.

Both were trained with `notebooks/02-train-v1.ipynb` at commit `af3bd5f730b52aaaf45118e41361783ce1b228a7` on dataset `v1.0` (commit `f35d26bfed9328a13abc053a7e2341d9bc802e3a`). Their results are `results/v1.0/afroxlmr-tokens-v1.0-seed46.json` and `results/v1.0/afroxlmr-document-v1.0-seed46.json`.

## Why AfroXLMR-base

Each base model was trained five times on each task, with seeds 42 to 46 (`results/README.md`). On the validation set:

- The two base models have nearly the same mean scores: 0.970 and 0.969 detail F1 on word-level details, 0.983 and 0.979 accuracy on the whole-text label. The differences are much smaller than the variation between seeds.
- AfroXLMR-base varies about a third as much between seeds as XLM-R-base on both tasks (standard deviation 0.009 against 0.026, and 0.013 against 0.037). Retraining it gives a similar model; XLM-R-base's whole-text accuracy ranged from 0.913 to 1.000.
- AfroXLMR-base was further trained on African languages, including Kiswahili. In the dataset, 55% of the texts contain Kiswahili (40% Kiswahili and 15% mixed with English).

## Why seed 46

Among the five AfroXLMR-base runs, seed 46 had the highest word-level detail F1 (0.980) and the highest whole-text accuracy (0.992, shared with seeds 42 and 44). Choosing a seed by validation score makes its validation scores slightly optimistic, which is why test results are reported separately.

## How the final evaluation uses this

- The chosen models are evaluated on the test sets as the models the tool uses.
- For the comparison of AfroXLMR-base and XLM-R-base, all five runs of each are evaluated, and the mean and spread are reported, so the comparison does not depend on one run.
- Decision thresholds are tuned on the validation set with the chosen models, before the test sets are used.
