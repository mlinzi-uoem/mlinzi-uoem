# Model choice

Which trained models MLINZI-UoEm uses, chosen from validation results before the test sets were used. Choosing before testing keeps the test results an honest estimate: a model picked because it did well on the test set would look better there than it is.

## Choice

AfroXLMR-base trained with seed 46, for both tasks:

| Task | Repository | Branch | Commit |
|---|---|---|---|
| Word-level details | `mlinzi-uoem/mlinzi-afroxlmr-tokens` | `seed-46` | `ff12898a6d7209acaafb8488f99307300caea7df` |
| Whole-text label | `mlinzi-uoem/mlinzi-afroxlmr-document` | `seed-46` | `55961f37d7695bee54742bc6897868a1a8c7abc9` |

Load these models by commit, for example `AutoModelForTokenClassification.from_pretrained(repo, revision=commit)`, so later uploads to the branch do not change them.

Both were trained with `notebooks/02-train-v1.ipynb` at commit `a8a13a6ebbf33492a7aa3e2ac59f206f5fe6f213` on dataset `v1.0` (commit `f35d26bfed9328a13abc053a7e2341d9bc802e3a`). Their results are `results/v1.0/afroxlmr-tokens-v1.0-seed46.json` and `results/v1.0/afroxlmr-document-v1.0-seed46.json`.

## Why AfroXLMR-base

Each base model was trained five times on each task, with seeds 42 to 46 (`results/README.md`). On the validation set:

- The two base models have nearly the same mean scores: 0.970 and 0.969 detail F1 on word-level details, 0.983 and 0.979 accuracy on the whole-text label. The differences are much smaller than the variation between seeds, so neither model is shown to be better.
- On word-level details, AfroXLMR-base's scores varied less between seeds (standard deviation 0.009 against 0.026). Without XLM-R-base's lowest run the difference remains (0.010 against 0.023 over seeds 43 to 46).
- On the whole-text label, XLM-R-base's larger spread (0.037 against 0.013) comes mostly from one run: seed 42 scored 0.913, 11 of 126 wrong, and accounts for 79% of its spread. Its other four runs scored a mean of 0.996, higher and steadier than AfroXLMR-base's 0.980 over the same seeds. So XLM-R-base can do as well or better on this task, but one of its five runs did markedly worse.
- AfroXLMR-base was further trained on African languages, including Kiswahili. 660 of the 1,200 examples in the dataset contain Kiswahili (480 Kiswahili and 180 mixed with English).

With equal mean scores, AfroXLMR-base is chosen because its runs were steadier on word-level details, none of its runs did markedly worse on either task, and it was trained on Kiswahili. These are five runs on a synthetic validation set of 126 examples, so they support a practical choice; they do not show that AfroXLMR-base is the better model, or that retraining it will always give a similar model.

## Why seed 46

Among the five AfroXLMR-base runs, seed 46 had the highest word-level detail F1 (0.980) and the highest whole-text accuracy (0.992, shared with seeds 42 and 44). Choosing a seed by validation score makes its validation scores slightly optimistic, which is why test results are reported separately.

## Rules for the final evaluation

These are fixed before either test set (`v1.0/test.jsonl` and the hand-written set) is opened:

- The test sets are used once, after the decision thresholds are tuned. Test results cannot change the chosen models, the seed or the thresholds.
- Decision thresholds are tuned on the validation set with the chosen models only.
- The chosen models are evaluated as the tool's models, with the tuned thresholds. They are loaded by the commits above, model and tokenizer from the same commit.
- For the comparison of AfroXLMR-base and XLM-R-base, all five runs of each are evaluated from their recorded commits on their raw predictions, without tuned thresholds, so that no run is favored by tuning. The mean and spread are reported.
