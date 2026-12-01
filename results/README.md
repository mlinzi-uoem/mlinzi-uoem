# Results

Each file records one evaluation run with the dataset version, the code commit and the date, so results can be reproduced.

## Decision threshold on v1.0 validation (`threshold-v1.0.json`)

`notebooks/03-tune-threshold.ipynb` at commit `30139ab` ran the chosen models (`docs/model-choice.md`) through the decision rules on the 126 v1.0 validation texts and scored each risk threshold. Every threshold gave the same result: 125 of 126 decisions right, no labeled detail left visible, no text that should be allowed blocked, and one exam text sent on. The team chose 0.5; the reasons and the missed text are in "Chosen threshold" in `docs/decision-rules.md`.

## v1.0, five seeds per model

AfroXLMR-base and XLM-R-base trained on both tasks with `notebooks/02-train-v1.ipynb` at commit `af3bd5f`, on dataset `v1.0` (commit `f35d26b`): 940 training examples, scored on the 126 validation examples, five times per model with seeds 42 to 46, on a Tesla T4. The results are in `v1.0/`, one file per run, each recording the branch and commit its model was saved to. Seed 42 is on each repository's main branch and the other seeds on `seed-43` to `seed-46`. The test set was not used.

| Model | Task and score | Mean | SD | Range | Seeds 42, 43, 44, 45, 46 |
|---|---|---|---|---|---|
| AfroXLMR-base | word-level details, detail F1 | 0.970 | 0.009 | 0.958 to 0.980 | 0.965, 0.969, 0.958, 0.977, 0.980 |
| XLM-R-base | word-level details, detail F1 | 0.969 | 0.026 | 0.938 to 1.000 | 0.938, 0.976, 1.000, 0.984, 0.945 |
| AfroXLMR-base | whole-text label, accuracy | 0.983 | 0.013 | 0.968 to 0.992 | 0.992, 0.968, 0.992, 0.968, 0.992 |
| XLM-R-base | whole-text label, accuracy | 0.979 | 0.037 | 0.913 to 1.000 | 0.913, 0.992, 1.000, 1.000, 0.992 |

- On average the two models are within 0.001 (word-level) and 0.003 (whole-text) of each other, much less than the variation between seeds, so these validation results do not show either model as better.
- AfroXLMR-base's scores varied less between seeds on word-level details (standard deviation 0.009 against 0.026), and still did without XLM-R-base's lowest run. On the whole-text label, most of XLM-R-base's spread comes from one run: seed 42 scored 0.913 (11 of 126 wrong), while its other four runs averaged 0.996, above AfroXLMR-base's 0.980 over the same seeds.
- An earlier session with the same code except for saving the models gave identical scores for all 20 runs, so these runs can be repeated.
- Validation uses the same generator as training, with templates not seen in training, so these scores are likely higher than on real text. One wrong whole-text label changes accuracy by 0.008.

The models chosen from these results are recorded in `docs/model-choice.md`.

## Release candidate v1.0-rc1

AfroXLMR-base and XLM-R-base trained on both tasks with `notebooks/02-train-v1.ipynb` at commit `9b32ad0`, on dataset commit `cb5e269` (tag `v1.0-rc1`): 940 training examples, scored on the 126 validation examples. One run each, seed 42, on a Tesla T4. The test set was not used.

| Run | Results file | Main score |
|---|---|---|
| AfroXLMR-base, word-level details | `afroxlmr-tokens-v1.0-rc1.json` | detail F1 0.931 (precision 0.910, recall 0.953) |
| XLM-R-base, word-level details | `xlmr-tokens-v1.0-rc1.json` | detail F1 0.941 (precision 0.938, recall 0.945) |
| AfroXLMR-base, whole-text label | `afroxlmr-document-v1.0-rc1.json` | accuracy 0.992 (1 of 126 wrong) |
| XLM-R-base, whole-text label | `xlmr-document-v1.0-rc1.json` | accuracy 0.968 (4 of 126 wrong) |

- A detail counts as found only when its exact tokens and kind match.
- On word-level details the two models are within one or two details of each other on about 127 details, too close to rank from one run.
- On the whole-text label, both models labeled at least one of the 14 exam texts as ordinary.
- Validation uses the same generator as training, with templates not seen in training, so these scores are likely higher than on real text.

A review of 60 examples from this candidate found three templates labeled mixed-language that were written entirely in English, and one Kiswahili template in a more formal register than university staff and students usually write. The final v1.0 fixes these templates.

## Setup test

### Colab setup test on v0.1 (`smoke-test-v0.1.json`)

A check that the training path works end to end, not a model result. `notebooks/01-colab-setup-test.ipynb` trained AfroXLMR-base for word-level labeling on 100 examples from v0.1 (83 for training and 17 for validation, split by template) for 30 steps on a Tesla T4, then pushed the model to a private repository.

- Every step ran: checkout of the pinned commit, Python 3.14 and PyTorch 2.15 on the GPU, loading the data, training, evaluation and upload.
- Training loss fell from 2.34 to 0.39, as shown in the training log (the results file records only the final validation scores).
- All detail and token scores are 0. Most tokens are not sensitive details, so after a few seconds of training the model labels every token as `O`, which lowers the loss without finding any details yet. Scores from full training are reported separately.

## Baselines

### Regex patterns on v0.1 (`regex-baseline-v0.1.json`)

The patterns in `src/mlinzi/patterns.py` find email addresses, Kenyan phone numbers, admission numbers and national ID numbers.

| Measure | Score |
|---|---|
| Details the patterns are built for (email, phone, admission number, ID number): F1 | 1.00 |
| All sensitive details, including names and grades: recall | 0.42 |
| Decisions correct | 59.7% |
| Texts that needed Redact or Block but were allowed | 54.9% |
| Safe texts wrongly flagged | 0.0% |

How to read this:

- The patterns find every detail with a fixed format, but no names or grades, and they can never block exam papers or confidential documents. That is the gap the trained model has to close.
- The perfect score on fixed-format details is partly expected: the synthetic data uses the same formats the patterns were written for. Real text will be messier. The fair comparison is on the hand-written test set, in the final evaluation.
- Kiswahili scores lowest (recall 0.24), because more of the Kiswahili examples rely on names and confidential content rather than numbers.

### Microsoft Presidio on v0.1 (`presidio-baseline-v0.1.json`)

Presidio 2.2.366 with its default English spaCy model (`en_core_web_lg` 3.8.0), plus a recognizer for Kenyan phone numbers. Only the entities that match our labels are used: PERSON (student and staff names together), EMAIL_ADDRESS and PHONE_NUMBER. A detection counts if it overlaps a labeled detail of the same kind.

| Measure | Score |
|---|---|
| Names: recall / precision | 0.90 / 0.18 |
| Emails: F1 | 1.00 |
| Phone numbers: F1 | 0.99 |
| All sensitive details: recall | 0.67 |
| Decisions correct | 54.7% |
| Texts that needed Redact or Block but were allowed | 16.6% |
| Safe texts wrongly flagged | 51.4% |

How to read this:

- Presidio finds most names, but most of what it calls a name is not one. In English its detections are 96% correct; in Kiswahili only 13%, because the English model reads ordinary Kiswahili phrases such as "barua ya" or "Haya ni majalada" as names.
- As a result it flags half of all safe texts, which would make a redaction tool frustrating to use, and it still allows 17% of texts that needed action.
- Presidio has nothing for admission numbers, Kenyan ID numbers or grades, and cannot block exam papers or confidential documents.

## Comparison on v0.1

| Method | All details found (recall) | Needed action but allowed | Safe texts flagged |
|---|---|---|---|
| Regex patterns | 0.42 | 54.9% | 0.0% |
| Presidio | 0.67 | 16.6% | 51.4% |

The patterns are precise but miss most details; Presidio finds more but flags too much, especially in Kiswahili. Neither can block. The trained model has to do better on both sides at once.

