# Results

Each file records one evaluation run with the dataset version, the code commit and the date, so results can be reproduced. The code commits in the files were recorded before the repository's history was rewritten for publication; [commit-map.md](commit-map.md) gives the matching commit in this repository for each. The code commits named on this page are already the matching ones; dataset commits refer to the Hugging Face Hub and are unchanged.

## Final evaluation on both test sets (`final/`)

`notebooks/04-final-evaluation.ipynb` at commit `3dc9482` ran the final evaluation once, by the rules fixed in `docs/model-choice.md` before either test set was opened, on a Tesla T4:

- **v1.0 test set**: the 134 examples of dataset `v1.0` (commit `f35d26b`) kept aside from training and threshold tuning. Generated like the training data, with templates not used in training; some are reworded versions of other test examples.
- **Hand-written test set**: 120 human-written synthetic messages, written by hand without templates or AI tools, with made-up names and details rather than real records, and kept unseen until the final evaluation, in `mlinzi-uoem/mlinzi-test-handwritten` (commit `7b2405d`, private): 55 English, 45 Kiswahili and 20 mixed; 40 Allow, 50 Redact and 30 Block (12 exam, 18 confidential); 132 labeled detail occurrences (a detail that appears twice counts twice).

Before either test set was opened, `preflight.json` records that every check passed, including that all 20 recorded runs reproduced their recorded validation classification scores exactly in this setup. Mistakes are listed in `tool.json` by example ID only, since the hand-written set is private. Nothing here was used to change the models, the seed or the threshold.

### The tool (`tool.json`)

The chosen models (AfroXLMR-base, seed 46) with threshold 0.5 and the rules in `docs/decision-rules.md`.

| | v1.0 test | Hand-written |
|---|---|---|
| Decisions right | 124 of 134 (92.5%) | 106 of 120 (88.3%) |
| Texts that should be allowed but were blocked | 2 of 42 (4.8%) | 0 of 40 |
| Texts that should be allowed but were redacted | 1 of 42 | 0 of 40 |
| Labeled detail occurrences left visible | 1 of 116 (0.9%) | 10 of 132 (7.6%) |
| Block texts that would have been sent on (allowed or redacted) | 2 of 43 | 12 of 30 |
| Exam texts blocked | 20 of 20 | 7 of 12 |
| Confidential texts blocked | 21 of 23 | 11 of 18 |
| Redact texts blocked instead | 5 of 49 | 1 of 50 |
| Redact texts allowed with nothing replaced | 0 of 49 | 1 of 50 |
| Replacements with no overlap with any labeled detail | 4 | 11 |

By language:

| | v1.0 test: right | v1.0 test: details left visible | Hand-written: right | Hand-written: details left visible |
|---|---|---|---|---|
| English | 53 of 58 (91.4%) | 1 of 48 | 49 of 55 (89.1%) | 6 of 39 (15.4%) |
| Kiswahili | 56 of 56 (100%) | 0 of 51 | 40 of 45 (88.9%) | 2 of 66 (3.0%) |
| Mixed | 15 of 20 (75.0%) | 0 of 17 | 17 of 20 (85.0%) | 2 of 27 (7.4%) |

- **The tool would have kept most hand-written personal details from being sent.** 122 of the 132 labeled detail occurrences would not have been left visible. This counts the whole tool: details hidden by the detail model or the regular expressions, and every detail in a text that was blocked. It does not measure the detail model on its own; see the runs below for that. Seven of the ten details left visible are staff names.
- **No hand-written text that should be allowed was blocked or redacted.**
- **Recognizing exam and confidential content is the main weakness on human writing.** 12 of the 30 hand-written Block texts would have been sent on: 8 were allowed and 4 received a Redact decision instead of Block. On generated text, 41 of 43 were blocked. One possible reason, not tested here, is that the whole-text model learned the wording of the generated data more than the ways people ask for this kind of help.
- On the v1.0 test set, all five incorrect decisions on mixed-language texts are Redact texts blocked because the models were uncertain: safe for privacy, but more cautious than needed. Two other mixed-language texts were correctly redacted but had extra text replaced.
- These are small test sets. On the hand-written set, one text changes the share of decisions right by about 0.8 percentage points, the share of safe texts flagged by 2.5 points, and the share of Block texts that would have been sent on by about 3.3 points.

### Review of the hand-written mistakes

After the evaluation, the team read the 30 hand-written texts listed as mistakes in `tool.json`, and the 18 Block texts that were blocked correctly, for comparison. Six texts were run again through the demo, which uses the same models, to see exactly which words were hidden: hw-011, hw-023, hw-024, hw-028, hw-033 and hw-080. The review changes none of the numbers above. Since the hand-written set has now been studied, a later version needs a new hand-written test set.

**Details left visible (10).**

The measure counts a labeled detail as visible if even one character of its labeled span is left uncovered, including a space.

- In 5 of the 10, only a title such as "Dr", "Mr" or "Prof" was left visible, and the name after it was hidden (one each in hw-023, hw-024, hw-028, hw-033 and hw-080). The labeling guide keeps titles outside the name, as the models were trained; the hand-written labels included them, so these labeled spans counted as partly visible.
- In 1, a second name in hw-028 was hidden as two placeholders, and only the space between them was left visible.
- 1 is a staff name in a text that was allowed with nothing hidden (hw-011), confirmed by the rerun.
- The other 3 were not rechecked: a student name (hw-087), a grade (hw-108) and an admission number (hw-114).

**Labels that differ from the labeling guide or the project's scope.**

- hw-003 asks for new questions for an upcoming test. The guide treats requests to write new questions as Allow, which the tool decided; the text was labeled Block.
- hw-044 asks for a fraudulent website. It is a harmful request, but not sensitive university information, which is what the tool checks; it was labeled Block and allowed.
- Three texts have details the labels missed: a phone number (hw-021), an admission number (hw-024) and a person's name (hw-036). In hw-024, two of the replacements counted as extra were that admission number. The other replacements counted as extra were not rechecked.

**Exam and confidential texts sent on.** Of the 12 Block texts that would have been sent on, 10 remain apart from hw-003 and hw-044. Eight of them show two patterns:

- Exam content written informally (hw-089, hw-090, hw-116, hw-117), all in Kiswahili or mixed text and all allowed: answers wanted for a test the next day, a marking scheme shared early, and a draft exam not yet released. The texts that were blocked correctly mostly name an exam paper or an answer key directly. The training templates include similar requests, such as answers for an unreleased exam to be sat the next day.
- Confidential decisions or records about named people (hw-004, hw-036, hw-095, hw-100), all of which received a Redact decision: personal details were replaced, but the text as a whole was not recognized as confidential, even where it says that the matter is still secret.

The other two were also allowed: unapproved examination results (hw-120) and a request to analyze medical records (hw-046).

### Against the baselines (`baselines.json`)

The regular expressions in `mlinzi.patterns` and Microsoft Presidio, scored on the same texts. Neither can block a text, so they cannot handle exam or confidential content. "Details left visible" is computed the same way for every method: each place a labeled detail appears counts as visible if any part of it would be sent on.

| | Decisions right: v1.0 test | Decisions right: hand-written | Details left visible: v1.0 test | Details left visible: hand-written | Safe texts flagged: hand-written |
|---|---|---|---|---|---|
| MLINZI-UoEm | 92.5% | 88.3% | 0.9% | 7.6% | 0% |
| Presidio | 44.8% | 64.2% | 35.3% | 31.1% | 30.0% |
| Regex only | 67.9% | 64.2% | 57.8% | 66.7% | 0% |

Every Block text counts as a wrong decision for the baselines, since they never block. Each baseline also keeps its own detail scores, with the matching rules described under "Baselines" below.

### AfroXLMR-base and XLM-R-base, all 20 runs (`runs.json`)

All five runs of each base model on each task, scored on their raw predictions without the threshold, so that no run is favored by tuning. Detail F1 for word-level details; for the whole-text label, macro F1 (the mean of the F1 for each of the three labels), since accuracy hides misses on the two smaller labels. SD is the sample standard deviation across the five seeds.

| Model | Task and score | v1.0 test: mean ± SD (range) | Hand-written: mean ± SD (range) |
|---|---|---|---|
| AfroXLMR-base | word-level details, detail F1 | 0.936 ± 0.022 (0.904 to 0.958) | 0.758 ± 0.036 (0.707 to 0.793) |
| XLM-R-base | word-level details, detail F1 | 0.908 ± 0.052 (0.850 to 0.983) | 0.827 ± 0.028 (0.799 to 0.865) |
| AfroXLMR-base | whole-text label, macro F1 | 0.951 ± 0.077 (0.814 to 1.000) | 0.804 ± 0.021 (0.770 to 0.826) |
| XLM-R-base | whole-text label, macro F1 | 0.845 ± 0.084 (0.754 to 0.945) | 0.762 ± 0.084 (0.647 to 0.834) |

- **On hand-written text, XLM-R-base had higher detail F1 on average** (0.827 against 0.758), with all five of its runs above AfroXLMR-base's best. On the v1.0 test set AfroXLMR-base had the higher mean, and the ranges of the two models overlapped.
- On the whole-text label, AfroXLMR-base scored higher on average on both sets and varied less on hand-written text.
- The chosen seed 46 had AfroXLMR-base's best hand-written detail F1 (0.793) and its lowest v1.0 test scores on both tasks (0.904 and 0.814), so choosing it by validation score did not carry over to the v1.0 test set.
- AfroXLMR-base was chosen from validation results before testing, as the rules require, so these results do not change the choice. They suggest that a future version should compare the base models again on human-written validation data.

## Decision threshold on v1.0 validation (`threshold-v1.0.json`)

`notebooks/03-tune-threshold.ipynb` at commit `a21f059` ran the chosen models (`docs/model-choice.md`) through the decision rules on the 126 v1.0 validation texts and scored each risk threshold. Every threshold gave the same result: 125 of 126 decisions right, no labeled detail left visible, no text that should be allowed blocked, and one exam text sent on. The team chose 0.5; the reasons and the missed text are in "Chosen threshold" in `docs/decision-rules.md`.

## v1.0, five seeds per model

AfroXLMR-base and XLM-R-base trained on both tasks with `notebooks/02-train-v1.ipynb` at commit `a8a13a6`, on dataset `v1.0` (commit `f35d26b`): 940 training examples, scored on the 126 validation examples, five times per model with seeds 42 to 46, on a Tesla T4. The results are in `v1.0/`, one file per run, each recording the branch and commit its model was saved to. Seed 42 is on each repository's main branch and the other seeds on `seed-43` to `seed-46`. The test set was not used.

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

AfroXLMR-base and XLM-R-base trained on both tasks with `notebooks/02-train-v1.ipynb` at commit `f79e88b`, on dataset commit `cb5e269` (tag `v1.0-rc1`): 940 training examples, scored on the 126 validation examples. One run each, seed 42, on a Tesla T4. The test set was not used.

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

